//! Encoder half of the codec: reference audio -> codes.
//!
//! Mirrors `MimiEncoder` as the checkpoint builds it:
//!
//! ```text
//! conv(1->64, k7) -> [resnet(64) elu conv(64->128,k8,s4)] x4 ... -> conv(1024->512,k3)
//!   -> encoder_transformer (8 layers, LayerNorm+affine, GELU MLP, layer scale,
//!      sliding window 250, RoPE theta 1e4)
//!   -> downsample conv(512->512, k4, s2)
//!   -> SplitResidualVectorQuantizer.encode(16)
//! ```
//!
//! Causal strided convs use `pad = kernel - stride` and `out = ceil(in / stride)`,
//! which is what makes the golden 82 211 samples land on 86 frames (82211 / 960).

use anyhow::Result;

use super::Codec;
use crate::device::Tensor;
use crate::ops::{self, Conv1d};

/// `MimiConv1d` geometry for a causal strided convolution.
fn causal(ks: usize, stride: usize, t_in: usize) -> Conv1d {
    Conv1d {
        cin: 0, // filled by the caller
        cout: 0,
        ks,
        dilation: 1,
        stride,
        pad: ks - stride,
        t_in,
        t_out: t_in.div_ceil(stride),
    }
}

impl Codec {
    /// One causal conv of the encoder stack (`bias` present on every layer).
    fn enc_conv(&self, x: &Tensor, weight_name: &str, bias_name: &str, cout: usize,
                ks: usize, stride: usize) -> Result<Tensor> {
        let dev = self.device();
        let [cin, t_in] = x.shape();
        let bias = self.vector(bias_name, cout)?;
        let geometry = causal(ks, stride, t_in);
        let t_out = geometry.t_out;
        let mut out = dev.uninit([cout, t_out])?;
        if let crate::device::Device::Gpu(gpu) = dev {
            // Channels-last register-blocked kernel, the same one the decoder
            // uses: the channels-first fallback is one thread per output with no
            // weight reuse, and the encoder ran at ~70 GFLOP/s (3% of this card)
            // because of it. Earlier the CL detour measured slower here - that
            // was before the 8x8 blocking and before the workgroup staging array
            // was cut from 36 KB to 8 KB (six times the occupancy).
            let packed = self.packed_conv1d(weight_name, cout, cin, ks)?;
            // Pooled scratch (see `seanet::causal_conv`): these are the encoder's
            // largest allocations and they used to bypass the pool entirely.
            let x_cl = dev.uninit([t_in, cin])?;
            crate::gpu_ops::transpose(gpu, x.gpu_buffer()?, x_cl.gpu_buffer()?, cin, t_in);
            let y_cl = dev.uninit([t_out, cout])?;
            // The 8x8-blocked kernel stages 64 output timesteps, i.e.
            // `64*stride + kernel` input samples per channel; its 8 KB window
            // covers the decoder's stride-1 shapes but not the encoder's strided
            // ones (528 samples at stride 8). Those go to the older channels-last
            // kernel, whose staging holds 640.
            let win_len = 64 * stride + ks;
            if win_len <= 128 {
                crate::gpu_ops::conv1d_reg8(gpu, x_cl.gpu_buffer()?, packed.gpu_buffer()?,
                                            bias.gpu_buffer()?, y_cl.gpu_buffer()?,
                                            cin, cout, ks, 1, stride, ks - stride, t_in, t_out);
            } else {
                crate::gpu_ops::conv1d_cl(gpu, x_cl.gpu_buffer()?, packed.gpu_buffer()?,
                                          bias.gpu_buffer()?, y_cl.gpu_buffer()?,
                                          cin, cout, ks, 1, stride, ks - stride, t_in, t_out);
            }
            crate::gpu_ops::transpose(gpu, y_cl.gpu_buffer()?, out.gpu_buffer()?, t_out, cout);
            return Ok(out);
        }
        let weight = self.tensor(weight_name, [cout, cin * ks])?;
        let mut geometry = geometry;
        geometry.cin = cin;
        geometry.cout = cout;
        ops::conv1d(dev, x, &weight, &bias, &mut out, &geometry)?;
        Ok(out)
    }

    /// `MimiResnetBlock`: elu -> conv(k3) -> elu -> conv(k1) + residual.
    fn enc_resnet(&self, x: &Tensor, prefix: &str) -> Result<Tensor> {
        let dev = self.device();
        let channels = x.shape()[0];
        let mut h = dev.copy(x)?;
        ops::elu(dev, &mut h)?;
        let h = self.enc_conv(&h, &format!("{prefix}.block.1.conv.weight"),
                              &format!("{prefix}.block.1.conv.bias"), channels / 2, 3, 1)?;
        let mut h = h;
        ops::elu(dev, &mut h)?;
        let out = self.enc_conv(&h, &format!("{prefix}.block.3.conv.weight"),
                                &format!("{prefix}.block.3.conv.bias"), channels, 1, 1)?;
        let mut sum = dev.zeros(x.shape())?;
        ops::add(dev, &out, x, &mut sum)?;
        Ok(sum)
    }

    /// SEANet encoder: `[channels=1, samples]` -> `[512, samples / 960]`.
    pub fn seanet_encode(&self, audio: &Tensor) -> Result<Tensor> {
        let dev = self.device();
        if audio.shape()[0] != 1 {
            anyhow::bail!("seanet_encode expects mono audio, got {} channels", audio.shape()[0]);
        }
        let mut h = self.enc_conv(audio, "encoder.encoder.layers.0.conv.weight",
                                  "encoder.encoder.layers.0.conv.bias", 64, 7, 1)?;
        // Stage pattern taken from the module list: resnet, elu, strided conv.
        for (resnet, conv, stride, cout) in
            [(1usize, 3usize, 4usize, 128usize), (4, 6, 5, 256), (7, 9, 6, 512), (10, 12, 8, 1024)]
        {
            h = self.enc_resnet(&h, &format!("encoder.encoder.layers.{resnet}"))?;
            ops::elu(dev, &mut h)?;
            h = self.enc_conv(&h, &format!("encoder.encoder.layers.{conv}.conv.weight"),
                              &format!("encoder.encoder.layers.{conv}.conv.bias"), cout, 2 * stride, stride)?;
        }
        // Trailing ELU then the last 1024 -> 512 conv.
        ops::elu(dev, &mut h)?;
        self.enc_conv(&h, "encoder.encoder.layers.14.conv.weight",
                      "encoder.encoder.layers.14.conv.bias", 512, 3, 1)
    }
}

impl Codec {
    /// Encoder transformer: 8 layers of pre-norm attention + GELU MLP, each with
    /// a learned layer scale. `LayerNorm` here has affine bias (unlike the
    /// decoder's RMSNorm), and the attention window is 250.
    pub fn encoder_transformer(&self, x: &Tensor) -> Result<Tensor> {
        let dev = self.device();
        let enc = &self.enc;
        let [frames, hidden] = x.shape();
        let inter = enc.intermediate_size;
        let q_dim = enc.num_attention_heads * enc.head_dim;
        let mut h = dev.copy(x)?;

        for index in 0..enc.num_hidden_layers {
            let p = format!("encoder.encoder_transformer.layers.{index}");
            let ln_w = self.vector(&format!("{p}.input_layernorm.weight"), hidden)?;
            let ln_b = self.vector(&format!("{p}.input_layernorm.bias"), hidden)?;
            let mut normed = dev.zeros([frames, hidden])?;
            ops::layer_norm(dev, &h, &ln_w, &ln_b, &mut normed, enc.norm_eps)?;

            let q_w = self.tensor(&format!("{p}.self_attn.q_proj.weight"), [q_dim, hidden])?;
            let k_w = self.tensor(&format!("{p}.self_attn.k_proj.weight"), [q_dim, hidden])?;
            let v_w = self.tensor(&format!("{p}.self_attn.v_proj.weight"), [q_dim, hidden])?;
            let o_w = self.tensor(&format!("{p}.self_attn.o_proj.weight"), [hidden, q_dim])?;
            let mut q = dev.zeros([frames, q_dim])?;
            let mut k = dev.zeros([frames, q_dim])?;
            let mut v = dev.zeros([frames, q_dim])?;
            ops::linear(dev, &normed, &q_w, None, &mut q)?;
            ops::linear(dev, &normed, &k_w, None, &mut k)?;
            ops::linear(dev, &normed, &v_w, None, &mut v)?;
            let theta = self.encoder_rope_theta();
            ops::rope(dev, &mut q, enc.num_attention_heads, enc.head_dim, theta)?;
            ops::rope(dev, &mut k, enc.num_attention_heads, enc.head_dim, theta)?;

            let mut attended = dev.zeros([frames, q_dim])?;
            // Full causal attention, *not* the config's `sliding_window: 250`.
            // The reference's `MimiTransformerModel` builds a plain causal mask
            // here (measured: query 0/1/250/252 keep 1/2/251/253 keys, always
            // from key 0), so a 250-key window - what the config field suggests -
            // diverges from frame 250 on. That was the encoder tail bug: a 10 s
            // reference recording got 17/2032 prompt codes wrong and the LM
            // started off on the wrong foot.
            ops::attention(dev, &q, &k, &v, &mut attended, enc.num_attention_heads, enc.head_dim,
                           frames)?;
            let mut projected = dev.zeros([frames, hidden])?;
            ops::linear(dev, &attended, &o_w, None, &mut projected)?;
            let attn_scale = self.vector(&format!("{p}.self_attn_layer_scale.scale"), hidden)?;
            let mut x1 = dev.zeros([frames, hidden])?;
            ops::add_scaled(dev, &h, &projected, &attn_scale, &mut x1)?;

            let ln2_w = self.vector(&format!("{p}.post_attention_layernorm.weight"), hidden)?;
            let ln2_b = self.vector(&format!("{p}.post_attention_layernorm.bias"), hidden)?;
            let mut normed2 = dev.zeros([frames, hidden])?;
            ops::layer_norm(dev, &x1, &ln2_w, &ln2_b, &mut normed2, enc.norm_eps)?;
            let fc1 = self.tensor(&format!("{p}.mlp.fc1.weight"), [inter, hidden])?;
            let fc2 = self.tensor(&format!("{p}.mlp.fc2.weight"), [hidden, inter])?;
            let mut wide = dev.zeros([frames, inter])?;
            ops::linear(dev, &normed2, &fc1, None, &mut wide)?;
            ops::gelu(dev, &mut wide)?;
            let mut narrow = dev.zeros([frames, hidden])?;
            ops::linear(dev, &wide, &fc2, None, &mut narrow)?;
            let mlp_scale = self.vector(&format!("{p}.mlp_layer_scale.scale"), hidden)?;
            let mut out = dev.zeros([frames, hidden])?;
            ops::add_scaled(dev, &x1, &narrow, &mlp_scale, &mut out)?;
            h = out;
        }
        Ok(h)
    }

    /// `downsample`: causal conv(512 -> 512, k4, s2), no bias.
    ///
    /// This one module uses `pad_mode="replicate"` while every other convolution in
    /// the codec uses `"constant"` (verified on the live modules). With causal
    /// padding that only changes the first output frame, which is exactly where the
    /// port diverged before. The two replicated frames are prepended here instead of
    /// adding a second padding mode to the kernels.
    pub fn encoder_downsample(&self, x: &Tensor) -> Result<Tensor> {
        let dev = self.device();
        let [channels, t_in] = x.shape();
        let weight = self.tensor("encoder.downsample.conv.weight", [channels, channels * 4])?;
        let zero = dev.zeros([channels, 1])?;

        const KS: usize = 4;
        const STRIDE: usize = 2;
        let pad = KS - STRIDE;
        // `pad_mode="replicate"` pads *both* ends. The left copy only shifts the
        // first frame, but the right one decides the last frame whenever the
        // input length is odd: its window reaches one sample past the signal, and
        // HF replicates the final sample there instead of reading a zero.
        let tail = KS;
        let padded_len = t_in + pad + tail;
        // On the card: this used to download the whole 512 x 43 x 4 B activation,
        // pad it on the host and upload it again, inside the one encode stage the
        // port was already 4.7x slower than cuDNN on.
        let padded = match dev {
            crate::device::Device::Gpu(gpu) => {
                let padded = dev.uninit([channels, padded_len])?;
                crate::gpu_ops::replicate_pad(gpu, x.gpu_buffer()?, padded.gpu_buffer()?,
                                              channels, t_in, pad, tail);
                padded
            }
            crate::device::Device::Cpu => {
                let host = dev.read(x)?;
                let mut padded = vec![0.0f32; channels * padded_len];
                for channel in 0..channels {
                    let src = &host[channel * t_in..(channel + 1) * t_in];
                    let dst = &mut padded[channel * padded_len..(channel + 1) * padded_len];
                    for slot in dst.iter_mut().take(pad) {
                        *slot = src[0]; // replicate the first frame
                    }
                    dst[pad..pad + t_in].copy_from_slice(src);
                    for slot in dst[pad + t_in..].iter_mut() {
                        *slot = src[t_in - 1]; // replicate the last frame
                    }
                }
                dev.tensor([channels, padded_len], &padded)?
            }
        };

        // The padding is materialised, so pad = 0 and the output length is the
        // reference's `ceil(input / stride)` — not derived from the padded length.
        let mut geometry = causal(KS, STRIDE, padded_len);
        geometry.pad = 0;
        geometry.t_out = t_in.div_ceil(STRIDE);
        geometry.cin = channels;
        geometry.cout = channels;
        let mut out = dev.zeros([channels, geometry.t_out])?;
        ops::conv1d(dev, &padded, &weight, &zero, &mut out, &geometry)?;
        Ok(out)
    }
}
