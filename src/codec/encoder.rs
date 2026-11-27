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
//!
//! On the GPU every stage stays `[time, channels]` (CL): the register-blocked
//! conv kernel wants that layout, the transformer already consumes it, and the
//! quantiser now reads it directly. The public channels-first entry points are
//! retained for the CPU twin and external callers.

use anyhow::Result;
use std::rc::Rc;

use super::Codec;
use crate::device::{Device, Tensor};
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
    /// One causal conv of the encoder stack, channels-first (public API / CPU).
    fn enc_conv(
        &self,
        x: &Tensor,
        weight_name: &str,
        bias_name: &str,
        cout: usize,
        ks: usize,
        stride: usize,
    ) -> Result<Tensor> {
        if self.device().is_gpu() {
            let y = if x.shape()[0] == 1 {
                // Mono `[1, T]` and `[T, 1]` share the same bytes: no copy, no view.
                let cl = x.handle([x.shape()[1], x.shape()[0]])?;
                self.enc_conv_cl(&cl, weight_name, bias_name, cout, ks, stride)?
            } else {
                let dev = self.device();
                let mut cl = dev.uninit([x.shape()[1], x.shape()[0]])?;
                ops::transpose(dev, x, &mut cl)?;
                self.enc_conv_cl(&cl, weight_name, bias_name, cout, ks, stride)?
            };
            let mut out = self.device().uninit([cout, y.shape()[0]])?;
            crate::ops::transpose(self.device(), &y, &mut out)?;
            return Ok(out);
        }
        let dev = self.device();
        let [cin, t_in] = x.shape();
        let bias = self.vector(bias_name, cout)?;
        let geometry = causal(ks, stride, t_in);
        let t_out = geometry.t_out;
        let mut out = dev.uninit([cout, t_out])?;
        let weight = self.tensor(weight_name, [cout, cin * ks])?;
        let mut geometry = geometry;
        geometry.cin = cin;
        geometry.cout = cout;
        ops::conv1d(dev, x, &weight, &bias, &mut out, &geometry)?;
        Ok(out)
    }

    /// The same conv on a channels-last `[t, cin]` tensor (GPU only).
    fn enc_conv_cl(
        &self,
        x: &Tensor,
        weight_name: &str,
        bias_name: &str,
        cout: usize,
        ks: usize,
        stride: usize,
    ) -> Result<Tensor> {
        let Device::Gpu(gpu) = self.device() else {
            anyhow::bail!("enc_conv_cl is GPU-only");
        };
        let [t_in, cin] = x.shape();
        let bias = self.vector(bias_name, cout)?;
        let t_out = t_in.div_ceil(stride);
        let y = self.device().uninit([t_out, cout])?;
        let win_len = 64 * stride + ks;
        // GEMM stages 64 rows; larger stride needs a wider input window than
        // the 4x4 kernel's staging buffer, so those layers use the chunked path.
        // A 1x1 causal conv is a plain [cout, cin] projection; the packed tile
        // kernel wastes 15/16 of its work on zero taps.
        if ks == 1 && stride == 1 && cin % 4 == 0 {
            let weight = self.tensor(weight_name, [cout, cin])?;
            crate::gpu_ops::linear(
                gpu,
                x.gpu_buffer()?,
                weight.gpu_buffer()?,
                Some(bias.gpu_buffer()?),
                y.gpu_buffer()?,
                t_out,
                cout,
                cin,
            );
        } else if win_len <= 128 {
            let packed = self.packed_conv1d(weight_name, cout, cin, ks)?;
            // The 4x4 kernel stages 64 output steps; one tile fits in its
            // 16-channel window, so even stride-1 layers stay on this path.
            crate::gpu_ops::conv1d_reg8(
                gpu,
                x.gpu_buffer()?,
                packed.gpu_buffer()?,
                bias.gpu_buffer()?,
                y.gpu_buffer()?,
                cin,
                cout,
                ks,
                1,
                stride,
                ks - stride,
                t_in,
                t_out,
            );
        } else {
            let packed = self.packed_conv1d(weight_name, cout, cin, ks)?;
            crate::gpu_ops::conv1d_cl(
                gpu,
                x.gpu_buffer()?,
                packed.gpu_buffer()?,
                bias.gpu_buffer()?,
                y.gpu_buffer()?,
                cin,
                cout,
                ks,
                1,
                stride,
                ks - stride,
                t_in,
                t_out,
            );
        }
        Ok(y)
    }

    /// `MimiResnetBlock`, channels-first (CPU / external callers).
    fn enc_resnet(&self, x: &Tensor, prefix: &str) -> Result<Tensor> {
        let dev = self.device();
        let channels = x.shape()[0];
        let mut h = dev.copy(x)?;
        ops::elu(dev, &mut h)?;
        let h = self.enc_conv(
            &h,
            &format!("{prefix}.block.1.conv.weight"),
            &format!("{prefix}.block.1.conv.bias"),
            channels / 2,
            3,
            1,
        )?;
        let mut h = h;
        ops::elu(dev, &mut h)?;
        let out = self.enc_conv(
            &h,
            &format!("{prefix}.block.3.conv.weight"),
            &format!("{prefix}.block.3.conv.bias"),
            channels,
            1,
            1,
        )?;
        let mut sum = dev.uninit(x.shape())?;
        ops::add(dev, &out, x, &mut sum)?;
        Ok(sum)
    }

    /// The same block in channels-last layout (GPU only).
    fn enc_resnet_cl(&self, x: &Tensor, prefix: &str) -> Result<Tensor> {
        let dev = self.device();
        let channels = x.shape()[1];
        let mut h = dev.copy(x)?;
        ops::elu(dev, &mut h)?;
        let h = self.enc_conv_cl(
            &h,
            &format!("{prefix}.block.1.conv.weight"),
            &format!("{prefix}.block.1.conv.bias"),
            channels / 2,
            3,
            1,
        )?;
        let mut h = h;
        ops::elu(dev, &mut h)?;
        let out = self.enc_conv_cl(
            &h,
            &format!("{prefix}.block.3.conv.weight"),
            &format!("{prefix}.block.3.conv.bias"),
            channels,
            1,
            1,
        )?;
        let mut sum = dev.uninit(x.shape())?;
        ops::add(dev, &out, x, &mut sum)?;
        Ok(sum)
    }

    /// SEANet encoder: `[channels=1, samples]` -> `[512, samples / 960]`.
    pub fn seanet_encode(&self, audio: &Tensor) -> Result<Tensor> {
        let dev = self.device();
        if audio.shape()[0] != 1 {
            anyhow::bail!(
                "seanet_encode expects mono audio, got {} channels",
                audio.shape()[0]
            );
        }
        if dev.is_gpu() {
            let cl = audio.handle([audio.shape()[1], 1])?;
            let y = self.seanet_encode_cl(&cl)?;
            let out = dev.uninit([512, y.shape()[0]])?;
            let mut out = out;
            crate::ops::transpose(dev, &y, &mut out)?;
            return Ok(out);
        }
        let mut h = self.enc_conv(
            audio,
            "encoder.encoder.layers.0.conv.weight",
            "encoder.encoder.layers.0.conv.bias",
            64,
            7,
            1,
        )?;
        for (resnet, conv, stride, cout) in [
            (1usize, 3usize, 4usize, 128usize),
            (4, 6, 5, 256),
            (7, 9, 6, 512),
            (10, 12, 8, 1024),
        ] {
            h = self.enc_resnet(&h, &format!("encoder.encoder.layers.{resnet}"))?;
            ops::elu(dev, &mut h)?;
            h = self.enc_conv(
                &h,
                &format!("encoder.encoder.layers.{conv}.conv.weight"),
                &format!("encoder.encoder.layers.{conv}.conv.bias"),
                cout,
                2 * stride,
                stride,
            )?;
        }
        ops::elu(dev, &mut h)?;
        self.enc_conv(
            &h,
            "encoder.encoder.layers.14.conv.weight",
            "encoder.encoder.layers.14.conv.bias",
            512,
            3,
            1,
        )
    }

    /// SEANet encoder in channels-last layout: `[T, 1]` -> `[frames, 512]`.
    ///
    /// The mono waveform's bytes are the same in `[1, T]` and `[T, 1]`; the GPU
    /// graph keeps this layout all the way into the transformer and quantiser.
    pub fn seanet_encode_cl(&self, audio: &Tensor) -> Result<Tensor> {
        let dev = self.device();
        if audio.shape()[1] != 1 {
            anyhow::bail!(
                "seanet_encode_cl expects mono audio, got {}",
                audio.shape()[1]
            );
        }
        let mut h = self.enc_conv_cl(
            audio,
            "encoder.encoder.layers.0.conv.weight",
            "encoder.encoder.layers.0.conv.bias",
            64,
            7,
            1,
        )?;
        for (resnet, conv, stride, cout) in [
            (1usize, 3usize, 4usize, 128usize),
            (4, 6, 5, 256),
            (7, 9, 6, 512),
            (10, 12, 8, 1024),
        ] {
            h = self.enc_resnet_cl(&h, &format!("encoder.encoder.layers.{resnet}"))?;
            ops::elu(dev, &mut h)?;
            h = self.enc_conv_cl(
                &h,
                &format!("encoder.encoder.layers.{conv}.conv.weight"),
                &format!("encoder.encoder.layers.{conv}.conv.bias"),
                cout,
                2 * stride,
                stride,
            )?;
        }
        ops::elu(dev, &mut h)?;
        self.enc_conv_cl(
            &h,
            "encoder.encoder.layers.14.conv.weight",
            "encoder.encoder.layers.14.conv.bias",
            512,
            3,
            1,
        )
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
            let mut normed = dev.uninit([frames, hidden])?;
            ops::layer_norm(dev, &h, &ln_w, &ln_b, &mut normed, enc.norm_eps)?;

            let q_w = self.tensor(&format!("{p}.self_attn.q_proj.weight"), [q_dim, hidden])?;
            let k_w = self.tensor(&format!("{p}.self_attn.k_proj.weight"), [q_dim, hidden])?;
            let v_w = self.tensor(&format!("{p}.self_attn.v_proj.weight"), [q_dim, hidden])?;
            let o_w = self.tensor(&format!("{p}.self_attn.o_proj.weight"), [hidden, q_dim])?;
            let mut q = dev.uninit([frames, q_dim])?;
            let mut k = dev.uninit([frames, q_dim])?;
            let mut v = dev.uninit([frames, q_dim])?;
            ops::linear(dev, &normed, &q_w, None, &mut q)?;
            ops::linear(dev, &normed, &k_w, None, &mut k)?;
            ops::linear(dev, &normed, &v_w, None, &mut v)?;
            let theta = self.encoder_rope_theta();
            ops::rope(dev, &mut q, enc.num_attention_heads, enc.head_dim, theta)?;
            ops::rope(dev, &mut k, enc.num_attention_heads, enc.head_dim, theta)?;

            let mut attended = dev.uninit([frames, q_dim])?;
            // Full causal attention, *not* the config's `sliding_window: 250`.
            // The reference's `MimiTransformerModel` builds a plain causal mask
            // here (measured: query 0/1/250/252 keep 1/2/251/253 keys, always
            // from key 0), so a 250-key window - what the config field suggests -
            // diverges from frame 250 on. That was the encoder tail bug: a 10 s
            // reference recording got 17/2032 prompt codes wrong and the LM
            // started off on the wrong foot.
            ops::attention(
                dev,
                &q,
                &k,
                &v,
                &mut attended,
                enc.num_attention_heads,
                enc.head_dim,
                frames,
            )?;
            let mut projected = dev.uninit([frames, hidden])?;
            ops::linear(dev, &attended, &o_w, None, &mut projected)?;
            let attn_scale = self.vector(&format!("{p}.self_attn_layer_scale.scale"), hidden)?;
            let mut x1 = dev.uninit([frames, hidden])?;
            ops::add_scaled(dev, &h, &projected, &attn_scale, &mut x1)?;

            let ln2_w = self.vector(&format!("{p}.post_attention_layernorm.weight"), hidden)?;
            let ln2_b = self.vector(&format!("{p}.post_attention_layernorm.bias"), hidden)?;
            let mut normed2 = dev.uninit([frames, hidden])?;
            ops::layer_norm(dev, &x1, &ln2_w, &ln2_b, &mut normed2, enc.norm_eps)?;
            let fc1 = self.tensor(&format!("{p}.mlp.fc1.weight"), [inter, hidden])?;
            let fc2 = self.tensor(&format!("{p}.mlp.fc2.weight"), [hidden, inter])?;
            let mut wide = dev.uninit([frames, inter])?;
            ops::linear(dev, &normed2, &fc1, None, &mut wide)?;
            ops::gelu(dev, &mut wide)?;
            let mut narrow = dev.uninit([frames, hidden])?;
            ops::linear(dev, &wide, &fc2, None, &mut narrow)?;
            let mlp_scale = self.vector(&format!("{p}.mlp_layer_scale.scale"), hidden)?;
            let mut out = dev.uninit([frames, hidden])?;
            ops::add_scaled(dev, &x1, &narrow, &mlp_scale, &mut out)?;
            h = out;
        }
        Ok(h)
    }

    /// `downsample`: causal conv(512 -> 512, k4, s2), no bias. Channels-first
    /// entry point (kept for the CPU twin and external callers).
    pub fn encoder_downsample(&self, x: &Tensor) -> Result<Tensor> {
        let dev = self.device();
        let [channels, t_in] = x.shape();
        let weight = self.tensor("encoder.downsample.conv.weight", [channels, channels * 4])?;
        let zero = dev.zeros([channels, 1])?;

        const KS: usize = 4;
        const STRIDE: usize = 2;
        let pad = KS - STRIDE;
        let tail = KS;
        let padded_len = t_in + pad + tail;
        let padded = match dev {
            crate::device::Device::Gpu(gpu) => {
                let padded = dev.uninit([channels, padded_len])?;
                crate::gpu_ops::replicate_pad(
                    gpu,
                    x.gpu_buffer()?,
                    padded.gpu_buffer()?,
                    channels,
                    t_in,
                    pad,
                    tail,
                );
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
        let mut geometry = causal(KS, STRIDE, padded_len);
        geometry.pad = 0;
        geometry.t_out = t_in.div_ceil(STRIDE);
        geometry.cin = channels;
        geometry.cout = channels;
        let mut out = dev.uninit([channels, geometry.t_out])?;
        ops::conv1d(dev, &padded, &weight, &zero, &mut out, &geometry)?;
        Ok(out)
    }

    /// Channels-last `downsample`: `[t_in, 512]` -> `[t_out, 512]`.
    pub fn encoder_downsample_cl(&self, x: &Tensor) -> Result<Tensor> {
        let Device::Gpu(gpu) = self.device() else {
            anyhow::bail!("encoder_downsample_cl is GPU-only");
        };
        let [t_in, channels] = x.shape();
        // The conv shader adds `b[co]` for every output channel, so the no-bias
        // downsample needs a full-length zero vector, not `dummy_bias()` (1 f32).
        let zkey = "encoder.downsample.zero-bias";
        let cached = self.cache_ref().borrow().get(zkey).cloned();
        let zero = if let Some(t) = cached {
            t
        } else {
            let t = Rc::new(self.device().zeros([channels, 1])?);
            self.cache_ref().borrow_mut().insert(zkey.into(), t.clone());
            t
        };
        const KS: usize = 4;
        const STRIDE: usize = 2;
        let pad = KS - STRIDE;
        let tail = KS;
        let padded_len = t_in + pad + tail;
        let padded = self.device().uninit([padded_len, channels])?;
        crate::gpu_ops::replicate_pad_cl(
            gpu,
            x.gpu_buffer()?,
            padded.gpu_buffer()?,
            t_in,
            channels,
            pad,
            tail,
        );
        let packed =
            self.packed_conv1d("encoder.downsample.conv.weight", channels, channels, KS)?;
        let t_out = t_in.div_ceil(STRIDE);
        let out = self.device().uninit([t_out, channels])?;
        crate::gpu_ops::conv1d_cl(
            gpu,
            padded.gpu_buffer()?,
            packed.gpu_buffer()?,
            zero.gpu_buffer()?,
            out.gpu_buffer()?,
            channels,
            channels,
            KS,
            1,
            STRIDE,
            0,
            padded_len,
            t_out,
        );
        Ok(out)
    }
}
