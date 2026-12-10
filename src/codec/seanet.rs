//! SEANet decoder tail: `decoder.0` conv, four upsampling blocks, final SnakeBeta
//! and the mono output conv. This is where codes become a waveform.

use anyhow::{bail, Result};
use std::rc::Rc;

use super::Codec;
use crate::cpu_ops;
use crate::device::{Device, Tensor};
use crate::ops::{self, Conv1d};
use crate::shaders;

/// `CausalConvNet(in, out, kernel, dilation)`: `pad = (kernel - 1) * dilation`,
/// time preserved. The reference computes the same padding and adds no extra tail
/// for stride 1.
fn causal_conv(
    codec: &Codec,
    x: &Tensor,
    weight_name: &str,
    bias_name: &str,
    cout: usize,
    ks: usize,
    dilation: usize,
) -> Result<Tensor> {
    let dev = codec.device();
    let [cin, frames] = x.shape();
    let bias = codec.vector(bias_name, cout)?;
    let mut out = dev.zeros([cout, frames])?;
    if let Device::Gpu(gpu) = dev {
        // Channels-last detour: the staged CL kernel is 3-5x faster than the
        // naive tiled one at these shapes, and on the P104 the two transposes
        // cost ~1 ms per 72 MB pass - noise against the kernel time.
        //
        // Only the packed copy of the weight goes to the card. Uploading the
        // checkpoint-layout f32 weight as well (`codec.tensor`) doubled every
        // convolution's PCIe traffic for a tensor this path never reads: at the
        // first decoder block that was 50 ms of a 62 ms stage.
        let packed = codec.packed_conv1d(weight_name, cout, cin, ks)?;
        // Pooled scratch: these are two 72 MB buffers at block 4 and a fresh
        // Vulkan allocation per call is what made the block-4 `conv1` jitter
        // between 6.8 and 17.5 ms.
        let x_cl = dev.uninit([frames, cin])?;
        crate::gpu_ops::transpose(gpu, x.gpu_buffer()?, x_cl.gpu_buffer()?, cin, frames);
        let y_cl = dev.uninit([frames, cout])?;
        crate::gpu_ops::conv1d_reg8(
            gpu,
            x_cl.gpu_buffer()?,
            packed.gpu_buffer()?,
            bias.gpu_buffer()?,
            y_cl.gpu_buffer()?,
            cin,
            cout,
            ks,
            dilation,
            1,
            (ks - 1) * dilation,
            frames,
            frames,
        );
        crate::gpu_ops::transpose(gpu, y_cl.gpu_buffer()?, out.gpu_buffer()?, frames, cout);
        return Ok(out);
    }
    let weight = codec.tensor(weight_name, [cout, cin * ks])?;
    let conv = Conv1d::causal(cin, cout, ks, frames).dilated(dilation);
    ops::conv1d(dev, x, &weight, &bias, &mut out, &conv)?;
    Ok(out)
}

/// `dst[dst_off .. dst_off+len] = src[src_off .. src_off+len]` on either device.
fn copy_range(
    dev: &Device,
    src: &Tensor,
    src_off: usize,
    dst: &mut Tensor,
    dst_off: usize,
    len: usize,
) -> Result<()> {
    match dev {
        Device::Gpu(gpu) => {
            crate::gpu_ops::copy_range(
                gpu,
                src.gpu_buffer()?,
                src_off,
                dst.gpu_buffer()?,
                dst_off,
                len,
            );
            Ok(())
        }
        Device::Cpu => {
            let from = src.cpu_slice()?;
            let to = dst.cpu_slice_mut()?;
            to[dst_off..dst_off + len].copy_from_slice(&from[src_off..src_off + len]);
            Ok(())
        }
    }
}

/// One `DecoderResidualUnit`: snake -> conv7(dilated) -> snake -> conv1 -> add.
/// One channels-last convolution: `[t_in, cin]` -> `[t_in, cout]`, no transposes.
///
/// The register-blocked kernel works channels-last; the channels-first tensors
/// around it exist only because the elementwise kernels were written that way.
/// Keeping a whole residual unit in this layout removes four transposes per unit
/// (0.36 ms each at block 4, and 40 MB of DRAM traffic apiece) and lets each
/// convolution read what the previous dispatch just wrote.
fn causal_conv_cl(
    codec: &Codec,
    x_cl: &Tensor,
    weight_name: &str,
    bias_name: &str,
    cout: usize,
    ks: usize,
    dilation: usize,
) -> Result<Tensor> {
    let Device::Gpu(gpu) = codec.device() else {
        bail!("causal_conv_cl is GPU-only");
    };
    let [t_in, cin] = x_cl.shape();
    let packed = codec.packed_conv1d(weight_name, cout, cin, ks)?;
    let bias = codec.vector(bias_name, cout)?;
    // Pooled and owned: the tensor returns its buffer to the scratch pool when
    // the block drops it (owned: false left every activation to the allocator).
    let y = codec.device().uninit([t_in, cout])?;
    crate::gpu_ops::conv1d_reg8(
        gpu,
        x_cl.gpu_buffer()?,
        packed.gpu_buffer()?,
        bias.gpu_buffer()?,
        y.gpu_buffer()?,
        cin,
        cout,
        ks,
        dilation,
        1,
        (ks - 1) * dilation,
        t_in,
        t_in,
    );
    Ok(y)
}

/// SnakeBeta over a channels-last `[time, channels]` tensor, out of place.
fn snake_cl(codec: &Codec, x_cl: &Tensor, alpha_name: &str, beta_name: &str) -> Result<Tensor> {
    let Device::Gpu(gpu) = codec.device() else {
        bail!("snake_cl is GPU-only");
    };
    let [time, channels] = x_cl.shape();
    let (ea, eb) = codec.snake_tables(alpha_name, beta_name, channels)?;
    // One src -> dst pass: the copy this replaced moved the whole activation
    // (up to 170 MB at block 4) through the device for nothing.
    let out = codec.device().uninit(x_cl.shape())?;
    crate::gpu_ops::snake_beta_cl_out(
        gpu,
        x_cl.gpu_buffer()?,
        ea.gpu_buffer()?,
        eb.gpu_buffer()?,
        out.gpu_buffer()?,
        time,
        channels,
    );
    Ok(out)
}

/// Channels-last `[t, c]` -> channels-first `[c, t]`.
fn to_channels_first(codec: &Codec, x_cl: &Tensor) -> Result<Tensor> {
    let Device::Gpu(gpu) = codec.device() else {
        bail!("to_channels_first is GPU-only");
    };
    let [t, c] = x_cl.shape();
    let out = codec.device().zeros([c, t])?;
    crate::gpu_ops::transpose(gpu, x_cl.gpu_buffer()?, out.gpu_buffer()?, t, c);
    Ok(out)
}

/// Channels-first `[c, t]` -> channels-last `[t, c]`.
fn to_channels_last(codec: &Codec, x: &Tensor) -> Result<Tensor> {
    let Device::Gpu(gpu) = codec.device() else {
        bail!("to_channels_last is GPU-only");
    };
    let [c, t] = x.shape();
    let out = codec.device().zeros([t, c])?;
    crate::gpu_ops::transpose(gpu, x.gpu_buffer()?, out.gpu_buffer()?, c, t);
    Ok(out)
}

fn residual_unit(codec: &Codec, x_cl: &Tensor, prefix: &str, dilation: usize) -> Result<Tensor> {
    let dev: &Device = codec.device();
    // GPU: `x_cl` is channels-last `[time, channels]`; CPU keeps channels-first.
    let channels = if dev.is_gpu() {
        x_cl.shape()[1]
    } else {
        x_cl.shape()[0]
    };
    let x = x_cl;
    // CPU: fuse each snake into its convolution and the residual into the last one.
    if !dev.is_gpu() {
        let cv1 = codec.snake_conv(
            x,
            &format!("{prefix}.act1"),
            &format!("{prefix}.conv1.conv.weight"),
            &format!("{prefix}.conv1.conv.bias"),
            channels,
            7,
            dilation,
            None,
        )?;
        return codec.snake_conv(
            &cv1,
            &format!("{prefix}.act2"),
            &format!("{prefix}.conv2.conv.weight"),
            &format!("{prefix}.conv2.conv.bias"),
            channels,
            1,
            1,
            Some(x),
        );
    }

    let prof = std::env::var("M5_PROFILE_DEEP").is_ok() && dev.is_gpu();
    let mut tick = std::time::Instant::now();
    let lap = |name: &str, tick: &mut std::time::Instant| {
        if prof {
            if let Device::Gpu(gpu) = dev {
                gpu.sync();
            }
            eprintln!(
                "          {name}: {:.0}us",
                tick.elapsed().as_secs_f64() * 1e6
            );
        }
        *tick = std::time::Instant::now();
    };
    lap("unit-start", &mut tick);
    // `x` arrives channels-last (the block converts once, see `decoder_block`):
    // snake -> conv7 -> snake -> conv1 -> residual add stays in that layout, so
    // the four per-convolution transposes disappear.
    let h = snake_cl(
        codec,
        x,
        &format!("{prefix}.act1.alpha"),
        &format!("{prefix}.act1.beta"),
    )?;
    lap("snake1", &mut tick);
    let h3 = causal_conv_cl(
        codec,
        &h,
        &format!("{prefix}.conv1.conv.weight"),
        &format!("{prefix}.conv1.conv.bias"),
        channels,
        7,
        dilation,
    )?;
    lap("conv7", &mut tick);
    let h4 = snake_cl(
        codec,
        &h3,
        &format!("{prefix}.act2.alpha"),
        &format!("{prefix}.act2.beta"),
    )?;
    lap("snake2", &mut tick);
    let out = causal_conv_cl(
        codec,
        &h4,
        &format!("{prefix}.conv2.conv.weight"),
        &format!("{prefix}.conv2.conv.bias"),
        channels,
        1,
        1,
    )?;
    lap("conv1", &mut tick);

    let mut sum = dev.zeros(x.shape())?;
    ops::add(dev, &out, x, &mut sum)?;
    Ok(sum)
}

/// One `DecoderBlock`: snake -> transposed conv -> three residual units.
fn decoder_block(codec: &Codec, x: &Tensor, prefix: &str, upsample_rate: usize) -> Result<Tensor> {
    let dev = codec.device();
    let [cin, frames] = x.shape();
    let profile = std::env::var("M5_PROFILE_DEEP").is_ok();
    let mut phase = std::time::Instant::now();
    // GPU work is queued, not executed: drain it before reading the clock so a
    // stage's elapsed includes its own execution (flush is a no-op on CPU).
    let lap = |name: &str, phase: &mut std::time::Instant| {
        if !profile {
            return;
        }
        if let crate::device::Device::Gpu(gpu) = dev {
            gpu.sync();
        }
        eprintln!("        {name}: {:.3}s", phase.elapsed().as_secs_f64());
        *phase = std::time::Instant::now();
    };
    let cout = cin / 2;

    let h = if let Device::Gpu(_) = dev {
        codec.snake_beta_gpu(
            x,
            &format!("{prefix}.block.0.alpha"),
            &format!("{prefix}.block.0.beta"),
            cin,
        )?
    } else {
        let alpha = codec.vector(&format!("{prefix}.block.0.alpha"), cin)?;
        let beta = codec.vector(&format!("{prefix}.block.0.beta"), cin)?;
        ops::snake_beta(dev, x, &alpha, &beta)?
    };

    // CausalTransConvNet(cin, cout, kernel=2*rate, stride=rate), trimmed to frames*rate.
    let ks = 2 * upsample_rate;
    // The GPU path never reads the checkpoint-layout weight or the zero tensor
    // the CPU path needs: uploading both anyway was 50 ms of a 62 ms first block
    // (the weight) and a full 72 MB `FILL_F32` per block (the zeros).
    let mut up = if let Device::Gpu(_) = dev {
        codec.conv_transpose_phased(
            &h,
            &format!("{prefix}.block.1.conv.weight"),
            &format!("{prefix}.block.1.conv.bias"),
            cout,
            ks,
            upsample_rate,
        )?
    } else {
        let weight = codec.tensor(&format!("{prefix}.block.1.conv.weight"), [cin, cout * ks])?;
        let bias = codec.vector(&format!("{prefix}.block.1.conv.bias"), cout)?;
        let mut up = dev.zeros([cout, frames * upsample_rate])?;
        ops::conv_transpose1d(dev, &h, &weight, &bias, &mut up, ks, upsample_rate)?;
        up
    };
    lap("transposed conv", &mut phase);

    if let Device::Gpu(_) = dev {
        // Convert once for the whole block instead of once per convolution.
        let mut up_cl = to_channels_last(codec, &up)?;
        for (unit, dilation) in [(2usize, 1usize), (3, 3), (4, 9)] {
            up_cl = residual_unit(codec, &up_cl, &format!("{prefix}.block.{unit}"), dilation)?;
            lap(&format!("residual unit (dilation {dilation})"), &mut phase);
        }
        return to_channels_first(codec, &up_cl);
    }
    for (unit, dilation) in [(2usize, 1usize), (3, 3), (4, 9)] {
        up = residual_unit(codec, &up, &format!("{prefix}.block.{unit}"), dilation)?;
        lap(&format!("residual unit (dilation {dilation})"), &mut phase);
    }
    Ok(up)
}

impl Codec {
    /// Zero-transpose channels-last SEANet tail (GPU only).
    ///
    /// Every activation stays `[time, channels]`. The phased transposed conv's
    /// packed rows are `phase * cout + co`, so its output is already CL; the
    /// final mono conv writes `[samples, 1]`, which is the same bytes as the
    /// public `[1, samples]` result.
    fn seanet_impl_cl(&self, upsampled: &Tensor) -> Result<Tensor> {
        let Device::Gpu(gpu) = self.device() else {
            bail!("seanet_impl_cl is GPU-only");
        };
        let cfg = &self.cfg;
        let profile = std::env::var("M5_PROFILE").is_ok();
        let mut phase = std::time::Instant::now();
        let [_, frames] = upsampled.shape();
        // The upsampler's `[1024, frames]` CF output is transposed once here;
        // from this point on the whole tail is CL.
        let mut h = self.device().uninit([frames, cfg.latent_dim])?;
        crate::gpu_ops::transpose(
            gpu,
            upsampled.gpu_buffer()?,
            h.gpu_buffer()?,
            cfg.latent_dim,
            frames,
        );

        // decoder.0: conv(1024 -> 512, k7), no Snake activation before it.
        h = self.cl_conv(
            &h,
            "decoder.decoder.0.conv.weight",
            "decoder.decoder.0.conv.bias",
            cfg.decoder_dim,
            7,
            1,
            6,
            None,
        )?;

        for (index, rate) in cfg.upsample_rates.iter().enumerate() {
            let prefix = format!("decoder.decoder.{}", index + 1);
            let t_in = h.shape()[0];
            let cin = h.shape()[1];
            let cout = cin / 2;
            let (alpha, beta) = self.snake_vec4_tables(
                &format!("{prefix}.block.0.alpha"),
                &format!("{prefix}.block.0.beta"),
                cin,
            )?;
            // block.0 SnakeBeta + block.1 phased transposed conv in one dispatch.
            // The transposed conv's raw `[cin, cout*ks]` weight must be packed
            // in phase-major (`phase * cout + co`) order, not forward-conv order.
            let wname = format!("{prefix}.block.1.conv.weight");
            let packed_t =
                self.packed_conv_transpose_phased_cl(&wname, cin, cout, 2 * rate, *rate)?;
            let bname = format!("{prefix}.block.1.conv.bias");
            let bias = self.packed_conv_transpose_phased_cl_bias(&bname, cout, *rate)?;
            let up_cl = self.cl_conv_packed_bias(
                &h,
                &packed_t,
                &bias,
                cout * rate,
                2,
                1,
                1,
                Some((&alpha, &beta)),
            )?;
            // [t_in, rate*cout] is bit-for-bit the CL tensor [t_in*rate, cout].
            h = up_cl.handle([t_in * rate, cout])?;
            if profile {
                gpu.sync();
                eprintln!(
                    "      up{} {}x: {:.3}s",
                    index + 1,
                    rate,
                    phase.elapsed().as_secs_f64()
                );
                phase = std::time::Instant::now();
            }
            for (unit, dilation) in [(2usize, 1usize), (3, 3), (4, 9)] {
                let up = format!("{prefix}.block.{unit}");
                let ch = h.shape()[1];
                let (a1, b1) = self.snake_vec4_tables(
                    &format!("{up}.act1.alpha"),
                    &format!("{up}.act1.beta"),
                    ch,
                )?;
                let conv1 = self.cl_conv(
                    &h,
                    &format!("{up}.conv1.conv.weight"),
                    &format!("{up}.conv1.conv.bias"),
                    ch,
                    7,
                    dilation,
                    (7 - 1) * dilation,
                    Some((&a1, &b1)),
                )?;
                if profile {
                    gpu.sync();
                    eprintln!("      k7 unit{unit}: {:.3}s", phase.elapsed().as_secs_f64());
                    phase = std::time::Instant::now();
                }
                // act2 SnakeBeta + conv2(1x1) + residual in one GEMM dispatch.
                let (a2, b2) = self.snake_vec4_tables(
                    &format!("{up}.act2.alpha"),
                    &format!("{up}.act2.beta"),
                    ch,
                )?;
                let weight = self.tensor(&format!("{up}.conv2.conv.weight"), [ch, ch])?;
                let bias = self.vector(&format!("{up}.conv2.conv.bias"), ch)?;
                let [t, _] = conv1.shape();
                let out = self.device().uninit([t, ch])?;
                crate::gpu_ops::gemm_64x64_snake_res(
                    gpu,
                    conv1.gpu_buffer()?,
                    weight.gpu_buffer()?,
                    bias.gpu_buffer()?,
                    a2.gpu_buffer()?,
                    b2.gpu_buffer()?,
                    h.gpu_buffer()?,
                    out.gpu_buffer()?,
                    t,
                    ch,
                    ch,
                );
                h = out;
                if profile {
                    gpu.sync();
                    eprintln!(
                        "      unit{unit} t={} ch={}: {:.3}s",
                        h.shape()[0],
                        h.shape()[1],
                        phase.elapsed().as_secs_f64()
                    );
                    phase = std::time::Instant::now();
                }
            }
        }

        let ch = h.shape()[1];
        let (alpha, beta) =
            self.snake_vec4_tables("decoder.decoder.5.alpha", "decoder.decoder.5.beta", ch)?;
        let pcm = self.cl_conv(
            &h,
            "decoder.decoder.6.conv.weight",
            "decoder.decoder.6.conv.bias",
            1,
            7,
            1,
            6,
            Some((&alpha, &beta)),
        )?;
        let clamped = self.device().uninit(pcm.shape())?;
        crate::gpu_ops::clamp(gpu, pcm.gpu_buffer()?, clamped.gpu_buffer()?, pcm.numel());
        clamped.handle([1, clamped.shape()[0]])
    }

    /// One CL causal conv, optionally fusing SnakeBeta into its staging loader.
    #[allow(clippy::too_many_arguments)]
    fn cl_conv(
        &self,
        x: &Tensor,
        weight_name: &str,
        bias_name: &str,
        cout: usize,
        ks: usize,
        dilation: usize,
        pad: usize,
        snake: Option<(&Rc<Tensor>, &Rc<Tensor>)>,
    ) -> Result<Tensor> {
        let [_, cin] = x.shape();
        let packed = self.packed_conv1d(weight_name, cout, cin, ks)?;
        let Device::Gpu(gpu) = self.device() else {
            return self.cl_conv_packed(x, &packed, bias_name, cout, ks, dilation, pad, snake);
        };
        // F16 weight conversion is checked once and cached. Any overflow/NaN
        // falls back to the existing packed F32 tensor without changing maths.
        if crate::gpu_ops::f16_enabled(gpu) {
            let raw = self.weights.get_f32(weight_name)?;
            let f16 = self
                .tensor_f16(
                    &format!("packed.{weight_name}"),
                    [ks * cin, cout],
                    &crate::cpu_ops::pack_conv_weights(&raw, cout, cin, ks),
                )
                .ok();
            if let (Some(f16), Some((alpha, beta))) = (f16, snake) {
                let bias = self.vector(bias_name, cout)?;
                let out = self.device().uninit([x.shape()[0], cout])?;
                crate::gpu_ops::conv1d_cl_snake_f16_w(
                    gpu,
                    x.gpu_buffer()?,
                    f16.gpu_buffer()?,
                    bias.gpu_buffer()?,
                    alpha.gpu_buffer()?,
                    beta.gpu_buffer()?,
                    out.gpu_buffer()?,
                    cin,
                    cout,
                    ks,
                    dilation,
                    1,
                    pad,
                    x.shape()[0],
                    x.shape()[0],
                    true,
                );
                return Ok(out);
            }
        }
        self.cl_conv_packed(x, &packed, bias_name, cout, ks, dilation, pad, snake)
    }

    #[allow(clippy::too_many_arguments)]
    fn cl_conv_packed(
        &self,
        x: &Tensor,
        packed: &Rc<Tensor>,
        bias_name: &str,
        cout: usize,
        ks: usize,
        dilation: usize,
        pad: usize,
        snake: Option<(&Rc<Tensor>, &Rc<Tensor>)>,
    ) -> Result<Tensor> {
        let bias = self.vector(bias_name, cout)?;
        self.cl_conv_packed_bias(x, packed, &bias, cout, ks, dilation, pad, snake)
    }

    #[allow(clippy::too_many_arguments)]
    fn cl_conv_packed_bias(
        &self,
        x: &Tensor,
        packed: &Rc<Tensor>,
        bias: &Rc<Tensor>,
        cout: usize,
        ks: usize,
        dilation: usize,
        pad: usize,
        snake: Option<(&Rc<Tensor>, &Rc<Tensor>)>,
    ) -> Result<Tensor> {
        let Device::Gpu(gpu) = self.device() else {
            bail!("cl_conv is GPU-only");
        };
        let [t_in, cin] = x.shape();
        let out = self.device().uninit([t_in, cout])?;
        match snake {
            Some((alpha, beta)) => crate::gpu_ops::conv1d_cl_snake(
                gpu,
                x.gpu_buffer()?,
                packed.gpu_buffer()?,
                bias.gpu_buffer()?,
                alpha.gpu_buffer()?,
                beta.gpu_buffer()?,
                out.gpu_buffer()?,
                cin,
                cout,
                ks,
                dilation,
                1,
                pad,
                t_in,
                t_in,
            ),
            None => crate::gpu_ops::conv1d_cl(
                gpu,
                x.gpu_buffer()?,
                packed.gpu_buffer()?,
                bias.gpu_buffer()?,
                out.gpu_buffer()?,
                cin,
                cout,
                ks,
                dilation,
                1,
                pad,
                t_in,
                t_in,
            ),
        }
        Ok(out)
    }
}

impl Codec {
    /// Walk the decoder once with dispatches dropped, so every weight (packed
    /// copies, expanded biases, snake tables) and pipeline is built now.
    ///
    /// Called from `Pipeline::load`, i.e. outside the synthesis timer, which is
    /// where a PyTorch baseline pays for `from_pretrained`. Done lazily, the
    /// decoder's 594 MB of weights were staged *inside* the decode and cost
    /// ~0.8 s of its 1.13 s; the synthesis drops to 2.4 s end to end now.
    pub fn warm_decoder(&self) -> Result<()> {
        let Device::Gpu(gpu) = self.device() else {
            return Ok(());
        };
        // Build the decode pipeline objects here, outside the synthesis timer.
        // `pipeline()` only populates Gpu's cache; `no_record` keeps this from
        // adding dispatches to the idle queue.
        gpu.pipeline("gemm_64x64_f32", shaders::GEMM_64X64_F32, "main");
        gpu.pipeline("conv1d_cl", shaders::CONV1D_CL_F32, "main");
        gpu.pipeline("conv1d_cl_snake_t128", shaders::CONV1D_CL_SNAKE_F32_T128, "main");
        if crate::gpu_ops::f16_enabled(gpu) {
            gpu.pipeline(
                "conv1d_cl_snake_f16_w",
                shaders::CONV1D_CL_SNAKE_F16_T128,
                "main",
            );
        }
        gpu.pipeline(
            "gemm_64x64_snake_res",
            shaders::GEMM_64X64_SNAKE_RES_F32,
            "main",
        );
        if crate::gpu_ops::subgroup_enabled(gpu) {
            gpu.pipeline(
                "flash_attention_sg_f32",
                shaders::FLASH_ATTENTION_SG_F32,
                "main",
            );
        } else {
            gpu.pipeline("flash_attention_f32", shaders::FLASH_ATTENTION_F32, "main");
        }
        gpu.set_no_record(true);
        gpu.begin_bulk_upload();
        let cfg = &self.cfg;
        // The CL decoder reads these under different keys than the CF warm walk
        // above. Warm the exact tensors used by every decode so no weight is
        // re-packed and re-uploaded inside the first real synthesis.
        let warm = (|| -> Result<()> {
            self.packed_conv1d(
                "decoder.decoder.0.conv.weight",
                cfg.decoder_dim,
                cfg.latent_dim,
                7,
            )?;
            self.packed_conv1d("decoder.decoder.6.conv.weight", 1, 96, 7)?;
            let mut cin = cfg.decoder_dim;
            for (index, rate) in cfg.upsample_rates.iter().enumerate() {
                let prefix = format!("decoder.decoder.{}", index + 1);
                let in_ch = cin;
                let out_ch = cin / 2;
                self.snake_vec4_tables(
                    &format!("{prefix}.block.0.alpha"),
                    &format!("{prefix}.block.0.beta"),
                    in_ch,
                )?;
                self.packed_conv_transpose_phased_cl(
                    &format!("{prefix}.block.1.conv.weight"),
                    in_ch,
                    out_ch,
                    2 * rate,
                    *rate,
                )?;
                self.packed_conv_transpose_phased_cl_bias(
                    &format!("{prefix}.block.1.conv.bias"),
                    out_ch,
                    *rate,
                )?;
                cin = out_ch;
                for (unit, _) in [(2usize, 1usize), (3, 3), (4, 9)] {
                    let up = format!("{prefix}.block.{unit}");
                    self.snake_vec4_tables(
                        &format!("{up}.act1.alpha"),
                        &format!("{up}.act1.beta"),
                        cin,
                    )?;
                    self.packed_conv1d(&format!("{up}.conv1.conv.weight"), cin, cin, 7)?;
                    self.snake_vec4_tables(
                        &format!("{up}.act2.alpha"),
                        &format!("{up}.act2.beta"),
                        cin,
                    )?;
                    self.tensor(&format!("{up}.conv2.conv.weight"), [cin, cin])?;
                }
            }
            self.snake_vec4_tables("decoder.decoder.5.alpha", "decoder.decoder.5.beta", cin)?;
            Ok(())
        })();
        let codes = vec![1u32; self.cfg.num_quantizers];
        // Walk the same hybrid graph a real decode uses: CF upsample -> CL
        // SEANet tail. The old CF `decoder` walk would also warm the unused
        // `phased.*` SEANet weights, wasting ~90 MB of VRAM and load time.
        let walked = self.decode_latent(&codes, 1);
        gpu.set_no_record(false);
        gpu.end_bulk_upload();
        if !gpu.in_bulk_upload() {
            gpu.sync();
        }
        warm?;
        walked?;
        Ok(())
    }

    /// Same for the encoder half: a short silent signal walks every stage.
    ///
    /// The walk follows the GPU's CL path (no transposes) all the way through
    /// `encode_codes`, so the sixteen codebook tables, the RVQ kernel and every
    /// pipeline are resident before the first real reference audio.
    pub fn warm_encoder(&self) -> Result<()> {
        let Device::Gpu(gpu) = self.device() else {
            return Ok(());
        };
        gpu.set_no_record(true);
        gpu.begin_bulk_upload();
        let samples = vec![0.0f32; 4800];
        let walked = self
            .device()
            .tensor([1, samples.len()], &samples)
            .and_then(|audio| audio.handle([samples.len(), 1]))
            .and_then(|cl| self.seanet_encode_cl(&cl))
            .and_then(|encoded| self.encoder_transformer(&encoded))
            .and_then(|transformed| self.encoder_downsample_cl(&transformed))
            .and_then(|down| self.encode_codes(&down).map(|_| ()));
        gpu.set_no_record(false);
        gpu.end_bulk_upload();
        if !gpu.in_bulk_upload() {
            gpu.sync();
        }
        walked?;
        Ok(())
    }

    /// SEANet tail only: `[latent, frames]` (upsampler output) -> `[1, samples]`.
    ///
    /// Split out so the tests can drive it with a fixed input and bisect GPU/CPU
    /// differences without re-running the whole decode.
    pub fn seanet(&self, upsampled: &Tensor) -> Result<Tensor> {
        self.seanet_impl(upsampled, None)
    }

    /// Same computation, but returns each stage's output so a GPU/CPU divergence
    /// can be localised instead of guessed at.
    pub fn seanet_trace(&self, upsampled: &Tensor) -> Result<(Tensor, Vec<(String, Tensor)>)> {
        let mut trace = Vec::new();
        let pcm = self.seanet_impl(upsampled, Some(&mut trace))?;
        Ok((pcm, trace))
    }

    fn seanet_impl(
        &self,
        upsampled: &Tensor,
        mut trace: Option<&mut Vec<(String, Tensor)>>,
    ) -> Result<Tensor> {
        let cfg = &self.cfg;
        if trace.is_none() && self.device().is_gpu() {
            return self.seanet_impl_cl(upsampled);
        }
        let mut h = causal_conv(
            self,
            upsampled,
            "decoder.decoder.0.conv.weight",
            "decoder.decoder.0.conv.bias",
            cfg.decoder_dim,
            7,
            1,
        )?;
        if let Some(t) = trace.as_deref_mut() {
            t.push(("conv0".to_string(), self.device().copy(&h)?));
        }
        let profile = std::env::var("M5_PROFILE").is_ok();
        let mut phase = std::time::Instant::now();
        for (index, rate) in cfg.upsample_rates.iter().enumerate() {
            let prefix = format!("decoder.decoder.{}", index + 1);
            h = decoder_block(self, &h, &prefix, *rate)?;
            if profile {
                eprintln!(
                    "      block{} ({}ch -> {:.0}k samples): {:.3}s",
                    index + 1,
                    h.shape()[0],
                    h.shape()[1] as f64 / 1e3,
                    phase.elapsed().as_secs_f64()
                );
                phase = std::time::Instant::now();
            }
            if let Some(t) = trace.as_deref_mut() {
                t.push((format!("block{}", index + 1), self.device().copy(&h)?));
            }
        }
        let channels = h.shape()[0];
        h = if let Device::Gpu(_) = self.device() {
            self.snake_beta_gpu(
                &h,
                "decoder.decoder.5.alpha",
                "decoder.decoder.5.beta",
                channels,
            )?
        } else {
            let alpha = self.vector("decoder.decoder.5.alpha", channels)?;
            let beta = self.vector("decoder.decoder.5.beta", channels)?;
            ops::snake_beta(self.device(), &h, &alpha, &beta)?
        };
        if let Some(t) = trace {
            t.push(("snake".to_string(), self.device().copy(&h)?));
        }
        if profile {
            if let crate::device::Device::Gpu(gpu) = self.device() {
                gpu.sync();
            }
            eprintln!("      final snake: {:.3}s", phase.elapsed().as_secs_f64());
            phase = std::time::Instant::now();
        }
        let pcm = causal_conv(
            self,
            &h,
            "decoder.decoder.6.conv.weight",
            "decoder.decoder.6.conv.bias",
            1,
            7,
            1,
        )?;
        if profile {
            if let crate::device::Device::Gpu(gpu) = self.device() {
                gpu.sync();
            }
            eprintln!("      final conv: {:.3}s", phase.elapsed().as_secs_f64());
        }

        // `wav.clamp(min=-1, max=1)`: the reference's own saturation, which is also
        // where its occasional click comes from. Done on the device - the host
        // version downloaded the whole waveform, clamped it and uploaded it again.
        let mut clamped = self.device().uninit(pcm.shape())?;
        if let Device::Gpu(gpu) = self.device() {
            crate::gpu_ops::clamp(gpu, pcm.gpu_buffer()?, clamped.gpu_buffer()?, pcm.numel());
        } else {
            let host = self.device().read(&pcm)?;
            let values: Vec<f32> = host.iter().map(|v| v.clamp(-1.0, 1.0)).collect();
            self.device().write(&mut clamped, &values)?;
        }
        Ok(clamped)
    }

    /// Samples per latent frame: `prod(upsample_rates + upsampling_ratios)`, the
    /// reference's `total_upsample` (1920 here = 24 kHz / 12.5 Hz).
    fn samples_per_frame(&self) -> usize {
        self.cfg.upsample_rates.iter().product::<usize>()
            * self.cfg.upsampling_ratios.iter().product::<usize>()
    }

    /// Codes -> PCM in `[-1, 1]`, `[1, frames * samples_per_frame]`.
    ///
    /// Mirrors the reference's `chunked_decode`: 300-frame chunks with up to 25
    /// frames of left context whose audio is dropped. A single-shot decode is
    /// **not** equivalent - the decoder transformer's sliding attention window
    /// restarts at every chunk - and the reference always takes this path, so any
    /// utterance past 300 frames (24 s) only agreed with it up to that frame
    /// (`clone_topk1` in `tests/parity_scenarios.rs` is the case that showed it).
    /// Chunking also bounds peak memory: one 325-frame working set instead of the
    /// whole utterance, which is what runs an 8 GB card out of memory at ~40 s.
    pub fn decoder(&self, codes: &[u32], frames: usize) -> Result<Tensor> {
        const CHUNK: usize = 300;
        const LEFT_CONTEXT: usize = 25;
        const SLOTS: usize = 16; // codebooks per frame in `codes`
        let dev = self.device();
        let per_frame = self.samples_per_frame();
        // One chunk covers the whole utterance: the loop below would decode it
        // into a temporary, clamp it there, and then copy the entire waveform to
        // `out` - two extra full-length passes over up to 14.9 s of PCM.
        if frames <= CHUNK {
            return self.decode_latent(codes, frames);
        }
        let mut out = dev.zeros([1, frames * per_frame])?;
        let mut start = 0usize;
        while start < frames {
            let end = (start + CHUNK).min(frames);
            let context = if start > LEFT_CONTEXT {
                LEFT_CONTEXT
            } else {
                start
            };
            let slice = &codes[(start - context) * SLOTS..end * SLOTS];
            let wav = self.decode_latent(slice, end - start + context)?;
            // Drop the context's audio, as `wav_chunk[..., context*upsample:]` does.
            copy_range(
                dev,
                &wav,
                context * per_frame,
                &mut out,
                start * per_frame,
                (end - start) * per_frame,
            )?;
            drop(wav);
            if let crate::device::Device::Gpu(gpu) = dev {
                gpu.sync();
                gpu.release_scratch();
            }
            start = end;
        }
        Ok(out)
    }

    /// One chunk of the decoder graph: latent codes in, PCM out (already clamped).
    fn decode_latent(&self, codes: &[u32], frames: usize) -> Result<Tensor> {
        let dev = self.device();
        let cfg = &self.cfg;
        let profile = std::env::var("M5_PROFILE").is_ok();
        let mut phase = std::time::Instant::now();

        let quantized = self.dequantize(codes, frames)?; // [codebook_dim, frames]
        if profile {
            if let crate::device::Device::Gpu(gpu) = self.device() {
                gpu.sync();
            }
            eprintln!("    quantise {:.3}s", phase.elapsed().as_secs_f64());
            phase = std::time::Instant::now();
        }
        let h = causal_conv(
            self,
            &quantized,
            "decoder.pre_conv.conv.weight",
            "decoder.pre_conv.conv.bias",
            cfg.latent_dim,
            3,
            1,
        )?;

        let mut time_major = dev.zeros([frames, cfg.latent_dim])?;
        ops::transpose(dev, &h, &mut time_major)?;
        if profile {
            if let crate::device::Device::Gpu(gpu) = self.device() {
                gpu.sync();
            }
            eprintln!("    pre_conv {:.3}s", phase.elapsed().as_secs_f64());
            phase = std::time::Instant::now();
        }
        let transformed = self.transformer(&time_major)?;
        if profile {
            if let crate::device::Device::Gpu(gpu) = self.device() {
                gpu.sync();
            }
            eprintln!("    pre_transformer {:.3}s", phase.elapsed().as_secs_f64());
            phase = std::time::Instant::now();
        }
        let mut channels_major = dev.zeros([cfg.latent_dim, frames])?;
        ops::transpose(dev, &transformed, &mut channels_major)?;
        let upsampled = self.upsample(&channels_major)?;
        if profile {
            if let crate::device::Device::Gpu(gpu) = self.device() {
                gpu.sync();
            }
            eprintln!("    upsample {:.3}s", phase.elapsed().as_secs_f64());
            phase = std::time::Instant::now();
        }
        // Channels-first stays. A channels-last rewrite (seanet_cl, same math,
        // SNR 112 dB) measures 2.66 s against 2.03 s here on the same input: at
        // these sizes the tail is DRAM-bound, so the better arithmetic intensity of
        // the channels-last kernels does not survive the streaming. See
        // examples/seanet_cl_check.rs. Cutting traffic (fusing snake/residual into
        // the convolution) is the lever that matters, not the layout.
        let pcm = self.seanet(&upsampled)?;
        if profile {
            if let crate::device::Device::Gpu(gpu) = dev {
                gpu.sync();
            }
            eprintln!("    seanet {:.3}s", phase.elapsed().as_secs_f64());
        }
        Ok(pcm)
    }
}

impl Codec {
    /// Fused `snake -> conv -> (+residual)` for the CPU path.
    ///
    /// `x` is the tensor the snake applies to; `residual` (when given) is added to
    /// the convolution result. Both fusions exist because the tail is DRAM-bound —
    /// see `cpu_ops::snake_conv1d`.
    fn snake_conv(
        &self,
        x: &Tensor,
        act_prefix: &str,
        weight_name: &str,
        bias_name: &str,
        cout: usize,
        ks: usize,
        dilation: usize,
        residual: Option<&Tensor>,
    ) -> Result<Tensor> {
        let dev = self.device();
        let [cin, t_in] = x.shape();
        let weight = self.tensor(weight_name, [cout, cin * ks])?;
        let bias = self.vector(bias_name, cout)?;
        let alpha = self.vector(&format!("{act_prefix}.alpha"), cin)?;
        let beta = self.vector(&format!("{act_prefix}.beta"), cin)?;
        let t_out = t_in;
        let mut out = dev.zeros([cout, t_out])?;
        match dev {
            crate::device::Device::Cpu => cpu_ops::snake_conv1d(
                x.cpu_slice()?,
                alpha.cpu_slice()?,
                beta.cpu_slice()?,
                weight.cpu_slice()?,
                bias.cpu_slice()?,
                residual.map(|r| r.cpu_slice()).transpose()?,
                out.cpu_slice_mut()?,
                (cin, cout, ks, dilation, 1, (ks - 1) * dilation, t_in, t_out),
            ),
            _ => anyhow::bail!("fused snake+conv is CPU-only"),
        }
        Ok(out)
    }
}
