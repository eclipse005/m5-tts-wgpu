//! Qwen 12 Hz speech codec (`ASLP-lab/M5-TTS-Audio-Tokenizer`).
//!
//! Decode path, mirroring `Qwen3TTSTokenizerV2Decoder.forward`:
//! codes -> RVQ split dequantise -> `pre_conv` -> `pre_transformer` ->
//! upsample (x2 transposed conv + ConvNeXt) -> SEANet decoder -> PCM.
//!
//! The encode path (reference audio -> codes) lives in `encode.rs` and shares the
//! weight map. Both graph halves call [`crate::ops`] only, so the same code runs
//! on wgpu and on the CPU twin.

pub mod encoder;
pub mod quantizer;
pub mod seanet;
pub mod seanet_cl;
pub mod transformer;
pub mod upsample;

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use crate::cpu_ops;
use crate::device::{Device, Tensor};
use crate::ops::{self, Conv1d};
use crate::weights::Weights;

/// `decoder_config` / `encoder_config` of the codec's `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct CodecConfig {
    pub codebook_dim: usize,
    pub codebook_size: usize,
    pub latent_dim: usize,
    pub decoder_dim: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub num_quantizers: usize,
    pub upsample_rates: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
    pub sliding_window: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub layer_scale_initial_scale: f64,
}

/// `encoder_config` of the codec: the encoder transformer has its own geometry
/// (8 heads, no GQA) and its own RoPE theta.
#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_enc_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_enc_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_intermediate")]
    pub intermediate_size: usize,
    #[serde(default = "default_window")]
    pub sliding_window: usize,
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
}

fn default_rope_theta() -> f64 {
    10_000.0
}
fn default_enc_heads() -> usize {
    8
}
fn default_head_dim() -> usize {
    64
}
fn default_enc_layers() -> usize {
    8
}
fn default_intermediate() -> usize {
    2048
}
fn default_window() -> usize {
    250
}
fn default_norm_eps() -> f64 {
    1e-5
}

#[derive(Deserialize)]
struct CodecFile {
    #[serde(default)]
    encoder_config: Option<EncoderConfig>,
    decoder_config: CodecConfig,
    #[serde(default)]
    #[allow(dead_code)]
    input_sample_rate: usize,
    #[serde(default)]
    encode_downsample_rate: usize,
}

impl CodecConfig {
    /// Frames per second of the codec (12.5 Hz for the Qwen 12 Hz tokenizer).
    ///
    /// `encode_downsample_rate` is *samples per frame* (1920), not frames per
    /// second — the reference divides the waveform length by 12.5 directly.
    pub fn frame_rate(&self, sample_rate: usize, encode_downsample_rate: usize) -> f64 {
        sample_rate as f64 / encode_downsample_rate as f64
    }
}

/// A codec bundle: parsed config plus device-resident weights.
pub struct Codec {
    pub cfg: CodecConfig,
    pub sample_rate: usize,
    /// Codec frame rate in Hz (24000 / `encode_downsample_rate`).
    pub frame_rate: f64,
    /// Encoder transformer geometry (its own heads/theta/window).
    pub enc: EncoderConfig,
    dev: Device,
    weights: Weights,
    /// Device tensors are created once per name; the SEANet stack alone is ~450
    /// tensors per decode otherwise.
    cache: RefCell<HashMap<String, Rc<Tensor>>>,
    /// Host-side f32 blobs that are cheaper to keep than to rebuild: the
    /// quantiser's codebook tables (2048 x 256 entries per layer) and its input
    /// projections. `rvq_encode` used to recompute all sixteen from the
    /// checkpoint on every call - 39 ms of a 132 ms encode.
    host_cache: RefCell<HashMap<String, Rc<Vec<f32>>>>,
}

impl Codec {
    pub fn load(dir: &Path, dev: Device, sample_rate: usize) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join("config.json"))
            .with_context(|| format!("read {}/config.json", dir.display()))?;
        let file: CodecFile = serde_json::from_str(&text).context("parse codec config.json")?;
        let weights = Weights::load(&dir.join("model.safetensors"))?;
        let frame_rate = file
            .decoder_config
            .frame_rate(file.input_sample_rate, file.encode_downsample_rate);
        let enc = file
            .encoder_config
            .unwrap_or_else(|| serde_json::from_str("{}").expect("encoder defaults"));
        Ok(Self {
            cfg: file.decoder_config,
            sample_rate,
            frame_rate,
            enc,
            dev,
            weights,
            cache: RefCell::new(HashMap::new()),
            host_cache: RefCell::new(HashMap::new()),
        })
    }

    /// RoPE theta of the encoder transformer (plain frequencies, no scaling).
    pub fn encoder_rope_theta(&self) -> f64 {
        self.enc.rope_theta
    }

    /// Weight cache, exposed so stage modules can memoise packed weights.
    pub(crate) fn cache_ref(&self) -> &RefCell<HashMap<String, Rc<Tensor>>> {
        &self.cache
    }

    /// Raw checkpoint f32 blob, exposed to codec submodules that pack weights.
    pub(crate) fn raw_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.weights.get_f32(name)
    }

    /// Host-side blob cache (see `host_cache`), exposed to the quantiser.
    pub(crate) fn host_cache_ref(&self) -> &RefCell<HashMap<String, Rc<Vec<f32>>>> {
        &self.host_cache
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// Device tensor for `name`, validated against `shape` (row-major).
    ///
    /// Handed out behind `Rc` because weights are read-only and shared; copying an
    /// 11M-float conv weight per call would dominate everything else.
    pub fn tensor(&self, name: &str, shape: [usize; 2]) -> Result<Rc<Tensor>> {
        if let Some(t) = self.cache.borrow().get(name) {
            if t.shape() != shape {
                bail!("{name}: cached shape {:?} != {shape:?}", t.shape());
            }
            return Ok(t.clone());
        }
        let entry = self.weights.get(name)?;
        if entry.shape.iter().product::<usize>() != shape[0] * shape[1] {
            bail!(
                "{name}: checkpoint shape {:?} does not flatten to {shape:?}",
                entry.shape
            );
        }
        let tensor = Rc::new(self.dev.tensor(shape, &entry.to_f32()?)?);
        self.cache
            .borrow_mut()
            .insert(name.to_string(), tensor.clone());
        Ok(tensor)
    }

    /// 1-D parameter as a `[len, 1]` tensor (kernels take 2-D shapes).
    pub fn vector(&self, name: &str, len: usize) -> Result<Rc<Tensor>> {
        self.tensor(name, [len, 1])
    }

    /// Pre-exponentiated SnakeBeta tables `[(exp(alpha), exp(beta)+1e-9)]` per
    /// channel, cached per layer: the GPU snake kernel otherwise recomputes two
    /// exps per element (18 M exps for 96 channels' worth of constants).
    pub fn snake_tables(
        &self,
        alpha_name: &str,
        beta_name: &str,
        channels: usize,
    ) -> Result<(Rc<Tensor>, Rc<Tensor>)> {
        let ea_key = format!("snake_exp.{alpha_name}");
        if let Some(ea) = self.cache.borrow().get(&ea_key) {
            let eb = self
                .cache
                .borrow()
                .get(&format!("snake_exp.{beta_name}"))
                .expect("ea cached implies eb cached")
                .clone();
            return Ok((ea.clone(), eb));
        }
        let ea_v: Vec<f32> = self
            .weights
            .get_f32(alpha_name)?
            .iter()
            .map(|v| v.exp())
            .collect();
        let ea = Rc::new(self.dev.tensor([channels, 1], &ea_v)?);
        let mut eb_v: Vec<f32> = self
            .weights
            .get_f32(beta_name)?
            .iter()
            .map(|v| v.exp() + 1e-9)
            .collect();
        eb_v.truncate(channels);
        let eb = Rc::new(self.dev.tensor([channels, 1], &eb_v)?);
        self.cache.borrow_mut().insert(ea_key, ea.clone());
        self.cache
            .borrow_mut()
            .insert(format!("snake_exp.{beta_name}"), eb.clone());
        Ok((ea, eb))
    }

    /// SnakeBeta on the GPU with pre-exponentiated tables (channels-first x).
    pub fn snake_beta_gpu(
        &self,
        x: &Tensor,
        alpha_name: &str,
        beta_name: &str,
        channels: usize,
    ) -> Result<Tensor> {
        let Device::Gpu(gpu) = self.device() else {
            bail!("snake_beta_gpu is GPU-only");
        };
        let (ea, eb) = self.snake_tables(alpha_name, beta_name, channels)?;
        // One src -> dst pass; `dev.copy` moved the whole activation too.
        let out = self.dev.uninit(x.shape())?;
        crate::gpu_ops::snake_beta_out(
            gpu,
            x.gpu_buffer()?,
            ea.gpu_buffer()?,
            eb.gpu_buffer()?,
            out.gpu_buffer()?,
            channels,
            x.shape()[1],
        );
        Ok(out)
    }

    /// Channels-last packed weight `[(tap*cin + ci) * cout + co]` (cached).
    ///
    /// The staged channels-last conv kernel needs this layout; the checkpoint
    /// stores `[cout, cin, ks]`. Packing is a one-time host pass per weight.
    pub fn packed_conv1d(
        &self,
        name: &str,
        cout: usize,
        cin: usize,
        ks: usize,
    ) -> Result<Rc<Tensor>> {
        let key = format!("packed.{name}");
        if let Some(t) = self.cache.borrow().get(&key) {
            return Ok(t.clone());
        }
        let raw = self.weights.get_f32(name)?;
        let packed = crate::cpu_ops::pack_conv_weights(&raw, cout, cin, ks);
        let tensor = Rc::new(self.dev.tensor([ks * cin, cout], &packed)?);
        self.cache.borrow_mut().insert(key, tensor.clone());
        Ok(tensor)
    }

    /// Canonical phased-CL weight for the GPU SEANet decoder.
    ///
    /// Cached under `phased-cl.<name>`; `seanet_impl_cl` and `warm_decoder`
    /// must agree on this key or every decode re-packs and re-uploads ~90 MB.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn packed_conv_transpose_phased_cl(
        &self,
        name: &str,
        cin: usize,
        cout: usize,
        ks: usize,
        stride: usize,
    ) -> Result<Rc<Tensor>> {
        let key = format!("phased-cl.{name}");
        if let Some(t) = self.cache.borrow().get(&key) {
            return Ok(t.clone());
        }
        let raw = self.raw_f32(name)?;
        let packed = cpu_ops::pack_conv_transpose_phased_cl(&raw, cin, cout, ks, stride);
        let t = Rc::new(
            self.dev
                .tensor([(ks / stride) * cin, cout * stride], &packed)?,
        );
        self.cache.borrow_mut().insert(key, t.clone());
        Ok(t)
    }

    /// Phase-replicated bias for the CL transposed conv, cached under
    /// `phased-cl-bias.<name>`.
    pub(crate) fn packed_conv_transpose_phased_cl_bias(
        &self,
        name: &str,
        cout: usize,
        stride: usize,
    ) -> Result<Rc<Tensor>> {
        let key = format!("phased-cl-bias.{name}");
        if let Some(t) = self.cache.borrow().get(&key) {
            return Ok(t.clone());
        }
        let raw = self.raw_f32(name)?;
        let mut expanded = vec![0.0f32; cout * stride];
        for phase in 0..stride {
            for co in 0..cout {
                expanded[phase * cout + co] = raw[co];
            }
        }
        let t = Rc::new(self.dev.tensor([cout * stride, 1], &expanded)?);
        self.cache.borrow_mut().insert(key, t.clone());
        Ok(t)
    }

    /// Native-F16 copy of a checked F32 weight tensor, cached by cache key.
    ///
    /// Keeping the logical F32 shape makes the tensor interchangeable at the
    /// call site; only the GPU buffer's element type differs.
    pub(crate) fn tensor_f16(
        &self,
        key: &str,
        shape: [usize; 2],
        data: &[f32],
    ) -> Result<Rc<Tensor>> {
        let fkey = format!("f16.{key}");
        if let Some(t) = self.cache.borrow().get(&fkey) {
            return Ok(t.clone());
        }
        let bits = crate::gpu_ops::f32_to_f16_checked(data)
            .ok_or_else(|| anyhow::anyhow!("{key}: weight is not representable as f16"))?;
        let t = Rc::new(self.dev.tensor_f16(shape, &bits)?);
        self.cache.borrow_mut().insert(fkey, t.clone());
        Ok(t)
    }

    /// Phased transposed conv on the GPU, channels-first in and out (the same
    /// contract as [`ops::conv_transpose1d`]); weights packed once and cached.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose_phased(
        &self,
        x: &Tensor,
        weight_name: &str,
        bias_name: &str,
        cout: usize,
        ks: usize,
        stride: usize,
    ) -> Result<Tensor> {
        let Device::Gpu(gpu) = self.device() else {
            bail!("phased transposed conv is GPU-only");
        };
        let [cin, t_in] = x.shape();
        let taps = ks / stride;
        let rows = cout * stride;
        let key = format!("phased.{weight_name}");
        let hit = self.cache.borrow().get(&key).cloned();
        let w2 = if let Some(t) = hit {
            t
        } else {
            let raw = self.weights.get_f32(weight_name)?;
            let packed = cpu_ops::pack_conv_transpose_phased(&raw, cin, cout, ks, stride);
            let t = Rc::new(self.dev.tensor([taps * cin, rows], &packed)?);
            self.cache.borrow_mut().insert(key, t.clone());
            t
        };
        // The conv epilogue indexes the bias by output row, so replicate each
        // channel's bias over its `stride` phase rows once per layer.
        let bkey = format!("phased-bias.{bias_name}");
        let bhit = self.cache.borrow().get(&bkey).cloned();
        let b_rows = if let Some(t) = bhit {
            t
        } else {
            let raw = self.weights.get_f32(bias_name)?;
            let mut expanded = vec![0.0f32; rows];
            for (row, value) in expanded.iter_mut().enumerate() {
                *value = raw[row / stride];
            }
            let t = Rc::new(self.dev.tensor([rows, 1], &expanded)?);
            self.cache.borrow_mut().insert(bkey, t.clone());
            t
        };
        // Transposed conv with ks == stride * taps == taps causal taps over the
        // phase rows, so it runs on the same register-blocked kernel the
        // forward convolutions use (8x8 per thread, inputs staged).
        // Pooled scratch (owned: true) instead of a fresh Vulkan allocation per
        // call: at block 4 these are 72 MB each, and allocate/free of that size
        // was where the 6.8 -> 17.5 ms jitter came from.
        let x_cl = self.dev.uninit([t_in, cin])?;
        crate::gpu_ops::transpose(gpu, x.gpu_buffer()?, x_cl.gpu_buffer()?, cin, t_in);
        let y_cl = self.dev.uninit([t_in, rows])?;
        crate::gpu_ops::conv1d_reg8(
            gpu,
            x_cl.gpu_buffer()?,
            w2.gpu_buffer()?,
            b_rows.gpu_buffer()?,
            y_cl.gpu_buffer()?,
            cin,
            rows,
            taps,
            1,
            1,
            taps - 1,
            t_in,
            t_in,
        );
        let out = self.dev.uninit([cout, t_in * stride])?;
        crate::gpu_ops::phased_interleave(
            gpu,
            y_cl.gpu_buffer()?,
            out.gpu_buffer()?,
            rows,
            stride,
            t_in,
        );
        Ok(out)
    }

    /// Channels-last phased transposed conv for the GPU SEANet decoder.
    ///
    /// Packed rows are `phase * cout + co`, so the register-blocked conv's
    /// `[t_in, stride*cout]` output is already CL `[t_in*stride, cout]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose_phased_cl(
        &self,
        x: &Tensor,
        weight_name: &str,
        bias_name: &str,
        cout: usize,
        ks: usize,
        stride: usize,
    ) -> Result<Tensor> {
        let Device::Gpu(gpu) = self.device() else {
            bail!("phased transposed CL conv is GPU-only");
        };
        let [t_in, cin] = x.shape();
        let taps = ks / stride;
        let rows = cout * stride;
        let key = format!("phased-cl.{weight_name}");
        let cached = self.cache.borrow().get(&key).cloned();
        let w2 = if let Some(t) = cached {
            t
        } else {
            let raw = self.weights.get_f32(weight_name)?;
            let packed = cpu_ops::pack_conv_transpose_phased_cl(&raw, cin, cout, ks, stride);
            let t = Rc::new(self.dev.tensor([taps * cin, rows], &packed)?);
            self.cache.borrow_mut().insert(key, t.clone());
            t
        };
        let bkey = format!("phased-cl-bias.{bias_name}");
        let cached = self.cache.borrow().get(&bkey).cloned();
        let b_rows = if let Some(t) = cached {
            t
        } else {
            let raw = self.weights.get_f32(bias_name)?;
            let mut expanded = vec![0.0f32; rows];
            for phase in 0..stride {
                for co in 0..cout {
                    expanded[phase * cout + co] = raw[co];
                }
            }
            let t = Rc::new(self.dev.tensor([rows, 1], &expanded)?);
            self.cache.borrow_mut().insert(bkey, t.clone());
            t
        };
        let out = self.dev.uninit([t_in * stride, cout])?;
        crate::gpu_ops::conv1d_cl(
            gpu,
            x.gpu_buffer()?,
            w2.gpu_buffer()?,
            b_rows.gpu_buffer()?,
            out.gpu_buffer()?,
            cin,
            rows,
            taps,
            1,
            1,
            taps - 1,
            t_in,
            t_in,
        );
        Ok(out)
    }

    /// Raw SnakeBeta parameters packed as vec4 pairs for the fused kernels.
    pub fn snake_vec4_tables(
        &self,
        alpha_name: &str,
        beta_name: &str,
        channels: usize,
    ) -> Result<(Rc<Tensor>, Rc<Tensor>)> {
        let akey = format!("snake-vec4.{alpha_name}");
        let bkey = format!("snake-vec4.{beta_name}");
        let cached = self.cache.borrow().get(&akey).cloned();
        if let Some(a) = cached {
            let b = self.cache.borrow().get(&bkey).expect("a implies b").clone();
            return Ok((a, b));
        }
        let alpha = self.weights.get_f32(alpha_name)?;
        let beta = self.weights.get_f32(beta_name)?;
        // The GEMM kernel reads vec4 slots; the conv kernel reads the first
        // `channels` scalars, so padding is harmless. Tables are pre-exponentiated
        // exactly like the reference (`exp(a)`, `exp(b) + 1e-9`).
        let slots = channels.div_ceil(4) * 4;
        let mut av = vec![0.0f32; slots];
        let mut bv = vec![0.0f32; slots];
        for (slot, value) in av.iter_mut().enumerate().take(alpha.len().min(channels)) {
            *value = alpha[slot].exp();
        }
        for (slot, value) in bv.iter_mut().enumerate().take(beta.len().min(channels)) {
            *value = beta[slot].exp() + 1e-9;
        }
        let a = Rc::new(self.dev.tensor([channels, 1], &av)?);
        let b = Rc::new(self.dev.tensor([channels, 1], &bv)?);
        self.cache.borrow_mut().insert(akey, a.clone());
        self.cache.borrow_mut().insert(bkey, b.clone());
        Ok((a, b))
    }

    /// The fifteen acoustic codebooks stacked into one table, built once.
    ///
    /// `rvq_rest` stores one tensor per codebook; concatenating them on the host
    /// keeps a decode at one bind group per group instead of fifteen.
    pub fn acoustic_tables(&self) -> Result<(Rc<Tensor>, Rc<Tensor>)> {
        let cfg = &self.cfg;
        let rest = cfg.num_quantizers - 1;
        let dim = cfg.codebook_dim / 2;
        if let (Some(t), Some(u)) = (
            self.cache.borrow().get("rvq_rest.tables"),
            self.cache.borrow().get("rvq_rest.usage"),
        ) {
            return Ok((t.clone(), u.clone()));
        }
        // Built from the checkpoint bytes on the host and uploaded once. It used
        // to upload each of the fifteen tables to the GPU individually, block on a
        // `dev.read()` of it, concatenate the read-back, and re-upload - 54 MB of
        // pure round trip per load.
        let mut tables = vec![0.0f32; rest * cfg.codebook_size * dim];
        let mut usage = vec![0.0f32; rest * cfg.codebook_size];
        for k in 0..rest {
            let table = self.weights.get_f32(&format!(
                "decoder.quantizer.rvq_rest.vq.layers.{k}._codebook.embedding_sum"
            ))?;
            let start = k * cfg.codebook_size * dim;
            tables[start..start + cfg.codebook_size * dim].copy_from_slice(&table);
            let u = self.weights.get_f32(&format!(
                "decoder.quantizer.rvq_rest.vq.layers.{k}._codebook.cluster_usage"
            ))?;
            let start = k * cfg.codebook_size;
            usage[start..start + cfg.codebook_size].copy_from_slice(&u[..cfg.codebook_size]);
        }
        let tables = Rc::new(self.dev.tensor([rest * cfg.codebook_size, dim], &tables)?);
        let usage = Rc::new(self.dev.tensor([rest * cfg.codebook_size, 1], &usage)?);
        self.cache
            .borrow_mut()
            .insert("rvq_rest.tables".into(), tables.clone());
        self.cache
            .borrow_mut()
            .insert("rvq_rest.usage".into(), usage.clone());
        Ok((tables, usage))
    }

    /// `decoder.quantizer.*` dequantise + `pre_conv`, i.e. everything before the
    /// transformer. Returns `[frames, latent_dim]` (time-major), which is the
    /// layout `pre_transformer` consumes.
    pub fn pre_transformer_input(&self, codes: &[u32], frames: usize) -> Result<Tensor> {
        let quantized = quantizer::dequantize(self, codes, frames)?; // [codebook_dim, frames]
        let cfg = &self.cfg;
        let mut projected = self.dev.zeros([cfg.latent_dim, frames])?;
        let weight = self.tensor(
            "decoder.pre_conv.conv.weight",
            [cfg.latent_dim, cfg.codebook_dim * 3],
        )?;
        let bias = self.vector("decoder.pre_conv.conv.bias", cfg.latent_dim)?;
        let conv = Conv1d::causal(cfg.codebook_dim, cfg.latent_dim, 3, frames);
        ops::conv1d(&self.dev, &quantized, &weight, &bias, &mut projected, &conv)?;
        let mut time_major = self.dev.zeros([frames, cfg.latent_dim])?;
        ops::transpose(&self.dev, &projected, &mut time_major)?;
        Ok(time_major)
    }
}
