//! Split residual vector quantiser decode (`SplitResidualVectorQuantizer`).
//!
//! Codebook 0 goes through `rvq_first`, codebooks 1..15 through `rvq_rest`; each
//! group has its own 256 -> 512 projection and the two are summed.
//! `embedding_sum / clamp(cluster_usage, 1e-5)` is the reference's formula,
//! evaluated at decode time exactly like it does.
//!
//! `encode_codes` keeps the CPU path for the CPU backend and for parity tests;
//! on the GPU the whole residual search runs on device (GEMM dots + one argmin
//! kernel per layer) and only the final `frames * 16` codes are read back.

use anyhow::Result;
use rayon::prelude::*;
use std::rc::Rc;

use super::Codec;
use crate::device::{Device, Tensor};
use crate::ops;

/// Projection of one quantiser group, `[frames, codebook_dim]`.
#[allow(clippy::too_many_arguments)]
fn project(
    dev: &Device,
    codec: &Codec,
    group: &str,
    tables: &Tensor,
    usage: &Tensor,
    codes: &[u32],
    frames: usize,
    k_start: usize,
    k_count: usize,
) -> Result<Tensor> {
    let dim = codec.cfg.codebook_dim / 2;
    let mut gathered = dev.uninit([dim, frames])?;
    ops::gather_sum(
        dev,
        codes,
        tables,
        usage,
        &mut gathered,
        dim,
        frames,
        k_start,
        k_count,
        codec.cfg.codebook_size,
        codec.cfg.num_quantizers,
    )?;

    // `output_proj` is a 1x1 conv without bias: a channel mix, not a time op.
    let weight = codec.tensor(
        &format!("decoder.quantizer.{group}.output_proj.weight"),
        [codec.cfg.codebook_dim, dim],
    )?;
    let mut time_major = dev.uninit([frames, dim])?;
    ops::transpose(dev, &gathered, &mut time_major)?;
    let mut projected = dev.uninit([frames, codec.cfg.codebook_dim])?;
    ops::linear(dev, &time_major, &weight, None, &mut projected)?;
    Ok(projected)
}

impl Codec {
    /// `SplitResidualVectorQuantizer.decode`, `[codebook_dim, frames]`.
    pub fn dequantize(&self, codes: &[u32], frames: usize) -> Result<Tensor> {
        dequantize(self, codes, frames)
    }
}

/// `SplitResidualVectorQuantizer.decode`, `[codebook_dim, frames]`.
///
/// `codes` is `[frames, num_codebooks]`, frame-major, codebook 0 first.
pub fn dequantize(codec: &Codec, codes: &[u32], frames: usize) -> Result<Tensor> {
    let dev = codec.device();
    let cfg = &codec.cfg;

    let semantic_tables = codec.tensor(
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
        [cfg.codebook_size, cfg.codebook_dim / 2],
    )?;
    let semantic_usage = codec.vector(
        "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage",
        cfg.codebook_size,
    )?;
    let semantic = project(
        dev,
        codec,
        "rvq_first",
        &semantic_tables,
        &semantic_usage,
        codes,
        frames,
        0,
        1,
    )?;

    let (acoustic_tables, acoustic_usage) = codec.acoustic_tables()?;
    let acoustic = project(
        dev,
        codec,
        "rvq_rest",
        &acoustic_tables,
        &acoustic_usage,
        codes,
        frames,
        1,
        cfg.num_quantizers - 1,
    )?;

    let mut sum = dev.uninit([frames, cfg.codebook_dim])?;
    ops::add(dev, &semantic, &acoustic, &mut sum)?;
    let mut channels = dev.uninit([cfg.codebook_dim, frames])?;
    ops::transpose(dev, &sum, &mut channels)?;
    Ok(channels)
}

impl Codec {
    /// `SplitResidualVectorQuantizer.encode(x, 16)`: 1 semantic + 15 acoustic
    /// codebooks, frame-major (`[frames, num_codebooks]`, codebook 0 first).
    ///
    /// `latent` may be `[512, frames]` (channels-first) or `[frames, 512]` (CL,
    /// from the zero-transpose encoder). GPU uses the device path; CPU keeps the
    /// original host loop.
    pub fn encode_codes(&self, latent: &Tensor) -> Result<Vec<u32>> {
        let [a, b] = latent.shape();
        let channels = if a == self.cfg.codebook_dim { a } else { b };
        if channels != self.cfg.codebook_dim {
            anyhow::bail!(
                "encode_codes expects {}-channel latents, got {a}x{b}",
                self.cfg.codebook_dim
            );
        }
        if let Device::Gpu(gpu) = self.device() {
            if a == channels {
                // Channels-first `[512, frames]`: transpose into CL once.
                let cl = self.device().uninit([b, a])?;
                crate::gpu_ops::transpose(gpu, latent.gpu_buffer()?, cl.gpu_buffer()?, a, b);
                return self.encode_codes_cl_gpu(&cl);
            }
            // Already `[frames, 512]` CL.
            return self.encode_codes_cl_gpu(latent);
        }
        let frames = b;
        let host = self.device().read(latent)?;
        let dim = self.cfg.codebook_dim / 2;
        let cf = if a == channels {
            host
        } else {
            let mut out = vec![0.0; host.len()];
            for f in 0..frames {
                for c in 0..channels {
                    out[c * frames + f] = host[f * channels + c];
                }
            }
            out
        };
        let semantic = self.rvq_encode("semantic", &cf, channels, frames, dim, 1)?;
        let acoustic = self.rvq_encode(
            "acoustic",
            &cf,
            channels,
            frames,
            dim,
            self.cfg.num_quantizers - 1,
        )?;
        Ok(interleave_codes(
            &semantic,
            &acoustic,
            frames,
            self.cfg.num_quantizers,
        ))
    }

    /// GPU quantisation of a `[frames, 512]` tensor.
    fn encode_codes_cl_gpu(&self, latent: &Tensor) -> Result<Vec<u32>> {
        let Device::Gpu(gpu) = self.device() else {
            anyhow::bail!("encode_codes_cl_gpu is GPU-only");
        };
        let cfg = &self.cfg;
        let [frames, channels] = latent.shape();
        let dim = cfg.codebook_dim / 2;
        let num = cfg.num_quantizers;
        let cb_size = cfg.codebook_size;

        let semantic_proj = self.tensor(
            "encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight",
            [dim, channels],
        )?;
        let acoustic_proj = self.tensor(
            "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight",
            [dim, channels],
        )?;
        let mut semantic = self.device().uninit([frames, dim])?;
        let mut acoustic = self.device().uninit([frames, dim])?;
        ops::linear(self.device(), latent, &semantic_proj, None, &mut semantic)?;
        ops::linear(self.device(), latent, &acoustic_proj, None, &mut acoustic)?;

        let codes_buf = gpu.upload_u32("rvq.codes", &vec![0u32; frames * num]);
        let last = (semantic, 0usize, 1usize);
        let branches = [(last.0, last.1, last.2), (acoustic, 1, num - 1)];
        for (residual, k_start, layers) in branches {
            for layer in 0..layers {
                let cb_index = k_start + layer;
                let name = format!(
                    "encoder.quantizer.{}_residual_vector_quantizer.layers.{layer}.codebook",
                    if k_start == 0 { "semantic" } else { "acoustic" }
                );
                let (table, norm2) = self.rvq_gpu_table(&name, dim, cb_size)?;
                let mut dots = self.device().uninit([frames, cb_size])?;
                ops::linear(self.device(), &residual, &table, None, &mut dots)?;
                crate::gpu_ops::rvq_argmin_sub(
                    gpu,
                    dots.gpu_buffer()?,
                    norm2.gpu_buffer()?,
                    table.gpu_buffer()?,
                    residual.gpu_buffer()?,
                    &codes_buf,
                    frames,
                    dim,
                    cb_size,
                    cb_index,
                    num,
                );
            }
        }
        Ok(gpu.download_u32(&codes_buf, frames * num))
    }

    /// Persistent codebook table and its squared norms, cached per layer.
    fn rvq_gpu_table(
        &self,
        prefix: &str,
        dim: usize,
        cb_size: usize,
    ) -> Result<(Rc<Tensor>, Rc<Tensor>)> {
        let tkey = format!("{prefix}.gpu.table");
        let nkey = format!("{prefix}.gpu.norm2");
        if let (Some(t), Some(n)) = (
            self.cache_ref().borrow().get(&tkey).cloned(),
            self.cache_ref().borrow().get(&nkey).cloned(),
        ) {
            return Ok((t, n));
        }
        let host = self.codebook_table(prefix, dim)?;
        let mut norms = Vec::with_capacity(cb_size);
        for entry in host.chunks_exact(dim).take(cb_size) {
            norms.push(entry.iter().map(|v| v * v).sum::<f32>());
        }
        let table = Rc::new(
            self.device()
                .tensor_fresh([cb_size, dim], host.as_slice())?,
        );
        let norm2 = Rc::new(self.device().tensor_fresh([cb_size, 1], &norms)?);
        self.cache_ref().borrow_mut().insert(tkey, table.clone());
        self.cache_ref().borrow_mut().insert(nkey, norm2.clone());
        Ok((table, norm2))
    }

    /// One branch of the split quantiser: project, then greedy residual coding.
    fn rvq_encode(
        &self,
        branch: &str,
        latent: &[f32],
        channels: usize,
        frames: usize,
        dim: usize,
        layers: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let prefix = format!("encoder.quantizer.{branch}_residual_vector_quantizer");
        let proj = self.host_blob(&format!("{prefix}.input_proj.weight"))?;
        // Conv1d(512 -> 256, k=1, no bias): a channel mix.
        let mut residual = vec![0.0f32; dim * frames];
        for (out_channel, row) in proj.chunks_exact(channels).enumerate().take(dim) {
            for frame in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..channels {
                    acc += row[c] * latent[c * frames + frame];
                }
                residual[out_channel * frames + frame] = acc;
            }
        }

        let mut codes = vec![vec![0u32; layers]; frames];
        // `codes` is laid out frame-major (frame, layer), so the inner loop writes
        // `codes[frame][layer]` and cannot borrow a row; the index is the layout.
        #[allow(clippy::needless_range_loop)]
        for layer in 0..layers {
            let table = self.codebook_table(&format!("{prefix}.layers.{layer}.codebook"), dim)?;
            // A plain slice: `Rc<Vec<f32>>` is not `Sync`, the borrowed data is.
            let entries: &[f32] = table.as_slice();
            let mut indices = vec![0u32; frames];
            indices
                .par_iter_mut()
                .enumerate()
                .for_each(|(frame, slot)| {
                    let vector: Vec<f32> = (0..dim).map(|d| residual[d * frames + frame]).collect();
                    *slot = nearest(entries, &vector) as u32;
                });
            for frame in 0..frames {
                codes[frame][layer] = indices[frame];
                let slot = indices[frame] as usize;
                for d in 0..dim {
                    residual[d * frames + frame] -= entries[slot * dim + d];
                }
            }
        }
        Ok(codes)
    }

    /// A host-side f32 blob decoded from the checkpoint once and kept.
    fn host_blob(&self, name: &str) -> Result<Rc<Vec<f32>>> {
        if let Some(blob) = self.host_cache_ref().borrow().get(name) {
            return Ok(blob.clone());
        }
        let blob = Rc::new(self.weights.get_f32(name)?);
        self.host_cache_ref()
            .borrow_mut()
            .insert(name.to_string(), blob.clone());
        Ok(blob)
    }

    /// `embed_sum / clamp(cluster_usage, 1e-5)`, one branch's codebook table.
    ///
    /// Divided once per layer and cached: it is 2048 x 256 f32 per codebook and
    /// `rvq_encode` needs all sixteen inside one encode.
    fn codebook_table(&self, prefix: &str, dim: usize) -> Result<Rc<Vec<f32>>> {
        let key = format!("{prefix}.table");
        if let Some(table) = self.host_cache_ref().borrow().get(&key) {
            return Ok(table.clone());
        }
        let sums = self.weights.get_f32(&format!("{prefix}.embed_sum"))?;
        let usage = self.weights.get_f32(&format!("{prefix}.cluster_usage"))?;
        let mut table = sums;
        for (index, value) in table.iter_mut().enumerate() {
            let entry = index / dim;
            *value /= usage[entry].max(1e-5);
        }
        let table = Rc::new(table);
        self.host_cache_ref()
            .borrow_mut()
            .insert(key, table.clone());
        Ok(table)
    }
}

fn interleave_codes(
    semantic: &[Vec<u32>],
    acoustic: &[Vec<u32>],
    frames: usize,
    num: usize,
) -> Vec<u32> {
    let mut codes = vec![0u32; frames * num];
    for frame in 0..frames {
        codes[frame * num] = semantic[frame][0];
        for k in 0..num - 1 {
            codes[frame * num + 1 + k] = acoustic[frame][k];
        }
    }
    codes
}

/// Nearest entry by squared L2 distance.
fn nearest(table: &[f32], vector: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_distance = f32::INFINITY;
    for (index, entry) in table.chunks_exact(vector.len()).enumerate() {
        let mut distance = 0.0f32;
        for (a, b) in entry.iter().zip(vector) {
            let d = a - b;
            distance += d * d;
        }
        if distance < best_distance {
            best_distance = distance;
            best = index;
        }
    }
    best
}
