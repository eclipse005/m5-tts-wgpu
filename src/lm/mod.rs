//! M5 LM: a llama-30M backbone plus a llama-20M depth decoder.
//!
//! Mirrors `m5/model/model.py` (`CSM`). The backbone consumes one hot-vector per
//! frame — 16 audio codebooks plus the text token, summed into one hidden row —
//! and emits the codebook-0 logits; the depth decoder then resolves the other
//! fifteen codebooks from the same hidden state (see `depth.rs`).
//!
//! Dimensions come from the checkpoint flavours (`llama-30M` /
//! `llama-20M`), which is what the reference pins, so they are validated on load
//! rather than configured.

pub mod backbone;
pub mod depth;
pub mod sample;

use anyhow::{bail, Context, Result};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use crate::conditioning::CONTROL_TOKENS;
use crate::config::{ConditioningMeta, ModelConfig};
use crate::device::{Device, Tensor};
use crate::tok::Tok;
use crate::weights::Weights;

/// The backbone's positional range: the rope table covers these positions and
/// the attention kernels stage that many scores. The reference calls the same
/// number `max_seq_len` and enforces `prompt tokens + audio frames < it`.
pub const MAX_CONTEXT: usize = 2048;

/// Fixed geometry of the 50M checkpoint (`config.json` flavours).
pub const HIDDEN: usize = 512;
pub const HEADS: usize = 8;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 64;
pub const INTERMEDIATE: usize = 2048;
pub const BACKBONE_LAYERS: usize = 8;
pub const DEPTH_LAYERS: usize = 5;
pub const AUDIO_VOCAB: usize = 2051;
pub const CODEBOOKS: usize = 16;
/// llama-3 RoPE scaling used by every flavour in `m5/model/flavors.py`.
pub const ROPE_THETA: f64 = 500_000.0;
pub const ROPE_FACTOR: f64 = 32.0;
pub const ROPE_HIGH_FREQ_FACTOR: f64 = 4.0;
pub const ROPE_LOW_FREQ_FACTOR: f64 = 1.0;
pub const ROPE_ORIGINAL_MAX: usize = 2048;

/// An M5 checkpoint bundle with its device-resident weights and host embedding
/// tables.
/// Packed BF16 head/projection weights for a BF16 checkpoint. Words hold two
/// little-endian bf16 values; the ordered shader widens them in F32 order.
pub struct HeadBf16W {
    pub codebook0: crate::gpu::WgpuBuffer,
    pub audio: Vec<crate::gpu::WgpuBuffer>,
    pub projection: crate::gpu::WgpuBuffer,
}
/// Packed BF16 backbone layer weights for the 8 decode layers.
pub struct BackboneBf16W {
    pub qkv: Vec<crate::gpu::WgpuBuffer>,
    pub o: Vec<crate::gpu::WgpuBuffer>,
    pub gate: Vec<crate::gpu::WgpuBuffer>,
    pub up: Vec<crate::gpu::WgpuBuffer>,
    pub down: Vec<crate::gpu::WgpuBuffer>,
}

pub struct Lm {
    pub cfg: ModelConfig,
    pub tok: Tok,
    pub meta: ConditioningMeta,
    dev: Device,
    weights: Weights,
    cache: RefCell<HashMap<String, Rc<Tensor>>>,
    /// Raw bf16 weight rows, kept as the checkpoint stores them so the decode GEMVs
    /// read half the bytes (see `cpu_ops::dot_bf16`).
    bf16_cache: RefCell<HashMap<String, Rc<Vec<u8>>>>,
    /// `text_embeddings` (129,992 x 512) is **not** decoded at load: it is
    /// 266 MiB as f32 and one synthesis reads a few dozen rows of it out of the
    /// checkpoint mapping instead (see `Weights::read_f32_rows`).
    ///
    /// `audio_embeddings` stays resident only on the CPU backend, which looks up
    /// 17 rows per frame; the GPU backend keeps its own device copy and decodes
    /// rows on demand for the host-side frame embedding.
    audio_emb: Option<Vec<f32>>,
    text_vocab: usize,
    /// Fixed decode-step scratch on the GPU (attended/x1/gate_up/out) so the
    /// fused layer does not allocate four buffers per layer step - in situ each
    /// allocation cost ~250 us, which was the whole depth pass.
    pub gpu_scratch: RefCell<Option<crate::lm::backbone::GpuLayerScratch>>,
    /// Full rope table [2048, head_dim] on the device, uploaded once: the fused
    /// layer indexes it by position instead of re-uploading cos/sin per step.
    pub gpu_rope: RefCell<Option<(std::rc::Rc<Tensor>, std::rc::Rc<Tensor>)>>,
    /// Arena kernels + persistent scratch for the GPU depth pass.
    /// Fused arena depth pass (6 dispatch/layer, cached bind groups, persistent
    /// scratch + KV): the default GPU depth path once verified.
    pub depth_fused: RefCell<Option<std::rc::Rc<backbone::DepthFusedGpu>>>,
    pub backbone_arena: RefCell<Option<std::rc::Rc<backbone::BackboneArena>>>,
    head_bf16: RefCell<Option<std::rc::Rc<HeadBf16W>>>,
    backbone_bf16: RefCell<Option<std::rc::Rc<BackboneBf16W>>>,
}

impl Lm {
    pub fn load(bundle: &Path, dev: Device) -> Result<Self> {
        let cfg = ModelConfig::load(&bundle.join("config.json"))?;
        let meta = ConditioningMeta::load(&bundle.join("conditioning.json"))?;
        let tok = Tok::load(bundle, &meta)?;
        if cfg.backbone_flavor != "llama-30M" || cfg.decoder_flavor != "llama-20M" {
            bail!("unsupported flavours {} / {}: this port pins llama-30M + llama-20M",
                  cfg.backbone_flavor, cfg.decoder_flavor);
        }
        let weights = Weights::load(&bundle.join("model.safetensors"))?;
        let specs = crate::weights::lm_specs(tok.vocab_size(), AUDIO_VOCAB, CODEBOOKS);
        crate::weights::validate(&weights, &specs).context("LM weight contract")?;

        let text_vocab = tok.vocab_size();
        // Shapes come from the contract check above; nothing is decoded here.
        // The audio table is materialised on the CPU backend only, where the
        // per-frame lookup would otherwise re-decode rows from the mapping.
        let audio_emb = if dev.is_gpu() {
            None
        } else {
            Some(weights.get_f32("audio_embeddings.weight")?)
        };
        Ok(Self {
            cfg,
            tok,
            meta,
            dev,
            weights,
            cache: RefCell::new(HashMap::new()),
            bf16_cache: RefCell::new(HashMap::new()),
            audio_emb,
            text_vocab,
            gpu_scratch: RefCell::new(None),
            gpu_rope: RefCell::new(None),
            depth_fused: RefCell::new(None),
            backbone_arena: RefCell::new(None),
            head_bf16: RefCell::new(None),
            backbone_bf16: RefCell::new(None),
        })
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// Raw audio embedding table (`[CODEBOOKS * AUDIO_VOCAB, HIDDEN]`), host side.
    /// Raw bf16 bytes of a weight, or `None` when the checkpoint stores f32.
    pub fn bf16_bytes(&self, name: &str) -> Option<Rc<Vec<u8>>> {
        if let Some(bytes) = self.bf16_cache.borrow().get(name) {
            return Some(bytes.clone());
        }
        let entry = self.weights.get(name).ok()?;
        if entry.dtype != crate::weights::DType::Bf16 {
            return None;
        }
        let bytes = Rc::new(entry.raw_bytes().to_vec());
        self.bf16_cache.borrow_mut().insert(name.to_string(), bytes.clone());
        Some(bytes)
    }

    /// Packed head/projection weights when the checkpoint stores them as BF16.
    /// Called from `warm_tables()` so the CPU transpose and GPU upload happen in
    /// the loader's bulk-upload window instead of on the first generation frame.
    pub fn head_bf16_weights(&self) -> Option<std::rc::Rc<HeadBf16W>> {
        if let Some(w) = self.head_bf16.borrow().as_ref() { return Some(w.clone()); }
        let gpu = self.dev.gpu().ok()?;
        let is_bf16 = |name: &str| self.weights.get(name).ok()
            .map(|e| e.dtype == crate::weights::DType::Bf16).unwrap_or(false);
        if !is_bf16("codebook0_head.weight") || !is_bf16("projection.weight") || !is_bf16("audio_head") {
            return None;
        }
        let upload_words = |label: &str, bytes: Vec<u8>| -> crate::gpu::WgpuBuffer {
            gpu.upload(label, bytemuck::cast_slice::<u8, f32>(&bytes))
        };
        let words = |bytes: &[u8]| -> Vec<u8> {
            bytes.as_chunks::<4>().0.iter()
                .flat_map(|c| c.iter().copied()).collect()
        };
        let codebook0 = upload_words("head-bf16-c0",
            words(self.weights.raw_bytes("codebook0_head.weight").ok()?));
        let projection = upload_words("head-bf16-proj",
            words(self.weights.raw_bytes("projection.weight").ok()?));
        let audio_entry = self.weights.get("audio_head").ok()?;
        let audio_bytes = audio_entry.raw_bytes();
        let row_bytes = audio_entry.row_width() * 2;
        let mut audio = Vec::with_capacity(CODEBOOKS - 1);
        for cb in 0..CODEBOOKS - 1 {
            let src = &audio_bytes[cb * row_bytes..(cb + 1) * row_bytes];
            // src is [HIDDEN, AUDIO_VOCAB] bf16; transpose to [AUDIO_VOCAB, HIDDEN].
            let mut dst = vec![0u8; AUDIO_VOCAB * HIDDEN * 2];
            for h in 0..HIDDEN {
                for v in 0..AUDIO_VOCAB {
                    let s = (h * AUDIO_VOCAB + v) * 2;
                    let d = (v * HIDDEN + h) * 2;
                    dst[d..d + 2].copy_from_slice(&src[s..s + 2]);
                }
            }
            audio.push(upload_words("head-bf16-audio", words(&dst)));
        }
        let w = std::rc::Rc::new(HeadBf16W { codebook0, audio, projection });
        *self.head_bf16.borrow_mut() = Some(w.clone());
        Some(w)
    }

    /// Packed BF16 weights for the GPU backbone decode, when the checkpoint is
    /// BF16 (VoiceClone). CustomVoice stays on F32.
    pub fn backbone_bf16_weights(&self) -> Option<std::rc::Rc<BackboneBf16W>> {
        if let Some(w) = self.backbone_bf16.borrow().as_ref() { return Some(w.clone()); }
        let gpu = self.dev.gpu().ok()?;
        let upload_words = |label: &str, bytes: Vec<u8>| -> crate::gpu::WgpuBuffer {
            gpu.upload(label, bytemuck::cast_slice::<u8, f32>(&bytes))
        };
        let words = |bytes: &[u8]| -> Vec<u8> {
            bytes.as_chunks::<4>().0.iter()
                .flat_map(|c| c.iter().copied()).collect()
        };
        let mut w = BackboneBf16W {
            qkv: Vec::new(), o: Vec::new(), gate: Vec::new(), up: Vec::new(), down: Vec::new(),
        };
        for layer in 0..BACKBONE_LAYERS {
            let p = format!("backbone.layers.{layer}");
            let qkv_bytes = self.concat_bf16(&format!("{p}.qkv.bf16"), &[
                format!("{p}.self_attn.q_proj.weight"),
                format!("{p}.self_attn.k_proj.weight"),
                format!("{p}.self_attn.v_proj.weight"),
            ])?;
            w.qkv.push(upload_words("bb-bf16-qkv", words(&qkv_bytes)));
            let o = self.bf16_bytes(&format!("{p}.self_attn.o_proj.weight"))?;
            w.o.push(upload_words("bb-bf16-o", words(&o)));
            let gate = self.bf16_bytes(&format!("{p}.mlp.gate_proj.weight"))?;
            w.gate.push(upload_words("bb-bf16-gate", words(&gate)));
            let up = self.bf16_bytes(&format!("{p}.mlp.up_proj.weight"))?;
            w.up.push(upload_words("bb-bf16-up", words(&up)));
            let down = self.bf16_bytes(&format!("{p}.mlp.down_proj.weight"))?;
            w.down.push(upload_words("bb-bf16-down", words(&down)));
        }
        let w = std::rc::Rc::new(w);
        *self.backbone_bf16.borrow_mut() = Some(w.clone());
        Some(w)
    }

    /// Weight cache, exposed so sibling modules can memoise device copies.
    pub(crate) fn cache_ref(&self) -> &RefCell<HashMap<String, Rc<Tensor>>> {
        &self.cache
    }

    /// `rows` rows of the audio embedding table starting at `first`, borrowed
    /// from the resident CPU table when there is one.
    pub fn audio_embedding_rows(&self, first: usize, rows: usize)
                                -> Result<std::borrow::Cow<'_, [f32]>> {
        match &self.audio_emb {
            Some(table) => Ok(std::borrow::Cow::Borrowed(
                &table[first * HIDDEN..(first + rows) * HIDDEN])),
            None => Ok(std::borrow::Cow::Owned(
                self.weights.read_f32_rows("audio_embeddings.weight", first, rows)?)),
        }
    }

    /// One codebook's projection matrix, transposed to `[vocab, HIDDEN]` and cached.
    pub fn audio_head_matrix(&self, codebook: usize) -> Result<Rc<Tensor>> {
        if codebook + 1 >= CODEBOOKS {
            bail!("audio_head has {} matrices, asked for {codebook}", CODEBOOKS - 1);
        }
        let key = format!("audio_head.{codebook}");
        if let Some(t) = self.cache.borrow().get(&key) {
            return Ok(t.clone());
        }
        // One codebook's `[hidden, vocab]` slice, decoded from the mapping: it is
        // 4.2 MB. Holding all fifteen (63 MB) resident only to transpose them
        // once each was most of this model's host footprint.
        let slice = self.weights.read_f32_rows("audio_head", codebook, 1)?;
        let mut rows = vec![0.0f32; AUDIO_VOCAB * HIDDEN];
        for h in 0..HIDDEN {
            for v in 0..AUDIO_VOCAB {
                rows[v * HIDDEN + h] = slice[h * AUDIO_VOCAB + v];
            }
        }
        // 常驻: fresh non-pooled upload - cached for the whole run; a pooled
        // buffer's recycled history can trip cross-pass RO->RW validation.
        let tensor = Rc::new(self.dev.tensor_fresh([AUDIO_VOCAB, HIDDEN], &rows)?);
        self.cache.borrow_mut().insert(key, tensor.clone());
        Ok(tensor)
    }

    pub fn text_vocab(&self) -> usize {
        self.text_vocab
    }

    /// Device tensor for `name`, validated against `shape`, shared via `Rc`.
    pub fn tensor(&self, name: &str, shape: [usize; 2]) -> Result<Rc<Tensor>> {
        if let Some(t) = self.cache.borrow().get(name) {
            if t.shape() != shape {
                bail!("{name}: cached shape {:?} != {shape:?}", t.shape());
            }
            return Ok(t.clone());
        }
        let entry = self.weights.get(name)?;
        if entry.shape.iter().product::<usize>() != shape[0] * shape[1] {
            bail!("{name}: checkpoint shape {:?} does not flatten to {shape:?}", entry.shape);
        }
        let tensor = Rc::new(self.dev.tensor(shape, &entry.to_f32()?)?);
        self.cache.borrow_mut().insert(name.to_string(), tensor.clone());
        Ok(tensor)
    }

    pub fn vector(&self, name: &str, len: usize) -> Result<Rc<Tensor>> {
        self.tensor(name, [len, 1])
    }

    /// Control-token ids, in `conditioning.json` order.
    pub fn control_ids(&self) -> [u32; 8] {
        self.tok.control_ids()
    }

    /// Reserved control token check used by the reference before tokenising.
    pub fn is_control_token(&self, token: &str) -> bool {
        CONTROL_TOKENS.contains(&token)
    }
}
