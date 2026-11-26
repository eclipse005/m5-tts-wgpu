//! safetensors loading with the checkpoint's own dtype preserved.
//!
//! The VoiceClone bundle stores bf16, CustomVoice and the codec store f32. bf16
//! widens to f32 losslessly (a 16-bit shift), so the CPU path is fp32-exact and
//! the GPU path can keep the packed form for half the bus traffic.
//!
//! Nothing here copies the checkpoint: the file is mapped once and every tensor
//! is a `{offset, len, dtype, shape}` window into that mapping. Bf16 readers and
//! callers that need f32 decode on demand, row-wise where they can.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Bf16,
    I64,
    Other,
}

impl DType {
    fn from_safetensors(dtype: safetensors::tensor::Dtype) -> Self {
        use safetensors::tensor::Dtype as S;
        match dtype {
            S::F32 => DType::F32,
            S::F16 => DType::F16,
            S::BF16 => DType::Bf16,
            S::I64 => DType::I64,
            _ => DType::Other,
        }
    }
}

/// One tensor of the checkpoint: where its bytes live in the mmap, its dtype and
/// its shape.
///
/// The bytes are **not** copied. The old `data: Vec<u8>` held a full second copy
/// of the checkpoint (0.94-1.22 GiB resident, on top of the page cache the mmap
/// already shares), and `to_f32` then made a third copy on first use. Every
/// accessor here reads through the mapping instead, so a tensor that is never
/// touched costs nothing at all.
pub struct TensorEntry {
    pub shape: Vec<usize>,
    pub dtype: DType,
    /// Where the tensor's bytes start inside [`Weights`]' mapping.
    offset: usize,
    len: usize,
    /// Keeps the mapping alive for as long as any entry can be read.
    map: Arc<Mmap>,
}

impl TensorEntry {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// The raw little-endian bytes of the tensor, exactly as the checkpoint
    /// stores them (no dtype conversion).
    pub fn raw_bytes(&self) -> &[u8] {
        &self.map[self.offset..self.offset + self.len]
    }

    /// Elements per "row", row 0 being the outermost axis. A 1-D tensor is one
    /// row, a 3-D one has rows of `shape[1] * shape[2]` elements.
    pub fn row_width(&self) -> usize {
        match self.shape.first() {
            Some(first) if *first > 0 => self.numel() / first,
            _ => 0,
        }
    }

    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(0)
    }

    /// Widen `rows` rows starting at `first_row` to f32.
    ///
    /// This is what makes the big embedding tables cheap: `text_embeddings` is
    /// 129,992 x 512 (266 MiB as f32) and one synthesis reads a few dozen of
    /// those rows.
    pub fn read_f32_rows(&self, first_row: usize, rows: usize) -> Result<Vec<f32>> {
        let width = self.row_width();
        let total_rows = self.rows();
        if first_row + rows > total_rows {
            bail!("row range {first_row}..{} exceeds {total_rows} rows", first_row + rows);
        }
        decode_f32(self.dtype, self.raw_bytes(), first_row * width, rows * width)
    }

    /// Widen to f32. bf16 -> f32 is exact; f16 -> f32 is exact as well.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        decode_f32(self.dtype, self.raw_bytes(), 0, self.numel())
    }

    pub fn to_i64(&self) -> Result<Vec<i64>> {
        if self.dtype != DType::I64 {
            bail!("expected i64 tensor, got {:?}", self.dtype);
        }
        Ok(self
            .raw_bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    pub fn require_shape(&self, expected: &[usize], name: &str) -> Result<()> {
        if self.shape != expected {
            bail!("{name}: expected shape {expected:?}, got {:?}", self.shape);
        }
        Ok(())
    }
}

/// Widen `count` elements starting at element `first` of a raw checkpoint buffer.
fn decode_f32(dtype: DType, raw: &[u8], first: usize, count: usize) -> Result<Vec<f32>> {
    match dtype {
        // The checkpoint's f32 bytes are already the in-memory image, so this is
        // a memcpy: the per-element `from_le_bytes` it used to do ran at a
        // fraction of that, and the codec's transposed-conv weights alone are
        // 75 MB.
        DType::F32 => {
            let bytes = &raw[first * 4..(first + count) * 4];
            let mut out = vec![0.0f32; count];
            bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(bytes);
            Ok(out)
        }
        DType::Bf16 => Ok(raw[first * 2..(first + count) * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(((c[1] as u32) << 24) | ((c[0] as u32) << 16)))
            .collect()),
        DType::F16 => Ok(raw[first * 2..(first + count) * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        other => bail!("unsupported dtype {other:?} for f32 conversion"),
    }
}

pub struct Weights {
    map: HashMap<String, TensorEntry>,
    /// The safetensors file itself, mapped once. Every [`TensorEntry`] holds an
    /// `Arc` of it, so entries stay readable even if `Weights` is dropped.
    mmap: Arc<Mmap>,
}

impl Weights {
    pub fn load(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = Arc::new(unsafe { Mmap::map(&file)? });
        let base = mmap.as_ptr() as usize;
        let st = SafeTensors::deserialize(&mmap).context("parse safetensors")?;
        // Each entry is a window into the mapping: no per-tensor copy, no thread
        // pool needed (the copy this replaced was 682 MB for the codec alone).
        let map: HashMap<String, TensorEntry> = st
            .iter()
            .map(|(name, view)| {
                let bytes = view.data();
                let offset = bytes.as_ptr() as usize - base;
                (
                    name.to_string(),
                    TensorEntry {
                        shape: view.shape().to_vec(),
                        dtype: DType::from_safetensors(view.dtype()),
                        offset,
                        len: bytes.len(),
                        map: Arc::clone(&mmap),
                    },
                )
            })
            .collect();
        Ok(Self { map, mmap })
    }

    pub fn get(&self, name: &str) -> Result<&TensorEntry> {
        self.map
            .get(name)
            .with_context(|| format!("missing tensor {name}"))
    }

    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.get(name)?.to_f32()
    }

    /// Raw checkpoint bytes of `name` (no decoding, no copy).
    pub fn raw_bytes(&self, name: &str) -> Result<&[u8]> {
        Ok(self.get(name)?.raw_bytes())
    }

    /// `rows` rows of `name` starting at `first_row`, widened to f32.
    pub fn read_f32_rows(&self, name: &str, first_row: usize, rows: usize) -> Result<Vec<f32>> {
        self.get(name)?.read_f32_rows(first_row, rows)
    }

    /// The whole mapping, for callers that want several tensors' bytes at once.
    pub fn mapping(&self) -> &Mmap {
        &self.mmap
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.map.keys().map(String::as_str)
    }
}

// ---------------------------------------------------------------------------
// Bundle contract
// ---------------------------------------------------------------------------

/// One expected tensor: name plus shape. Kept as data so the error message can
/// say exactly what is wrong instead of failing later inside a kernel.
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

fn llama_specs(prefix: &str, layers: usize, hidden: usize, kv: usize, inter: usize,
               head_dim: usize) -> Vec<TensorSpec> {
    let mut out = vec![TensorSpec {
        name: format!("{prefix}.norm.weight"),
        shape: vec![hidden],
    }];
    for i in 0..layers {
        let p = format!("{prefix}.layers.{i}");
        let specs = [
            (format!("{p}.input_layernorm.weight"), vec![hidden]),
            (format!("{p}.post_attention_layernorm.weight"), vec![hidden]),
            (format!("{p}.self_attn.q_proj.weight"), vec![hidden, hidden]),
            (format!("{p}.self_attn.k_proj.weight"), vec![kv * head_dim, hidden]),
            (format!("{p}.self_attn.v_proj.weight"), vec![kv * head_dim, hidden]),
            (format!("{p}.self_attn.o_proj.weight"), vec![hidden, hidden]),
            (format!("{p}.mlp.gate_proj.weight"), vec![inter, hidden]),
            (format!("{p}.mlp.up_proj.weight"), vec![inter, hidden]),
            (format!("{p}.mlp.down_proj.weight"), vec![hidden, inter]),
        ];
        out.extend(specs.into_iter().map(|(name, shape)| TensorSpec { name, shape }));
    }
    out
}

/// Shapes of the LM half of an M5 bundle (`config.json` + `model.safetensors`).
/// llama-30M backbone = 8 layers / 8 heads / 2 kv / 512 hidden / 2048 inter;
/// llama-20M depth decoder = 5 layers, same widths.
pub fn lm_specs(text_vocab: usize, audio_vocab: usize, codebooks: usize) -> Vec<TensorSpec> {
    let mut specs = vec![
        TensorSpec { name: "text_embeddings.weight".into(), shape: vec![text_vocab, 512] },
        TensorSpec { name: "audio_embeddings.weight".into(), shape: vec![audio_vocab * codebooks, 512] },
        TensorSpec { name: "codebook0_head.weight".into(), shape: vec![audio_vocab, 512] },
        TensorSpec { name: "projection.weight".into(), shape: vec![512, 512] },
        TensorSpec { name: "audio_head".into(), shape: vec![codebooks - 1, 512, audio_vocab] },
    ];
    specs.extend(llama_specs("backbone", 8, 512, 2, 2048, 64));
    specs.extend(llama_specs("decoder", 5, 512, 2, 2048, 64));
    specs
}

/// Verify every spec against the loaded tensors; returns the parameter count.
pub fn validate(w: &Weights, specs: &[TensorSpec]) -> Result<u64> {
    let mut total = 0u64;
    let mut errors = Vec::new();
    for spec in specs {
        match w.map.get(&spec.name) {
            None => errors.push(format!("missing {}", spec.name)),
            Some(entry) => {
                if entry.shape != spec.shape {
                    errors.push(format!(
                        "{}.shape {:?} != {:?}",
                        spec.name, entry.shape, spec.shape
                    ));
                }
                total += entry.numel() as u64;
            }
        }
    }
    if !errors.is_empty() {
        bail!("bundle contract failed:\n  {}", errors.join("\n  "));
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stand-in mapping: real entries point into the checkpoint mmap.
    fn entry(dtype: DType, shape: Vec<usize>, bytes: &[u8]) -> TensorEntry {
        let path = std::env::temp_dir().join(format!("m5-weights-{}-{:?}.bin", bytes.len(), shape));
        std::fs::write(&path, bytes).unwrap();
        let map = Arc::new(unsafe { Mmap::map(&std::fs::File::open(&path).unwrap()).unwrap() });
        std::fs::remove_file(&path).ok();
        TensorEntry { shape, dtype, offset: 0, len: bytes.len(), map }
    }

    #[test]
    fn bf16_widens_losslessly() {
        // 0x3f80 bf16 == 1.0f32
        let entry = entry(DType::Bf16, vec![2], &[0x80, 0x3f, 0x00, 0xc0]);
        assert_eq!(entry.to_f32().unwrap(), vec![1.0, -2.0]);
    }

    #[test]
    fn row_reads_touch_only_their_rows() {
        let data: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let bytes = bytemuck::cast_slice::<f32, u8>(&data);
        let entry = entry(DType::F32, vec![3, 4], bytes);
        assert_eq!(entry.row_width(), 4);
        assert_eq!(entry.read_f32_rows(1, 1).unwrap(), vec![4.0, 5.0, 6.0, 7.0]);
        assert_eq!(entry.read_f32_rows(2, 1).unwrap(), vec![8.0, 9.0, 10.0, 11.0]);
        assert!(entry.read_f32_rows(2, 2).is_err());
    }
}
