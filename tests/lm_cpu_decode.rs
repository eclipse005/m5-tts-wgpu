//! CPU decode parity: the fused f32/bf16 layer steps must match the generic
//! layer at every position, not just at the first one.
//!
//! Skips (rather than fails) on a machine without the M5-TTS checkpoints.

use m5_tts_wgpu::cpu_ops;
use m5_tts_wgpu::device::Device;
use m5_tts_wgpu::lm::backbone::{rope_table, KvCache};
use m5_tts_wgpu::lm::{Lm, BACKBONE_LAYERS, HEAD_DIM, HEADS, HIDDEN, KV_HEADS};
use std::path::Path;

const POSITIONS: usize = 48;

fn run_case(bundle: &str, tag: &str) {
    let dir = Path::new(bundle);
    if !dir.join("model.safetensors").exists() {
        eprintln!("SKIP: {tag} checkpoint not present at {bundle}");
        return;
    }
    let lm = Lm::load(dir, Device::Cpu).unwrap();
    let mut fused_cache = KvCache::new(lm.device(), BACKBONE_LAYERS, POSITIONS + 1).unwrap();
    let mut generic_cache = KvCache::new(lm.device(), BACKBONE_LAYERS, POSITIONS + 1).unwrap();

    for position in 0..POSITIONS {
        // Same frame for both paths; a varying pattern keeps every projection
        // and score live without depending on a sampler or a reference WAV.
        let mut row = vec![0.0f32; HIDDEN];
        for (i, value) in row.iter_mut().enumerate() {
            *value = ((position * 31 + i * 7) % 97) as f32 / 97.0 - 0.5;
        }
        let x = lm.device().tensor([1, HIDDEN], &row).unwrap();
        let (cos, sin) = rope_table(&[position]);

        let mut fused = lm.device().copy(&x).unwrap();
        for layer in 0..BACKBONE_LAYERS {
            fused = lm
                .llama_layer(
                    "backbone",
                    layer,
                    &fused,
                    &cos,
                    &sin,
                    Some((&mut fused_cache, position, false)),
                )
                .unwrap();
        }
        let mut generic = lm.device().copy(&x).unwrap();
        for layer in 0..BACKBONE_LAYERS {
            generic = lm
                .llama_layer_generic(
                    "backbone",
                    layer,
                    &generic,
                    &cos,
                    &sin,
                    Some((&mut generic_cache, position, false)),
                )
                .unwrap();
        }

        assert_eq!(
            lm.device().read(&fused).unwrap(),
            lm.device().read(&generic).unwrap(),
            "{tag}: fused decode differs from the generic path at position {position}"
        );
    }
    eprintln!("{tag}: {POSITIONS} CPU decode positions bit-identical");
}

#[test]
fn cpu_fused_decode_matches_generic_at_every_position() {
    run_case(
        r"D:\M5-TTS\weights\M5-TTS-50M-CustomVoice",
        "CustomVoice/f32",
    );
    run_case(
        r"D:\M5-TTS\weights\M5-TTS-50M-VoiceClone",
        "VoiceClone/bf16",
    );
}

/// Tiny deterministic LCG; high bits mapped to `[-1, 1]`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((self.0 >> 40) as f64 / (1u64 << 23) as f64) as f32) - 1.0
    }
}

/// `attention_decode_gqa` must match the original expand-then-attend composition
/// (`repeat_kv` + `attention_decode`) bit for bit, at every cache length.
#[test]
fn attention_decode_gqa_matches_expand_then_attend_bitwise() {
    let q_cols = HEADS * HEAD_DIM;
    let kv_cols = KV_HEADS * HEAD_DIM;
    let mut rng = Lcg(0x5eed_1234_5678_9abc);
    let mut q = vec![0.0f32; q_cols];
    for v in &mut q {
        *v = rng.next();
    }
    // A few special values so the test is not vacuous.
    q[0] = 0.0;
    q[1] = f32::from_bits(1); // smallest positive denormal
    q[2] = -f32::from_bits(1);
    q[3] = 1e30;
    q[4] = -1e30;

    let rows = 64;
    let mut k = vec![0.0f32; rows * kv_cols];
    let mut v = vec![0.0f32; rows * kv_cols];
    for i in 0..k.len() {
        k[i] = rng.next();
        v[i] = rng.next();
    }
    k[0] = 0.0;
    v[0] = 0.0;
    k[1] = f32::from_bits(1);
    v[1] = -f32::from_bits(1);
    k[2] = 1e30;
    v[2] = -1e30;

    for &len in &[1usize, 2, 3, 5, 17, 48, 64] {
        let mut k_expanded = vec![0.0f32; len * q_cols];
        let mut v_expanded = vec![0.0f32; len * q_cols];
        cpu_ops::repeat_kv(&k[..len * kv_cols], &mut k_expanded, len, KV_HEADS, HEADS, HEAD_DIM);
        cpu_ops::repeat_kv(&v[..len * kv_cols], &mut v_expanded, len, KV_HEADS, HEADS, HEAD_DIM);

        let mut expected = vec![0.0f32; q_cols];
        cpu_ops::attention_decode(
            &q,
            &k_expanded,
            &v_expanded,
            &mut expected,
            len,
            HEADS,
            HEAD_DIM,
        );
        let mut actual = vec![0.0f32; q_cols];
        cpu_ops::attention_decode_gqa(
            &q,
            &k,
            &v,
            &mut actual,
            len,
            HEADS,
            KV_HEADS,
            HEAD_DIM,
        );

        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "len {len}, output element {i}: gqa={a:?} ({}), expand={b:?} ({})",
                a.to_bits(),
                b.to_bits()
            );
        }
    }
}

#[test]
#[should_panic(expected = "attention_decode_gqa needs")]
fn attention_decode_gqa_rejects_len_beyond_cache() {
    let kv_cols = KV_HEADS * HEAD_DIM;
    let q = vec![0.0f32; HEADS * HEAD_DIM];
    let k = vec![0.0f32; 2 * kv_cols];
    let v = vec![0.0f32; 2 * kv_cols];
    let mut out = vec![0.0f32; HEADS * HEAD_DIM];
    cpu_ops::attention_decode_gqa(&q, &k, &v, &mut out, 3, HEADS, KV_HEADS, HEAD_DIM);
}
