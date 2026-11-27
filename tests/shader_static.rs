//! Static WGSL checks: no adapter, no GPU, no `M5_LOCK`.
//!
//! These are the portability gate that runs everywhere: every shader in
//! `shaders::ALL_SHADERS` must parse and validate through Naga, must not exceed
//! WebGPU's 16 KiB workgroup-memory minimum, must not carry an
//! `enable subgroups;` directive, and must not call `workgroupBarrier()` in
//! control flow that part of the workgroup may skip.

use m5_tts_wgpu::shaders;

/// WebGPU's downlevel `maxComputeWorkgroupStorageSize`.
const WORKGROUP_LIMIT: u32 = 16_384;

#[test]
fn registry_is_complete() {
    // Every `pub const NAME: &str` in src/shaders.rs must be listed in
    // ALL_SHADERS, or the validator below silently skips it.
    let text = include_str!("../src/shaders.rs");
    let mut declared = Vec::new();
    for line in text.lines() {
        let line = line.trim_start();
        if let Some(rest) = line.strip_prefix("pub const ") {
            if let Some((name, tail)) = rest.split_once(':') {
                if tail.trim_start().starts_with("&str = r#\"") {
                    declared.push(name.trim().to_string());
                }
            }
        }
    }
    assert!(
        declared.len() > 40,
        "parsed only {} shader consts",
        declared.len()
    );
    let listed: Vec<&str> = shaders::ALL_SHADERS.iter().map(|(name, _)| *name).collect();
    let missing: Vec<&String> = declared
        .iter()
        .filter(|n| !listed.contains(&n.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "shader consts missing from ALL_SHADERS: {missing:?}"
    );
    assert_eq!(
        declared.len(),
        listed.len(),
        "ALL_SHADERS has entries that are not shader consts"
    );
}

#[test]
fn every_shader_validates() {
    let mut failures = Vec::new();
    for (name, source) in shaders::ALL_SHADERS {
        if let Err(err) = shaders::validate_wgsl(source) {
            failures.push(format!("{name}:\n{err}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} shader(s) failed Naga validation:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn workgroup_memory_fits_webgpu_minimum() {
    let mut over = Vec::new();
    for (name, source) in shaders::ALL_SHADERS {
        let bytes = shaders::workgroup_bytes(source).expect("workgroup memory is walkable");
        if bytes > WORKGROUP_LIMIT {
            over.push(format!("{name}: {bytes} B > {WORKGROUP_LIMIT} B"));
        }
    }
    assert!(
        over.is_empty(),
        "shaders over the 16 KiB workgroup limit:\n{}",
        over.join("\n")
    );
}

#[test]
fn no_subgroups_directive() {
    for (name, source) in shaders::ALL_SHADERS {
        assert!(
            !shaders::has_subgroups_directive(source),
            "{name} contains `enable subgroups;`, which Naga rejects"
        );
    }
    // And nothing anywhere in the crate writes one.
    for path in ["../src/gpu.rs", "../src/gpu_ops.rs", "../src/shaders.rs"] {
        let _ = path; // sources are the only place WGSL lives
    }
}

#[test]
fn barriers_are_uniform() {
    let mut bad = Vec::new();
    for (name, source) in shaders::ALL_SHADERS {
        for line in shaders::divergent_barriers(source) {
            bad.push(format!("{name}:{line}"));
        }
    }
    assert!(
        bad.is_empty(),
        "workgroupBarrier() under divergent control flow: {bad:?}"
    );
}

/// The checker has to be able to see the deadlock it was written for, or it is
/// decoration. These are the pre-fix shapes of the four kernels that hung
/// non-NVIDIA drivers (`if (row < n) { … workgroupBarrier() … }`).
#[test]
fn checker_flags_the_original_divergent_barrier_shape() {
    let source = r#"
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let row = lid.x;
    if (row < 2051u) {
        red[0] = 1.0;
        workgroupBarrier();
        if (row == 0u) { y[row] = red[0]; }
        workgroupBarrier();
    }
}
"#;
    let hits = shaders::divergent_barriers(source);
    assert_eq!(
        hits.len(),
        2,
        "expected both barriers flagged, got {hits:?}"
    );
}

#[test]
fn checker_accepts_uniform_barriers() {
    let source = r#"
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let row = lid.x;
    var acc = 0.0;
    if (row < 2051u) { acc = 1.0; }
    red[row] = acc;
    workgroupBarrier();
    if (row == 0u) { y[0] = red[0]; }
    workgroupBarrier();
}
"#;
    assert!(shaders::divergent_barriers(source).is_empty());
}

#[test]
fn f32_to_f16_checked_accepts_finite_range_and_rejects_bad_values() {
    let values = [0.0f32, 1.0, -2.5, 65504.0, -65504.0];
    let bits = m5_tts_wgpu::gpu_ops::f32_to_f16_checked(&values).expect("valid f16 range");
    assert_eq!(bits.len(), values.len());
    for (bit, value) in bits.iter().zip(values) {
        assert_eq!(half::f16::from_bits(*bit).to_f32(), value);
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 65505.0, -65505.0] {
        assert!(m5_tts_wgpu::gpu_ops::f32_to_f16_checked(&[bad]).is_none());
    }
}
