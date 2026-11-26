//! `m5-tts-gpu-check` — hardware self-check for the wgpu backend.
//!
//! Three groups, all of which have to pass:
//!
//! 1. **Adapter capabilities** — printed so a bug report carries the hardware
//!    contract with it (subgroup width class, f16, workgroup storage, the
//!    effective storage-binding limit, pipeline-cache state).
//! 2. **Static WGSL checks** — every shader in [`m5_tts_wgpu::shaders::ALL_SHADERS`]
//!    is parsed and validated by Naga with `SUBGROUP | SHADER_FLOAT16`
//!    capabilities enabled, its `var<workgroup>` bytes are summed and compared
//!    against WebGPU's 16 KiB downlevel minimum, `enable subgroups;` must appear
//!    nowhere, and no `workgroupBarrier()` may sit under divergent control flow.
//! 3. **GPU-vs-CPU operator accuracy** — every core kernel against its CPU twin
//!    (or an f64 reference) at `max |err| / max(1, |ref|) < 1e-4`, plus the
//!    sampler compared token-exactly.
//!
//! Exits non-zero on any failure. Only one GPU process at a time, please: the
//! whole point of `GPU_LOCK` in the test suite is that this machine has one card.

use m5_tts_wgpu::gpu::{self, Gpu};
use m5_tts_wgpu::shaders;

/// WebGPU's downlevel `maxComputeWorkgroupStorageSize`.
const WORKGROUP_LIMIT: u32 = 16_384;

fn main() {
    let mut failures = 0usize;

    // ---- 1. capabilities -------------------------------------------------
    println!("== adapter capabilities ==");
    let adapters = match gpu::list_adapters() {
        Ok(adapters) => adapters,
        Err(err) => {
            println!("FAIL  no wgpu adapter: {err:#}");
            std::process::exit(1);
        }
    };
    for (index, caps) in adapters.iter().enumerate() {
        println!("  #{index} {}", caps.summary());
        println!("      vendor 0x{:04x} device 0x{:04x} driver {} / {}",
                 caps.vendor, caps.device, caps.driver, caps.driver_info);
    }

    // ---- 2. static shader checks ----------------------------------------
    println!("\n== static WGSL checks ({} shaders) ==", shaders::ALL_SHADERS.len());
    for (name, source) in shaders::ALL_SHADERS {
        let mut problems: Vec<String> = Vec::new();
        if let Err(err) = shaders::validate_wgsl(source) {
            problems.push(format!("naga: {}", err.lines().next().unwrap_or("").trim()));
        }
        match shaders::workgroup_bytes(source) {
            Ok(bytes) if bytes > WORKGROUP_LIMIT =>
                problems.push(format!("var<workgroup> {bytes} B > {WORKGROUP_LIMIT} B")),
            Ok(_) => {}
            Err(err) => problems.push(format!("workgroup memory: {err}")),
        }
        if shaders::has_subgroups_directive(source) {
            problems.push("contains `enable subgroups;` (Naga rejects it)".to_string());
        }
        let divergent = shaders::divergent_barriers(source);
        if !divergent.is_empty() {
            problems.push(format!("workgroupBarrier() under divergent control flow at line(s) {divergent:?}"));
        }
        if problems.is_empty() {
            let bytes = shaders::workgroup_bytes(source).unwrap_or(0);
            println!("PASS  {name}  (workgroup memory {bytes} B)");
        } else {
            failures += 1;
            println!("FAIL  {name}");
            for problem in problems {
                println!("        {problem}");
            }
        }
    }
    if shaders::ALL_SHADERS.iter().any(|(_, source)| shaders::has_subgroups_directive(source)) {
        failures += 1;
    }

    // ---- 3. operator accuracy -------------------------------------------
    println!("\n== GPU vs CPU operator accuracy ==");
    let gpu = match Gpu::new(None) {
        Ok(gpu) => gpu,
        Err(err) => {
            println!("FAIL  cannot open the best adapter: {err:#}");
            std::process::exit(1);
        }
    };
    println!("  device: {} | pipeline cache: {}",
             gpu.describe(),
             gpu.pipeline_cache_path().map(|p| p.display().to_string())
                 .unwrap_or_else(|| "disabled".into()));
    let report = m5_tts_wgpu::gpu_ops::self_check(&gpu);
    failures += report.failures;
    println!("\n  {} checks passed, {} failed", report.passed, report.failures);

    if failures == 0 {
        println!("\nALL PASS — {} shaders validated, {} operator checks green",
                 shaders::ALL_SHADERS.len(), report.passed);
    } else {
        println!("\n{failures} FAILURE(S)");
        std::process::exit(1);
    }
}
