//! Nothing else may touch the card while one GPU test runs: this machine has a
//! single P104-100, and two adapter users at once lose the device.
//! Every GPU test in this file takes this lock first.
static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|poison| poison.into_inner())
}

fn skip(reason: &str) {
    eprintln!("SKIP: {reason}");
}

/// Open the best adapter, or `None` when this machine has none (a CPU-only CI
/// box should report the skip instead of failing).
fn open_gpu() -> Option<m5_tts_wgpu::gpu::Gpu> {
    match m5_tts_wgpu::gpu::Gpu::new(None) {
        Ok(gpu) => Some(gpu),
        Err(err) => {
            skip(&format!("no usable wgpu adapter: {err:#}"));
            None
        }
    }
}

#[test]
fn adapter_capabilities_are_reportable() {
    let _guard = lock();
    let caps = match m5_tts_wgpu::gpu::list_adapters() {
        Ok(adapters) => adapters,
        Err(err) => {
            skip(&format!("no wgpu adapters: {err:#}"));
            return;
        }
    };
    if caps.is_empty() {
        skip("no wgpu adapters available");
        return;
    }
    for caps in &caps {
        // The fields kernels select on have to be plausible, not just present.
        if caps.has_subgroup {
            assert!(caps.subgroup_max >= 1, "{}: subgroup max {}", caps.name, caps.subgroup_max);
            assert!(caps.subgroup_min >= 1);
        }
        assert!(caps.subgroup_min <= caps.subgroup_max);
        assert_eq!(caps.subgroup_tier == m5_tts_wgpu::gpu::SubgroupTier::None,
                   !caps.has_subgroup);
        assert!(caps.max_compute_workgroup_storage_size >= 16_384,
                "{}: adapters must offer at least the WebGPU minimum", caps.name);
        assert!(caps.effective_max_binding > 0);
        assert!(caps.max_compute_workgroups_per_dimension >= 65_535);
        println!("{}", caps.summary());
    }
}

#[test]
fn gpu_operators_match_the_cpu_twin() {
    let _guard = lock();
    let Some(gpu) = open_gpu() else { return };
    let report = m5_tts_wgpu::gpu_ops::self_check(&gpu);
    assert_eq!(report.failures, 0, "GPU/C PU operator mismatches:\n{}",
               report.failed.join("\n"));
    assert!(report.passed > 30, "only {} checks ran", report.passed);
}

#[test]
fn pipeline_cache_survives_a_second_device() {
    let _guard = lock();
    let Some(first) = open_gpu() else { return };
    let path = first.pipeline_cache_path().map(|p| p.to_path_buf());
    let Some(path) = path else {
        skip("this adapter has no Features::PIPELINE_CACHE");
        return;
    };
    // Force one pipeline, persist, and check the file is a real cache blob.
    let _ = first.pipeline("cache-test", m5_tts_wgpu::shaders::ADD_F32, "main");
    first.save_pipeline_cache();
    drop(first);
    let Ok(bytes) = std::fs::read(&path) else {
        skip("adapter driver returned no serialisable pipeline cache blob");
        return;
    };
    assert!(bytes.len() > 8, "pipeline cache file is {} bytes", bytes.len());
    // A second device must load it without erroring.
    let second = open_gpu().expect("adapter still present");
    assert!(second.pipeline_cache_path().is_some());
}

#[test]
fn an_unknown_adapter_error_lists_what_exists() {
    let _guard = lock();
    let Ok(caps) = m5_tts_wgpu::gpu::list_adapters() else {
        skip("this machine has no adapters to reject against");
        return;
    };
    if caps.is_empty() {
        skip("this machine has no adapters to reject against");
        return;
    }
    let spec = "definitely-not-an-adapter";
    let error = match m5_tts_wgpu::gpu::Gpu::new(Some(spec)) {
        Ok(_) => panic!("unknown adapter spec unexpectedly succeeded"),
        Err(error) => format!("{error:#}"),
    };
    assert!(error.contains(spec), "{error}");
    assert!(error.contains("available adapters"), "{error}");
    assert!(error.contains("#0"), "{error}");
}
