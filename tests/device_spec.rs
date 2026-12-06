//! `--device` parsing and adapter ordering. Pure logic: no GPU is opened here,
//! so these run everywhere.

use m5_tts_wgpu::gpu::{self, AdapterRequest, SubgroupTier};

#[test]
fn classic_spellings_are_unchanged() {
    // `gpu` and `cuda` mean "the best adapter", exactly as before.
    for spec in ["gpu", "cuda", "GPU", "Cuda"] {
        let request = gpu::parse_adapter_spec(spec).unwrap();
        assert_eq!(request, AdapterRequest::default(), "{spec}");
    }
    // `cpu` and `auto` are handled before adapter parsing (Device::open), but
    // they must not be mistaken for adapter *names* by the parser either.
    for spec in ["cpu", "auto"] {
        let request = gpu::parse_adapter_spec(spec).unwrap();
        assert_eq!(
            request.name.as_deref(),
            Some(spec),
            "{spec} becomes a name filter"
        );
    }
}

#[test]
fn api_spellings_select_that_api() {
    assert_eq!(
        gpu::parse_adapter_spec("vulkan").unwrap().api,
        Some(wgpu::Backend::Vulkan)
    );
    let request = gpu::parse_adapter_spec("vulkan:1").unwrap();
    assert_eq!(request.api, Some(wgpu::Backend::Vulkan));
    assert_eq!(request.api_index, 1);
    assert_eq!(
        gpu::parse_adapter_spec("Metal:0").unwrap().api,
        Some(wgpu::Backend::Metal)
    );
    assert_eq!(
        gpu::parse_adapter_spec("GL").unwrap().api,
        Some(wgpu::Backend::Gl)
    );
    assert_eq!(gpu::parse_adapter_spec("gl:2").unwrap().api_index, 2);
}

#[test]
fn index_and_name_spellings() {
    let request = gpu::parse_adapter_spec("#2").unwrap();
    assert_eq!(request.global_index, Some(2));
    assert_eq!(request.name, None);
    let request = gpu::parse_adapter_spec("NVIDIA P104").unwrap();
    assert_eq!(request.name.as_deref(), Some("nvidia p104"));
    assert_eq!(request.global_index, None);
    assert_eq!(request.api, None);
}

#[test]
fn bad_spellings_are_errors() {
    assert!(gpu::parse_adapter_spec("").is_err());
    assert!(gpu::parse_adapter_spec("#x").is_err());
    assert!(gpu::parse_adapter_spec("vulkan:two").is_err());
}

#[test]
fn api_order_puts_the_platform_api_first() {
    let mac = cfg!(target_os = "macos") || cfg!(target_os = "ios");
    let vulkan = gpu::api_rank(wgpu::Backend::Vulkan);
    let metal = gpu::api_rank(wgpu::Backend::Metal);
    let gl = gpu::api_rank(wgpu::Backend::Gl);
    if mac {
        assert!(metal < vulkan, "macOS must prefer Metal");
    } else {
        assert!(vulkan < metal, "Windows/Linux must prefer Vulkan");
    }
    assert!(vulkan < gl && metal < gl);
    // DX12 is not requested at all (Cargo.toml drops the feature on purpose).
    assert!(gpu::api_rank(wgpu::Backend::Dx12) > gl);
}

#[test]
fn device_type_order_prefers_discrete() {
    use wgpu::DeviceType;
    assert!(
        gpu::device_type_rank(DeviceType::DiscreteGpu)
            < gpu::device_type_rank(DeviceType::IntegratedGpu)
    );
    assert!(
        gpu::device_type_rank(DeviceType::IntegratedGpu)
            < gpu::device_type_rank(DeviceType::VirtualGpu)
    );
    assert!(gpu::device_type_rank(DeviceType::VirtualGpu) < gpu::device_type_rank(DeviceType::Cpu));
}

#[test]
fn subgroup_tiers_cover_the_known_widths() {
    assert_eq!(SubgroupTier::of(32, 32, true), SubgroupTier::Warp32);
    assert_eq!(SubgroupTier::of(64, 64, true), SubgroupTier::Wave64);
    assert_eq!(SubgroupTier::of(8, 32, true), SubgroupTier::Generic);
    assert_eq!(SubgroupTier::of(4, 128, true), SubgroupTier::Generic);
    // No SUBGROUP feature means no tier, whatever the widths say.
    assert_eq!(SubgroupTier::of(32, 32, false), SubgroupTier::None);
    assert_eq!(SubgroupTier::of(0, 0, true), SubgroupTier::None);
}

#[test]
fn device_open_accepts_the_classic_specs() {
    // `cpu` must build without touching wgpu at all.
    let cpu = m5_tts_wgpu::Device::open("cpu").unwrap();
    assert!(!cpu.is_gpu());
    // `auto` on a machine with no card still works (it falls back and says so).
    let auto = m5_tts_wgpu::Device::open("auto").unwrap();
    let _ = auto.describe();
}

// ---------------------------------------------------------------------------
// Backend probing plan
//
// Which backends get a `wgpu::Instance` is pure policy, and the policy is what
// keeps an unused OpenGL instance (and its vendor ICD) from being loaded and
// pinned for the life of the process. No GPU is touched below.
// ---------------------------------------------------------------------------

/// The plan as `[backends per tier]`, for readable assertions.
fn tiers(plan: &[gpu::BackendTier]) -> Vec<Vec<wgpu::Backend>> {
    plan.iter().map(|tier| tier.backends.clone()).collect()
}

#[test]
fn explicit_api_plans_init_that_backend_alone() {
    for (spec, api) in [
        ("vulkan", wgpu::Backend::Vulkan),
        ("vulkan:1", wgpu::Backend::Vulkan),
        ("metal", wgpu::Backend::Metal),
        ("Metal:0", wgpu::Backend::Metal),
        ("gl", wgpu::Backend::Gl),
        ("gl:2", wgpu::Backend::Gl),
    ] {
        let request = gpu::parse_adapter_spec(spec).unwrap();
        let plan = gpu::backend_plan(Some(&request));
        assert_eq!(tiers(&plan), vec![vec![api]], "{spec}: {plan:?}");
    }
}

#[test]
fn unpinned_plans_put_the_native_tier_before_gl() {
    let default = gpu::backend_plan(None);
    assert_eq!(
        tiers(&default),
        vec![gpu::primary_backends(), vec![wgpu::Backend::Gl]],
        "auto / gpu / cuda / #N / name must try native backends first, GL last"
    );
    // Every unpinned spelling resolves to the same plan: only `api` is pinned.
    for spec in ["gpu", "cuda", "#2", "NVIDIA P104"] {
        let request = gpu::parse_adapter_spec(spec).unwrap();
        assert_eq!(gpu::backend_plan(Some(&request)), default, "{spec}");
    }
    assert_eq!(gpu::backend_plan(Some(&AdapterRequest::default())), default);
}

#[test]
fn native_tier_is_os_ordered_and_excludes_gl() {
    let mac = cfg!(target_os = "macos") || cfg!(target_os = "ios");
    let expected = if mac {
        vec![wgpu::Backend::Metal, wgpu::Backend::Vulkan]
    } else {
        vec![wgpu::Backend::Vulkan, wgpu::Backend::Metal]
    };
    assert_eq!(gpu::primary_backends(), expected);
    assert!(!gpu::primary_backends().contains(&wgpu::Backend::Gl));
    // Tier order has to agree with the `--device` ranking, or the adapter `auto`
    // picks would not be `#0`.
    let ranks: Vec<u8> = gpu::primary_backends()
        .iter()
        .map(|backend| gpu::api_rank(*backend))
        .collect();
    assert!(ranks.windows(2).all(|pair| pair[0] <= pair[1]), "{ranks:?}");
    assert!(gpu::api_rank(gpu::primary_backends()[0]) < gpu::api_rank(wgpu::Backend::Gl));
}

#[test]
fn gl_is_a_lower_tier_than_every_native_backend() {
    assert_eq!(gpu::fallback_backends(), vec![wgpu::Backend::Gl]);
    let plan = gpu::backend_plan(None);
    assert_eq!(plan.len(), 2, "native tier + fallback tier: {plan:?}");
    assert_eq!(plan[1].backends, vec![wgpu::Backend::Gl]);
    // GL is not a member of the tier probed first, so a native adapter always
    // wins: the fallback tier is only reached when the native tier is empty.
    assert!(plan[0]
        .backends
        .iter()
        .all(|backend| *backend != wgpu::Backend::Gl));
}

#[test]
fn no_backend_is_probed_twice() {
    let explicit_gl = gpu::parse_adapter_spec("gl").unwrap();
    for plan in [
        gpu::backend_plan(None),
        gpu::backend_plan(Some(&AdapterRequest::default())),
        gpu::backend_plan(Some(&explicit_gl)),
    ] {
        let mut seen: Vec<wgpu::Backend> = Vec::new();
        for tier in &plan {
            assert!(!tier.backends.is_empty(), "empty tier probes nothing");
            for backend in &tier.backends {
                assert!(!seen.contains(backend), "{backend:?} probed twice");
                seen.push(*backend);
            }
        }
    }
}
