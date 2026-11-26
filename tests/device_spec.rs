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
        assert_eq!(request.name.as_deref(), Some(spec), "{spec} becomes a name filter");
    }
}

#[test]
fn api_spellings_select_that_api() {
    assert_eq!(gpu::parse_adapter_spec("vulkan").unwrap().api, Some(wgpu::Backend::Vulkan));
    let request = gpu::parse_adapter_spec("vulkan:1").unwrap();
    assert_eq!(request.api, Some(wgpu::Backend::Vulkan));
    assert_eq!(request.api_index, 1);
    assert_eq!(gpu::parse_adapter_spec("Metal:0").unwrap().api, Some(wgpu::Backend::Metal));
    assert_eq!(gpu::parse_adapter_spec("GL").unwrap().api, Some(wgpu::Backend::Gl));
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
    assert!(gpu::device_type_rank(DeviceType::DiscreteGpu)
            < gpu::device_type_rank(DeviceType::IntegratedGpu));
    assert!(gpu::device_type_rank(DeviceType::IntegratedGpu)
            < gpu::device_type_rank(DeviceType::VirtualGpu));
    assert!(gpu::device_type_rank(DeviceType::VirtualGpu)
            < gpu::device_type_rank(DeviceType::Cpu));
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
