//! wgpu device setup with deferred submission.
//!
//! One dispatch = one encoder + one submit is what kills per-frame decode on
//! WDDM: a single frame is hundreds of small dispatches. Recording into a batch
//! and submitting at readback (or at a size cap) is the discipline the other
//! ports converged on.

use anyhow::{bail, Context, Result};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
use wgpu::util::DeviceExt;
use wgpu::{BindGroupEntry, Buffer, BufferUsages, Device, Queue};

/// The wgpu buffer handle, re-exported for the model crates.
pub use wgpu::Buffer as WgpuBuffer;

// ---------------------------------------------------------------------------
// Adapter capability reporting
// ---------------------------------------------------------------------------

/// Subgroup width class of an adapter.
///
/// The width is never assumed: a kernel that hard-codes 32 is wrong on AMD GCN
/// (64), Intel Xe (8/16) and Apple (32 but a different feature set), so the
/// device reports which class it is in and kernels pick a variant from that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubgroupTier {
    /// Fixed 32-lane subgroups (NVIDIA, AMD RDNA, Apple, Intel Arc).
    Warp32,
    /// Fixed 64-lane subgroups (AMD GCN/Vega).
    Wave64,
    /// A range the kernel cannot pin down; shared-memory reductions only.
    Generic,
    /// No subgroup operations at all.
    None,
}

impl SubgroupTier {
    pub fn of(min: u32, max: u32, has_subgroup: bool) -> Self {
        if !has_subgroup || max == 0 {
            return SubgroupTier::None;
        }
        match (min, max) {
            (32, 32) => SubgroupTier::Warp32,
            (64, 64) => SubgroupTier::Wave64,
            _ => SubgroupTier::Generic,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SubgroupTier::Warp32 => "warp32",
            SubgroupTier::Wave64 => "wave64",
            SubgroupTier::Generic => "generic",
            SubgroupTier::None => "none",
        }
    }
}

/// Everything the kernels may need to know about the adapter they run on.
///
/// Filled in once at device creation. Stage 2/3 choose kernels from these fields
/// (`subgroup_tier`, `has_f16`), and `gpu_check` prints them so a bug report
/// carries the hardware contract with it.
#[derive(Clone, Debug)]
pub struct DeviceCaps {
    pub name: String,
    pub backend: &'static str,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub driver_info: String,
    /// `AdapterInfo::subgroup_min_size` (wgpu 30 puts these on `AdapterInfo`,
    /// not on `Limits`).
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    pub subgroup_tier: SubgroupTier,
    pub has_subgroup: bool,
    pub has_f16: bool,
    pub has_pipeline_cache: bool,
    pub max_compute_workgroup_storage_size: u32,
    /// `min(max_storage_buffer_binding_size, max_buffer_size)` (u64 in wgpu 30).
    pub effective_max_binding: u64,
    pub max_compute_workgroups_per_dimension: u32,
}

impl DeviceCaps {
    pub fn summary(&self) -> String {
        format!(
            "{} ({}, {}) | subgroup {}..{} {} | f16 {} | pipeline_cache {} | wg storage {} B | max binding {:.0} MiB | {} workgroups/dim",
            self.name, self.backend, self.device_type,
            self.subgroup_min, self.subgroup_max, self.subgroup_tier.label(),
            self.has_f16, self.has_pipeline_cache,
            self.max_compute_workgroup_storage_size,
            self.effective_max_binding as f64 / (1024.0 * 1024.0),
            self.max_compute_workgroups_per_dimension,
        )
    }
}

fn device_type_label(kind: wgpu::DeviceType) -> &'static str {
    match kind {
        wgpu::DeviceType::DiscreteGpu => "discrete",
        wgpu::DeviceType::IntegratedGpu => "integrated",
        wgpu::DeviceType::VirtualGpu => "virtual",
        wgpu::DeviceType::Cpu => "cpu",
        wgpu::DeviceType::Other => "other",
    }
}

/// Which adapter to take, decoded from `--device`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AdapterRequest {
    /// Restrict to one graphics API. `None` is unpinned: the OS's native
    /// compute backends are probed first and `Gl` only if they expose no adapter
    /// at all (see [`backend_plan`]).
    pub api: Option<wgpu::Backend>,
    /// Index within the API's own adapter list.
    pub api_index: usize,
    /// Position in the global, ranked adapter list (`#2`).
    pub global_index: Option<usize>,
    /// Case-insensitive substring of the adapter name.
    pub name: Option<String>,
}

/// Parse a `--device` spelling that names an adapter.
///
/// `gpu` and `cuda` mean "the best adapter"; `vulkan`, `vulkan:1`, `metal`,
/// `gl:0`, `#2` and a plain name substring all narrow it down. Pure function so
/// the parser can be unit-tested without a GPU.
pub fn parse_adapter_spec(spec: &str) -> Result<AdapterRequest> {
    let lower = spec.trim().to_lowercase();
    if lower.is_empty() {
        bail!("--device needs a value: auto, cpu, gpu, vulkan[:N], metal[:N], gl[:N], #N or an adapter name substring");
    }
    if let Some(rest) = lower.strip_prefix('#') {
        let index: usize = rest
            .parse()
            .map_err(|_| anyhow::anyhow!("#N takes an adapter index, got {spec:?}"))?;
        return Ok(AdapterRequest {
            global_index: Some(index),
            ..Default::default()
        });
    }
    let (api_part, index_part) = match lower.split_once(':') {
        Some((api, index)) => (api, Some(index)),
        None => (lower.as_str(), None),
    };
    let api = match api_part {
        "gpu" | "cuda" => None,
        "vulkan" => Some(wgpu::Backend::Vulkan),
        "metal" => Some(wgpu::Backend::Metal),
        "gl" | "gles" | "opengl" => Some(wgpu::Backend::Gl),
        // Not an API name: treat the whole spec as a name substring.
        _ => {
            return Ok(AdapterRequest {
                name: Some(lower),
                ..Default::default()
            });
        }
    };
    let api_index = match index_part {
        None => 0,
        Some(text) => text
            .parse()
            .map_err(|_| anyhow::anyhow!("{api_part}:N takes an adapter index, got {spec:?}"))?,
    };
    Ok(AdapterRequest {
        api,
        api_index,
        global_index: None,
        // `gpu`, `cuda`, `vulkan`, `vulkan:0`, `metal`, `gl` all mean "that
        // API's adapter N"; only a non-API word becomes a name filter.
        name: None,
    })
}

/// Order graphics APIs for this OS: Metal first on macOS, Vulkan first
/// everywhere else. DX12 stays disabled in `Cargo.toml` on purpose.
pub fn api_rank(backend: wgpu::Backend) -> u8 {
    let mac = cfg!(target_os = "macos") || cfg!(target_os = "ios");
    match backend {
        wgpu::Backend::Vulkan => {
            if mac {
                1
            } else {
                0
            }
        }
        wgpu::Backend::Metal => {
            if mac {
                0
            } else {
                1
            }
        }
        wgpu::Backend::Gl => 2,
        _ => 3,
    }
}

/// The native compute backends of this OS, best first.
///
/// `Gl` is deliberately absent. On Windows the GL backend is WGL: creating its
/// `Instance` starts a hidden-window helper thread and loads `opengl32.dll` plus
/// the vendor's *OpenGL* ICD (Intel's `igxelpgicd64.dll`, for example) even when
/// nothing ever drives it. That load must not happen in a Vulkan run at all - an
/// unused GL instance outlives the probe (the device keeps the whole
/// `wgpu_core::Global`, and with it every initialized backend, alive for the
/// process), and that OpenGL ICD then faults while unloading itself inside
/// `LdrShutdownProcess`. GL is still offered, one tier down.
pub fn primary_backends() -> Vec<wgpu::Backend> {
    let mac = cfg!(target_os = "macos") || cfg!(target_os = "ios");
    if mac {
        // Metal is the OS compute API there; Vulkan needs a portability layer.
        vec![wgpu::Backend::Metal, wgpu::Backend::Vulkan]
    } else {
        vec![wgpu::Backend::Vulkan, wgpu::Backend::Metal]
    }
}

/// The last-resort backend tier, probed only when the native tier found nothing.
pub fn fallback_backends() -> Vec<wgpu::Backend> {
    vec![wgpu::Backend::Gl]
}

/// One probing tier: the backends to try, in this order, each in its own
/// single-backend `wgpu::Instance`. A tier is only reached when *every* backend
/// of the tier above it exposed zero adapters.
#[derive(Debug, PartialEq, Eq)]
pub struct BackendTier {
    pub backends: Vec<wgpu::Backend>,
}

/// Which backends to initialize for `request`, best tier first.
///
/// An explicit `vulkan` / `metal` / `gl` pins the plan to that one backend and
/// nothing else is ever initialized. Everything else (`auto`, `gpu`, `cuda`, a
/// name substring, `#N`) is unpinned: the OS's native compute backends first,
/// `Gl` only if those expose no adapter at all. Pure, so the tiering is testable
/// without a GPU.
pub fn backend_plan(request: Option<&AdapterRequest>) -> Vec<BackendTier> {
    match request.and_then(|request| request.api) {
        Some(api) => vec![BackendTier {
            backends: vec![api],
        }],
        None => vec![
            BackendTier {
                backends: primary_backends(),
            },
            BackendTier {
                backends: fallback_backends(),
            },
        ],
    }
}

/// Human-readable plan, e.g. `vulkan/metal, then gl`.
fn plan_label(plan: &[BackendTier]) -> String {
    plan.iter()
        .map(|tier| {
            tier.backends
                .iter()
                .map(|backend| backend_name(*backend))
                .collect::<Vec<_>>()
                .join("/")
        })
        .collect::<Vec<_>>()
        .join(", then ")
}

/// Discrete before integrated before virtual before CPU: the LM decode is
/// latency bound and the codec is ~300 GFLOP, so the fastest device wins over
/// the first one enumerated.
pub fn device_type_rank(kind: wgpu::DeviceType) -> u8 {
    match kind {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        wgpu::DeviceType::Other => 4,
    }
}

/// Enumerate one backend's adapters, in an `Instance` that initializes that
/// backend and no other.
///
/// The instance is returned with its adapters because it has to outlive them
/// (`Adapter` needs the driver context it was enumerated from). Handing it back
/// instead of keeping it in a long-lived struct is what lets a losing backend be
/// torn down before the next one is initialized.
fn probe_backend(backend: wgpu::Backend) -> (wgpu::Instance, Vec<wgpu::Adapter>) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from(backend);
    let backends = desc.backends;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    (instance, adapters)
}

/// Walk the plan and return the first backend that exposes an adapter.
///
/// Tiers are all-or-nothing: the fallback tier is only initialized when the
/// native tier reported no adapter at all. That is what keeps a `#N` index out
/// of range, or a name substring that matches nothing, from silently taking the
/// process through the GL backend - such a miss is reported against the native
/// adapter list instead.
fn probe_plan(plan: &[BackendTier]) -> Option<(wgpu::Instance, Vec<wgpu::Adapter>)> {
    for tier in plan {
        for &backend in &tier.backends {
            let (instance, adapters) = probe_backend(backend);
            if !adapters.is_empty() {
                return Some((instance, adapters));
            }
            // Nothing here: drop the instance (and its backend's driver state)
            // before the next backend is initialized.
            drop(instance);
        }
    }
    None
}

/// No adapter was enumerated for any backend in the plan.
fn no_probed_adapter(spec: &str, plan: &[BackendTier]) -> anyhow::Error {
    anyhow::anyhow!(
        "no wgpu adapter found for --device {spec:?} (probed {}); \
         use auto, cpu, gpu, vulkan[:N], metal[:N], gl[:N], #N or a name substring",
        plan_label(plan)
    )
}

/// Ranked adapter list: `(rank, adapter)`, best first.
fn ranked_adapters(mut adapters: Vec<wgpu::Adapter>) -> Vec<wgpu::Adapter> {
    adapters.sort_by_key(|adapter| {
        let info = adapter.get_info();
        (api_rank(info.backend), device_type_rank(info.device_type))
    });
    adapters
}

/// Adapter list in the order `#N` and `<api>:N` index them, for error messages.
fn adapter_catalogue(adapters: &[wgpu::Adapter]) -> String {
    let mut out = String::new();
    for (index, adapter) in adapters.iter().enumerate() {
        let info = adapter.get_info();
        out.push_str(&format!(
            "\n  #{index} {} ({}, {})",
            info.name,
            backend_name(info.backend),
            device_type_label(info.device_type),
        ));
    }
    out
}

fn no_such_adapter(spec: &str, adapters: &[wgpu::Adapter]) -> anyhow::Error {
    anyhow::anyhow!(
        "no adapter matches --device {spec:?}; available adapters:{}\n\
         use auto, cpu, gpu, vulkan[:N], metal[:N], gl[:N], #N or a name substring",
        adapter_catalogue(adapters)
    )
}

/// Resolve an [`AdapterRequest`] against the ranked adapter list.
fn pick_adapter<'a>(
    adapters: &'a [wgpu::Adapter],
    request: &AdapterRequest,
    spec: &str,
) -> Result<&'a wgpu::Adapter> {
    if let Some(index) = request.global_index {
        return adapters
            .get(index)
            .ok_or_else(|| no_such_adapter(spec, adapters));
    }
    if let Some(name) = &request.name {
        let needle = name.to_lowercase();
        return adapters
            .iter()
            .find(|adapter| adapter.get_info().name.to_lowercase().contains(&needle))
            .ok_or_else(|| no_such_adapter(spec, adapters));
    }
    let of_api: Vec<&wgpu::Adapter> = adapters
        .iter()
        .filter(|adapter| {
            request
                .api
                .is_none_or(|api| adapter.get_info().backend == api)
        })
        .collect();
    of_api
        .get(request.api_index)
        .copied()
        .ok_or_else(|| no_such_adapter(spec, adapters))
}

/// Per-user cache directory for `.pipeline_cache` files.
///
/// `M5_PIPELINE_CACHE_DIR` overrides it; otherwise the platform's cache root
/// (`LOCALAPPDATA`, `$XDG_CACHE_HOME`, `~/.cache`, `~/Library/Caches`) plus
/// `m5-tts` is used. `None` when no root is discoverable.
fn pipeline_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("M5_PIPELINE_CACHE_DIR") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join("Library").join("Caches"))
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
    };
    base.map(|dir| dir.join("m5-tts"))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    hash
}

/// Open (or create) the driver pipeline cache for this adapter.
///
/// The file name carries backend + vendor + device + driver + a fingerprint of
/// every shader source, so data from a different driver or an older shader set
/// is never even read - `fallback: true` covers the remaining case of a file the
/// driver itself rejects. `M5_NO_PIPELINE_CACHE=1` disables it.
fn open_pipeline_cache(
    device: &Device,
    caps: &DeviceCaps,
) -> (Option<wgpu::PipelineCache>, Option<PathBuf>) {
    if !caps.has_pipeline_cache {
        return (None, None);
    }
    if let Some(value) = std::env::var_os("M5_NO_PIPELINE_CACHE") {
        if !value.is_empty() && value != "0" {
            return (None, None);
        }
    }
    let Some(dir) = pipeline_cache_dir() else {
        return (None, None);
    };
    let driver_key = fnv1a(format!("{}|{}", caps.driver, caps.driver_info).as_bytes());
    let name = format!(
        "m5-tts-{}-{}-{}-{driver_key:016x}-{:016x}.cache",
        caps.backend,
        caps.vendor,
        caps.device,
        crate::shaders::source_fingerprint(),
    );
    let path = dir.join(name);
    // Unreadable / truncated / foreign data is simply not used.
    let data = std::fs::read(&path).ok();
    let cache = unsafe {
        device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
            label: Some("m5-tts"),
            data: data.as_deref(),
            fallback: true,
        })
    };
    (Some(cache), Some(path))
}

/// Every adapter on this machine, in the order `#N` index them.
///
/// Probed exactly like [`Gpu::new`] opens one: native compute backends first,
/// `Gl` only when they expose nothing at all.
pub fn list_adapters() -> Result<Vec<DeviceCaps>> {
    let plan = backend_plan(None);
    let Some((_probe, adapters)) = probe_plan(&plan) else {
        return Err(no_probed_adapter("auto", &plan));
    };
    let adapters = ranked_adapters(adapters);
    Ok(adapters
        .iter()
        .map(|adapter| caps_of(&adapter.get_info(), adapter.features(), &adapter.limits()))
        .collect())
}

/// The real width of one subgroup, measured by a 32-lane dispatch that writes
/// `@builtin(subgroup_size)`.
///
/// wgpu-hal hard-codes Metal's advertised range to `4..64` ("typical values",
/// not a query), so [`SubgroupTier::of`] cannot pin the class down and the
/// engine falls back to the portable shared-memory kernels. The NVIDIA
/// reference this port was tuned on runs the warp32 kernels, so measuring the
/// width is what keeps Apple silicon on the same path. A build/validation
/// failure returns `None` and the tier stays whatever the range said.
fn measure_subgroup_size(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<u32> {
    const PROBE: &str = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(32)
fn main(@builtin(subgroup_size) size: u32) {
    out[0] = size;
}
"#;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("subgroup-size-probe"),
        source: wgpu::ShaderSource::Wgsl(PROBE.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("subgroup-size-probe"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("subgroup-size-probe"),
        layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subgroup-size-probe"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        })),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let storage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subgroup-size-probe"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("subgroup-size-probe-read"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("subgroup-size-probe"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: storage.as_entire_binding(),
        }],
    });
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&storage, 0, &readback, 0, 4);
    queue.submit([encoder.finish()]);
    let built = pollster::block_on(scope.pop()).is_none();
    if !built
        || device
            .poll(wgpu::PollType::wait_indefinitely())
            .is_err()
    {
        return None;
    }
    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().ok()?.ok()?;
    let value = {
        let view = slice.get_mapped_range().ok()?;
        u32::from_le_bytes([view[0], view[1], view[2], view[3]])
    };
    readback.unmap();
    Some(value)
}

fn caps_of(
    info: &wgpu::AdapterInfo,
    features: wgpu::Features,
    limits: &wgpu::Limits,
) -> DeviceCaps {
    let has_subgroup = features.contains(wgpu::Features::SUBGROUP);
    DeviceCaps {
        name: info.name.clone(),
        backend: backend_name(info.backend),
        device_type: device_type_label(info.device_type).to_string(),
        vendor: info.vendor,
        device: info.device,
        driver: info.driver.clone(),
        driver_info: info.driver_info.clone(),
        subgroup_min: info.subgroup_min_size,
        subgroup_max: info.subgroup_max_size,
        subgroup_tier: SubgroupTier::of(
            info.subgroup_min_size,
            info.subgroup_max_size,
            has_subgroup,
        ),
        has_subgroup,
        has_f16: features.contains(wgpu::Features::SHADER_F16),
        has_pipeline_cache: features.contains(wgpu::Features::PIPELINE_CACHE),
        max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
        effective_max_binding: limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size),
        max_compute_workgroups_per_dimension: limits.max_compute_workgroups_per_dimension,
    }
}

/// One recorded dispatch plus everything the command buffer still points at.
///
/// wgpu does not keep a bind group's buffers alive for a *recorded* command
/// buffer, so dropping them before the submit lets Vulkan free them underneath
/// ("Cannot get non-existent resource"). They are held here until after submit.
///
/// Parameter-block pool: 1024 small buffers bound whole (offset 0).
struct ParamsPool {
    buffers: Vec<Buffer>,
    next: usize,
}

/// An arena kernel: explicit layout + bind-group cache (ming nn.rs Kernel).
type CachedBind = (wgpu::BindGroup, Buffer, Vec<Buffer>);

pub struct Kernel {
    pub bgl: wgpu::BindGroupLayout,
    pub pipe: wgpu::ComputePipeline,
    name: String,
    /// key -> (bind group, its own params buffer, bound buffers). The params
    /// buffer is bound whole at offset 0 - no arena slots, no dynamic offsets,
    /// no cross-pass usage-state reuse. It is rewritten only when the bytes
    /// change. The bound buffers are kept both to pin them for the lifetime of
    /// the bind group and to detect a caller reusing a key with a different
    /// buffer set (a new KV cache for the next audio fragment, for example).
    cache: RefCell<HashMap<u64, CachedBind>>,
    /// key -> the params last uploaded for it. The fused decode re-uses each
    /// (layer, step, op) key with *identical* params every frame (the position is
    /// baked into the key), so this drops ~700 `write_buffer` calls from a
    /// 720-dispatch frame; each of those stages a fresh host-visible buffer.
    params: RefCell<HashMap<u64, Vec<u32>>>,
}

impl Kernel {
    /// Dispatch with a cached bind group under `key`. A key whose bound buffer
    /// set changes is rebound and its params are re-uploaded; only unchanged
    /// bytes on the same buffers skip the write.
    pub fn run(
        &self,
        gpu: &Gpu,
        key: u64,
        uni: &[u32],
        bufs: &[&Buffer],
        workgroups: (u32, u32, u32),
    ) {
        self.run_impl(gpu, key, uni, bufs, workgroups, false);
    }

    /// Same, but the params bytes are uploaded as the LAST binding (a storage
    /// buffer with a dynamic offset) instead of the uniform arena. Lets the
    /// existing storage-params shaders run through cached bind groups with
    /// zero shader edits; the bytes land in a per-params ring buffer whose
    /// write_buffer is queued with the batch that reads it.
    pub fn run_params(
        &self,
        gpu: &Gpu,
        key: u64,
        uni: &[u32],
        bufs: &[&Buffer],
        workgroups: (u32, u32, u32),
    ) {
        self.run_impl(gpu, key, uni, bufs, workgroups, true);
    }

    fn run_impl(
        &self,
        gpu: &Gpu,
        key: u64,
        uni: &[u32],
        bufs: &[&Buffer],
        workgroups: (u32, u32, u32),
        _params_dyn: bool,
    ) {
        let started = host_timing_on().then(std::time::Instant::now);
        let hit = {
            let cache = self.cache.borrow();
            cache
                .get(&key)
                .and_then(|(bind, params_buffer, prev_bufs)| {
                    let same_bufs = prev_bufs.len() == bufs.len()
                        && prev_bufs
                            .iter()
                            .zip(bufs.iter())
                            .all(|(prev, cur)| prev == *cur);
                    same_bufs.then(|| (bind.clone(), params_buffer.clone()))
                })
        };
        let (bind, params_buffer) = if let Some(pair) = hit {
            pair
        } else {
            let mut entries = Vec::with_capacity(bufs.len() + 1);
            for (i, b) in bufs.iter().enumerate() {
                entries.push(wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                });
            }
            let params_buffer = gpu.empty(&format!("kernel.{}.params", self.name), 16);
            entries.push(wgpu::BindGroupEntry {
                binding: bufs.len() as u32,
                resource: params_buffer.as_entire_binding(),
            });
            gpu.bind_groups_created
                .set(gpu.bind_groups_created.get() + 1);
            let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("kernel.{}", self.name)),
                layout: &self.bgl,
                entries: &entries,
            });
            self.cache.borrow_mut().insert(
                key,
                (
                    bind.clone(),
                    params_buffer.clone(),
                    bufs.iter().map(|b| (*b).clone()).collect(),
                ),
            );
            // Rebinding invalidates the cached bytes: the new params buffer
            // starts uninitialised, or a recycled one now belongs to a new
            // buffer set and must be uploaded afresh.
            self.params.borrow_mut().remove(&key);
            (bind, params_buffer)
        };
        // The params bytes land with the batch that reads them (write_buffer is
        // staged per submit), and each (layer, op) owns its buffer exclusively.
        // Unchanged params skip the write: wgpu allocates and maps a staging
        // buffer for every `write_buffer`, and 700 of them a frame is pure churn.
        let changed = {
            let mut params = self.params.borrow_mut();
            match params.get(&key) {
                Some(previous) if previous.as_slice() == uni => false,
                _ => {
                    params.insert(key, uni.to_vec());
                    true
                }
            }
        };
        if changed {
            gpu.write_u32(&params_buffer, uni);
        }
        gpu.record(&self.pipe, &bind, workgroups);
        if let Some(started) = started {
            HOST_ENCODE_NS.fetch_add(
                started.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            HOST_ENCODE_OPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Host time spent recording one dispatch (`Kernel::run_impl`) and replaying the
/// pending batch into a compute pass. `M5_PROFILE` prints both, which is how the
/// "is this host-bound or GPU-bound" question gets answered without perturbing
/// the model (an ablation that skips the dispatch makes it never reach EOS).
pub static HOST_ENCODE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HOST_ENCODE_OPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HOST_PASS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HOST_PASS_OPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host-side dispatch timings are on. `M5_PROFILE` only, so an
/// ordinary run pays one relaxed atomic load per dispatch instead of two
/// `Instant::now` calls (which would add ~0.1 us each to a 0.28 us path).
fn host_timing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("M5_PROFILE").is_some())
}

/// `(encode_ms, ops, pass_ms, passes)` since the last call, then reset.
pub fn host_encode_stats() -> (f64, u64, f64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let ns = HOST_ENCODE_NS.swap(0, Relaxed);
    let ops = HOST_ENCODE_OPS.swap(0, Relaxed);
    let pns = HOST_PASS_NS.swap(0, Relaxed);
    let pops = HOST_PASS_OPS.swap(0, Relaxed);
    (ns as f64 / 1e6, ops, pns as f64 / 1e6, pops)
}

/// One recorded dispatch, replayed into a single compute pass at flush time./// One recorded dispatch, replayed into a single compute pass at flush time.
///
/// Recording a pass (or an encoder) per dispatch makes every kernel pay the full
/// pipeline-drain latency; on this backend that dominated everything (measured
/// 20.5 us per trivial dispatch). WebGPU guarantees each dispatch sees the
/// previous one's writes inside a pass, so a single pass preserves ordering.
struct Pending {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    /// Some(offset): the bind group has one dynamic uniform binding (arena
    /// params). None: no dynamic bindings.
    dyn_offset: Option<u32>,
    workgroups: (u32, u32, u32),
}

/// Submits kept in flight before a blocking wait (ming-3.0-tts: 4 overlaps
/// CPU recording with GPU execution; deeper queues flake on the P104).
const MAX_IN_FLIGHT: u32 = 4;
/// Dispatches allowed in one submit once the process is warm; `M5_MAX_PENDING`
/// overrides it.
///
/// 64 is a *measurable* knee on this class of card, not a leftover: 512 MB of
/// scratch can only be recycled once the batch that references it is submitted,
/// so a longer batch holds every intermediate alive and turns scratch reuse into
/// fresh 36-72 MB Vulkan allocations. Measured on the P104-100 (4 GB), case 01
/// (143 frames, 7.9 s of audio): cap 64 -> 4.40 s, 80 -> 6.93 s, 128 -> 5.23 s,
/// 512 -> 6.90 s. The submit count is noise either way (a decode frame is ~750
/// dispatches, so ~12 submits); what the old code got wrong was the 8/16/32/64/128
/// ramp in front of this cap, which only ever lowered it.
const MAX_PENDING_DEFAULT: usize = 64;
/// Uniform slots are 256 B: the guaranteed minUniformBufferOffsetAlignment.
pub const UNIFORM_SLOT: usize = 256;
const ARENA_SLOTS: usize = 4096;
/// Dispatches allowed in the very first submit of the process (P104 faults the
/// device above ~50 in a cold first command buffer); it is drained immediately.
const FIRST_SUBMIT_MAX: usize = 8;
/// Weight uploads are staged in chunks of this size before one
/// `copy_buffer_to_buffer` submit (bounds the extra host memory).
const BULK_STAGING_BYTES: usize = 64 << 20;
/// Buffers waiting for a flush to finish the batch they were dropped in, before
/// the batch is submitted early. Measured: without this, pooling the codec's
/// 26-72 MB activations *cost* VRAM on a 4 GB card instead of saving it.
const DEFERRED_POOL_BYTES: usize = 96 << 20;

/// Weight bytes queued for one batched upload: one staging write, N device
/// copies, one submit - instead of one `queue.write_buffer` per tensor (which
/// cost ~1.1 s of client time for the codec's 594 MB at load).
struct BulkUpload {
    blob: Vec<u8>,
    /// `(destination buffer, offset into `blob`, byte length)`.
    copies: Vec<(Buffer, u64, u64)>,
}

impl BulkUpload {
    fn new() -> Self {
        Self {
            blob: Vec::new(),
            copies: Vec::new(),
        }
    }
}

pub struct Gpu {
    pub device: Device,
    pub queue: Queue,
    pub adapter_name: String,
    pub backend: &'static str,
    /// Everything the kernels may need to know about this adapter.
    caps: DeviceCaps,
    /// `M5_MAX_PENDING` (default `MAX_PENDING_DEFAULT`): dispatches allowed in
    /// one submit before it is cut short.
    max_pending: usize,
    /// Per-frame override used only by the AR generation loop. It keeps the
    /// global cap (and its buffer-retention behaviour) for codec/prefill work.
    frame_cap: Cell<usize>,
    pending: RefCell<Vec<Pending>>,
    pipelines: RefCell<HashMap<String, (wgpu::ComputePipeline, wgpu::BindGroupLayout)>>,
    /// Driver pipeline cache (`.pipeline_cache` on disk when the adapter has
    /// `Features::PIPELINE_CACHE`), so a second start does not recompile every
    /// SPIR-V module from scratch.
    pipeline_cache: Option<wgpu::PipelineCache>,
    pipeline_cache_path: Option<PathBuf>,
    pub stats: RefCell<Stats>,
    /// Bind groups created (diagnostic: one per dispatch on the generic op path).
    pub bind_groups_created: std::cell::Cell<u64>,
    /// Upload bytes per call-site label, so a profiling run can show where the
    /// PCIe traffic actually comes from (`M5_PROFILE=1`).
    pub upload_labels: RefCell<HashMap<String, u64>>,
    /// Parameter-block pool: 1024 small buffers bound whole (offset 0). A ring
    /// of distinct slices on one buffer made wgpu's resource tracking
    /// superlinear; separate whole-bound buffers are the proven form.
    params_pool: RefCell<ParamsPool>,
    /// Submits in flight without a wait: a few queued submits let the CPU
    /// record the next batch while the GPU drains the previous one
    /// (ming-3.0-tts proved 4 is the sweet spot on this exact card).
    in_flight: Cell<u32>,
    /// The first submit of the process is capped (FIRST_SUBMIT_MAX) and
    /// drained: the P104 faults the whole device when the first submit
    /// carries more than ~50 dispatches (nvlddmkm 153 -> device lost).
    primed: Cell<bool>,
    /// Scratch-buffer pool keyed by element count: codec ops allocate 36-72 MB
    /// outputs per call, and a fresh Vulkan buffer per op cost ~70 ms each once
    /// the allocator fragmented. Dropped tensors return here.
    pool: RefCell<HashMap<usize, Vec<Buffer>>>,
    pool_bytes: RefCell<usize>,
    pool_counter: Cell<usize>,
    submit_count: Cell<usize>,
    /// Buffers dropped while a submit batch was still open: they may be
    /// referenced by recorded dispatches, so they only join the pool after the
    /// next flush (write_buffer semantics make post-submit rewrites safe).
    deferred_pool: RefCell<Vec<(usize, Buffer)>>,
    /// Bytes sitting in `deferred_pool`. When this grows past
    /// `DEFERRED_POOL_BYTES` the batch is flushed, so a long run of 26-72 MB
    /// codec activations cannot pin hundreds of megabytes of VRAM just because
    /// the batch cap has not been reached yet.
    deferred_bytes: Cell<usize>,
    /// Uniform arena: one buffer, 256 B slots selected per dispatch via a
    /// dynamic bind-group offset. Params cost one host memcpy per dispatch
    /// instead of a buffer allocation (ming-3.0-tts gpu.rs:267/398).
    arena: Buffer,
    arena_host: RefCell<Vec<u8>>,
    arena_used: Cell<usize>,
    /// Client time spent inside `queue.write_buffer` (diagnostic: separates the
    /// host staging cost from the device copy).
    pub upload_host_nanos: Cell<u64>,
    /// Drop recorded dispatches. Set while walking a graph at load time to make
    /// every weight resident: nothing executes, so the queue stays empty, which
    /// is what lets `write_buffer` stage at full speed.
    no_record: Cell<bool>,
    /// Batches whose submits may still be in flight: their bind groups (and the
    /// buffers those bind) must stay alive until a blocking wait.
    retired: RefCell<Vec<Vec<Pending>>>,
    /// A singleton 1-float zero buffer for kernels whose bias slot is unused
    /// (`gpu_ops::linear` without a bias). It used to allocate a fresh Vulkan
    /// buffer per call - ~90 lost allocations per depth frame.
    dummy_bias: RefCell<Option<Buffer>>,
    /// MAP_READ staging buffer reused by `download` / `download_u32`.
    read_staging: RefCell<Option<Buffer>>,
    /// Weight uploads queued for one batched `copy_buffer_to_buffer` submit
    /// (`begin_bulk_upload` .. `end_bulk_upload`).
    bulk: RefCell<Option<BulkUpload>>,
    bulk_depth: Cell<usize>,
}

/// A parameter block from the pool: bound whole, offset always 0.
#[derive(Clone)]
pub struct Params {
    pub buffer: Buffer,
    pub offset: u64,
    pub size: u64,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub dispatches: u64,
    pub submits: u64,
    pub bytes_uploaded: u64,
    pub bytes_readback: u64,
}

impl Gpu {
    /// Give the scratch pool back to the driver.
    ///
    /// Safe only after a full drain. Useful between utterances when one process
    /// serves many syntheses: each utterance wants pooled buffers of a different
    /// size, and the pool otherwise keeps up to half a gigabyte of the last one.
    pub fn release_scratch(&self) {
        self.sync();
        let mut pool = self.pool.borrow_mut();
        pool.clear();
        *self.pool_bytes.borrow_mut() = 0;
        self.deferred_pool.borrow_mut().clear();
    }

    /// Drop every retired batch: safe once the queue has been waited on.
    fn release_retired(&self) {
        self.retired.borrow_mut().clear();
    }

    /// Drop dispatches while a load-time graph walk makes weights resident.
    pub fn set_no_record(&self, on: bool) {
        self.no_record.set(on);
    }

    /// Snapshot of the counters (dispatches, submits, transfer bytes).
    pub fn snapshot(&self) -> Stats {
        *self.stats.borrow()
    }

    /// The raw wgpu device (diagnostics / probes).
    pub fn raw_device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Block until everything queued so far has executed. `flush` alone only
    /// submits — profiling laps need the wait too, or elapsed measures command
    /// recording, not execution.
    pub fn sync(&self) {
        self.flush();
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll");
        self.release_retired();
    }

    fn drain_deferred(&self) {
        let mut deferred = self.deferred_pool.borrow_mut();
        if deferred.is_empty() {
            self.deferred_bytes.set(0);
            return;
        }
        for (len, buf) in deferred.drain(..) {
            self.recycle(len, buf);
        }
        self.deferred_bytes.set(0);
    }
}

fn backend_name(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Vulkan => "vulkan",
        wgpu::Backend::Metal => "metal",
        wgpu::Backend::Gl => "gl",
        wgpu::Backend::BrowserWebGpu => "webgpu",
        _ => "other",
    }
}

impl Gpu {
    /// Open the adapter `spec` names (`None` = the best one available).
    pub fn new(spec: Option<&str>) -> Result<Self> {
        let request = match spec {
            None => AdapterRequest::default(),
            Some(text) => parse_adapter_spec(text)?,
        };
        let spec_text = spec.unwrap_or("auto");
        // One backend per `wgpu::Instance`, and only the backends the plan
        // needs: a losing backend's instance - and the driver it loaded - is
        // dropped while probing, so the device below is the only thing that
        // keeps a backend alive. `_probe` is that winning instance; the
        // `Device` shares its `wgpu_core::Global`, so it stays loaded for as
        // long as the device does and no further.
        let plan = backend_plan(Some(&request));
        let (_probe, adapters) =
            probe_plan(&plan).ok_or_else(|| no_probed_adapter(spec_text, &plan))?;
        let adapters = ranked_adapters(adapters);
        let adapter = pick_adapter(&adapters, &request, spec_text)?.clone();
        let info = adapter.get_info();
        // Ask for what the adapter actually offers. `Features::empty()` used to
        // be requested here, which silently disabled the disk pipeline cache and
        // hid `SUBGROUP` / `SHADER_F16` from the capability report.
        let supported = adapter.features();
        let mut required = wgpu::Features::empty();
        for feature in [
            wgpu::Features::PIPELINE_CACHE,
            wgpu::Features::SUBGROUP,
            wgpu::Features::SHADER_F16,
        ] {
            if supported.contains(feature) {
                required |= feature;
            }
        }
        let mut caps = caps_of(&info, required, &adapter.limits());
        let (device, queue) = pollster::block_on(async {
            adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("m5-tts"),
                    required_features: required,
                    // Take what the adapter offers: the codec wants large storage
                    // bindings and bigger workgroups than wgpu's baseline.
                    required_limits: adapter.limits(),
                    ..Default::default()
                })
                .await
        })
        .context("request wgpu device")?;
        // A range the kernel cannot pin down is not the same as a wide subgroup:
        // Metal advertises 4..64 while every Apple simdgroup is 32. Measure it
        // so the warp32 kernels the reference runs stay enabled.
        if caps.subgroup_tier == SubgroupTier::Generic
            && std::env::var_os("M5_NO_SUBGROUP_PROBE").is_none()
        {
            match measure_subgroup_size(&device, &queue) {
                Some(32) => caps.subgroup_tier = SubgroupTier::Warp32,
                Some(64) => caps.subgroup_tier = SubgroupTier::Wave64,
                _ => {}
            }
        }
        // Windows resets the device (TDR) if a single submit runs longer than
        // ~2 s, and one SEANet block is already hundreds of dispatches. This cap
        // used to be 64 dispatches with a "ramp" of 8/16/32/64/128 submits in
        // front of it, so ordinary inference paid a queue.drain every 64
        // dispatches (~18 submits a decode frame). 512 dispatches is still far
        // inside the watchdog for every kernel here, and `M5_MAX_PENDING` exists
        // so a slow/odd driver can be dialled back without a rebuild.
        let max_pending = std::env::var("M5_MAX_PENDING")
            .ok()
            .and_then(|text| text.trim().parse::<usize>().ok())
            .filter(|value| *value >= FIRST_SUBMIT_MAX)
            .unwrap_or(MAX_PENDING_DEFAULT);
        let device = device;
        let arena = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniform-arena"),
            size: (ARENA_SLOTS * UNIFORM_SLOT) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (pipeline_cache, pipeline_cache_path) = open_pipeline_cache(&device, &caps);
        Ok(Self {
            device,
            queue,
            adapter_name: info.name.clone(),
            backend: backend_name(info.backend),
            caps,
            max_pending,
            frame_cap: Cell::new(0),
            pending: RefCell::new(Vec::new()),
            pipelines: RefCell::new(HashMap::new()),
            pipeline_cache,
            pipeline_cache_path,
            stats: RefCell::new(Stats::default()),
            bind_groups_created: std::cell::Cell::new(0),
            upload_labels: RefCell::new(HashMap::new()),
            params_pool: RefCell::new(ParamsPool {
                buffers: Vec::new(),
                next: 0,
            }),
            in_flight: Cell::new(0),
            primed: Cell::new(false),
            pool: RefCell::new(HashMap::new()),
            pool_bytes: RefCell::new(0),
            pool_counter: Cell::new(0),
            submit_count: Cell::new(0),
            deferred_pool: RefCell::new(Vec::new()),
            deferred_bytes: Cell::new(0),
            arena,
            arena_host: RefCell::new(Vec::new()),
            arena_used: Cell::new(0),
            upload_host_nanos: Cell::new(0),
            no_record: Cell::new(false),
            retired: RefCell::new(Vec::new()),
            dummy_bias: RefCell::new(None),
            read_staging: RefCell::new(None),
            bulk: RefCell::new(None),
            bulk_depth: Cell::new(0),
        })
    }

    /// Allow one submit per AR frame without changing the global cap used by
    /// the codec (a global 512 was measurably slower on this 4 GB card).
    pub fn set_frame_mode(&self, on: bool) {
        // A full generation frame is ~135 dispatches; 2048 keeps even a
        // profiled/instrumented frame in one submit while the normal 64-dispatch
        // cap stays in force for codec/prefill work.
        self.frame_cap.set(if on { 2048 } else { 0 });
    }

    /// Adapter capabilities (subgroup width class, f16, binding limits, ...).
    pub fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    pub fn describe(&self) -> String {
        format!("{} ({})", self.adapter_name, self.backend)
    }

    /// Persist the driver pipeline cache (atomically: temp file + rename).
    ///
    /// Safe to call at any time; a no-op when the adapter has no
    /// `Features::PIPELINE_CACHE`, when it is disabled, or when the driver has
    /// nothing to report.
    pub fn save_pipeline_cache(&self) {
        let (Some(cache), Some(path)) = (&self.pipeline_cache, &self.pipeline_cache_path) else {
            return;
        };
        let Some(data) = cache.get_data() else { return };
        if let Some(dir) = path.parent() {
            if std::fs::create_dir_all(dir).is_err() {
                return;
            }
        }
        let temp = path.with_extension("tmp");
        if std::fs::write(&temp, &data).is_ok() {
            let _ = std::fs::rename(&temp, path);
        }
    }

    /// The path the pipeline cache is persisted to, when it is enabled.
    pub fn pipeline_cache_path(&self) -> Option<&std::path::Path> {
        self.pipeline_cache_path.as_deref()
    }

    /// A shared 1-float zero buffer for kernels whose bias slot is unused.
    pub fn dummy_bias(&self) -> Buffer {
        if let Some(buffer) = self.dummy_bias.borrow().as_ref() {
            return buffer.clone();
        }
        let buffer = self.empty("dummy-bias", 1);
        self.write(&buffer, &[0.0]);
        *self.dummy_bias.borrow_mut() = Some(buffer.clone());
        buffer
    }

    /// Start collecting weight uploads into one staging buffer.
    ///
    /// Weight load is hundreds of tensors; each `queue.write_buffer` allocates
    /// from wgpu's staging belt and pays a full pipeline-stage flip on the client
    /// (~1.0-1.2 s for the codec alone). Inside a bulk window the bytes are
    /// queued instead, and `end_bulk_upload` moves them with one write and one
    /// `copy_buffer_to_buffer` submit per 64 MB chunk.
    pub fn in_bulk_upload(&self) -> bool {
        self.bulk_depth.get() > 0
    }

    pub fn begin_bulk_upload(&self) {
        let d = self.bulk_depth.get();
        self.bulk_depth.set(d + 1);
        if d == 0 {
            *self.bulk.borrow_mut() = Some(BulkUpload::new());
        }
    }

    /// Close the bulk window, flushing whatever is still queued.
    pub fn end_bulk_upload(&self) {
        let d = self.bulk_depth.get().saturating_sub(1);
        self.bulk_depth.set(d);
        if d == 0 {
            self.bulk_flush();
            *self.bulk.borrow_mut() = None;
        }
    }

    /// Flush the queued bulk uploads (also called from `flush`, so a buffer is
    /// never read before its bytes land).
    fn bulk_flush(&self) {
        let queued = {
            let mut slot = self.bulk.borrow_mut();
            match slot.as_mut() {
                Some(bulk) if !bulk.copies.is_empty() => {
                    Some(std::mem::replace(bulk, BulkUpload::new()))
                }
                _ => None,
            }
        };
        let Some(bulk) = queued else { return };
        let start = std::time::Instant::now();
        // COPY_BUFFER_ALIGNMENT is 4 bytes; every tensor here is f32 or u32.
        let size = (bulk.blob.len().max(4) + 3) & !3;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bulk-staging"),
            size: size as u64,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&staging, 0, &bulk.blob);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bulk-upload"),
            });
        for (destination, offset, len) in &bulk.copies {
            encoder.copy_buffer_to_buffer(&staging, *offset, destination, 0, *len);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        self.stats.borrow_mut().submits += 1;
        self.upload_host_nanos
            .set(self.upload_host_nanos.get() + start.elapsed().as_nanos() as u64);
    }

    /// Queue `bytes` for `buffer` inside a bulk window, or write them now.
    fn stage_bytes(&self, buffer: &Buffer, bytes: &[u8]) {
        let mut flushed = None;
        {
            let mut slot = self.bulk.borrow_mut();
            if let Some(bulk) = slot.as_mut() {
                let offset = bulk.blob.len() as u64;
                bulk.blob.extend_from_slice(bytes);
                bulk.copies
                    .push((buffer.clone(), offset, bytes.len() as u64));
                if bulk.blob.len() >= BULK_STAGING_BYTES {
                    flushed = Some(std::mem::replace(bulk, BulkUpload::new()));
                }
            } else {
                self.queue.write_buffer(buffer, 0, bytes);
                return;
            }
        }
        if let Some(pending) = flushed {
            // Put it back and flush through the shared path.
            *self.bulk.borrow_mut() = Some(pending);
            self.bulk_flush();
            *self.bulk.borrow_mut() = Some(BulkUpload::new());
        }
    }

    fn storage_usage() -> BufferUsages {
        BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC
    }

    /// Take a pooled buffer of exactly `len` f32, or allocate one.
    pub fn take_pooled(&self, len: usize) -> Buffer {
        // Small buffers skip the pool: the LM decode re-reads buffers (RO) in a
        // later pass after writing them (RW) in an earlier one, and wgpu-core's
        // per-buffer usage state across submits flags the recycled buffer's
        // new RW binding against its stale RO one. Fresh small buffers cost
        // ~2 us; the codec's multi-MB buffers keep pooling (their flow is
        // write->read only).
        if len <= 4096 {
            let n = self.pool_counter.get();
            self.pool_counter.set(n + 1);
            return self.empty(&format!("fresh.{n}.{len}"), len);
        }
        if let Some(buf) = self.pool.borrow_mut().get_mut(&len).and_then(Vec::pop) {
            *self.pool_bytes.borrow_mut() -= len * 4;
            return buf;
        }
        let n = self.pool_counter.get();
        self.pool_counter.set(n + 1);
        self.empty(&format!("pooled.{n}.{len}"), len)
    }

    /// Return a dropped buffer to the pool (capped: ~1.5 GB of scratch).
    pub fn recycle(&self, len: usize, buf: Buffer) {
        const CAP_BYTES: usize = 512_000_000;
        let mut pool = self.pool.borrow_mut();
        let slot = pool.entry(len).or_default();
        if slot.len() < 4 && *self.pool_bytes.borrow() + len * 4 <= CAP_BYTES {
            *self.pool_bytes.borrow_mut() += len * 4;
            slot.push(buf);
        }
    }

    /// Recycle on tensor drop: a buffer recorded in the open submit batch is
    /// deferred to after the flush (rewrites before submit would corrupt it).
    pub fn recycle_on_drop(&self, len: usize, buf: Buffer) {
        if self.pending.borrow().is_empty() {
            self.recycle(len, buf);
            return;
        }
        self.deferred_pool.borrow_mut().push((len, buf));
        let bytes = self.deferred_bytes.get() + len * 4;
        self.deferred_bytes.set(bytes);
        if bytes >= DEFERRED_POOL_BYTES {
            // Submit what is recorded so these can come back into the pool.
            self.flush();
        }
    }

    /// Allocate-or-pool a storage buffer and upload `data`. Weights hit this
    /// once and stay cached; pooled buffers only help per-op scratch tensors.
    pub fn upload_pooled(&self, data: &[f32]) -> Buffer {
        let buffer = self.take_pooled(data.len());
        self.write_chunked(&buffer, data);
        self.stats.borrow_mut().bytes_uploaded += (data.len() * 4) as u64;
        buffer
    }

    /// Allocate a storage buffer and upload `data`.
    ///
    /// create + queue.write_buffer, NOT mapped_at_creation: the P104's driver
    /// fails the creation-time map under memory pressure/fragmentation
    /// ("Buffer is invalid" at get_mapped_range); the staged write_buffer path
    /// is what ming-3.0-tts uses on the same card.
    pub fn upload(&self, label: &str, data: &[f32]) -> Buffer {
        let buffer = self.storage((data.len() * 4) as u64, label);
        self.write_chunked(&buffer, data);
        self.stats.borrow_mut().bytes_uploaded += (data.len() * 4) as u64;
        *self
            .upload_labels
            .borrow_mut()
            .entry(label.to_string())
            .or_insert(0) += (data.len() * 4) as u64;
        buffer
    }

    /// The raw storage allocation (create_buffer, no mapping).
    pub fn storage(&self, size: u64, label: &str) -> Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: Self::storage_usage(),
            mapped_at_creation: false,
        })
    }

    /// Allocate an uninitialised storage buffer for `len` f32.
    pub fn empty(&self, label: &str, len: usize) -> Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (len.max(1) * 4) as u64,
            usage: Self::storage_usage(),
            mapped_at_creation: false,
        })
    }

    /// Params block (u32 words) for a kernel.
    /// Upload raw u16 weight bits (native f16 storage).
    pub fn upload_u16(&self, label: &str, data: &[u16]) -> Buffer {
        let bytes = bytemuck::cast_slice(data);
        let buffer = self.storage(bytes.len() as u64, label);
        self.write_chunked_u16(&buffer, bytes);
        self.stats.borrow_mut().bytes_uploaded += bytes.len() as u64;
        *self
            .upload_labels
            .borrow_mut()
            .entry(label.to_string())
            .or_insert(0) += bytes.len() as u64;
        buffer
    }

    pub fn upload_u32(&self, label: &str, data: &[u32]) -> Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: Self::storage_usage(),
            })
    }

    /// Reserve a uniform slot, copying the bytes into the arena's host staging
    /// area. Returns the byte offset for the dynamic bind-group offset. The
    /// arena uploads once per flush (one write_buffer for all slots).
    pub fn alloc_uniform(&self, data: &[u8]) -> u32 {
        debug_assert!(data.len() <= UNIFORM_SLOT);
        let mut used = self.arena_used.get();
        if used + UNIFORM_SLOT > ARENA_SLOTS * UNIFORM_SLOT {
            self.flush();
            used = 0;
        }
        let mut host = self.arena_host.borrow_mut();
        if host.len() < used + UNIFORM_SLOT {
            host.resize(used + UNIFORM_SLOT, 0);
        }
        host[used..used + data.len()].copy_from_slice(data);
        self.arena_used.set(used + UNIFORM_SLOT);
        used as u32
    }

    /// Carve a parameter block from the pool: small buffers bound whole. A ring
    /// of distinct slices on one buffer made wgpu's resource tracking
    /// superlinear (28 us/dispatch); whole bindings on reused buffers stay on
    /// the fast path. The pool flushes when it wraps so no pending dispatch can
    /// see its params overwritten.
    pub fn params_u32(&self, data: &[u32]) -> Params {
        const POOL: usize = 1024;
        let size = (data.len() * 4) as u64;
        let mut pool = self.params_pool.borrow_mut();
        if pool.buffers.is_empty() {
            for i in 0..POOL {
                pool.buffers
                    .push(self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(&format!("params.{i}")),
                        size: 64,
                        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }));
            }
        }
        if pool.next >= POOL {
            self.flush();
            pool.next = 0;
        }
        let buffer = pool.buffers[pool.next].clone();
        pool.next += 1;
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(data));
        self.stats.borrow_mut().bytes_uploaded += size;
        Params {
            buffer,
            offset: 0,
            size,
        }
    }

    /// dispatch() with the params block bound as a ring slice.
    pub fn dispatch_params(
        &self,
        key: &str,
        shader: &str,
        entry: &str,
        bindings: &[(u32, &Buffer)],
        params: &Params,
        workgroups: (u32, u32, u32),
    ) {
        let (pipeline, layout) = self.pipeline_with_layout(key, shader, entry);
        let mut entries: Vec<BindGroupEntry<'_>> = bindings
            .iter()
            .map(|(binding, buffer)| BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        entries.push(BindGroupEntry {
            binding: entries.len() as u32,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &params.buffer,
                offset: params.offset,
                size: Some(params.size.try_into().expect("non-zero params")),
            }),
        });
        self.bind_groups_created
            .set(self.bind_groups_created.get() + 1);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(key),
            layout: &layout,
            entries: &entries,
        });
        self.reuse(key, &pipeline, &group, workgroups);
    }

    /// Upload u32 params into an existing buffer.
    pub fn write_u32(&self, buffer: &Buffer, data: &[u32]) {
        self.queue
            .write_buffer(buffer, 0, bytemuck::cast_slice(data));
        self.stats.borrow_mut().bytes_uploaded += (data.len() * 4) as u64;
    }

    /// Upload into an existing buffer (uniforms / small params).
    pub fn write(&self, buffer: &Buffer, data: &[f32]) {
        self.write_chunked(buffer, data);
        self.stats.borrow_mut().bytes_uploaded += (data.len() * 4) as u64;
    }

    /// `queue.write_buffer` in 16 MB slices.
    ///
    /// One call per whole weight makes wgpu allocate and map a staging buffer of
    /// that size: a 75 MB transposed-conv weight cost 118 ms of submit-side copy
    /// that way, 89 ms with the same bytes in slices (the staging belt then
    /// reuses its buffers). Slower than the 2.5-5.9 GB/s a clean process
    /// measures, so the destination buffer's first-touch is also in there.
    fn write_chunked_u16(&self, buffer: &Buffer, bytes: &[u8]) {
        const CHUNK: usize = 4 << 20;
        if self.bulk.borrow().is_some() {
            self.stage_bytes(buffer, bytes);
        } else {
            let mut offset = 0usize;
            while offset < bytes.len() {
                let end = (offset + CHUNK).min(bytes.len());
                self.queue
                    .write_buffer(buffer, offset as u64, &bytes[offset..end]);
                offset = end;
            }
        }
    }

    fn write_chunked(&self, buffer: &Buffer, data: &[f32]) {
        const CHUNK: usize = 4 << 20; // floats: 16 MB
        let start = std::time::Instant::now();
        if self.bulk.borrow().is_some() {
            // Weight load: queue the bytes for one batched submit instead of
            // paying a staging-belt allocation per tensor.
            self.stage_bytes(buffer, bytemuck::cast_slice::<f32, u8>(data));
        } else {
            let mut offset = 0usize;
            while offset < data.len() {
                let end = (offset + CHUNK).min(data.len());
                self.queue.write_buffer(
                    buffer,
                    (offset * 4) as u64,
                    bytemuck::cast_slice(&data[offset..end]),
                );
                offset = end;
            }
        }
        self.upload_host_nanos
            .set(self.upload_host_nanos.get() + start.elapsed().as_nanos() as u64);
    }

    pub fn pipeline(&self, key: &str, shader: &str, entry: &str) -> wgpu::ComputePipeline {
        self.pipeline_with_layout(key, shader, entry).0
    }

    /// Pipeline + its bind group layout, both cached: `get_bind_group_layout`
    /// costs ~15 us per call and sat inside every dispatch (gpu_probe a/b/e).
    pub fn pipeline_with_layout(
        &self,
        key: &str,
        shader: &str,
        entry: &str,
    ) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
        if let Some(pair) = self.pipelines.borrow().get(key) {
            return pair.clone();
        }
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(key),
                source: wgpu::ShaderSource::Wgsl(shader.into()),
            });
        // `layout: None` derives the bind group layout from the shader, so the
        // kernels do not have to keep a second copy of their binding contract.
        let cache = self.pipeline_cache.clone();
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(key),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: cache.as_ref(),
            });
        let layout = pipeline.get_bind_group_layout(0);
        self.pipelines
            .borrow_mut()
            .insert(key.to_string(), (pipeline.clone(), layout.clone()));
        (pipeline, layout)
    }

    /// Drain now if the given pipeline has never been through a submit: its
    /// first dispatch triggers the driver's lazy compilation, which must not
    /// pile up with other new pipelines in one batch on the P104.
    /// dispatch_params with a pre-built pipeline + layout: probe variant.
    pub fn reuse_with_slice(
        &self,
        _key: &str,
        pipeline: &wgpu::ComputePipeline,
        layout: &wgpu::BindGroupLayout,
        bindings: &[(u32, &Buffer)],
        params: &Params,
        workgroups: (u32, u32, u32),
    ) {
        let mut entries: Vec<BindGroupEntry<'_>> = bindings
            .iter()
            .map(|(binding, buffer)| BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        entries.push(BindGroupEntry {
            binding: entries.len() as u32,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &params.buffer,
                offset: params.offset,
                size: Some(params.size.try_into().expect("non-zero params")),
            }),
        });
        self.bind_groups_created
            .set(self.bind_groups_created.get() + 1);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("probe-slice"),
            layout,
            entries: &entries,
        });
        self.reuse(_key, pipeline, &group, workgroups);
    }

    /// Flush policy: the P104's cold-start window faults the device when the
    /// first submits carry too many dispatches (the threshold ~50, dropping to
    /// ~16 with the encoder resident - ming-3.0-tts gpu.rs). The submit size
    /// ramps 8 -> 16 -> 32 -> 64 -> 128 -> max_pending over the first six
    /// submits, each drained, before steady state.
    /// Flush policy.
    ///
    /// The P104's cold-start window faults the device when the *first* submit
    /// carries more than ~50 dispatches, so that one is capped at
    /// `FIRST_SUBMIT_MAX` and drained. After it the cap is `MAX_PENDING_DEFAULT`
    /// (`M5_MAX_PENDING` overrides). The 8/16/32/64/128 "ramp" that used to sit
    /// in front of it only ever lowered the steady-state cap, and the `unprimed`
    /// map next to it was written and never read.
    fn maybe_flush(&self) {
        let n = self.pending.borrow().len();
        let cap = if !self.primed.get() {
            FIRST_SUBMIT_MAX
        } else if self.frame_cap.get() != 0 {
            self.frame_cap.get()
        } else {
            self.max_pending
        };
        if n < cap {
            return;
        }
        if !self.primed.get() {
            self.primed.set(true);
            self.flush();
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("prime poll");
            self.in_flight.set(0);
        } else {
            self.flush();
        }
    }

    /// Record a dispatch from a pre-built pipeline + bind group: the probe path
    /// that separates object-creation cost from plain recording.
    pub fn reuse(
        &self,
        _key: &str,
        pipeline: &wgpu::ComputePipeline,
        group: &wgpu::BindGroup,
        workgroups: (u32, u32, u32),
    ) {
        if self.no_record.get() {
            return;
        }
        self.pending.borrow_mut().push(Pending {
            pipeline: pipeline.clone(),
            group: group.clone(),
            dyn_offset: None,
            workgroups,
        });
        self.stats.borrow_mut().dispatches += 1;
        self.maybe_flush();
    }

    /// Explicit bind group layout for the arena pattern: uniform (dynamic
    /// offset) at binding 0, `storage_ro` read-only buffers, one read-write
    /// buffer last. The shader must declare `var<uniform> p` at binding 0.
    pub fn arena_layout(
        &self,
        key: &str,
        shader: &str,
        kinds: &str,
    ) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        self.arena_layout_impl(key, shader, kinds, true)
    }

    /// Same, without the leading uniform binding: `kinds` starts at binding 0
    /// (the existing storage-params shaders keep their original binding order,
    /// with the params binding marked `dyn` for the ring's dynamic offset).
    pub fn arena_layout_plain(
        &self,
        key: &str,
        shader: &str,
        kinds: &str,
    ) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        self.arena_layout_impl(key, shader, kinds, false)
    }

    fn arena_layout_impl(
        &self,
        key: &str,
        shader: &str,
        kinds: &str,
        leading_uniform: bool,
    ) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(key),
                source: wgpu::ShaderSource::Wgsl(shader.into()),
            });
        let mut entries = Vec::new();
        if leading_uniform {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(UNIFORM_SLOT as u64),
                },
                count: None,
            });
        }
        let base = if leading_uniform { 1 } else { 0 };
        for (i, kind) in kinds.split(',').enumerate() {
            let k = kind.trim();
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: (i as u32) + base,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    // the dyn params binding stays read-only: the ring's bytes
                    // are written via queue.write_buffer before the submit
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: k != "rw",
                    },
                    has_dynamic_offset: k == "dyn",
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let bgl = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(key),
                entries: &entries,
            });
        let layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(key),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let cache = self.pipeline_cache.clone();
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(key),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: cache.as_ref(),
            });
        (bgl, pipeline)
    }

    /// Record one dispatch into the current batch.    /// An arena-kernel: explicit layout (uniform params at binding 0 with a
    /// dynamic offset) plus a bind-group cache keyed by the caller's buffer
    /// set. Dispatches against a cached key cost one host memcpy + record.
    pub fn kernel(&self, key: &str, shader: &str, kinds: &str) -> Kernel {
        let (bgl, pipe) = self.arena_layout(key, shader, kinds);
        Kernel {
            bgl,
            pipe,
            name: key.to_string(),
            cache: RefCell::new(HashMap::new()),
            params: RefCell::new(HashMap::new()),
        }
    }

    /// Kernel for the existing storage-params shaders: the params binding is
    /// the LAST one, a read-only storage buffer bound whole at offset 0. (It
    /// used to carry has_dynamic_offset for the shared params ring; since the
    /// per-key params buffers each dispatch owns its whole small buffer, and a
    /// dynamic-offset binding replayed without its offset fails validation.)
    pub fn kernel_params(&self, key: &str, shader: &str, kinds: &str) -> Kernel {
        // The params binding is the LAST one: a read-only storage buffer bound
        // whole at offset 0 (one per cached key). It must be in the layout too.
        let kinds_full = format!("{kinds},ro");
        let (bgl, pipe) = self.arena_layout_plain(key, shader, &kinds_full);
        Kernel {
            bgl,
            pipe,
            name: key.to_string(),
            cache: RefCell::new(HashMap::new()),
            params: RefCell::new(HashMap::new()),
        }
    }

    /// Record a dispatch (no dynamic offsets) into the current batch.
    pub fn record(
        &self,
        pipeline: &wgpu::ComputePipeline,
        group: &wgpu::BindGroup,
        workgroups: (u32, u32, u32),
    ) {
        if self.no_record.get() {
            return;
        }
        self.pending.borrow_mut().push(Pending {
            pipeline: pipeline.clone(),
            group: group.clone(),
            dyn_offset: None,
            workgroups,
        });
        self.stats.borrow_mut().dispatches += 1;
        self.maybe_flush();
    }

    /// Record a dispatch whose bind group has one dynamic offset.
    pub fn record_dyn_off(
        &self,
        pipeline: &wgpu::ComputePipeline,
        group: &wgpu::BindGroup,
        offset: u32,
        workgroups: (u32, u32, u32),
    ) {
        self.pending.borrow_mut().push(Pending {
            pipeline: pipeline.clone(),
            group: group.clone(),
            dyn_offset: Some(offset),
            workgroups,
        });
        self.stats.borrow_mut().dispatches += 1;
        self.maybe_flush();
    }

    /// Record a dispatch with a dynamic uniform offset into the current batch.
    pub fn record_dyn(
        &self,
        _label: &str,
        pipeline: &wgpu::ComputePipeline,
        group: &wgpu::BindGroup,
        offset: u32,
        workgroups: (u32, u32, u32),
    ) {
        self.pending.borrow_mut().push(Pending {
            pipeline: pipeline.clone(),
            group: group.clone(),
            dyn_offset: Some(offset),
            workgroups,
        });
        self.stats.borrow_mut().dispatches += 1;
        self.maybe_flush();
    }

    /// Record one dispatch into the current batch.
    pub fn dispatch(
        &self,
        key: &str,
        shader: &str,
        entry: &str,
        bindings: &[(u32, &Buffer)],
        workgroups: (u32, u32, u32),
    ) {
        let pipeline = self.pipeline(key, shader, entry);
        let layout = pipeline.get_bind_group_layout(0);
        let entries: Vec<BindGroupEntry<'_>> = bindings
            .iter()
            .map(|(binding, buffer)| BindGroupEntry {
                binding: *binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        self.bind_groups_created
            .set(self.bind_groups_created.get() + 1);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(key),
            layout: &layout,
            entries: &entries,
        });
        self.stats.borrow_mut().dispatches += 1;
        if self.no_record.get() {
            return;
        }
        self.pending.borrow_mut().push(Pending {
            pipeline,
            group,
            dyn_offset: None,
            workgroups,
        });
        self.maybe_flush();
    }

    /// Record the pending batch into one pass. `None` when nothing is pending.
    fn encode_batch(&self) -> Option<wgpu::CommandBuffer> {
        let batch = std::mem::take(&mut *self.pending.borrow_mut());
        if batch.is_empty() {
            return None;
        }
        let n = self.submit_count.get();
        self.submit_count.set(n + 1);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&format!("batch.{n}")),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            for pending in &batch {
                pass.set_pipeline(&pending.pipeline);
                match pending.dyn_offset {
                    Some(off) => pass.set_bind_group(0, &pending.group, &[off]),
                    None => pass.set_bind_group(0, &pending.group, &[]),
                }
                pass.dispatch_workgroups(
                    pending.workgroups.0,
                    pending.workgroups.1,
                    pending.workgroups.2,
                );
            }
        }
        self.stats.borrow_mut().submits += 1;
        // Bind groups must outlive the submit that references them, but only
        // until it completes: retry them until the next blocking wait. (The
        // previous `std::mem::forget(batch)` here leaked every batch's bind
        // groups for the life of the process - and a bind group pins the buffers
        // it binds, so a second synthesis on the same device ran out of VRAM.)
        self.retired.borrow_mut().push(batch);
        Some(encoder.finish())
    }

    /// Submit everything recorded so far.
    pub fn flush(&self) {
        // Queued weight bytes must land before anything reads them.
        self.bulk_flush();
        let used = self.arena_used.get();
        if used > 0 {
            let host = self.arena_host.borrow();
            self.queue.write_buffer(&self.arena, 0, &host[..used]);
        }
        self.arena_used.set(0);
        let pass_started = host_timing_on().then(std::time::Instant::now);
        let encoded = self.encode_batch();
        if let Some(pass_started) = pass_started {
            HOST_PASS_NS.fetch_add(
                pass_started.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            HOST_PASS_OPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(batch) = encoded {
            self.queue.submit(std::iter::once(batch));
            self.drain_deferred();
            let n = self.in_flight.get() + 1;
            self.in_flight.set(n);
            if n >= MAX_IN_FLIGHT {
                // block: the pipeline is deep enough
                self.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("device poll");
                self.in_flight.set(0);
                self.release_retired();
            } else {
                // non-blocking: let the driver start the batch while the CPU
                // records the next one
                let _ = self.device.poll(wgpu::PollType::Poll);
            }
        }
    }

    /// Read `len` u32 back from `buffer`.
    /// The shared MAP_READ staging buffer, grown on demand.
    ///
    /// `download` used to create a fresh MAP_READ buffer (and wait for it to be
    /// mapped, then unmap it) for every readback - 16 per depth frame. One
    /// reused buffer is a single copy into memory the driver already mapped.
    fn read_staging(&self, bytes: u64) -> Buffer {
        let want = (bytes.max(4) + 3) & !3;
        let mut slot = self.read_staging.borrow_mut();
        if let Some(buffer) = slot.as_ref() {
            if buffer.size() >= want {
                return buffer.clone();
            }
        }
        // Round up so consecutive readbacks of growing size stop reallocating.
        let size = want.next_power_of_two().max(4096);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback.staging"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        *slot = Some(buffer.clone());
        buffer
    }

    /// Copy `bytes` from `buffer` into the staging buffer and map it, all in one
    /// submit (the open batch and the copy share a command encoder).
    fn read_back(&self, buffer: &Buffer, bytes: u64) -> Buffer {
        self.bulk_flush();
        let staging = self.read_staging(bytes);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback"),
            });
        let batch = std::mem::take(&mut *self.pending.borrow_mut());
        if !batch.is_empty() {
            let n = self.submit_count.get();
            self.submit_count.set(n + 1);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                for pending in &batch {
                    pass.set_pipeline(&pending.pipeline);
                    match pending.dyn_offset {
                        Some(off) => pass.set_bind_group(0, &pending.group, &[off]),
                        None => pass.set_bind_group(0, &pending.group, &[]),
                    }
                    pass.dispatch_workgroups(
                        pending.workgroups.0,
                        pending.workgroups.1,
                        pending.workgroups.2,
                    );
                }
            }
            self.retired.borrow_mut().push(batch);
        }
        let arena = self.arena_used.get();
        if arena > 0 {
            let host = self.arena_host.borrow();
            self.queue.write_buffer(&self.arena, 0, &host[..arena]);
            self.arena_used.set(0);
        }
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, bytes);
        self.queue.submit(std::iter::once(encoder.finish()));
        self.stats.borrow_mut().submits += 1;
        self.in_flight.set(self.in_flight.get() + 1);
        let slice = staging.slice(..bytes);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll");
        self.in_flight.set(0);
        // The queue is idle: every retired batch's bind groups may go.
        self.release_retired();
        self.drain_deferred();
        self.stats.borrow_mut().bytes_readback += bytes;
        staging
    }

    /// Read `len` u32 back from `buffer`.
    pub fn download_u32(&self, buffer: &Buffer, len: usize) -> Vec<u32> {
        let bytes = (len.max(1) * 4) as u64;
        let staging = self.read_back(buffer, bytes);
        let out = {
            let view = staging
                .slice(..bytes)
                .get_mapped_range()
                .expect("map readback range");
            bytemuck::cast_slice::<u8, u32>(&view).to_vec()
        };
        staging.unmap();
        out
    }

    /// Read `len` f32 back from `buffer`.
    pub fn download(&self, buffer: &Buffer, len: usize) -> Vec<f32> {
        let bytes = (len.max(1) * 4) as u64;
        let staging = self.read_back(buffer, bytes);
        let out = {
            let view = staging
                .slice(..bytes)
                .get_mapped_range()
                .expect("map readback range");
            bytemuck::cast_slice::<u8, f32>(&view).to_vec()
        };
        staging.unmap();
        out
    }
}
