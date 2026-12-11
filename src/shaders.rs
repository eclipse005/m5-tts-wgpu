//! WGSL kernels. Each entry point is one dispatch; host wrappers live in
//! `crate::ops`.
//!
//! [`ALL_SHADERS`] lists every source here; [`validate_wgsl`],
//! [`workgroup_bytes`] and [`divergent_barriers`] are the static checks
//! `gpu_check` and the test suite run over it (no adapter required).

use wgpu::naga;

/// `y += x`, in place (`y` is read_write, `x` read-only).
pub const RESIDUAL_F32: &str = r#"
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 1>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0]) { return; }
    y[i] = y[i] + x[i];
}
"#;

/// `y[m,n] = sum_k x[m,k] * w[n,k] + bias[n]` — one workgroup per 16x16 tile.
///
/// Weight layout is the checkpoint's own `[out_features, in_features]`, so no
/// transpose is needed at load time; both the 1-token decode GEMV and the
/// 100-token prefills go through this kernel.
pub const LINEAR_F32: &str = r#"
// params[0]=m params[1]=n params[2]=k params[3]=has_bias
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;

const T: u32 = 16u;
var<workgroup> xs: array<array<f32, 16>, 16>;
var<workgroup> ws: array<array<f32, 16>, 16>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let row0 = wid.x * T;
    let col0 = wid.y * T;
    let ty = li / T;
    let tx = li % T;
    var acc = 0.0;
    let steps = (p[2] + T - 1u) / T;
    for (var t = 0u; t < steps; t = t + 1u) {
        let kk = t * T + tx;
        let xr = row0 + ty;
        let wr = col0 + ty;
        xs[ty][tx] = 0.0;
        if (xr < p[0] && kk < p[2]) { xs[ty][tx] = x[xr * p[2] + kk]; }
        ws[ty][tx] = 0.0;
        if (wr < p[1] && kk < p[2]) { ws[ty][tx] = w[wr * p[2] + kk]; }
        workgroupBarrier();
        for (var i = 0u; i < T; i = i + 1u) {
            acc = acc + xs[ty][i] * ws[tx][i];
        }
        workgroupBarrier();
    }
    let out_r = row0 + ty;
    let out_c = col0 + tx;
    if (out_r < p[0] && out_c < p[1]) {
        var v = acc;
        if (p[3] == 1u) { v = v + b[out_c]; }
        y[out_r * p[1] + out_c] = v;
    }
}
"#;

/// `y[m,n] = x[m,k] · w[n,k]^T + bias[n]` for a *small* m, one thread per output.
///
/// The 16x16 tiled kernel above computes sixteen rows whether or not they exist,
/// and the two-token depth prefill re-runs every frame - eight times the useful
/// work, 5.8 ms of a 17.9 ms frame. This variant keeps the accumulation order
/// (a single running sum over ascending k, four products per 16-byte load, so the
/// result is bit-identical to the tile) and only touches the rows asked for.
pub const LINEAR_ROW_F32: &str = r#"
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;   // [m * k/4]
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;   // [n * k/4]
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= p[0] * p[1]) { return; }
    let row = idx / p[1];
    let col = idx % p[1];
    let groups = p[2] / 4u;
    var acc = 0.0;
    let xbase = row * groups;
    let wbase = col * groups;
    for (var g = 0u; g < groups; g = g + 1u) {
        let xv = x[xbase + g];
        let wv = w[wbase + g];
        acc = acc + wv.x * xv.x;
        acc = acc + wv.y * xv.y;
        acc = acc + wv.z * xv.z;
        acc = acc + wv.w * xv.w;
    }
    if (p[3] == 1u) { acc = acc + b[col]; }
    y[row * p[1] + col] = acc;
}
"#;

/// `y[m,n] = x[m,k] · w[n,k]^T + bias[n]` — 64x64 register-blocked GEMM.
///
/// One workgroup computes a 64x64 output tile with a 16-deep K step and a
/// 4x4 accumulator register tile per thread. Shared tiles are padded to 65
/// floats per row to avoid bank conflicts; 8,320 B stays under WebGPU's 16 KiB
/// downlevel limit. Every load/store is bounds-checked so odd shapes work.
pub const GEMM_64X64_F32: &str = r#"
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
// Padded shared tiles (16 * 65 floats each, 4,160 B) keep consecutive-K reads
// conflict-free. Every lane's store is followed by a full barrier; no lane
// reads a tile until all 256 stores have retired.
var<workgroup> as_tile: array<f32, 16 * 65>;
var<workgroup> bs_tile: array<f32, 16 * 65>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let row0 = wid.x * BM;
    let col0 = wid.y * BN;
    let trow = li / 16u;
    let tcol = li % 16u;
    var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
    var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;
    var a8 = 0.0; var a9 = 0.0; var a10 = 0.0; var a11 = 0.0;
    var a12 = 0.0; var a13 = 0.0; var a14 = 0.0; var a15 = 0.0;

    var kbase = 0u;
    loop {
        if (kbase >= p[2]) { break; }
        let load_row = li / 4u;  // 0..63: one A/B row per four lanes
        let load_k4 = li % 4u;   // 0..3: four vec4 (16 floats) per staged row
        let mrow = row0 + load_row;
        let ncol = col0 + load_row;
        let k4 = p[2] / 4u;
        let k4base = kbase / 4u;
        var av = vec4<f32>(0.0);
        var bv = vec4<f32>(0.0);
        if (mrow < p[0] && k4base + load_k4 < k4) {
            av = x[mrow * k4 + k4base + load_k4];
        }
        if (ncol < p[1] && k4base + load_k4 < k4) {
            bv = w[ncol * k4 + k4base + load_k4];
        }
        let slot0 = (load_k4 * 4u) * 65u + load_row;
        as_tile[slot0] = av.x;
        bs_tile[slot0] = bv.x;
        as_tile[slot0 + 65u] = av.y;
        bs_tile[slot0 + 65u] = bv.y;
        as_tile[slot0 + 130u] = av.z;
        bs_tile[slot0 + 130u] = bv.z;
        as_tile[slot0 + 195u] = av.w;
        bs_tile[slot0 + 195u] = bv.w;
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            if (kbase + kk >= p[2]) { break; }
            let av0 = as_tile[kk * 65u + trow];
            let av1 = as_tile[kk * 65u + trow + 16u];
            let av2 = as_tile[kk * 65u + trow + 32u];
            let av3 = as_tile[kk * 65u + trow + 48u];
            let bv0 = bs_tile[kk * 65u + tcol];
            let bv1 = bs_tile[kk * 65u + tcol + 16u];
            let bv2 = bs_tile[kk * 65u + tcol + 32u];
            let bv3 = bs_tile[kk * 65u + tcol + 48u];
            a0 = fma(av0, bv0, a0); a1 = fma(av0, bv1, a1); a2 = fma(av0, bv2, a2); a3 = fma(av0, bv3, a3);
            a4 = fma(av1, bv0, a4); a5 = fma(av1, bv1, a5); a6 = fma(av1, bv2, a6); a7 = fma(av1, bv3, a7);
            a8 = fma(av2, bv0, a8); a9 = fma(av2, bv1, a9); a10 = fma(av2, bv2, a10); a11 = fma(av2, bv3, a11);
            a12 = fma(av3, bv0, a12); a13 = fma(av3, bv1, a13); a14 = fma(av3, bv2, a14); a15 = fma(av3, bv3, a15);
        }
        workgroupBarrier();
        kbase = kbase + BK;
    }
    var bias0 = 0.0;
    var bias1 = 0.0;
    var bias2 = 0.0;
    var bias3 = 0.0;
    if (p[3] == 1u && col0 + tcol < p[1]) { bias0 = b[col0 + tcol]; }
    if (p[3] == 1u && col0 + tcol + 16u < p[1]) { bias1 = b[col0 + tcol + 16u]; }
    if (p[3] == 1u && col0 + tcol + 32u < p[1]) { bias2 = b[col0 + tcol + 32u]; }
    if (p[3] == 1u && col0 + tcol + 48u < p[1]) { bias3 = b[col0 + tcol + 48u]; }
    if (row0 + trow < p[0] && col0 + tcol < p[1]) { y[(row0 + trow) * p[1] + col0 + tcol] = a0 + bias0; }
    if (row0 + trow < p[0] && col0 + tcol + 16u < p[1]) { y[(row0 + trow) * p[1] + col0 + tcol + 16u] = a1 + bias1; }
    if (row0 + trow < p[0] && col0 + tcol + 32u < p[1]) { y[(row0 + trow) * p[1] + col0 + tcol + 32u] = a2 + bias2; }
    if (row0 + trow < p[0] && col0 + tcol + 48u < p[1]) { y[(row0 + trow) * p[1] + col0 + tcol + 48u] = a3 + bias3; }
    if (row0 + trow + 16u < p[0] && col0 + tcol < p[1]) { y[(row0 + trow + 16u) * p[1] + col0 + tcol] = a4 + bias0; }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 16u < p[1]) { y[(row0 + trow + 16u) * p[1] + col0 + tcol + 16u] = a5 + bias1; }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 32u < p[1]) { y[(row0 + trow + 16u) * p[1] + col0 + tcol + 32u] = a6 + bias2; }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 48u < p[1]) { y[(row0 + trow + 16u) * p[1] + col0 + tcol + 48u] = a7 + bias3; }
    if (row0 + trow + 32u < p[0] && col0 + tcol < p[1]) { y[(row0 + trow + 32u) * p[1] + col0 + tcol] = a8 + bias0; }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 16u < p[1]) { y[(row0 + trow + 32u) * p[1] + col0 + tcol + 16u] = a9 + bias1; }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 32u < p[1]) { y[(row0 + trow + 32u) * p[1] + col0 + tcol + 32u] = a10 + bias2; }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 48u < p[1]) { y[(row0 + trow + 32u) * p[1] + col0 + tcol + 48u] = a11 + bias3; }
    if (row0 + trow + 48u < p[0] && col0 + tcol < p[1]) { y[(row0 + trow + 48u) * p[1] + col0 + tcol] = a12 + bias0; }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 16u < p[1]) { y[(row0 + trow + 48u) * p[1] + col0 + tcol + 16u] = a13 + bias1; }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 32u < p[1]) { y[(row0 + trow + 48u) * p[1] + col0 + tcol + 32u] = a14 + bias2; }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 48u < p[1]) { y[(row0 + trow + 48u) * p[1] + col0 + tcol + 48u] = a15 + bias3; }
}
"#;

/// FP16-weight counterpart of [`GEMM_64X64_F32`].
///
/// Weights are stored as `vec4<f16>` and widened to `vec4<f32>` before every
/// f32 FMA; activations, bias, accumulators and output stay f32. This halves
/// weight bandwidth without changing the arithmetic contract.
pub const GEMM_64X64_F16: &str = r#"
enable f16;
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;
var<workgroup> as_tile: array<f32, 16 * 65>;
var<workgroup> bs_tile: array<f32, 16 * 65>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let row0 = wid.x * BM;
    let col0 = wid.y * BN;
    let trow = li / 16u;
    let tcol = li % 16u;
    var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
    var a4 = 0.0; var a5 = 0.0; var a6 = 0.0; var a7 = 0.0;
    var a8 = 0.0; var a9 = 0.0; var a10 = 0.0; var a11 = 0.0;
    var a12 = 0.0; var a13 = 0.0; var a14 = 0.0; var a15 = 0.0;

    var kbase = 0u;
    loop {
        if (kbase >= p[2]) { break; }
        let load_row = li / 4u;
        let load_k4 = li % 4u;
        let mrow = row0 + load_row;
        let ncol = col0 + load_row;
        let k4 = p[2] / 4u;
        let k4base = kbase / 4u;
        var av = vec4<f32>(0.0);
        var bv = vec4<f32>(0.0);
        if (mrow < p[0] && k4base + load_k4 < k4) {
            av = x[mrow * k4 + k4base + load_k4];
        }
        if (ncol < p[1] && k4base + load_k4 < k4) {
            let bv_f16 = w[ncol * k4 + k4base + load_k4];
            bv = vec4<f32>(bv_f16);
        }
        let slot0 = (load_k4 * 4u) * 65u + load_row;
        as_tile[slot0] = av.x;
        bs_tile[slot0] = bv.x;
        as_tile[slot0 + 65u] = av.y;
        bs_tile[slot0 + 65u] = bv.y;
        as_tile[slot0 + 130u] = av.z;
        bs_tile[slot0 + 130u] = bv.z;
        as_tile[slot0 + 195u] = av.w;
        bs_tile[slot0 + 195u] = bv.w;
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            if (kbase + kk >= p[2]) { break; }
            let av0 = as_tile[kk * 65u + trow];
            let av1 = as_tile[kk * 65u + trow + 16u];
            let av2 = as_tile[kk * 65u + trow + 32u];
            let av3 = as_tile[kk * 65u + trow + 48u];
            let bv0 = bs_tile[kk * 65u + tcol];
            let bv1 = bs_tile[kk * 65u + tcol + 16u];
            let bv2 = bs_tile[kk * 65u + tcol + 32u];
            let bv3 = bs_tile[kk * 65u + tcol + 48u];
            a0 = fma(av0, bv0, a0); a1 = fma(av0, bv1, a1); a2 = fma(av0, bv2, a2); a3 = fma(av0, bv3, a3);
            a4 = fma(av1, bv0, a4); a5 = fma(av1, bv1, a5); a6 = fma(av1, bv2, a6); a7 = fma(av1, bv3, a7);
            a8 = fma(av2, bv0, a8); a9 = fma(av2, bv1, a9); a10 = fma(av2, bv2, a10); a11 = fma(av2, bv3, a11);
            a12 = fma(av3, bv0, a12); a13 = fma(av3, bv1, a13); a14 = fma(av3, bv2, a14); a15 = fma(av3, bv3, a15);
        }
        workgroupBarrier();
        kbase = kbase + BK;
    }
    var bias0 = 0.0;
    var bias1 = 0.0;
    var bias2 = 0.0;
    var bias3 = 0.0;
    if (p[3] == 1u && col0 + tcol < p[1]) { bias0 = b[col0 + tcol]; }
    if (p[3] == 1u && col0 + tcol + 16u < p[1]) { bias1 = b[col0 + tcol + 16u]; }
    if (p[3] == 1u && col0 + tcol + 32u < p[1]) { bias2 = b[col0 + tcol + 32u]; }
    if (p[3] == 1u && col0 + tcol + 48u < p[1]) { bias3 = b[col0 + tcol + 48u]; }
    if (row0 + trow < p[0] && col0 + tcol < p[1]) { y[(row0 + trow) * p[1] + col0 + tcol] = a0 + bias0; }
    if (row0 + trow < p[0] && col0 + tcol + 16u < p[1]) { y[(row0 + trow) * p[1] + col0 + tcol + 16u] = a1 + bias1; }
    if (row0 + trow < p[0] && col0 + tcol + 32u < p[1]) { y[(row0 + trow) * p[1] + col0 + tcol + 32u] = a2 + bias2; }
    if (row0 + trow < p[0] && col0 + tcol + 48u < p[1]) { y[(row0 + trow) * p[1] + col0 + tcol + 48u] = a3 + bias3; }
    if (row0 + trow + 16u < p[0] && col0 + tcol < p[1]) { y[(row0 + trow + 16u) * p[1] + col0 + tcol] = a4 + bias0; }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 16u < p[1]) { y[(row0 + trow + 16u) * p[1] + col0 + tcol + 16u] = a5 + bias1; }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 32u < p[1]) { y[(row0 + trow + 16u) * p[1] + col0 + tcol + 32u] = a6 + bias2; }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 48u < p[1]) { y[(row0 + trow + 16u) * p[1] + col0 + tcol + 48u] = a7 + bias3; }
    if (row0 + trow + 32u < p[0] && col0 + tcol < p[1]) { y[(row0 + trow + 32u) * p[1] + col0 + tcol] = a8 + bias0; }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 16u < p[1]) { y[(row0 + trow + 32u) * p[1] + col0 + tcol + 16u] = a9 + bias1; }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 32u < p[1]) { y[(row0 + trow + 32u) * p[1] + col0 + tcol + 32u] = a10 + bias2; }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 48u < p[1]) { y[(row0 + trow + 32u) * p[1] + col0 + tcol + 48u] = a11 + bias3; }
    if (row0 + trow + 48u < p[0] && col0 + tcol < p[1]) { y[(row0 + trow + 48u) * p[1] + col0 + tcol] = a12 + bias0; }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 16u < p[1]) { y[(row0 + trow + 48u) * p[1] + col0 + tcol + 16u] = a13 + bias1; }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 32u < p[1]) { y[(row0 + trow + 48u) * p[1] + col0 + tcol + 32u] = a14 + bias2; }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 48u < p[1]) { y[(row0 + trow + 48u) * p[1] + col0 + tcol + 48u] = a15 + bias3; }
}
"#;

/// Multi-row GEMV (`2 <= m < 16`, `k % 4 == 0`).
///
/// One WG owns one output column. Each of the 256 lanes reduces a disjoint
/// slice of K for *all* m rows, then a small shared reduction produces each
/// row's result. Weights are loaded from L2 once per K group and reused.
pub const GEMV_MULTI_F32: &str = r#"
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;
var<workgroup> red: array<f32, 256 * 16>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let col = wid.x;
    let groups = p[2] / 4u;
    var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;
    var acc4 = 0.0; var acc5 = 0.0; var acc6 = 0.0; var acc7 = 0.0;
    var acc8 = 0.0; var acc9 = 0.0; var acc10 = 0.0; var acc11 = 0.0;
    var acc12 = 0.0; var acc13 = 0.0; var acc14 = 0.0; var acc15 = 0.0;
    if (col < p[1]) {
        var g = li;
        loop {
            if (g >= groups) { break; }
            let wv = w[col * groups + g];
            if (p[0] > 0u) { let xv = x[g]; acc0 = acc0 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 1u) { let xv = x[groups + g]; acc1 = acc1 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 2u) { let xv = x[2u * groups + g]; acc2 = acc2 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 3u) { let xv = x[3u * groups + g]; acc3 = acc3 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 4u) { let xv = x[4u * groups + g]; acc4 = acc4 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 5u) { let xv = x[5u * groups + g]; acc5 = acc5 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 6u) { let xv = x[6u * groups + g]; acc6 = acc6 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 7u) { let xv = x[7u * groups + g]; acc7 = acc7 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 8u) { let xv = x[8u * groups + g]; acc8 = acc8 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 9u) { let xv = x[9u * groups + g]; acc9 = acc9 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 10u) { let xv = x[10u * groups + g]; acc10 = acc10 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 11u) { let xv = x[11u * groups + g]; acc11 = acc11 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 12u) { let xv = x[12u * groups + g]; acc12 = acc12 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 13u) { let xv = x[13u * groups + g]; acc13 = acc13 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 14u) { let xv = x[14u * groups + g]; acc14 = acc14 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            if (p[0] > 15u) { let xv = x[15u * groups + g]; acc15 = acc15 + xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w; }
            g = g + 256u;
        }
    }
    let accs = array<f32, 16>(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7,
                               acc8, acc9, acc10, acc11, acc12, acc13, acc14, acc15);
    for (var r = 0u; r < p[0]; r = r + 1u) { red[li * 16u + r] = accs[r]; }
    workgroupBarrier();
    if (col < p[1] && li < p[0]) {
        var sum = 0.0;
        for (var j = 0u; j < 256u; j = j + 1u) { sum = sum + red[j * 16u + li]; }
        if (p[3] == 1u) { sum = sum + b[col]; }
        y[li * p[1] + col] = sum;
    }
}
"#;

/// Causal conv1d in `[channels, time]` layout, one thread per output element.
///
/// `x[ci, t*stride + k*dilation - pad]`, out-of-range taps read 0. This is the
/// straightforward form: correct first, then tile it once the pipeline is whole.
pub const CONV1D_F32: &str = r#"
// 0=cin 1=cout 2=ks 3=dilation 4=stride 5=pad 6=t_in 7=t_out
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 8>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= p[1] * p[7]) { return; }
    let co = idx / p[7];
    let t = idx % p[7];
    var acc = 0.0;
    for (var ci = 0u; ci < p[0]; ci = ci + 1u) {
        for (var k = 0u; k < p[2]; k = k + 1u) {
            let src = i32(t * p[4] + k * p[3]) - i32(p[5]);
            if (src >= 0 && src < i32(p[6])) {
                let wv = w[(co * p[0] + ci) * p[2] + k];
                acc = acc + x[ci * p[6] + u32(src)] * wv;
            }
        }
    }
    y[co * p[7] + t] = acc + b[co];
}
"#;

/// `x + sin(exp(alpha) * x)^2 / (exp(beta) + 1e-9)` — SnakeBeta, in place.
pub const SNAKE_BETA_F32: &str = r#"
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> alpha: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 2>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= p[0] * p[1]) { return; }
    let c = idx / p[1];
    let v = x[idx];
    // alpha/beta arrive pre-exp'ed (they are per-channel constants) and the
    // square is a multiply: pow(sin(x), 2.0) compiles to the exp2/log2 slow
    // path, and exp() per element was 18 M exps for 96 channels' worth.
    let s = sin(v * alpha[c]);
    x[idx] = v + s * s / beta[c];
}
"#;

/// SnakeBeta on a channels-last tensor `[time, channels]`, in place.
///
/// Same arithmetic as [`SNAKE_BETA_F32`]; only the channel index differs
/// (`idx % channels` instead of `idx / time`). The decoder's residual units are
/// then free to stay channels-last end to end - the convolutions already are -
/// instead of paying two 72 MB transposes per convolution to hand elementwise
/// kernels a channels-first tensor.
pub const SNAKE_BETA_CL_F32: &str = r#"
// 0=time 1=channels
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> alpha: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 2>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= p[0] * p[1]) { return; }
    let c = idx % p[1];
    let v = x[idx];
    let s = sin(v * alpha[c]);
    x[idx] = v + s * s / beta[c];
}
"#;

/// `y += x` in place. A separate kernel because wgpu forbids binding one buffer
/// as both `read` and `read_write` inside a single dispatch, which the general
/// `ADD_F32` would need for an in-place residual.
pub const ADD_F32: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 1>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0]) { return; }
    y[i] = a[i] + b[i];
}
"#;

/// RVQ dequantise-and-sum: `out[d,t] = sum_k table[k][code[t,k]][d] / clamp(usage, eps)`.
///
/// One thread per (dim, t). The embedding tables are pre-divided on load? No —
/// the reference divides at decode time, so we do too, bit for bit.
pub const GATHER_SUM_F32: &str = r#"
// 0=dim 1=T 2=k_start 3=k_count 4=codebook_size 5=num_codebooks
@group(0) @binding(0) var<storage, read> codes: array<u32>;
@group(0) @binding(1) var<storage, read> tables: array<f32>;
@group(0) @binding(2) var<storage, read> usage: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 8>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 128u;
    let dim = p[0];
    let frames = p[1];
    if (idx >= dim * frames) { return; }
    let d = idx % dim;
    let t = idx / dim;
    var acc = 0.0;
    for (var k = 0u; k < p[3]; k = k + 1u) {
        let cb = p[2] + k;
        let code = codes[t * p[5] + cb];
        let slot = (cb - p[2]) * p[4] + code;
        acc = acc + tables[slot * dim + d] / max(usage[slot], 0.00001);
    }
    out[d * frames + t] = acc;
}
"#;

/// One quantiser layer: argmin over `norm2 - 2*dot` plus residual subtraction.
///
/// One workgroup per frame; the same 256 lanes reduce the codebook and then
/// subtract the chosen entry from the frame's residual vector. `dots` comes
/// from a GEMM in the same f32 order the CPU uses, so a nearest-code tie keeps
/// the lowest index on both backends.
pub const RVQ_ARGMIN_SUB_F32: &str = r#"
// 0=frames 1=dim 2=codebook_size 3=cb_index 4=num_quantizers
@group(0) @binding(0) var<storage, read> dots: array<f32>;
@group(0) @binding(1) var<storage, read> norm2: array<f32>;
@group(0) @binding(2) var<storage, read> table: array<f32>;
@group(0) @binding(3) var<storage, read_write> residual: array<f32>;
@group(0) @binding(4) var<storage, read_write> codes: array<u32>;
@group(0) @binding(5) var<storage, read> p: array<u32, 5>;
var<workgroup> best_d: array<f32, 256>;
var<workgroup> best_i: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let frame = wid.x;
    var local_d = 1.0e30;
    var local_i = p[2];
    if (frame < p[0]) {
        for (var j = li; j < p[2]; j = j + 256u) {
            let dist = norm2[j] - 2.0 * dots[frame * p[2] + j];
            if (dist < local_d || (dist == local_d && j < local_i)) {
                local_d = dist;
                local_i = j;
            }
        }
    }
    best_d[li] = local_d;
    best_i[li] = local_i;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (li < stride) {
            let a = best_d[li];
            let bb = best_d[li + stride];
            let ia = best_i[li];
            let ib = best_i[li + stride];
            if (bb < a || (bb == a && ib < ia)) {
                best_d[li] = bb;
                best_i[li] = ib;
            }
        }
        workgroupBarrier();
    }
    if (frame < p[0]) {
        let best = best_i[0];
        if (li == 0u) { codes[frame * p[4] + p[3]] = best; }
        for (var d = li; d < p[1]; d = d + 256u) {
            residual[frame * p[1] + d] = residual[frame * p[1] + d] - table[best * p[1] + d];
        }
    }
}
"#;

/// `[rows, cols] -> [cols, rows]`. Cheap here (T is small before the SEANet
/// stack) and keeps the graph honest about layouts.
pub const TRANSPOSE_F32: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let r = gid.x;
    let c = gid.y;
    if (r >= p[0] || c >= p[1]) { return; }
    y[c * p[0] + r] = x[r * p[1] + c];
}
"#;

/// Tiled 2-D transpose: both sides coalesced via a padded shared tile.
///
/// The naive one-element-per-thread kernel read x rows 752 KB apart - every
/// warp transaction fetched a full line for 4 used bytes (128x read
/// amplification), which cost ~2 s across the codec's 48 transposes.
pub const TRANSPOSE_TILED_F32: &str = r#"
// 0=rows 1=cols
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 2>;

var<workgroup> tile: array<f32, 17 * 16>;  // +1 padding: no bank conflicts

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r0 = wid.x * 16u;
    let c0 = wid.y * 16u;
    let r = r0 + lid.x;
    let c = c0 + lid.y;
    if (r < p[0] && c < p[1]) {
        tile[lid.x * 17u + lid.y] = x[r * p[1] + c];
    }
    workgroupBarrier();
    // write phase: consecutive threads take consecutive r (coalesced y writes)
    let i = lid.x;
    let j = lid.y;
    let rr = r0 + i;
    let cc = c0 + j;
    if (rr < p[0] && cc < p[1]) {
        y[cc * p[0] + rr] = tile[i * 17u + j];
    }
}
"#;

/// Row-wise RMSNorm: `y = x / sqrt(mean(x^2) + eps) * w`.
pub const RMS_NORM_F32: &str = r#"
// 0=rows 1=cols 2=eps(bits) 3=0
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 4>;
var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let cols = p[1];
    let row = wid.x;
    let lane = lid.x;
    let base = row * cols;
    var acc = 0.0;
    var c = lane;
    loop {
        if (c >= cols) { break; }
        let v = x[base + c];
        acc = acc + v * v;
        c = c + 64u;
    }
    partial[lane] = acc;
    workgroupBarrier();
    if (lane == 0u) {
        var total = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) { total = total + partial[i]; }
        let eps = bitcast<f32>(p[2]);
        partial[0] = inverseSqrt(total / f32(cols) + eps);
    }
    workgroupBarrier();
    let inv = partial[0];
    var c2 = lane;
    loop {
        if (c2 >= cols) { break; }
        y[base + c2] = x[base + c2] * inv * w[c2];
        c2 = c2 + 64u;
    }
}
"#;

/// Row-wise LayerNorm with affine: `y = (x - mean) / sqrt(var + eps) * w + b`.
pub const LAYER_NORM_F32: &str = r#"
// 0=rows 1=cols 2=eps(bits) 3=0
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;
var<workgroup> partial: array<f32, 64>;
var<workgroup> stats: array<f32, 2>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let cols = p[1];
    let base = wid.x * cols;
    let lane = lid.x;
    var sum = 0.0;
    var c = lane;
    loop {
        if (c >= cols) { break; }
        sum = sum + x[base + c];
        c = c + 64u;
    }
    partial[lane] = sum;
    workgroupBarrier();
    if (lane == 0u) {
        var total = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) { total = total + partial[i]; }
        stats[0] = total / f32(cols);
    }
    workgroupBarrier();
    let mean = stats[0];
    var sq = 0.0;
    var c2 = lane;
    loop {
        if (c2 >= cols) { break; }
        let d = x[base + c2] - mean;
        sq = sq + d * d;
        c2 = c2 + 64u;
    }
    partial[lane] = sq;
    workgroupBarrier();
    if (lane == 0u) {
        var total = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) { total = total + partial[i]; }
        let eps = bitcast<f32>(p[2]);
        stats[1] = inverseSqrt(total / f32(cols) + eps);
    }
    workgroupBarrier();
    let inv = stats[1];
    var c3 = lane;
    loop {
        if (c3 >= cols) { break; }
        y[base + c3] = (x[base + c3] - mean) * inv * w[c3] + b[c3];
        c3 = c3 + 64u;
    }
}
"#;

/// `y = silu(gate) * up`.
pub const SILU_MUL_F32: &str = r#"
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 1>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0]) { return; }
    let g = gate[i];
    y[i] = (g / (1.0 + exp(-g))) * up[i];
}
"#;

/// `x[.., c] *= scale[c]` on a `[rows, cols]` tensor.
pub const SCALE_COLS_F32: &str = r#"
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> scale: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 2>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0] * p[1]) { return; }
    x[i] = x[i] * scale[i % p[1]];
}
"#;

/// `y = a + scale * b` (residual with a learned per-channel gate).
pub const ADD_SCALED_F32: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> scale: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0] * p[1]) { return; }
    let c = i % p[1];
    y[i] = a[i] + scale[c] * b[i];
}
"#;

/// Rotary position embedding, rotate-half form, applied in place to `[T, H*D]`.
pub const ROPE_F32: &str = r#"
// 0=T 1=heads 2=head_dim 3=theta(bits)
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let d = p[2];
    let h = p[1];
    let half = d / 2u;
    let total = p[0] * h * half;
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= total) { return; }
    let j = i % half;              // rotary pair index
    let t = i / (h * half);        // position
    let theta = bitcast<f32>(p[3]);
    let freq = pow(theta, -2.0 * f32(j) / f32(d));
    let angle = f32(t) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let base = t * h * d + (i / half % h) * d;
    let a = x[base + j];
    let b = x[base + j + half];
    x[base + j] = a * c - b * s;
    x[base + j + half] = b * c + a * s;
}
"#;

/// Causal attention with a sliding window, `[T, H*D]` in and out.
///
/// One workgroup per (query, head). Lanes split the score pass across keys and
/// each lane writes one output element. Nothing is written back to workgroup
/// memory after the barrier: every lane recomputes exp() locally, which removes
/// a genuine write/read race.
///
/// `scores` holds one span, so it must cover the longest span any caller asks
/// for. The codec passes its 72-frame sliding window, but the backbone prefill
/// passes the whole prompt (`window = frames`), i.e. up to the model's context
/// limit - the array used to be 256 entries and silently corrupted workgroup
/// memory for any prompt longer than that (a 500-token text already did).
pub const ATTENTION_F32: &str = r#"
// 0=T 1=heads 2=head_dim 3=window 4=kv_heads (0 = expanded layout)
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 5>;
// MAX_CONTEXT = 2048 (crate::lm::MAX_CONTEXT); the host rejects longer requests.
var<workgroup> scores: array<f32, 2048>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let heads = p[1];
    let d = p[2];
    let window = p[3];
    let kv_heads = p[4];
    let row = wid.x;
    let qpos = row / heads;
    let head = row % heads;
    let lane = lid.x;
    let start = select(0u, qpos + 1u - window, qpos + 1u > window);
    let span = qpos + 1u - start;
    let stride = heads * d;
    // select() evaluates both arms: avoid a divide by zero when kv_heads = 0.
    let group = max(heads / max(kv_heads, 1u), 1u);
    let kv_stride = select(stride, kv_heads * d, kv_heads != 0u);
    let kv_head = select(head, head / group, kv_heads != 0u);
    let qbase = qpos * stride + head * d;
    let scale = inverseSqrt(f32(d));

    var kk = lane;
    loop {
        if (kk >= span) { break; }
        let kpos = start + kk;
        let kbase = kpos * kv_stride + kv_head * d;
        var acc = 0.0;
        for (var i = 0u; i < d; i = i + 1u) {
            acc = acc + q[qbase + i] * k[kbase + i];
        }
        scores[kk] = acc * scale;
        kk = kk + 64u;
    }
    workgroupBarrier();

    var maxs = -1e30;
    for (var i = 0u; i < span; i = i + 1u) { maxs = max(maxs, scores[i]); }
    var sum = 0.0;
    for (var i = 0u; i < span; i = i + 1u) { sum = sum + exp(scores[i] - maxs); }
    let inv_sum = 1.0 / sum;

    if (lane < d) {
        var acc = 0.0;
        for (var j = 0u; j < span; j = j + 1u) {
            acc = acc + exp(scores[j] - maxs) * v[(start + j) * kv_stride + kv_head * d + lane];
        }
        out[qbase + lane] = acc * inv_sum;
    }
}
"#;

/// Tiled online-softmax causal attention for `head_dim == 64`.
///
/// One workgroup owns one `(query, head)` row. The 64 lanes own the 64 key
/// slots of one 64-key tile; each tile is reduced for max and sum in shared
/// memory, so workgroup storage is constant instead of the old `scores[2048]`.
pub const FLASH_ATTENTION_F32: &str = r#"
// 0=T 1=heads 2=head_dim 3=window 4=kv_heads (0 = expanded layout)
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 5>;

var<workgroup> qs: array<f32, 64>;
var<workgroup> tile_w: array<f32, 64>;
var<workgroup> red: array<f32, 64>;
var<workgroup> red2: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let heads = p[1];
    let d = p[2];
    let window = p[3];
    let kv_heads = p[4];
    let row = wid.x;
    let qpos = row / heads;
    let head = row % heads;
    let t = lid.x;
    let start = select(0u, qpos + 1u - window, qpos + 1u > window);
    let span = qpos + 1u - start;
    let stride = heads * d;
    let group = max(heads / max(kv_heads, 1u), 1u);
    let kv_stride = select(stride, kv_heads * d, kv_heads != 0u);
    let kv_head = select(head, head / group, kv_heads != 0u);
    let qbase = qpos * stride + head * d;
    let scale = inverseSqrt(f32(d));

    qs[t] = 0.0;
    if (t < d) { qs[t] = q[qbase + t]; }
    workgroupBarrier();

    var m_prev = -1e30;
    var l_val = 0.0;
    var acc_v = 0.0;
    for (var base = 0u; base < span; base = base + 64u) {
        let kk = base + t;
        var score = -1e30;
        if (kk < span) {
            let kbase = (start + kk) * kv_stride + kv_head * d;
            var dot = 0.0;
            for (var i = 0u; i < d; i = i + 1u) {
                dot = dot + qs[i] * k[kbase + i];
            }
            score = dot * scale;
        }
        red[t] = score;
        workgroupBarrier();
        for (var stride2 = 32u; stride2 > 0u; stride2 = stride2 >> 1u) {
            if (t < stride2) { red[t] = max(red[t], red[t + stride2]); }
            workgroupBarrier();
        }
        let tile_max = red[0];
        let new_max = max(m_prev, tile_max);
        var rescale = 0.0;
        if (base > 0u) { rescale = exp(m_prev - new_max); }
        var w_t = 0.0;
        if (kk < span) { w_t = exp(score - new_max); }
        tile_w[t] = w_t;
        workgroupBarrier();
        red2[t] = w_t;
        workgroupBarrier();
        for (var stride2 = 32u; stride2 > 0u; stride2 = stride2 >> 1u) {
            if (t < stride2) { red2[t] = red2[t] + red2[t + stride2]; }
            workgroupBarrier();
        }
        let tile_sum = red2[0];
        workgroupBarrier();
        l_val = l_val * rescale + tile_sum;
        acc_v = acc_v * rescale;
        let count = min(64u, span - base);
        for (var u = 0u; u < count; u = u + 1u) {
            acc_v = acc_v + tile_w[u] * v[(start + base + u) * kv_stride + kv_head * d + t];
        }
        workgroupBarrier();
        m_prev = new_max;
        workgroupBarrier();
    }
    if (t < d) { out[qbase + t] = acc_v / l_val; }
}
"#;

/// FP16 K/V counterpart of [`FLASH_ATTENTION_F32`].
///
/// All loads are widened to f32 before dot products, online softmax and V
/// accumulation; softmax state, q staging and output stay f32.
pub const FLASH_ATTENTION_F16: &str = r#"
enable f16;
// 0=T 1=heads 2=head_dim 3=window 4=kv_heads (0 = expanded layout)
@group(0) @binding(0) var<storage, read> q: array<f16>;
@group(0) @binding(1) var<storage, read> k: array<f16>;
@group(0) @binding(2) var<storage, read> v: array<f16>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 5>;

var<workgroup> qs: array<f32, 64>;
var<workgroup> tile_w: array<f32, 64>;
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let heads = p[1];
    let d = p[2];
    let window = p[3];
    let kv_heads = p[4];
    let row = wid.x;
    let qpos = row / heads;
    let head = row % heads;
    let t = lid.x;
    let start = select(0u, qpos + 1u - window, qpos + 1u > window);
    let span = qpos + 1u - start;
    let stride = heads * d;
    let group = max(heads / max(kv_heads, 1u), 1u);
    let kv_stride = select(stride, kv_heads * d, kv_heads != 0u);
    let kv_head = select(head, head / group, kv_heads != 0u);
    let qbase = qpos * stride + head * d;
    let scale = inverseSqrt(f32(d));

    qs[t] = 0.0;
    if (t < d) { qs[t] = f32(q[qbase + t]); }
    workgroupBarrier();

    var m_prev = -1e30;
    var l_val = 0.0;
    var acc_v = 0.0;
    for (var base = 0u; base < span; base = base + 64u) {
        let kk = base + t;
        var score = -1e30;
        if (kk < span) {
            let kbase = (start + kk) * kv_stride + kv_head * d;
            var dot = 0.0;
            for (var i = 0u; i < d; i = i + 1u) {
                dot = dot + qs[i] * f32(k[kbase + i]);
            }
            score = dot * scale;
        }
        red[t] = score;
        workgroupBarrier();
        for (var stride2 = 32u; stride2 > 0u; stride2 = stride2 >> 1u) {
            if (t < stride2) { red[t] = max(red[t], red[t + stride2]); }
            workgroupBarrier();
        }
        let tile_max = red[0];
        let new_max = max(m_prev, tile_max);
        var rescale = 0.0;
        if (base > 0u) { rescale = exp(m_prev - new_max); }
        var w_t = 0.0;
        if (kk < span) { w_t = exp(score - new_max); }
        tile_w[t] = w_t;
        workgroupBarrier();
        red[t] = w_t;
        workgroupBarrier();
        for (var stride2 = 32u; stride2 > 0u; stride2 = stride2 >> 1u) {
            if (t < stride2) { red[t] = red[t] + red[t + stride2]; }
            workgroupBarrier();
        }
        let tile_sum = red[0];
        workgroupBarrier();
        l_val = l_val * rescale + tile_sum;
        acc_v = acc_v * rescale;
        let count = min(64u, span - base);
        for (var u = 0u; u < count; u = u + 1u) {
            acc_v = acc_v + tile_w[u] * f32(v[(start + base + u) * kv_stride + kv_head * d + t]);
        }
        workgroupBarrier();
        m_prev = new_max;
        workgroupBarrier();
    }
    if (t < d) { out[qbase + t] = acc_v / l_val; }
}
"#;

/// Subgroup twin of [`FLASH_ATTENTION_F32`]. Subgroup max/add reduce each
/// 64-key tile before a small shared-memory merge across subgroups; no
/// `enable subgroups;` directive is used (wgpu 30 enables it via `Features`).
pub const FLASH_ATTENTION_SG_F32: &str = r#"
// 0=T 1=heads 2=head_dim 3=window 4=kv_heads (0 = expanded layout)
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 5>;

var<workgroup> qs: array<f32, 64>;
var<workgroup> tile_w: array<f32, 64>;
var<workgroup> sg_max: array<f32, 16>;
var<workgroup> sg_sum: array<f32, 16>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_size) sg: u32,
        @builtin(subgroup_invocation_id) sl: u32) {
    let heads = p[1];
    let d = p[2];
    let window = p[3];
    let kv_heads = p[4];
    let row = wid.x;
    let qpos = row / heads;
    let head = row % heads;
    let t = lid.x;
    let sid = t / sg;
    let ns = (63u + sg) / sg;
    let start = select(0u, qpos + 1u - window, qpos + 1u > window);
    let span = qpos + 1u - start;
    let stride = heads * d;
    let group = max(heads / max(kv_heads, 1u), 1u);
    let kv_stride = select(stride, kv_heads * d, kv_heads != 0u);
    let kv_head = select(head, head / group, kv_heads != 0u);
    let qbase = qpos * stride + head * d;
    let scale = inverseSqrt(f32(d));

    qs[t] = 0.0;
    if (t < d) { qs[t] = q[qbase + t]; }
    workgroupBarrier();

    var m_prev = -1e30;
    var l_val = 0.0;
    var acc_v = 0.0;
    for (var base = 0u; base < span; base = base + 64u) {
        let kk = base + t;
        var score = -1e30;
        if (kk < span) {
            let kbase = (start + kk) * kv_stride + kv_head * d;
            var dot = 0.0;
            for (var i = 0u; i < d; i = i + 1u) {
                dot = dot + qs[i] * k[kbase + i];
            }
            score = dot * scale;
        }
        let sg_mx = subgroupMax(score);
        if (sl == 0u && sid < 16u) { sg_max[sid] = sg_mx; }
        workgroupBarrier();
        var tile_max = -1e30;
        for (var j = 0u; j < ns; j = j + 1u) { tile_max = max(tile_max, sg_max[j]); }
        let new_max = max(m_prev, tile_max);
        var rescale = 0.0;
        if (base > 0u) { rescale = exp(m_prev - new_max); }
        var w_t = 0.0;
        if (kk < span) { w_t = exp(score - new_max); }
        tile_w[t] = w_t;
        let sg_sm = subgroupAdd(w_t);
        if (sl == 0u && sid < 16u) { sg_sum[sid] = sg_sm; }
        workgroupBarrier();
        var tile_sum = 0.0;
        for (var j = 0u; j < ns; j = j + 1u) { tile_sum = tile_sum + sg_sum[j]; }
        workgroupBarrier();
        l_val = l_val * rescale + tile_sum;
        acc_v = acc_v * rescale;
        let count = min(64u, span - base);
        for (var u = 0u; u < count; u = u + 1u) {
            acc_v = acc_v + tile_w[u] * v[(start + base + u) * kv_stride + kv_head * d + t];
        }
        workgroupBarrier();
        m_prev = new_max;
        workgroupBarrier();
    }
    if (t < d) { out[qbase + t] = acc_v / l_val; }
}
"#;

/// Depthwise causal conv1d (`groups == channels`): `y[c,t] = sum_k x[c,t+k-pad] w[c,k] + b[c]`.
pub const CONV1D_DW_F32: &str = r#"
// 0=channels 1=ks 2=pad 3=t_in 4=t_out
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 8>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= p[0] * p[4]) { return; }
    let c = idx / p[4];
    let t = idx % p[4];
    var acc = 0.0;
    for (var k = 0u; k < p[1]; k = k + 1u) {
        let src = i32(t) + i32(k) - i32(p[2]);
        if (src >= 0 && src < i32(p[3])) {
            acc = acc + x[c * p[3] + u32(src)] * w[c * p[1] + k];
        }
    }
    y[c * p[4] + t] = acc + b[c];
}
"#;

/// Transposed conv1d, causal form: `y[co, t*S + k] += x[ci, t] * w[ci, co, k]`,
/// then the reference trims `kernel - stride` samples from the right.
///
/// Weight layout is PyTorch's `ConvTranspose1d`: `[in, out, kernel]`.
pub const CONV_TRANSPOSE_F32: &str = r#"
// 0=cin 1=cout 2=ks 3=stride 4=t_in 5=t_out
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 8>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= p[1] * p[5]) { return; }
    let co = idx / p[5];
    let j = idx % p[5];
    var acc = 0.0;
    for (var k = 0u; k < p[2]; k = k + 1u) {
        let num = i32(j) - i32(k);
        if (num < 0) { continue; }
        if (num % i32(p[3]) != 0) { continue; }
        let t = u32(num) / p[3];
        if (t >= p[4]) { continue; }
        for (var ci = 0u; ci < p[0]; ci = ci + 1u) {
            acc = acc + x[ci * p[4] + t] * w[(ci * p[1] + co) * p[2] + k];
        }
    }
    y[co * p[5] + j] = acc + b[co];
}
"#;

/// Phased transposed conv1d for the codec's upsampling shapes (`ks == taps*stride`).
///
/// Output `t = m*stride + q` reads only input samples `m-tap` with kernel tap
/// `q + tap*stride`, so each `(co, q)` pair is an independent contiguous stream:
/// no modulo, no gather, and 32 m-accumulators per thread give the FMA pipeline
/// something to chew on (the naive kernel above is one accumulator + modulo per
/// output, measured 16-25 GFLOP/s on the P104). Weights are pre-packed on the
/// host as `[(co*stride + q)*taps*cin + tap*cin + ci]` - one cache line's worth
/// of broadcast reads per input channel per thread.
/// Scatter for the phased transposed conv: `out[co][m*stride+q] = y[m][co*stride+q]`.
///
/// The convolution itself is the register-blocked causal one (`CONV1D_REG8_F32`
/// with `cout := cout*stride`, tap order reversed in the packed weight): a
/// transposed conv with `ks == stride * taps` is `taps`-tap causal conv on the
/// phase rows, and reusing that kernel is what took the codec's upsampling from
/// ~50 GFLOP/s to the same rate as its forward convolutions.
pub const PHASED_INTERLEAVE_F32: &str = r#"
// 0=rows(cout*stride) 1=stride 2=t_in
@group(0) @binding(0) var<storage, read> y: array<f32>;        // [t_in, rows]
@group(0) @binding(1) var<storage, read_write> out: array<f32>; // [rows/stride, t_in*stride]
@group(0) @binding(2) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    let cout = p[0] / p[1];
    if (i >= cout * p[2]) { return; }
    let co = i / p[2];
    let m = i % p[2];
    let src = m * p[0] + co * p[1];
    let dst = co * p[2] * p[1] + m * p[1];
    for (var q = 0u; q < p[1]; q = q + 1u) {
        out[dst + q] = y[src + q];
    }
}
"#;

/// Exact GELU (`erf` form; A&S 7.1.26 for erf, max error ~1.5e-7).
pub const GELU_F32: &str = r#"
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> p: array<u32, 1>;

fn erf_approx(v: f32) -> f32 {
    let s = select(-1.0, 1.0, v >= 0.0);
    let ax = abs(v);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return s * y;
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0]) { return; }
    let v = x[i];
    x[i] = 0.5 * v * (1.0 + erf_approx(v * 0.70710678));
}
"#;

/// `y = x`, used by [`crate::device::Device::copy`].
/// `y[dst_off .. dst_off+len] = x[src_off .. src_off+len]` (chunk splicing).
pub const COPY_RANGE_F32: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0]) { return; }
    y[p[2] + i] = x[p[1] + i];
}
"#;

/// `y[0..len] = value`, 4 stores per thread.
///
/// `Device::zeros` used to reach the device by uploading a host-side zero vec
/// through `queue.write_buffer`: at codec block-4 sizes that is a 72 MB copy over
/// a x1 PCIe link (~2 GB/s measured) for data the GPU could write itself in a
/// fraction of a millisecond.
pub const FILL_F32: &str = r#"
@group(0) @binding(0) var<storage, read_write> y: array<f32>;
@group(0) @binding(1) var<storage, read> p: array<u32, 2>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let base = (gid.x + gid.y * nwg.x * 128u) * 4u;
    let v = bitcast<f32>(p[1]);
    if (base + 3u < p[0]) {
        y[base] = v;
        y[base + 1u] = v;
        y[base + 2u] = v;
        y[base + 3u] = v;
    } else {
        for (var i = base; i < p[0]; i = i + 1u) { y[i] = v; }
    }
}
"#;

pub const COPY_F32: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 1>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0]) { return; }
    y[i] = x[i];
}
"#;

/// Fused decode-step attention block: RMSNorm -> qkv projection -> rope ->
/// KV-cache append -> attention, one workgroup per query head (the GPU twin of
/// `cpu_ops::qkv_attend_bf16`). The heads sharing a KV head re-project its rows
/// (128 dots duplicated - cheaper than a barrier). Cache layout, rope and score
/// accumulation order match the unfused kernels, so results are bit-identical.
pub const QKV_ATTEND_F32: &str = r#"
// 0=q_rows 1=kv_rows 2=head_dim 3=position 4=heads 5=compact_kv
//
// `scores` is one span over the KV cache: it used to be 1024 entries while
// `len = position + 1` runs to the model's 2048-position context, so every
// generation past frame ~1024 wrote out of bounds and the output stopped being
// reproducible (the same command produced 467 or 1168 frames on this card).
@group(0) @binding(0) var<storage, read> qkv: array<f32>;      // [q_rows + 2*kv_rows]
@group(0) @binding(1) var<storage, read_write> cache_k: array<f32>; // [cap, q_rows]
@group(0) @binding(2) var<storage, read_write> cache_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> attended: array<f32>; // [q_rows]
@group(0) @binding(4) var<storage, read> cos_t: array<f32>;    // [cap, head_dim]
@group(0) @binding(5) var<storage, read> sin_t: array<f32>;
@group(0) @binding(6) var<storage, read> p: array<u32, 6>;

var<workgroup> qs: array<f32, 64>;
var<workgroup> ks: array<f32, 64>;
// MAX_CONTEXT wide (crate::lm::MAX_CONTEXT); the host rejects longer requests.
var<workgroup> scores: array<f32, 2048>;
var<workgroup> red123: array<f32, 1>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let head = wid.x;
    let hd = p[2];   // head_dim (p[1] is kv_rows)
    let t = lid.x;
    let qo = head * hd;
    let kvh = head / (p[0] / p[1]);  // heads / kv_heads

    // Load this head's projected q and its kv head's k/v rows.
    qs[t] = qkv[qo + t];
    ks[t] = qkv[p[0] + kvh * hd + t];
    let vv = qkv[p[0] + p[1] + kvh * hd + t];

    // Rotate-half rope inside the 64-dim head (t < 32 owns the (j, j+32) pair).
    // The cos/sin table covers every position; this layer reads row `p[2]`.
    workgroupBarrier();
    if (t < hd / 2u) {
        let c = cos_t[p[3] * hd + t];
        let sn = sin_t[p[3] * hd + t];
        let ha = qs[t]; let hb = qs[t + hd / 2u];
        qs[t] = ha * c - hb * sn;
        qs[t + hd / 2u] = hb * c + ha * sn;
        let ka = ks[t]; let kb = ks[t + hd / 2u];
        ks[t] = ka * c - kb * sn;
        ks[t + hd / 2u] = kb * c + ka * sn;
    }
    workgroupBarrier();

    // Append to the cache at this position. Compact GQA: only the first query
    // head of each group writes the shared KV head; the expanded layout keeps
    // one disjoint row per query head. Both hold the identical k/v values.
    let compact = p[5] != 0u;
    // AUDIO geometry always has kv_rows > 0; the select guard avoids a
    // potential divide by zero from the non-compiled-away second arm.
    let group = max(p[0] / max(p[1], 1u), 1u);
    let cache_head = select(qo, kvh * hd, compact);
    let cache_stride = select(p[0], p[1], compact);
    let off = p[3] * cache_stride + cache_head;
    if (!compact || head % group == 0u) {
        cache_k[off + t] = ks[t];
        cache_v[off + t] = vv;
    }
    // The rows just written are read back below (key `position` included), so the
    // barrier has to order *storage* accesses, not only workgroup memory.
    workgroupBarrier();
    storageBarrier();

    // Attention over rows 0..=position: scores in shared, softmax in thread 0,
    // weighted sum per thread over this head's value slice.
    let len = p[3] + 1u;
    let scale = 1.0 / sqrt(f32(hd));
    for (var j = t; j < len; j = j + 64u) {
        var acc = 0.0;
        for (var i = 0u; i < hd; i = i + 1u) { acc = acc + qs[i] * cache_k[j * cache_stride + cache_head + i]; }
        scores[j] = acc * scale;
    }
    workgroupBarrier();
    if (t == 0u) {
        var maxs = -1e30;
        for (var j = 0u; j < len; j = j + 1u) { maxs = max(maxs, scores[j]); }
        var sum = 0.0;
        for (var j = 0u; j < len; j = j + 1u) {
            let e = exp(scores[j] - maxs);
            scores[j] = e;
            sum = sum + e;
        }
        red123[0u] = 1.0 / sum;
    }
    workgroupBarrier();
    let inv_sum = red123[0u];
    if (t < hd) {
        var acc = 0.0;
        for (var j = 0u; j < len; j = j + 1u) {
            acc = acc + scores[j] * cache_v[j * cache_stride + cache_head + t];
        }
        attended[qo + t] = acc * inv_sum;
    }
}
"#;

/// Single-dispatch compact-GQA decode attention with a parallel tiled online
/// softmax. One workgroup per query head; only the first head of each KV group
/// writes the shared KV row, and the current row is read from `ks`/`vv` so the
/// dispatch has no cross-workgroup race.
pub const QKV_ATTEND_COMPACT_F32: &str = r#"
// 0=q_rows 1=kv_rows 2=head_dim 3=position 4=heads 5=unused
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> cache_k: array<f32>;
@group(0) @binding(2) var<storage, read_write> cache_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> attended: array<f32>;
@group(0) @binding(4) var<storage, read> cos_t: array<f32>;
@group(0) @binding(5) var<storage, read> sin_t: array<f32>;
@group(0) @binding(6) var<storage, read> p: array<u32, 6>;

const TILE: u32 = 64u;
var<workgroup> qs: array<f32, 64>;
var<workgroup> ks: array<f32, 64>;
var<workgroup> red: array<f32, 64>;
var<workgroup> tile_w: array<f32, 64>;

fn tile_reduce_max(t: u32, value: f32) -> f32 {
    red[t] = value;
    workgroupBarrier();
    var stride = TILE / 2u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) { red[t] = max(red[t], red[t + stride]); }
        workgroupBarrier();
        stride = stride / 2u;
    }
    workgroupBarrier();
    return red[0];
}
fn tile_reduce_sum(t: u32, value: f32) -> f32 {
    red[t] = value;
    workgroupBarrier();
    var stride = TILE / 2u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) { red[t] = red[t] + red[t + stride]; }
        workgroupBarrier();
        stride = stride / 2u;
    }
    workgroupBarrier();
    return red[0];
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let hd = p[2];
    let t = lid.x;
    let head = wid.x;
    let group = max(p[0] / max(p[1], 1u), 1u);
    let kvh = head / group;
    let kvh_dim = kvh * hd;
    let kv_base = p[0] + kvh_dim;
    let v_base = p[0] + p[1] + kvh_dim;
    let qo = head * hd;
    let pos = p[3];
    let len = pos + 1u;
    let scale = inverseSqrt(f32(hd));
    let kv_stride = p[1];

    qs[t] = qkv[qo + t];
    ks[t] = qkv[kv_base + t];
    let vv_t = qkv[v_base + t];
    workgroupBarrier();
    if (t < hd / 2u) {
        let c = cos_t[pos * hd + t];
        let sn = sin_t[pos * hd + t];
        let qa = qs[t]; let qb = qs[t + hd / 2u];
        qs[t] = qa * c - qb * sn;
        qs[t + hd / 2u] = qb * c + qa * sn;
        let ka = ks[t]; let kb = ks[t + hd / 2u];
        ks[t] = ka * c - kb * sn;
        ks[t + hd / 2u] = kb * c + ka * sn;
    }
    workgroupBarrier();
    if (head % group == 0u) {
        cache_k[pos * kv_stride + kvh_dim + t] = ks[t];
        cache_v[pos * kv_stride + kvh_dim + t] = vv_t;
    }

    var maxv = -1e30;
    var l_val = 0.0;
    var acc_v = 0.0;
    for (var base = 0u; base < len; base = base + TILE) {
        let j = base + t;
        var score = -1e30;
        if (j < len) {
            var dot = 0.0;
            for (var i = 0u; i < hd; i = i + 1u) {
                let k_val = select(cache_k[j * kv_stride + kvh_dim + i], ks[i], j == pos);
                dot = dot + qs[i] * k_val;
            }
            score = dot * scale;
        }
        let tile_max = tile_reduce_max(t, score);
        let new_max = max(maxv, tile_max);
        let rescale = select(0.0, exp(maxv - new_max), base > 0u);
        let w_t = select(0.0, exp(score - new_max), j < len);
        tile_w[t] = w_t;
        let tile_sum = tile_reduce_sum(t, w_t);
        l_val = l_val * rescale + tile_sum;
        acc_v = acc_v * rescale;
        workgroupBarrier();
        let count = min(TILE, len - base);
        for (var u = 0u; u < count; u = u + 1u) {
            let v_val = select(cache_v[(base + u) * kv_stride + kvh_dim + t], vv_t, base + u == pos);
            acc_v = acc_v + tile_w[u] * v_val;
        }
        maxv = new_max;
        workgroupBarrier();
    }
    attended[qo + t] = acc_v / l_val;
}
"#;

pub const QKV_ATTEND_COMPACT_SG_F32: &str = r#"
// 0=q_rows 1=kv_rows 2=head_dim 3=position 4=heads 5=unused
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> cache_k: array<f32>;
@group(0) @binding(2) var<storage, read_write> cache_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> attended: array<f32>;
@group(0) @binding(4) var<storage, read> cos_t: array<f32>;
@group(0) @binding(5) var<storage, read> sin_t: array<f32>;
@group(0) @binding(6) var<storage, read> p: array<u32, 6>;

const TILE: u32 = 64u;
var<workgroup> qs: array<f32, 64>;
var<workgroup> ks: array<f32, 64>;
var<workgroup> sg_max: array<f32, 16>;
var<workgroup> sg_sum: array<f32, 16>;
var<workgroup> tile_w: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_size) sg: u32, @builtin(subgroup_invocation_id) sl: u32) {
    let hd = p[2];
    let t = lid.x;
    let head = wid.x;
    let group = max(p[0] / max(p[1], 1u), 1u);
    let kvh = head / group;
    let kvh_dim = kvh * hd;
    let kv_base = p[0] + kvh_dim;
    let v_base = p[0] + p[1] + kvh_dim;
    let qo = head * hd;
    let pos = p[3];
    let len = pos + 1u;
    let scale = inverseSqrt(f32(hd));
    let kv_stride = p[1];
    let sid = t / sg;

    qs[t] = qkv[qo + t];
    ks[t] = qkv[kv_base + t];
    workgroupBarrier();
    if (t < hd / 2u) {
        let c = cos_t[pos * hd + t];
        let sn = sin_t[pos * hd + t];
        let qa = qs[t]; let qb = qs[t + hd / 2u];
        qs[t] = qa * c - qb * sn;
        qs[t + hd / 2u] = qb * c + qa * sn;
        let ka = ks[t]; let kb = ks[t + hd / 2u];
        ks[t] = ka * c - kb * sn;
        ks[t + hd / 2u] = kb * c + ka * sn;
    }
    workgroupBarrier();
    let vv_t = qkv[v_base + t];

    if (head % group == 0u) {
        cache_k[pos * kv_stride + kvh_dim + t] = ks[t];
        cache_v[pos * kv_stride + kvh_dim + t] = vv_t;
    }

    var m_prev = -1e30;
    var l_val = 0.0;
    var acc_v = 0.0;
    for (var base = 0u; base < len; base = base + TILE) {
        let j = base + t;
        var score = -1e30;
        if (j < len) {
            var dot = 0.0;
            for (var i = 0u; i < hd; i = i + 1u) {
                let k_val = select(cache_k[j * kv_stride + kvh_dim + i], ks[i], j == pos);
                dot = dot + qs[i] * k_val;
            }
            score = dot * scale;
        }
        let sg_mx = subgroupMax(score);
        if (sl == 0u && sid < 16u) { sg_max[sid] = sg_mx; }
        workgroupBarrier();
        var tile_max = -1e30;
        let ns = (63u + sg) / sg;
        for (var k = 0u; k < ns; k = k + 1u) { tile_max = max(tile_max, sg_max[k]); }
        let new_max = max(m_prev, tile_max);
        let rescale = select(0.0, exp(m_prev - new_max), base > 0u);
        let w_t = select(0.0, exp(score - new_max), j < len);
        tile_w[t] = w_t;
        let sg_sm = subgroupAdd(w_t);
        if (sl == 0u && sid < 16u) { sg_sum[sid] = sg_sm; }
        workgroupBarrier();
        var tile_sum = 0.0;
        for (var k = 0u; k < ns; k = k + 1u) { tile_sum = tile_sum + sg_sum[k]; }
        l_val = l_val * rescale + tile_sum;
        acc_v = acc_v * rescale;
        workgroupBarrier();
        let count = min(TILE, len - base);
        for (var u = 0u; u < count; u = u + 1u) {
            let v_val = select(cache_v[(base + u) * kv_stride + kvh_dim + t], vv_t, base + u == pos);
            acc_v = acc_v + tile_w[u] * v_val;
        }
        m_prev = new_max;
        workgroupBarrier();
    }
    attended[qo + t] = acc_v / l_val;
}
"#;

/// FP16-weight counterpart of [`CONV1D_CL_SNAKE_F32`].
///
/// Weight loads are explicitly widened to f32 before any FMA; activations,
/// Snake parameters, bias and output remain f32. The coalesced 4x4 tile layout
/// is identical to the F32 kernel.
pub const CONV1D_CL_SNAKE_F16: &str = r#"
enable f16;
// 0=cin
// 0=cin 1=cout 2=ks 3=dilation 4=stride 5=pad 6=t_in 7=t_out
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f16>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> alpha: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read> p: array<u32, 9>;
// p[8] == 1u enables the SnakeBeta form (otherwise raw x is staged).

const TT: u32 = 64u;
const CT: u32 = 64u;
const CI: u32 = 16u;
const PAD: u32 = 129u;
// 16 channels x 129 padded timesteps = 8,256 B, plus a 16 x 65 weight tile
// (4,160 B), together 12,416 B <= 16 KiB.
var<workgroup> stage: array<f32, 16 * 129>;
var<workgroup> w_tile: array<f32, 16 * 65>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) tid: u32,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let t0 = wid.x * TT;
    let co0 = wid.y * CT;
    let trow = lid.y;
    let tcol = lid.x;
    let span = (p[2] - 1u) * p[3] + 1u;
    let win_len = TT * p[4] + span;

    var a00: f32 = 0.0;
    var a01: f32 = 0.0;
    var a02: f32 = 0.0;
    var a03: f32 = 0.0;
    var a10: f32 = 0.0;
    var a11: f32 = 0.0;
    var a12: f32 = 0.0;
    var a13: f32 = 0.0;
    var a20: f32 = 0.0;
    var a21: f32 = 0.0;
    var a22: f32 = 0.0;
    var a23: f32 = 0.0;
    var a30: f32 = 0.0;
    var a31: f32 = 0.0;
    var a32: f32 = 0.0;
    var a33: f32 = 0.0;

    let chunks = (p[0] + CI - 1u) / CI;
    for (var c0 = 0u; c0 < chunks; c0 = c0 + 1u) {
        for (var i = tid; i < CI * win_len; i = i + 256u) {
            let ci_local = i % CI;
            let j = i / CI;
            let ci = c0 * CI + ci_local;
            var value = 0.0;
            if (ci < p[0]) {
                let src = i32(t0 * p[4]) + i32(j) - i32(p[5]);
                if (src >= 0 && src < i32(p[6])) {
                    let raw = x[u32(src) * p[0] + ci];
                    if (p[8] == 1u) {
                        let s = sin(raw * alpha[ci]);
                        value = raw + s * s / beta[ci];
                    } else {
                        value = raw;
                    }
                }
            }
            stage[ci_local * PAD + j] = value;
        }
        workgroupBarrier();

        for (var tap = 0u; tap < p[2]; tap = tap + 1u) {
            for (var wi = tid; wi < CI * CT; wi = wi + 256u) {
                let ci_w = wi / CT;
                let co_w = wi % CT;
                let ci = c0 * CI + ci_w;
                let co = co0 + co_w;
                var wv = 0.0;
                if (ci < p[0] && co < p[1]) {
                    wv = f32(w[(tap * p[0] + ci) * p[1] + co]);
                }
                w_tile[ci_w * 65u + co_w] = wv;
            }
            workgroupBarrier();
            for (var ci_local = 0u; ci_local < CI; ci_local = ci_local + 1u) {
                let s_base = ci_local * PAD + tap * p[3];
                let x0 = f32(stage[s_base + (trow + 0u) * p[4]]);
                let x1 = f32(stage[s_base + (trow + 16u) * p[4]]);
                let x2 = f32(stage[s_base + (trow + 32u) * p[4]]);
                let x3 = f32(stage[s_base + (trow + 48u) * p[4]]);
                let w_base = ci_local * 65u + tcol;
                let w0 = f32(w_tile[w_base + 0u]);
                let w1 = f32(w_tile[w_base + 16u]);
                let w2 = f32(w_tile[w_base + 32u]);
                let w3 = f32(w_tile[w_base + 48u]);
                a00 = fma(x0, w0, a00);
                a01 = fma(x0, w1, a01);
                a02 = fma(x0, w2, a02);
                a03 = fma(x0, w3, a03);
                a10 = fma(x1, w0, a10);
                a11 = fma(x1, w1, a11);
                a12 = fma(x1, w2, a12);
                a13 = fma(x1, w3, a13);
                a20 = fma(x2, w0, a20);
                a21 = fma(x2, w1, a21);
                a22 = fma(x2, w2, a22);
                a23 = fma(x2, w3, a23);
                a30 = fma(x3, w0, a30);
                a31 = fma(x3, w1, a31);
                a32 = fma(x3, w2, a32);
                a33 = fma(x3, w3, a33);
            }
            workgroupBarrier();
        }
    }

        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a00 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a01 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a02 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a03 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a10 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a11 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a12 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a13 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a20 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a21 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a22 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a23 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a30 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a31 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a32 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a33 + b[co];
            }
        }
}
"#;

/// TT=128 form of [`CONV1D_CL_SNAKE_F16`]: eight row groups per thread
/// (32 accumulators), 15.9 KB of shared memory. Halves the weight re-reads.
pub const CONV1D_CL_SNAKE_F16_T128: &str = r#"
enable f16;
// 0=cin
// 0=cin 1=cout 2=ks 3=dilation 4=stride 5=pad 6=t_in 7=t_out
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f16>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> alpha: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read> p: array<u32, 9>;
// p[8] == 1u enables the SnakeBeta form (otherwise raw x is staged).

const TT: u32 = 128u;
const CT: u32 = 64u;
const CI: u32 = 16u;
const PAD: u32 = 184u;
// 16 channels x 184 padded timesteps = 11,776 B, plus a 16 x 65 weight tile
// (4,160 B), together 15,936 B <= 16 KiB. TT=128 halves the weight re-reads.
var<workgroup> stage: array<f32, 16 * 184>;
var<workgroup> w_tile: array<f32, 16 * 65>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) tid: u32,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let t0 = wid.x * TT;
    let co0 = wid.y * CT;
    let trow = lid.y;
    let tcol = lid.x;
    let span = (p[2] - 1u) * p[3] + 1u;
    let win_len = TT * p[4] + span;

    var a00: f32 = 0.0;
    var a01: f32 = 0.0;
    var a02: f32 = 0.0;
    var a03: f32 = 0.0;
    var a10: f32 = 0.0;
    var a11: f32 = 0.0;
    var a12: f32 = 0.0;
    var a13: f32 = 0.0;
    var a20: f32 = 0.0;
    var a21: f32 = 0.0;
    var a22: f32 = 0.0;
    var a23: f32 = 0.0;
    var a30: f32 = 0.0;
    var a31: f32 = 0.0;
    var a32: f32 = 0.0;
    var a33: f32 = 0.0;
    var a40: f32 = 0.0;
    var a41: f32 = 0.0;
    var a42: f32 = 0.0;
    var a43: f32 = 0.0;
    var a50: f32 = 0.0;
    var a51: f32 = 0.0;
    var a52: f32 = 0.0;
    var a53: f32 = 0.0;
    var a60: f32 = 0.0;
    var a61: f32 = 0.0;
    var a62: f32 = 0.0;
    var a63: f32 = 0.0;
    var a70: f32 = 0.0;
    var a71: f32 = 0.0;
    var a72: f32 = 0.0;
    var a73: f32 = 0.0;

    let chunks = (p[0] + CI - 1u) / CI;
    for (var c0 = 0u; c0 < chunks; c0 = c0 + 1u) {
        for (var i = tid; i < CI * win_len; i = i + 256u) {
            let ci_local = i % CI;
            let j = i / CI;
            let ci = c0 * CI + ci_local;
            var value = 0.0;
            if (ci < p[0]) {
                let src = i32(t0 * p[4]) + i32(j) - i32(p[5]);
                if (src >= 0 && src < i32(p[6])) {
                    let raw = x[u32(src) * p[0] + ci];
                    if (p[8] == 1u) {
                        let s = sin(raw * alpha[ci]);
                        value = raw + s * s / beta[ci];
                    } else {
                        value = raw;
                    }
                }
            }
            stage[ci_local * PAD + j] = value;
        }
        workgroupBarrier();

        for (var tap = 0u; tap < p[2]; tap = tap + 1u) {
            for (var wi = tid; wi < CI * CT; wi = wi + 256u) {
                let ci_w = wi / CT;
                let co_w = wi % CT;
                let ci = c0 * CI + ci_w;
                let co = co0 + co_w;
                var wv = 0.0;
                if (ci < p[0] && co < p[1]) {
                    wv = f32(w[(tap * p[0] + ci) * p[1] + co]);
                }
                w_tile[ci_w * 65u + co_w] = wv;
            }
            workgroupBarrier();
            for (var ci_local = 0u; ci_local < CI; ci_local = ci_local + 1u) {
                let s_base = ci_local * PAD + tap * p[3];
                let x0 = f32(stage[s_base + (trow + 0u) * p[4]]);
                let x1 = f32(stage[s_base + (trow + 16u) * p[4]]);
                let x2 = f32(stage[s_base + (trow + 32u) * p[4]]);
                let x3 = f32(stage[s_base + (trow + 48u) * p[4]]);
                let x4 = f32(stage[s_base + (trow + 64u) * p[4]]);
                let x5 = f32(stage[s_base + (trow + 80u) * p[4]]);
                let x6 = f32(stage[s_base + (trow + 96u) * p[4]]);
                let x7 = f32(stage[s_base + (trow + 112u) * p[4]]);
                let w_base = ci_local * 65u + tcol;
                let w0 = f32(w_tile[w_base + 0u]);
                let w1 = f32(w_tile[w_base + 16u]);
                let w2 = f32(w_tile[w_base + 32u]);
                let w3 = f32(w_tile[w_base + 48u]);
                a00 = fma(x0, w0, a00);
                a01 = fma(x0, w1, a01);
                a02 = fma(x0, w2, a02);
                a03 = fma(x0, w3, a03);
                a10 = fma(x1, w0, a10);
                a11 = fma(x1, w1, a11);
                a12 = fma(x1, w2, a12);
                a13 = fma(x1, w3, a13);
                a20 = fma(x2, w0, a20);
                a21 = fma(x2, w1, a21);
                a22 = fma(x2, w2, a22);
                a23 = fma(x2, w3, a23);
                a30 = fma(x3, w0, a30);
                a31 = fma(x3, w1, a31);
                a32 = fma(x3, w2, a32);
                a33 = fma(x3, w3, a33);
                a40 = fma(x4, w0, a40);
                a41 = fma(x4, w1, a41);
                a42 = fma(x4, w2, a42);
                a43 = fma(x4, w3, a43);
                a50 = fma(x5, w0, a50);
                a51 = fma(x5, w1, a51);
                a52 = fma(x5, w2, a52);
                a53 = fma(x5, w3, a53);
                a60 = fma(x6, w0, a60);
                a61 = fma(x6, w1, a61);
                a62 = fma(x6, w2, a62);
                a63 = fma(x6, w3, a63);
                a70 = fma(x7, w0, a70);
                a71 = fma(x7, w1, a71);
                a72 = fma(x7, w2, a72);
                a73 = fma(x7, w3, a73);
            }
            workgroupBarrier();
        }
    }

        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a00 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a01 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a02 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a03 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a10 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a11 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a12 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a13 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a20 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a21 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a22 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a23 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a30 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a31 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a32 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a33 + b[co];
            }
        }
        {
            let t = t0 + trow + 64u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a40 + b[co];
            }
        }
        {
            let t = t0 + trow + 64u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a41 + b[co];
            }
        }
        {
            let t = t0 + trow + 64u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a42 + b[co];
            }
        }
        {
            let t = t0 + trow + 64u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a43 + b[co];
            }
        }
        {
            let t = t0 + trow + 80u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a50 + b[co];
            }
        }
        {
            let t = t0 + trow + 80u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a51 + b[co];
            }
        }
        {
            let t = t0 + trow + 80u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a52 + b[co];
            }
        }
        {
            let t = t0 + trow + 80u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a53 + b[co];
            }
        }
        {
            let t = t0 + trow + 96u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a60 + b[co];
            }
        }
        {
            let t = t0 + trow + 96u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a61 + b[co];
            }
        }
        {
            let t = t0 + trow + 96u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a62 + b[co];
            }
        }
        {
            let t = t0 + trow + 96u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a63 + b[co];
            }
        }
        {
            let t = t0 + trow + 112u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a70 + b[co];
            }
        }
        {
            let t = t0 + trow + 112u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a71 + b[co];
            }
        }
        {
            let t = t0 + trow + 112u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a72 + b[co];
            }
        }
        {
            let t = t0 + trow + 112u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a73 + b[co];
            }
        }
}
"#;

/// Register-blocked channels-last conv: 8 timesteps x 8 output channels per
/// thread (64 named accumulators), 16 staged input channels per chunk. The
/// previous staged kernel read its staged window through a runtime-indexed
/// local array, which spilled to local memory; with named registers the inner
/// loop is 64 FMAs against 8 shared + 8 coalesced global loads. Same bindings
/// and packed weights as CONV1D_REG_GPU (channels-last x, [(tap*cin+ci)*cout+co]).
/// Channels-last causal conv: 4x4 register tile per thread (16 accumulated
/// outputs), coalesced staging and coalesced weight/output access. Replaces the
/// old 8x8 kernel with 100% uncoalesced staging and 64 spilling accumulators.
pub const CONV1D_CL_F32: &str = r#"
// 0=cin
// 0=cin 1=cout 2=ks 3=dilation 4=stride 5=pad 6=t_in 7=t_out
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 8>;

const TT: u32 = 64u;
const CT: u32 = 64u;
const CI: u32 = 16u;
const PAD: u32 = 129u;
// 16 channels x 129 padded timesteps = 8,256 B, plus a 16 x 65 weight tile
// (4,160 B), together 12,416 B <= 16 KiB.
var<workgroup> stage: array<f32, 16 * 129>;
var<workgroup> w_tile: array<f32, 16 * 65>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) tid: u32,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let t0 = wid.x * TT;
    let co0 = wid.y * CT;
    let trow = lid.y;
    let tcol = lid.x;
    let span = (p[2] - 1u) * p[3] + 1u;
    let win_len = TT * p[4] + span;

    var a00: f32 = 0.0;
    var a01: f32 = 0.0;
    var a02: f32 = 0.0;
    var a03: f32 = 0.0;
    var a10: f32 = 0.0;
    var a11: f32 = 0.0;
    var a12: f32 = 0.0;
    var a13: f32 = 0.0;
    var a20: f32 = 0.0;
    var a21: f32 = 0.0;
    var a22: f32 = 0.0;
    var a23: f32 = 0.0;
    var a30: f32 = 0.0;
    var a31: f32 = 0.0;
    var a32: f32 = 0.0;
    var a33: f32 = 0.0;

    let chunks = (p[0] + CI - 1u) / CI;
    for (var c0 = 0u; c0 < chunks; c0 = c0 + 1u) {
        for (var i = tid; i < CI * win_len; i = i + 256u) {
            let ci_local = i % CI;
            let j = i / CI;
            let ci = c0 * CI + ci_local;
            var value = 0.0;
            if (ci < p[0]) {
                let src = i32(t0 * p[4]) + i32(j) - i32(p[5]);
                if (src >= 0 && src < i32(p[6])) {
                    value = x[u32(src) * p[0] + ci];
                }
            }
            stage[ci_local * PAD + j] = value;
        }
        workgroupBarrier();

        for (var tap = 0u; tap < p[2]; tap = tap + 1u) {
            for (var wi = tid; wi < CI * CT; wi = wi + 256u) {
                let ci_w = wi / CT;
                let co_w = wi % CT;
                let ci = c0 * CI + ci_w;
                let co = co0 + co_w;
                var wv = 0.0;
                if (ci < p[0] && co < p[1]) {
                    wv = w[(tap * p[0] + ci) * p[1] + co];
                }
                w_tile[ci_w * 65u + co_w] = wv;
            }
            workgroupBarrier();
            for (var ci_local = 0u; ci_local < CI; ci_local = ci_local + 1u) {
                let s_base = ci_local * PAD + tap * p[3];
                let x0 = stage[s_base + (trow + 0u) * p[4]];
                let x1 = stage[s_base + (trow + 16u) * p[4]];
                let x2 = stage[s_base + (trow + 32u) * p[4]];
                let x3 = stage[s_base + (trow + 48u) * p[4]];
                let w_base = ci_local * 65u + tcol;
                let w0 = w_tile[w_base + 0u];
                let w1 = w_tile[w_base + 16u];
                let w2 = w_tile[w_base + 32u];
                let w3 = w_tile[w_base + 48u];
                a00 = fma(x0, w0, a00);
                a01 = fma(x0, w1, a01);
                a02 = fma(x0, w2, a02);
                a03 = fma(x0, w3, a03);
                a10 = fma(x1, w0, a10);
                a11 = fma(x1, w1, a11);
                a12 = fma(x1, w2, a12);
                a13 = fma(x1, w3, a13);
                a20 = fma(x2, w0, a20);
                a21 = fma(x2, w1, a21);
                a22 = fma(x2, w2, a22);
                a23 = fma(x2, w3, a23);
                a30 = fma(x3, w0, a30);
                a31 = fma(x3, w1, a31);
                a32 = fma(x3, w2, a32);
                a33 = fma(x3, w3, a33);
            }
            workgroupBarrier();
        }
    }

        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a00 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a01 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a02 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a03 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a10 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a11 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a12 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a13 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a20 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a21 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a22 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a23 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a30 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a31 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a32 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a33 + b[co];
            }
        }
}
"#;

/// Channels-last causal conv with SnakeBeta fused into the input staging pass.
/// 4x4 register tile per thread, 100% coalesced staging and weight loads, and
/// 8,256 B of padded workgroup memory. Zero-padded taps stay exactly zero.
/// TT=128 form of [`CONV1D_CL_SNAKE_F32`]: eight row groups per thread
/// (32 accumulators), 15.9 KB of shared memory, half the weight re-reads.
pub const CONV1D_CL_SNAKE_F32_T128: &str = r#"
// 0=cin
// 0=cin 1=cout 2=ks 3=dilation 4=stride 5=pad 6=t_in 7=t_out
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> alpha: array<f32>;
@group(0) @binding(4) var<storage, read> beta: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
@group(0) @binding(6) var<storage, read> p: array<u32, 8>;

const TT: u32 = 128u;
const CT: u32 = 64u;
const CI: u32 = 16u;
const PAD: u32 = 184u;
// 16 channels x 129 padded timesteps = 8,256 B, plus a 16 x 65 weight tile
// (4,160 B), together 12,416 B <= 16 KiB.
var<workgroup> stage: array<f32, 16 * 184>;
var<workgroup> w_tile: array<f32, 16 * 65>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) tid: u32,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let t0 = wid.x * TT;
    let co0 = wid.y * CT;
    let trow = lid.y;
    let tcol = lid.x;
    let span = (p[2] - 1u) * p[3] + 1u;
    let win_len = TT * p[4] + span;

    var a00: f32 = 0.0;
    var a01: f32 = 0.0;
    var a02: f32 = 0.0;
    var a03: f32 = 0.0;
    var a10: f32 = 0.0;
    var a11: f32 = 0.0;
    var a12: f32 = 0.0;
    var a13: f32 = 0.0;
    var a20: f32 = 0.0;
    var a21: f32 = 0.0;
    var a22: f32 = 0.0;
    var a23: f32 = 0.0;
    var a30: f32 = 0.0;
    var a31: f32 = 0.0;
    var a32: f32 = 0.0;
    var a33: f32 = 0.0;
    var a40: f32 = 0.0;
    var a41: f32 = 0.0;
    var a42: f32 = 0.0;
    var a43: f32 = 0.0;
    var a50: f32 = 0.0;
    var a51: f32 = 0.0;
    var a52: f32 = 0.0;
    var a53: f32 = 0.0;
    var a60: f32 = 0.0;
    var a61: f32 = 0.0;
    var a62: f32 = 0.0;
    var a63: f32 = 0.0;
    var a70: f32 = 0.0;
    var a71: f32 = 0.0;
    var a72: f32 = 0.0;
    var a73: f32 = 0.0;

    let chunks = (p[0] + CI - 1u) / CI;
    for (var c0 = 0u; c0 < chunks; c0 = c0 + 1u) {
        for (var i = tid; i < CI * win_len; i = i + 256u) {
            let ci_local = i % CI;
            let j = i / CI;
            let ci = c0 * CI + ci_local;
            var value = 0.0;
            if (ci < p[0]) {
                let src = i32(t0 * p[4]) + i32(j) - i32(p[5]);
                if (src >= 0 && src < i32(p[6])) {
                    let raw = x[u32(src) * p[0] + ci];
                    let s = sin(raw * alpha[ci]);
                    value = raw + s * s / beta[ci];
                }
            }
            stage[ci_local * PAD + j] = value;
        }
        workgroupBarrier();

        for (var tap = 0u; tap < p[2]; tap = tap + 1u) {
            for (var wi = tid; wi < CI * CT; wi = wi + 256u) {
                let ci_w = wi / CT;
                let co_w = wi % CT;
                let ci = c0 * CI + ci_w;
                let co = co0 + co_w;
                var wv = 0.0;
                if (ci < p[0] && co < p[1]) {
                    wv = w[(tap * p[0] + ci) * p[1] + co];
                }
                w_tile[ci_w * 65u + co_w] = wv;
            }
            workgroupBarrier();
            for (var ci_local = 0u; ci_local < CI; ci_local = ci_local + 1u) {
                let s_base = ci_local * PAD + tap * p[3];
                let x0 = stage[s_base + (trow + 0u) * p[4]];
                let x1 = stage[s_base + (trow + 16u) * p[4]];
                let x2 = stage[s_base + (trow + 32u) * p[4]];
                let x3 = stage[s_base + (trow + 48u) * p[4]];
                let x4 = stage[s_base + (trow + 64u) * p[4]];
                let x5 = stage[s_base + (trow + 80u) * p[4]];
                let x6 = stage[s_base + (trow + 96u) * p[4]];
                let x7 = stage[s_base + (trow + 112u) * p[4]];
                let w_base = ci_local * 65u + tcol;
                let w0 = w_tile[w_base + 0u];
                let w1 = w_tile[w_base + 16u];
                let w2 = w_tile[w_base + 32u];
                let w3 = w_tile[w_base + 48u];
                a00 = fma(x0, w0, a00);
                a01 = fma(x0, w1, a01);
                a02 = fma(x0, w2, a02);
                a03 = fma(x0, w3, a03);
                a10 = fma(x1, w0, a10);
                a11 = fma(x1, w1, a11);
                a12 = fma(x1, w2, a12);
                a13 = fma(x1, w3, a13);
                a20 = fma(x2, w0, a20);
                a21 = fma(x2, w1, a21);
                a22 = fma(x2, w2, a22);
                a23 = fma(x2, w3, a23);
                a30 = fma(x3, w0, a30);
                a31 = fma(x3, w1, a31);
                a32 = fma(x3, w2, a32);
                a33 = fma(x3, w3, a33);
                a40 = fma(x4, w0, a40);
                a41 = fma(x4, w1, a41);
                a42 = fma(x4, w2, a42);
                a43 = fma(x4, w3, a43);
                a50 = fma(x5, w0, a50);
                a51 = fma(x5, w1, a51);
                a52 = fma(x5, w2, a52);
                a53 = fma(x5, w3, a53);
                a60 = fma(x6, w0, a60);
                a61 = fma(x6, w1, a61);
                a62 = fma(x6, w2, a62);
                a63 = fma(x6, w3, a63);
                a70 = fma(x7, w0, a70);
                a71 = fma(x7, w1, a71);
                a72 = fma(x7, w2, a72);
                a73 = fma(x7, w3, a73);
            }
            workgroupBarrier();
        }
    }

        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a00 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a01 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a02 + b[co];
            }
        }
        {
            let t = t0 + trow + 0u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a03 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a10 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a11 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a12 + b[co];
            }
        }
        {
            let t = t0 + trow + 16u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a13 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a20 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a21 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a22 + b[co];
            }
        }
        {
            let t = t0 + trow + 32u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a23 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a30 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a31 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a32 + b[co];
            }
        }
        {
            let t = t0 + trow + 48u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a33 + b[co];
            }
        }
        {
            let t = t0 + trow + 64u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a40 + b[co];
            }
        }
        {
            let t = t0 + trow + 64u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a41 + b[co];
            }
        }
        {
            let t = t0 + trow + 64u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a42 + b[co];
            }
        }
        {
            let t = t0 + trow + 64u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a43 + b[co];
            }
        }
        {
            let t = t0 + trow + 80u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a50 + b[co];
            }
        }
        {
            let t = t0 + trow + 80u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a51 + b[co];
            }
        }
        {
            let t = t0 + trow + 80u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a52 + b[co];
            }
        }
        {
            let t = t0 + trow + 80u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a53 + b[co];
            }
        }
        {
            let t = t0 + trow + 96u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a60 + b[co];
            }
        }
        {
            let t = t0 + trow + 96u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a61 + b[co];
            }
        }
        {
            let t = t0 + trow + 96u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a62 + b[co];
            }
        }
        {
            let t = t0 + trow + 96u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a63 + b[co];
            }
        }
        {
            let t = t0 + trow + 112u;
            let co = co0 + tcol + 0u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a70 + b[co];
            }
        }
        {
            let t = t0 + trow + 112u;
            let co = co0 + tcol + 16u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a71 + b[co];
            }
        }
        {
            let t = t0 + trow + 112u;
            let co = co0 + tcol + 32u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a72 + b[co];
            }
        }
        {
            let t = t0 + trow + 112u;
            let co = co0 + tcol + 48u;
            if (t < p[7] && co < p[1]) {
                y[t * p[1] + co] = a73 + b[co];
            }
        }
}
"#;

/// Fused SnakeBeta -> 1x1 GEMM -> bias -> residual, 64x64 tile.
/// Weight rows are already `[cout, cin]` (the checkpoint's conv2 layout).
pub const GEMM_64X64_SNAKE_RES_F32: &str = r#"
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> alpha: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> beta: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> res: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(7) var<storage, read> p: array<u32, 4>;

const BM: u32 = 64u;
const BK: u32 = 16u;
var<workgroup> as_tile: array<f32, 16 * 65>;
var<workgroup> bs_tile: array<f32, 16 * 65>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let row0 = wid.x * BM;
    let col0 = wid.y * BM;
    let trow = li / 16u;
    let tcol = li % 16u;
    var a00 = 0.0;
    var a01 = 0.0;
    var a02 = 0.0;
    var a03 = 0.0;
    var a10 = 0.0;
    var a11 = 0.0;
    var a12 = 0.0;
    var a13 = 0.0;
    var a20 = 0.0;
    var a21 = 0.0;
    var a22 = 0.0;
    var a23 = 0.0;
    var a30 = 0.0;
    var a31 = 0.0;
    var a32 = 0.0;
    var a33 = 0.0;

    var kbase = 0u;
    loop {
        if (kbase >= p[2]) { break; }
        let load_row = li / 4u;
        let load_k4 = li % 4u;
        let mrow = row0 + load_row;
        let ncol = col0 + load_row;
        let k4 = p[2] / 4u;
        let k4base = kbase / 4u;
        var xv = vec4<f32>(0.0);
        var bv = vec4<f32>(0.0);
        if (mrow < p[0] && k4base + load_k4 < k4) {
            xv = x[mrow * k4 + k4base + load_k4];
            let av = alpha[k4base + load_k4];
            let btv = beta[k4base + load_k4];
            let s = sin(xv * av);
            xv = xv + (s * s) / btv;
        }
        if (ncol < p[1] && k4base + load_k4 < k4) {
            bv = w[ncol * k4 + k4base + load_k4];
        }
        let slot0 = (load_k4 * 4u) * 65u + load_row;
        as_tile[slot0] = xv.x;
        bs_tile[slot0] = bv.x;
        as_tile[slot0 + 65u] = xv.y;
        bs_tile[slot0 + 65u] = bv.y;
        as_tile[slot0 + 130u] = xv.z;
        bs_tile[slot0 + 130u] = bv.z;
        as_tile[slot0 + 195u] = xv.w;
        bs_tile[slot0 + 195u] = bv.w;
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            if (kbase + kk >= p[2]) { break; }
            let av0 = as_tile[kk * 65u + trow];
            let av1 = as_tile[kk * 65u + trow + 16u];
            let av2 = as_tile[kk * 65u + trow + 32u];
            let av3 = as_tile[kk * 65u + trow + 48u];
            let bv0 = bs_tile[kk * 65u + tcol];
            let bv1 = bs_tile[kk * 65u + tcol + 16u];
            let bv2 = bs_tile[kk * 65u + tcol + 32u];
            let bv3 = bs_tile[kk * 65u + tcol + 48u];
            a00 = fma(av0, bv0, a00);
            a01 = fma(av0, bv1, a01);
            a02 = fma(av0, bv2, a02);
            a03 = fma(av0, bv3, a03);
            a10 = fma(av1, bv0, a10);
            a11 = fma(av1, bv1, a11);
            a12 = fma(av1, bv2, a12);
            a13 = fma(av1, bv3, a13);
            a20 = fma(av2, bv0, a20);
            a21 = fma(av2, bv1, a21);
            a22 = fma(av2, bv2, a22);
            a23 = fma(av2, bv3, a23);
            a30 = fma(av3, bv0, a30);
            a31 = fma(av3, bv1, a31);
            a32 = fma(av3, bv2, a32);
            a33 = fma(av3, bv3, a33);
        }
        workgroupBarrier();
        kbase = kbase + BK;
    }
    if (row0 + trow + 0u < p[0] && col0 + tcol + 0u < p[1]) {
        let rr = row0 + trow + 0u;
        let cc = col0 + tcol + 0u;
        y[rr * p[1] + cc] = a00 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 0u < p[0] && col0 + tcol + 16u < p[1]) {
        let rr = row0 + trow + 0u;
        let cc = col0 + tcol + 16u;
        y[rr * p[1] + cc] = a01 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 0u < p[0] && col0 + tcol + 32u < p[1]) {
        let rr = row0 + trow + 0u;
        let cc = col0 + tcol + 32u;
        y[rr * p[1] + cc] = a02 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 0u < p[0] && col0 + tcol + 48u < p[1]) {
        let rr = row0 + trow + 0u;
        let cc = col0 + tcol + 48u;
        y[rr * p[1] + cc] = a03 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 0u < p[1]) {
        let rr = row0 + trow + 16u;
        let cc = col0 + tcol + 0u;
        y[rr * p[1] + cc] = a10 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 16u < p[1]) {
        let rr = row0 + trow + 16u;
        let cc = col0 + tcol + 16u;
        y[rr * p[1] + cc] = a11 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 32u < p[1]) {
        let rr = row0 + trow + 16u;
        let cc = col0 + tcol + 32u;
        y[rr * p[1] + cc] = a12 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 16u < p[0] && col0 + tcol + 48u < p[1]) {
        let rr = row0 + trow + 16u;
        let cc = col0 + tcol + 48u;
        y[rr * p[1] + cc] = a13 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 0u < p[1]) {
        let rr = row0 + trow + 32u;
        let cc = col0 + tcol + 0u;
        y[rr * p[1] + cc] = a20 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 16u < p[1]) {
        let rr = row0 + trow + 32u;
        let cc = col0 + tcol + 16u;
        y[rr * p[1] + cc] = a21 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 32u < p[1]) {
        let rr = row0 + trow + 32u;
        let cc = col0 + tcol + 32u;
        y[rr * p[1] + cc] = a22 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 32u < p[0] && col0 + tcol + 48u < p[1]) {
        let rr = row0 + trow + 32u;
        let cc = col0 + tcol + 48u;
        y[rr * p[1] + cc] = a23 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 0u < p[1]) {
        let rr = row0 + trow + 48u;
        let cc = col0 + tcol + 0u;
        y[rr * p[1] + cc] = a30 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 16u < p[1]) {
        let rr = row0 + trow + 48u;
        let cc = col0 + tcol + 16u;
        y[rr * p[1] + cc] = a31 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 32u < p[1]) {
        let rr = row0 + trow + 48u;
        let cc = col0 + tcol + 32u;
        y[rr * p[1] + cc] = a32 + b[cc] + res[rr * p[1] + cc];
    }
    if (row0 + trow + 48u < p[0] && col0 + tcol + 48u < p[1]) {
        let rr = row0 + trow + 48u;
        let cc = col0 + tcol + 48u;
        y[rr * p[1] + cc] = a33 + b[cc] + res[rr * p[1] + cc];
    }
}
"#;

/// GEMV with a residual add in the epilogue: `y[r] = dot(w[r], x) + res[r]`.
pub const GEMV_ADD_F32: &str = r#"
// 0=n 1=k
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;   // [n, k]
@group(0) @binding(2) var<storage, read> res: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;
var<workgroup> red: array<array<f32, 32>, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    var acc = 0.0;
    if (row < p[0]) {
        let base = row * p[1];
        var i = lane;
        loop {
            if (i >= p[1]) { break; }
            acc = acc + x[i] * w[base + i];
            i = i + 32u;
        }
    }
    red[warp][lane] = acc;
    workgroupBarrier();
    if (lane == 0u && row < p[0]) {
        var sum = 0.0;
        for (var i = 0u; i < 32u; i = i + 1u) { sum = sum + red[warp][i]; }
        y[row] = sum + res[row];
    }
}
"#;

/// Fused RMSNorm -> gate+up projection: one dispatch for what was three.
/// Output rows `[0, inter)` are the gate projection, `[inter, 2*inter)` the up
/// projection; the norm is recomputed per workgroup (512 loads) instead of
/// paying a barrier round-trip between two kernels.
/// Warp32 row GEMV: one subgroup of 32 lanes owns one output row. Reduction is
/// a single `subgroupAdd`; there are no barriers inside the row loop. Selected
/// only on Warp32 adapters; portable `GEMV_F32` remains the fallback.
pub const GEMV_F32_SG: &str = r#"
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let valid = row < p[1];
    let base = select(0u, row * p[2], valid);
    var acc = 0.0;
    var i = lane;
    loop {
        if (i >= p[2]) { break; }
        acc = acc + x[i] * w[base + i];
        i = i + 32u;
    }
    let sum = subgroupAdd(acc);
    if (sl == 0u && valid) {
        var value = sum;
        if (p[3] == 1u) { value = value + b[row]; }
        y[row] = value;
    }
}
"#;

/// Warp32 vec4 GEMV: same row assignment as `GEMV_F32_SG`, with 16-byte
/// coalesced x/w loads and four independent accumulators per lane.
pub const GEMV_VEC4_F32_SG: &str = r#"
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let valid = row < p[1];
    let groups = p[2] / 4u;
    var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;
    var acc4 = 0.0; var acc5 = 0.0; var acc6 = 0.0; var acc7 = 0.0;
    var acc8 = 0.0; var acc9 = 0.0; var acc10 = 0.0; var acc11 = 0.0;
    var acc12 = 0.0; var acc13 = 0.0; var acc14 = 0.0; var acc15 = 0.0;
    let base = select(0u, row * groups, valid);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    var g = lane;
    loop {
        if (g >= groups) { break; }
        let wv = w[base + g];
        let xv = x[g];
        a0 = a0 + xv.x * wv.x;
        a1 = a1 + xv.y * wv.y;
        a2 = a2 + xv.z * wv.z;
        a3 = a3 + xv.w * wv.w;
        g = g + 32u;
    }
    var value = subgroupAdd((a0 + a1) + (a2 + a3));
    if (sl == 0u && valid) {
        if (p[3] == 1u) { value = value + b[row]; }
        y[row] = value;
    }
}
"#;

/// Warp32 vectorized GEMV + residual (`k % 4 == 0`).
pub const GEMV_ADD_F32_SG: &str = r#"
// 0=n 1=k
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> res: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let groups = p[1] / 4u;
    let base = select(0u, row * groups, row < p[0]);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    var g = lane;
    loop {
        if (g >= groups) { break; }
        let wv = w[base + g];
        let xv = x[g];
        a0 = a0 + xv.x * wv.x;
        a1 = a1 + xv.y * wv.y;
        a2 = a2 + xv.z * wv.z;
        a3 = a3 + xv.w * wv.w;
        g = g + 32u;
    }
    let sum = subgroupAdd((a0 + a1) + (a2 + a3));
    if (sl == 0u && row < p[0]) { y[row] = sum + res[row]; }
}
"#;

/// Warp32 fused RMSNorm + GEMV. The norm square sum uses eight subgroup
/// partials instead of a 256-step thread-0 serial loop.
pub const NORM_GEMV_F32_SG: &str = r#"
// 0=n 1=k 2=eps_bits
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 3>;
var<workgroup> normed: array<vec4<f32>, 128>;
var<workgroup> nred: array<f32, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let k = p[1];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    var sq = 0.0;
    var c = lid.x;
    loop {
        if (c >= k) { break; }
        sq = sq + x[c] * x[c];
        c = c + 256u;
    }
    let sqs = subgroupAdd(sq);
    if (sl == 0u) { nred[warp] = sqs; }
    workgroupBarrier();
    if (lid.x == 0u) {
        var total = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) { total = total + nred[j]; }
        nred[0] = inverseSqrt(total / f32(k) + bitcast<f32>(p[2]));
    }
    workgroupBarrier();
    let inv = nred[0];
    let quads = k / 4u;
    for (var q = lid.x; q < quads; q = q + 256u) {
        let i = q * 4u;
        normed[q] = vec4<f32>(x[i] * inv * norm_w[i], x[i + 1u] * inv * norm_w[i + 1u],
                              x[i + 2u] * inv * norm_w[i + 2u], x[i + 3u] * inv * norm_w[i + 3u]);
    }
    workgroupBarrier();
    let groups = k / 4u;
    for (var r = 0u; r < 4u; r = r + 1u) {
        let row = wid.x * 32u + warp + 8u * r;
        let valid = row < p[0];
        let base = select(0u, row * groups, valid);
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var g = lane;
        loop {
            if (g >= groups) { break; }
            let wv = w[base + g];
            let nv = normed[g];
            a0 = a0 + wv.x * nv.x;
            a1 = a1 + wv.y * nv.y;
            a2 = a2 + wv.z * nv.z;
            a3 = a3 + wv.w * nv.w;
            g = g + 32u;
        }
        let sum = subgroupAdd((a0 + a1) + (a2 + a3));
        if (sl == 0u && valid) { y[row] = sum; }
    }
}
"#;

/// Warp32 fused RMSNorm + gate/up projection.
pub const NORM_GATEUP_F32_SG: &str = r#"
// 0=inter 1=hidden 2=eps_bits
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> gate_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> up_w: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32, 3>;
var<workgroup> normed: array<vec4<f32>, 128>;
var<workgroup> nred: array<f32, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let hidden = p[1];
    let inter = p[0];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    var sq = 0.0;
    var c = lid.x;
    loop {
        if (c >= hidden) { break; }
        sq = sq + x[c] * x[c];
        c = c + 256u;
    }
    let sqs = subgroupAdd(sq);
    if (sl == 0u) { nred[warp] = sqs; }
    workgroupBarrier();
    if (lid.x == 0u) {
        var total = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) { total = total + nred[j]; }
        nred[0] = 1.0 / sqrt(total / f32(hidden) + bitcast<f32>(p[2]));
    }
    workgroupBarrier();
    let inv = nred[0];
    let quads = hidden / 4u;
    for (var q = lid.x; q < quads; q = q + 256u) {
        let i = q * 4u;
        normed[q] = vec4<f32>(x[i] * inv * norm_w[i], x[i + 1u] * inv * norm_w[i + 1u],
                              x[i + 2u] * inv * norm_w[i + 2u], x[i + 3u] * inv * norm_w[i + 3u]);
    }
    workgroupBarrier();
    let groups = hidden / 4u;
    for (var r = 0u; r < 4u; r = r + 1u) {
        let row = wid.x * 32u + warp + 8u * r;
        let valid = row < 2u * inter;
        let base = select(0u, (row % inter) * groups, valid);
        let use_gate = row < inter;
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var g = lane;
        loop {
            if (g >= groups) { break; }
            // `select(a, b, c)` evaluates both operands, so the old form streamed both
            // the gate and the up row for every output row: twice the weights.
            var wv: vec4<f32>;
            if (use_gate) {
                wv = gate_w[base + g];
            } else {
                wv = up_w[base + g];
            }
            let nv = normed[g];
            a0 = a0 + wv.x * nv.x;
            a1 = a1 + wv.y * nv.y;
            a2 = a2 + wv.z * nv.z;
            a3 = a3 + wv.w * nv.w;
            g = g + 32u;
        }
        let sum = subgroupAdd((a0 + a1) + (a2 + a3));
        if (sl == 0u && valid) { y[row] = sum; }
    }
}
"#;

/// Warp32 silu-mul -> down projection -> residual, with 16-byte `gate_up`
/// loads and no barriers in the row loop.
pub const SILU_DOWN_F32_SG: &str = r#"
// 0=inter 1=hidden
@group(0) @binding(0) var<storage, read> gate_up: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> down_w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> x1: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let valid = row < p[1];
    let inter = p[0];
    let groups = inter / 4u;
    let base = select(0u, row * groups, valid);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    var g = lane;
    loop {
        if (g >= groups) { break; }
        let gv = gate_up[g];
        let uv = gate_up[inter / 4u + g];
        let s0 = gv.x / (1.0 + exp(-gv.x)) * uv.x;
        let s1 = gv.y / (1.0 + exp(-gv.y)) * uv.y;
        let s2 = gv.z / (1.0 + exp(-gv.z)) * uv.z;
        let s3 = gv.w / (1.0 + exp(-gv.w)) * uv.w;
        let wv = down_w[base + g];
        a0 = a0 + wv.x * s0;
        a1 = a1 + wv.y * s1;
        a2 = a2 + wv.z * s2;
        a3 = a3 + wv.w * s3;
        g = g + 32u;
    }
    let sum = subgroupAdd((a0 + a1) + (a2 + a3));
    if (sl == 0u && valid) { out[row] = sum + x1[row]; }
}
"#;

pub const NORM_GATEUP_F32: &str = r#"
// 0=inter 1=hidden 2=eps_bits
@group(0) @binding(0) var<storage, read> x: array<f32>;             // [hidden]
@group(0) @binding(1) var<storage, read> norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> gate_w: array<vec4<f32>>;  // [inter * hidden/4]
@group(0) @binding(3) var<storage, read> up_w: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32, 3>;
var<workgroup> normed: array<vec4<f32>, 128>;
var<workgroup> nred: array<f32, 256>;
var<workgroup> wred: array<array<f32, 32>, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let hidden = p[1];
    let inter = p[0];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;

    var sq = 0.0;
    for (var i = lid.x; i < hidden; i = i + 256u) { sq = sq + x[i] * x[i]; }
    nred[lid.x] = sq;
    workgroupBarrier();
    if (lid.x == 0u) {
        var sum = 0.0;
        for (var i = 0u; i < 256u; i = i + 1u) { sum = sum + nred[i]; }
        nred[0u] = 1.0 / sqrt(sum / f32(hidden) + bitcast<f32>(p[2]));
    }
    workgroupBarrier();
    let inv = nred[0u];
    let quads = hidden / 4u;
    for (var q = lid.x; q < quads; q = q + 256u) {
        let i = q * 4u;
        normed[q] = vec4<f32>(x[i] * inv * norm_w[i],
                              x[i + 1u] * inv * norm_w[i + 1u],
                              x[i + 2u] * inv * norm_w[i + 2u],
                              x[i + 3u] * inv * norm_w[i + 3u]);
    }
    workgroupBarrier();

    // One row per warp: 64 rows per workgroup left the 4096-row projection with
    // only 64 workgroups, and the staged row was read at an eight-float lane
    // stride (eight banks in conflict per load).
    let groups = hidden / 4u;
    for (var r = 0u; r < 4u; r = r + 1u) {
    // Uniform control flow around both barriers (see NORM_GEMV_F32): the last
    // workgroup of a 4096-row projection has rows past 2*inter, and a barrier
    // inside `if (row < n)` deadlocks wherever warps are scheduled in lockstep.
    let row = wid.x * 32u + warp + 8u * r;
    let valid = row < 2u * inter;
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    if (valid) {
        let base = (row % inter) * groups;
        let use_gate = row < inter;
        for (var g = lane; g < groups; g = g + 32u) {
            // `select(a, b, c)` evaluates both operands, so the old form streamed both
            // the gate and the up row for every output row: twice the weights.
            var wv: vec4<f32>;
            if (use_gate) {
                wv = gate_w[base + g];
            } else {
                wv = up_w[base + g];
            }
            let nv = normed[g];
            a0 = a0 + wv.x * nv.x;
            a1 = a1 + wv.y * nv.y;
            a2 = a2 + wv.z * nv.z;
            a3 = a3 + wv.w * nv.w;
        }
    }
    wred[warp][lane] = (a0 + a1) + (a2 + a3);
    workgroupBarrier();
    if (lane == 0u && valid) {
        var sum = 0.0;
        for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + wred[warp][j]; }
        y[row] = sum;
    }
    workgroupBarrier();
    }
}
"#;

/// RMSNorm fused into an f32 GEMV (the per-codebook audio head).
///
/// `out = (rms_norm(x) @ w^T)`: rows per workgroup 32, the norm recomputed per
/// workgroup in the same order the standalone kernel uses. The depth decode runs
/// this once per codebook (15 a frame) on a 2051x512 head, where the separate
/// norm + row copy used to cost two extra dispatches each.
pub const NORM_GEMV_F32: &str = r#"
// 0=n 1=k 2=eps_bits
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;   // [n * k/4]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 3>;
var<workgroup> normed: array<vec4<f32>, 128>;
/// 64 partials, summed in lane 0: the same reduction the standalone RMS_NORM_F32
/// uses (64 lanes, stride 64). A 256-lane reduction gives a different f32 sum in
/// the last bits, which is enough to move sampling tokens.
var<workgroup> nred: array<f32, 64>;
var<workgroup> wred: array<array<f32, 32>, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let k = p[1];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;

    if (lid.x < 64u) {
        var acc = 0.0;
        var c = lid.x;
        loop {
            if (c >= k) { break; }
            let v = x[c];
            acc = acc + v * v;
            c = c + 64u;
        }
        nred[lid.x] = acc;
    }
    workgroupBarrier();
    if (lid.x == 0u) {
        var total = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) { total = total + nred[i]; }
        nred[0u] = inverseSqrt(total / f32(k) + bitcast<f32>(p[2]));
    }
    workgroupBarrier();
    let inv = nred[0u];
    let quads = k / 4u;
    for (var q = lid.x; q < quads; q = q + 256u) {
        let i = q * 4u;
        normed[q] = vec4<f32>(x[i] * inv * norm_w[i],
                              x[i + 1u] * inv * norm_w[i + 1u],
                              x[i + 2u] * inv * norm_w[i + 2u],
                              x[i + 3u] * inv * norm_w[i + 3u]);
    }
    workgroupBarrier();

    let groups = k / 4u;
    for (var r = 0u; r < 4u; r = r + 1u) {
        // Every lane of the workgroup must reach both barriers. AUDIO_VOCAB is
        // 2051 = 64 x 32 + 3, so in the last workgroup rows 3..7 of the last
        // round are out of range; a barrier inside `if (row < n)` is a hard
        // deadlock wherever the workgroup runs in lockstep (AMD/Intel/Apple).
        // Out-of-range rows compute nothing and only skip their global store;
        // in-range rows compute exactly what they did before, in the same order.
        let row = wid.x * 32u + warp + 8u * r;
        let valid = row < p[0];
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        if (valid) {
            let base = row * groups;
            for (var g = lane; g < groups; g = g + 32u) {
                let wv = w[base + g];
                let nv = normed[g];
                a0 = a0 + wv.x * nv.x;
                a1 = a1 + wv.y * nv.y;
                a2 = a2 + wv.z * nv.z;
                a3 = a3 + wv.w * nv.w;
            }
        }
        wred[warp][lane] = (a0 + a1) + (a2 + a3);
        workgroupBarrier();
        if (lane == 0u && valid) {
            var sum = 0.0;
            for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + wred[warp][j]; }
            y[row] = sum;
        }
        workgroupBarrier();
    }
}
"#;

/// Fused silu-mul -> down projection -> residual: `out[r] = x1[r] +
/// dot(silu(g)*u, down_w[r])`. The silu is recomputed per workgroup from the
/// gate/up rows (2048 ops, trivial) so the activation never hits memory.
pub const SILU_DOWN_F32: &str = r#"
// 0=inter 1=hidden
@group(0) @binding(0) var<storage, read> gate_up: array<vec4<f32>>;  // [2*inter/4]
@group(0) @binding(1) var<storage, read> down_w: array<vec4<f32>>;  // [hidden * inter/4]
@group(0) @binding(2) var<storage, read> x1: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;
var<workgroup> red: array<array<f32, 32>, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let inter = p[0];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let groups = inter / 4u;
    var acc = 0.0;
    if (row < p[1]) {
        let base = row * groups;
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        for (var g = lane; g < groups; g = g + 32u) {
            let gv = gate_up[g];
            let uv = gate_up[inter / 4u + g];
            let s0 = gv.x / (1.0 + exp(-gv.x)) * uv.x;
            let s1 = gv.y / (1.0 + exp(-gv.y)) * uv.y;
            let s2 = gv.z / (1.0 + exp(-gv.z)) * uv.z;
            let s3 = gv.w / (1.0 + exp(-gv.w)) * uv.w;
            let wv = down_w[base + g];
            a0 = a0 + wv.x * s0;
            a1 = a1 + wv.y * s1;
            a2 = a2 + wv.z * s2;
            a3 = a3 + wv.w * s3;
        }
        acc = (a0 + a1) + (a2 + a3);
    }
    red[warp][lane] = acc;
    workgroupBarrier();
    if (lane == 0u && row < p[1]) {
        var sum = 0.0;
        for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + red[warp][j]; }
        out[row] = sum + x1[row];
    }
}
"#;

// ---- uniform-arena fused decode kernels (ming nn.rs pattern) ----
// The arena form (uniform params at binding 0 with a dynamic offset, storage at
// binding 1) has no WGSL left in this file: the FUSED_RMS / FUSED_GEMV /
// FUSED_QKV_ATTEND / FUSED_GEMV_ADD / FUSED_NORM_GATEUP / FUSED_SILU_DOWN
// variants were never dispatched - the fused decode paths run the
// storage-params kernels below through cached bind groups (`kernel_params`) -
// and they were deleted together with the other dead shaders. `Gpu::arena_layout`
// and the `gpu_ops::a_*` launchers remain for the next stage's persistent arena.
//
// ---- bf16-weight fused decode kernels (storage params, cached bind groups) ----
// Weights are resident bf16 packed 2-per-u32 (little-endian pairs); activations
// stay f32. The inner loop walks elements in the SAME order as the f32 kernels
// (lane, lane+32, ...) and expands each bf16 exactly, so the result is
// bit-identical to the f32 path while reading half the weight bytes.

/// GEMV with bf16 weights, params {m, n, k, has_bias}.
/// Warp32 BF16-weight GEMV with 16-byte `vec4<u32>` loads.
pub const GEMV_BF16_SG: &str = r#"
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;
fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let valid = row < p[1];
    let groups = p[2] / 8u;
    let base = select(0u, row * groups, valid);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    var g = lane;
    loop {
        if (g >= groups) { break; }
        let wv = w[base + g];
        let xa = x[g * 2u];
        let xb = x[g * 2u + 1u];
        a0 = a0 + lo(wv.x) * xa.x + hi(wv.x) * xa.y;
        a1 = a1 + lo(wv.y) * xa.z + hi(wv.y) * xa.w;
        a2 = a2 + lo(wv.z) * xb.x + hi(wv.z) * xb.y;
        a3 = a3 + lo(wv.w) * xb.z + hi(wv.w) * xb.w;
        g = g + 32u;
    }
    var value = subgroupAdd((a0 + a1) + (a2 + a3));
    if (sl == 0u && valid) {
        if (p[3] == 1u) { value = value + b[row]; }
        y[row] = value;
    }
}
"#;

pub const GEMV_BF16_F32: &str = r#"
// 0=m 1=n 2=k 3=has_bias
//
// Weights are viewed as `vec4<u32>` (8 bf16 per load) and x as `vec4<f32>`: one
// 16-byte weight load per 8-element group. The previous form did one 4-byte load
// per element (two loads per FMA), which held these GEMVs at 50-70 GB/s on a
// card whose CRAM does ~190; the depth decode streams ~600 MB of weights per
// frame, so it was the largest remaining cost in the whole run.
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;   // [k/4]
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;   // [n * k/8]
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;
var<workgroup> red: array<array<f32, 32>, 8>;

// bf16 pair: element 2j is the low half of word j, 2j+1 the high half.
fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let groups = p[2] / 8u;   // one group per 8 elements
    var acc = 0.0;
    if (row < p[1]) {
        let base = row * groups;
        // Four accumulators over the four words of a group: the same 8 products
        // per lane, four independent FMA chains instead of one.
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        for (var g = lane; g < groups; g = g + 32u) {
            let wv = w[base + g];
            let xa = x[g * 2u];
            let xb = x[g * 2u + 1u];
            a0 = a0 + lo(wv.x) * xa.x + hi(wv.x) * xa.y;
            a1 = a1 + lo(wv.y) * xa.z + hi(wv.y) * xa.w;
            a2 = a2 + lo(wv.z) * xb.x + hi(wv.z) * xb.y;
            a3 = a3 + lo(wv.w) * xb.z + hi(wv.w) * xb.w;
        }
        acc = (a0 + a1) + (a2 + a3);
    }
    red[warp][lane] = acc;
    workgroupBarrier();
    if (lane == 0u && row < p[1]) {
        var sum = 0.0;
        for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + red[warp][j]; }
        if (p[3] == 1u) { sum = sum + b[row]; }
        y[row] = sum;
    }
}
"#;

/// RMSNorm fused into the qkv projection (bf16 weights), params {n, k, eps_bits}.
///
/// Same trick as `NORM_GATEUP_BF16_F32`: the norm is recomputed per workgroup
/// (512 loads, 256+256-element reduction, the same order the standalone kernel
/// uses) instead of costing its own dispatch. In the depth decode every layer
/// step is a dependent chain of six dispatches, so removing one is worth more
/// than the arithmetic it duplicates.
pub const NORM_GEMV_BF16_F32: &str = r#"
// 0=n 1=k 2=eps_bits
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;   // [n * k/8]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 3>;
var<workgroup> normed: array<vec4<f32>, 128>;
var<workgroup> nred: array<f32, 256>;
var<workgroup> wred: array<array<f32, 32>, 8>;

fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let k = p[1];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;

    var sq = 0.0;
    for (var i = lid.x; i < k; i = i + 256u) { sq = sq + x[i] * x[i]; }
    nred[lid.x] = sq;
    workgroupBarrier();
    if (lid.x == 0u) {
        var sum = 0.0;
        for (var i = 0u; i < 256u; i = i + 1u) { sum = sum + nred[i]; }
        nred[0u] = 1.0 / sqrt(sum / f32(k) + bitcast<f32>(p[2]));
    }
    workgroupBarrier();
    let inv = nred[0u];
    let quads = k / 4u;
    for (var q = lid.x; q < quads; q = q + 256u) {
        let i = q * 4u;
        normed[q] = vec4<f32>(x[i] * inv * norm_w[i],
                              x[i + 1u] * inv * norm_w[i + 1u],
                              x[i + 2u] * inv * norm_w[i + 2u],
                              x[i + 3u] * inv * norm_w[i + 3u]);
    }
    workgroupBarrier();

    let groups = k / 8u;
    for (var r = 0u; r < 4u; r = r + 1u) {
        // Uniform control flow around both barriers (see NORM_GEMV_F32).
        let row = wid.x * 32u + warp + 8u * r;
        let valid = row < p[0];
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        if (valid) {
            let base = row * groups;
            for (var g = lane; g < groups; g = g + 32u) {
                let wv = w[base + g];
                let n0 = normed[g * 2u];
                let n1 = normed[g * 2u + 1u];
                a0 = a0 + lo(wv.x) * n0.x + hi(wv.x) * n0.y;
                a1 = a1 + lo(wv.y) * n0.z + hi(wv.y) * n0.w;
                a2 = a2 + lo(wv.z) * n1.x + hi(wv.z) * n1.y;
                a3 = a3 + lo(wv.w) * n1.z + hi(wv.w) * n1.w;
            }
        }
        wred[warp][lane] = (a0 + a1) + (a2 + a3);
        workgroupBarrier();
        if (lane == 0u && valid) {
            var sum = 0.0;
            for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + wred[warp][j]; }
            y[row] = sum;
        }
        workgroupBarrier();
    }
}
"#;

/// GEMV + residual with bf16 weights, params {n, k}.
/// Warp32 BF16 GEMV + residual.
pub const GEMV_ADD_BF16_SG: &str = r#"
// 0=n 1=k
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> res: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;
fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let valid = row < p[0];
    let groups = p[1] / 8u;
    let base = select(0u, row * groups, valid);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    var g = lane;
    loop {
        if (g >= groups) { break; }
        let wv = w[base + g];
        let xa = x[g * 2u];
        let xb = x[g * 2u + 1u];
        a0 = a0 + lo(wv.x) * xa.x + hi(wv.x) * xa.y;
        a1 = a1 + lo(wv.y) * xa.z + hi(wv.y) * xa.w;
        a2 = a2 + lo(wv.z) * xb.x + hi(wv.z) * xb.y;
        a3 = a3 + lo(wv.w) * xb.z + hi(wv.w) * xb.w;
        g = g + 32u;
    }
    let sum = subgroupAdd((a0 + a1) + (a2 + a3));
    if (sl == 0u && valid) { y[row] = sum + res[row]; }
}
"#;
/// Warp32 fused RMSNorm + BF16-weight GEMV.
pub const NORM_GEMV_BF16_SG: &str = r#"
// 0=n 1=k 2=eps_bits
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 3>;
var<workgroup> normed: array<vec4<f32>, 128>;
var<workgroup> nred: array<f32, 8>;
fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let k = p[1];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    var sq = 0.0;
    var c = lid.x;
    loop {
        if (c >= k) { break; }
        sq = sq + x[c] * x[c];
        c = c + 256u;
    }
    let sqs = subgroupAdd(sq);
    if (sl == 0u) { nred[warp] = sqs; }
    workgroupBarrier();
    if (lid.x == 0u) {
        var total = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) { total = total + nred[j]; }
        nred[0] = inverseSqrt(total / f32(k) + bitcast<f32>(p[2]));
    }
    workgroupBarrier();
    let inv = nred[0];
    let quads = k / 4u;
    for (var q = lid.x; q < quads; q = q + 256u) {
        let i = q * 4u;
        normed[q] = vec4<f32>(x[i] * inv * norm_w[i], x[i + 1u] * inv * norm_w[i + 1u],
                              x[i + 2u] * inv * norm_w[i + 2u], x[i + 3u] * inv * norm_w[i + 3u]);
    }
    workgroupBarrier();
    let groups = k / 8u;
    for (var r = 0u; r < 4u; r = r + 1u) {
        let row = wid.x * 32u + warp + 8u * r;
        let valid = row < p[0];
        let base = select(0u, row * groups, valid);
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var g = lane;
        loop {
            if (g >= groups) { break; }
            let wv = w[base + g];
            let n0 = normed[g * 2u];
            let n1 = normed[g * 2u + 1u];
            a0 = a0 + lo(wv.x) * n0.x + hi(wv.x) * n0.y;
            a1 = a1 + lo(wv.y) * n0.z + hi(wv.y) * n0.w;
            a2 = a2 + lo(wv.z) * n1.x + hi(wv.z) * n1.y;
            a3 = a3 + lo(wv.w) * n1.z + hi(wv.w) * n1.w;
            g = g + 32u;
        }
        let sum = subgroupAdd((a0 + a1) + (a2 + a3));
        if (sl == 0u && valid) { y[row] = sum; }
    }
}
"#;

pub const GEMV_ADD_BF16_F32: &str = r#"
// 0=n 1=k
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;   // [k/4]
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;   // [n * k/8]
@group(0) @binding(2) var<storage, read> res: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;
var<workgroup> red: array<array<f32, 32>, 8>;

fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let groups = p[1] / 8u;
    var acc = 0.0;
    if (row < p[0]) {
        let base = row * groups;
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        for (var g = lane; g < groups; g = g + 32u) {
            let wv = w[base + g];
            let xa = x[g * 2u];
            let xb = x[g * 2u + 1u];
            a0 = a0 + lo(wv.x) * xa.x + hi(wv.x) * xa.y;
            a1 = a1 + lo(wv.y) * xa.z + hi(wv.y) * xa.w;
            a2 = a2 + lo(wv.z) * xb.x + hi(wv.z) * xb.y;
            a3 = a3 + lo(wv.w) * xb.z + hi(wv.w) * xb.w;
        }
        acc = (a0 + a1) + (a2 + a3);
    }
    red[warp][lane] = acc;
    workgroupBarrier();
    if (lane == 0u && row < p[0]) {
        var sum = 0.0;
        for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + red[warp][j]; }
        y[row] = sum + res[row];
    }
}
"#;

/// Fused RMSNorm -> gate+up with bf16 weights, params {inter, hidden, eps_bits}.
/// Warp32 fused RMSNorm + BF16 gate/up projection.
pub const NORM_GATEUP_BF16_SG: &str = r#"
// 0=inter 1=hidden 2=eps_bits
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> gate_w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> up_w: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32, 3>;
var<workgroup> normed: array<vec4<f32>, 128>;
var<workgroup> nred: array<f32, 8>;
fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let hidden = p[1];
    let inter = p[0];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    var sq = 0.0;
    var c = lid.x;
    loop {
        if (c >= hidden) { break; }
        sq = sq + x[c] * x[c];
        c = c + 256u;
    }
    let sqs = subgroupAdd(sq);
    if (sl == 0u) { nred[warp] = sqs; }
    workgroupBarrier();
    if (lid.x == 0u) {
        var total = 0.0;
        for (var j = 0u; j < 8u; j = j + 1u) { total = total + nred[j]; }
        nred[0] = 1.0 / sqrt(total / f32(hidden) + bitcast<f32>(p[2]));
    }
    workgroupBarrier();
    let inv = nred[0];
    let quads = hidden / 4u;
    for (var q = lid.x; q < quads; q = q + 256u) {
        let i = q * 4u;
        normed[q] = vec4<f32>(x[i] * inv * norm_w[i], x[i + 1u] * inv * norm_w[i + 1u],
                              x[i + 2u] * inv * norm_w[i + 2u], x[i + 3u] * inv * norm_w[i + 3u]);
    }
    workgroupBarrier();
    let groups = hidden / 8u;
    for (var r = 0u; r < 4u; r = r + 1u) {
        let row = wid.x * 32u + warp + 8u * r;
        let valid = row < 2u * inter;
        let base = select(0u, (row % inter) * groups, valid);
        let use_gate = row < inter;
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        var g = lane;
        loop {
            if (g >= groups) { break; }
            var wv: vec4<u32>;
            if (use_gate) {
                wv = gate_w[base + g];
            } else {
                wv = up_w[base + g];
            }
            let n0 = normed[g * 2u];
            let n1 = normed[g * 2u + 1u];
            a0 = a0 + lo(wv.x) * n0.x + hi(wv.x) * n0.y;
            a1 = a1 + lo(wv.y) * n0.z + hi(wv.y) * n0.w;
            a2 = a2 + lo(wv.z) * n1.x + hi(wv.z) * n1.y;
            a3 = a3 + lo(wv.w) * n1.z + hi(wv.w) * n1.w;
            g = g + 32u;
        }
        let sum = subgroupAdd((a0 + a1) + (a2 + a3));
        if (sl == 0u && valid) { y[row] = sum; }
    }
}
"#;

pub const NORM_GATEUP_BF16_F32: &str = r#"
// 0=inter 1=hidden 2=eps_bits
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> norm_w: array<f32>;
@group(0) @binding(2) var<storage, read> gate_w: array<vec4<u32>>;  // [inter * hidden/8]
@group(0) @binding(3) var<storage, read> up_w: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<storage, read> p: array<u32, 3>;
var<workgroup> normed: array<vec4<f32>, 128>;   // hidden/4, read as 16-byte groups
var<workgroup> nred: array<f32, 256>;
var<workgroup> wred: array<array<f32, 32>, 8>;

fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let hidden = p[1];
    let inter = p[0];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;

    var sq = 0.0;
    for (var i = lid.x; i < hidden; i = i + 256u) { sq = sq + x[i] * x[i]; }
    nred[lid.x] = sq;
    workgroupBarrier();
    if (lid.x == 0u) {
        var sum = 0.0;
        for (var i = 0u; i < 256u; i = i + 1u) { sum = sum + nred[i]; }
        nred[0u] = 1.0 / sqrt(sum / f32(hidden) + bitcast<f32>(p[2]));
    }
    workgroupBarrier();
    let inv = nred[0u];
    // One thread writes a whole vec4: storing components separately would be a
    // read-modify-write on the same 16 bytes from four lanes.
    let quads = hidden / 4u;
    for (var q = lid.x; q < quads; q = q + 256u) {
        let i = q * 4u;
        normed[q] = vec4<f32>(x[i] * inv * norm_w[i],
                              x[i + 1u] * inv * norm_w[i + 1u],
                              x[i + 2u] * inv * norm_w[i + 2u],
                              x[i + 3u] * inv * norm_w[i + 3u]);
    }
    workgroupBarrier();

    // One row per warp (8 rows per workgroup): with 64 rows per group the kernel
    // only had 64 workgroups for 4096 rows, i.e. 3.2 per SM, and the staged
    // normalised row was read as 8 scalars per group at an 8-float lane stride -
    // eight banks fighting per load. Now 512 workgroups, 16-byte reads.
    let groups = hidden / 8u;
    for (var r = 0u; r < 4u; r = r + 1u) {
    // Uniform control flow around both barriers (see NORM_GEMV_F32).
    let row = wid.x * 32u + warp + 8u * r;
    let valid = row < 2u * inter;
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    if (valid) {
        let base = (row % inter) * groups;
        let use_gate = row < inter;
        for (var g = lane; g < groups; g = g + 32u) {
            var wv: vec4<u32>;
            if (use_gate) {
                wv = gate_w[base + g];
            } else {
                wv = up_w[base + g];
            }
            let n0 = normed[g * 2u];
            let n1 = normed[g * 2u + 1u];
            a0 = a0 + lo(wv.x) * n0.x + hi(wv.x) * n0.y;
            a1 = a1 + lo(wv.y) * n0.z + hi(wv.y) * n0.w;
            a2 = a2 + lo(wv.z) * n1.x + hi(wv.z) * n1.y;
            a3 = a3 + lo(wv.w) * n1.z + hi(wv.w) * n1.w;
        }
    }
    wred[warp][lane] = (a0 + a1) + (a2 + a3);
    workgroupBarrier();
    if (lane == 0u && valid) {
        var sum = 0.0;
        for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + wred[warp][j]; }
        y[row] = sum;
    }
    workgroupBarrier();
    }
}
"#;

/// Fused silu-mul -> down -> residual with bf16 weights, params {inter, hidden}.
/// Warp32 BF16 silu-mul -> down -> residual with 16-byte activations.
pub const SILU_DOWN_BF16_SG: &str = r#"
// 0=inter 1=hidden
@group(0) @binding(0) var<storage, read> gate_up: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> down_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x1: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;
fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_invocation_id) sl: u32) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let valid = row < p[1];
    let inter = p[0];
    let groups = inter / 8u;
    let base = select(0u, row * groups, valid);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    var g = lane;
    loop {
        if (g >= groups) { break; }
        let i = g * 8u;
        let wv = down_w[base + g];
        let gv0 = gate_up[i / 4u];
        let gv1 = gate_up[i / 4u + 1u];
        let uv0 = gate_up[inter / 4u + i / 4u];
        let uv1 = gate_up[inter / 4u + i / 4u + 1u];
        let s0 = gv0.x / (1.0 + exp(-gv0.x)) * uv0.x;
        let s1 = gv0.y / (1.0 + exp(-gv0.y)) * uv0.y;
        let s2 = gv0.z / (1.0 + exp(-gv0.z)) * uv0.z;
        let s3 = gv0.w / (1.0 + exp(-gv0.w)) * uv0.w;
        let s4 = gv1.x / (1.0 + exp(-gv1.x)) * uv1.x;
        let s5 = gv1.y / (1.0 + exp(-gv1.y)) * uv1.y;
        let s6 = gv1.z / (1.0 + exp(-gv1.z)) * uv1.z;
        let s7 = gv1.w / (1.0 + exp(-gv1.w)) * uv1.w;
        a0 = a0 + lo(wv.x) * s0 + hi(wv.x) * s1;
        a1 = a1 + lo(wv.y) * s2 + hi(wv.y) * s3;
        a2 = a2 + lo(wv.z) * s4 + hi(wv.z) * s5;
        a3 = a3 + lo(wv.w) * s6 + hi(wv.w) * s7;
        g = g + 32u;
    }
    let sum = subgroupAdd((a0 + a1) + (a2 + a3));
    if (sl == 0u && valid) { out[row] = sum + x1[row]; }
}
"#;

pub const SILU_DOWN_BF16_F32: &str = r#"
// 0=inter 1=hidden
@group(0) @binding(0) var<storage, read> gate_up: array<vec4<f32>>;  // [2*inter/4]
@group(0) @binding(1) var<storage, read> down_w: array<vec4<u32>>;   // [hidden * inter/8]
@group(0) @binding(2) var<storage, read> x1: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;
var<workgroup> red: array<array<f32, 32>, 8>;

fn lo(word: u32) -> f32 { return bitcast<f32>((word & 0xFFFFu) << 16u); }
fn hi(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let inter = p[0];
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let groups = inter / 8u;
    var acc = 0.0;
    if (row < p[1]) {
        let base = row * groups;
        var a0 = 0.0;
        var a1 = 0.0;
        var a2 = 0.0;
        var a3 = 0.0;
        for (var g = lane; g < groups; g = g + 32u) {
            let i = g * 8u;
            let wv = down_w[base + g];
            let gv0 = gate_up[i / 4u];
            let gv1 = gate_up[i / 4u + 1u];
            let uv0 = gate_up[inter / 4u + i / 4u];
            let uv1 = gate_up[inter / 4u + i / 4u + 1u];
            let s0 = gv0.x / (1.0 + exp(-gv0.x)) * uv0.x;
            let s1 = gv0.y / (1.0 + exp(-gv0.y)) * uv0.y;
            let s2 = gv0.z / (1.0 + exp(-gv0.z)) * uv0.z;
            let s3 = gv0.w / (1.0 + exp(-gv0.w)) * uv0.w;
            let s4 = gv1.x / (1.0 + exp(-gv1.x)) * uv1.x;
            let s5 = gv1.y / (1.0 + exp(-gv1.y)) * uv1.y;
            let s6 = gv1.z / (1.0 + exp(-gv1.z)) * uv1.z;
            let s7 = gv1.w / (1.0 + exp(-gv1.w)) * uv1.w;
            a0 = a0 + lo(wv.x) * s0 + hi(wv.x) * s1;
            a1 = a1 + lo(wv.y) * s2 + hi(wv.y) * s3;
            a2 = a2 + lo(wv.z) * s4 + hi(wv.z) * s5;
            a3 = a3 + lo(wv.w) * s6 + hi(wv.w) * s7;
        }
        acc = (a0 + a1) + (a2 + a3);
    }
    red[warp][lane] = acc;
    workgroupBarrier();
    if (lane == 0u && row < p[1]) {
        var sum = 0.0;
        for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + red[warp][j]; }
        out[row] = sum + x1[row];
    }
}
"#;

/// Copy `rows` rows into `dst` starting at row `offset` (KV-cache append).
pub const WRITE_ROWS_F32: &str = r#"
// 0=cols 1=offset 2=rows
@group(0) @binding(0) var<storage, read_write> dst: array<f32>;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0] * p[2]) { return; }
    dst[p[1] * p[0] + i] = src[i];
}
"#;

/// Attention for a single query row against a KV cache of `len` rows.
///
/// No mask: the query is the newest position, so every cached key is in the past.
/// One workgroup per head; lanes split the keys for the score pass and one lane
/// writes one output dimension, exactly like [`ATTENTION_F32`].
pub const ATTENTION_DECODE_F32: &str = r#"
// 0=len 1=heads 2=head_dim 3=0
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;
// MAX_CONTEXT = 2048 (crate::lm::MAX_CONTEXT); the host rejects longer requests.
var<workgroup> scores: array<f32, 2048>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let heads = p[1];
    let d = p[2];
    let len = p[0];
    let head = wid.x;
    let lane = lid.x;
    let stride = heads * d;
    let qbase = head * d;
    let scale = inverseSqrt(f32(d));

    var kk = lane;
    loop {
        if (kk >= len) { break; }
        let kbase = kk * stride + head * d;
        var acc = 0.0;
        for (var i = 0u; i < d; i = i + 1u) {
            acc = acc + q[qbase + i] * k[kbase + i];
        }
        scores[kk] = acc * scale;
        kk = kk + 64u;
    }
    workgroupBarrier();

    var maxs = -1e30;
    for (var i = 0u; i < len; i = i + 1u) { maxs = max(maxs, scores[i]); }
    var sum = 0.0;
    for (var i = 0u; i < len; i = i + 1u) { sum = sum + exp(scores[i] - maxs); }
    let inv_sum = 1.0 / sum;

    if (lane < d) {
        var acc = 0.0;
        for (var j = 0u; j < len; j = j + 1u) {
            acc = acc + exp(scores[j] - maxs) * v[j * stride + head * d + lane];
        }
        out[qbase + lane] = acc * inv_sum;
    }
}
"#;

/// Rotary embedding driven by a precomputed cos/sin table (llama-3 scaled freqs
/// for the LM, plain freqs for the codec). `cos`/`sin` are `[T, head_dim]`.
pub const ROPE_TABLED_F32: &str = r#"
// 0=T 1=heads 2=head_dim 3=0
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> cos_t: array<f32>;
@group(0) @binding(2) var<storage, read> sin_t: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let d = p[2];
    let h = p[1];
    let half = d / 2u;
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0] * h * half) { return; }
    let j = i % half;
    let t = i / (h * half);
    let head = (i / half) % h;
    let base = t * h * d + head * d;
    let c = cos_t[t * d + j];
    let s = sin_t[t * d + j];
    let a = x[base + j];
    let b = x[base + j + half];
    x[base + j] = a * c - b * s;
    x[base + j + half] = b * c + a * s;
}
"#;

/// Single-query attention over a compact GQA cache `[T, kv_heads*D]`.
/// Identical score/sum order to `ATTENTION_DECODE_F32`; only the kv indexing
/// changes: stride `kv_heads*d`, kv head `head / (heads/kv_heads)`.
pub const ATTENTION_DECODE_COMPACT_F32: &str = r#"
// 0=len 1=heads 2=head_dim 3=kv_heads
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;
var<workgroup> scores: array<f32, 2048>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let heads = p[1];
    let d = p[2];
    let len = p[0];
    let head = wid.x;
    let lane = lid.x;
    let stride = p[3] * d;
    let kv_off = (head / (heads / p[3])) * d;
    let qbase = head * d;
    let scale = inverseSqrt(f32(d));

    var kk = lane;
    loop {
        if (kk >= len) { break; }
        let kbase = kk * stride + kv_off;
        var acc = 0.0;
        for (var i = 0u; i < d; i = i + 1u) {
            acc = acc + q[qbase + i] * k[kbase + i];
        }
        scores[kk] = acc * scale;
        kk = kk + 64u;
    }
    workgroupBarrier();

    var maxs = -1e30;
    for (var i = 0u; i < len; i = i + 1u) { maxs = max(maxs, scores[i]); }
    var sum = 0.0;
    for (var i = 0u; i < len; i = i + 1u) { sum = sum + exp(scores[i] - maxs); }
    let inv_sum = 1.0 / sum;

    if (lane < d) {
        var acc = 0.0;
        for (var j = 0u; j < len; j = j + 1u) {
            acc = acc + exp(scores[j] - maxs) * v[j * stride + kv_off + lane];
        }
        out[qbase + lane] = acc * inv_sum;
    }
}
"#;

/// Repeat KV heads for grouped-query attention: `[T, kv*D] -> [T, heads*D]`.
pub const REPEAT_KV_F32: &str = r#"
// 0=T 1=kv_heads 2=heads 3=head_dim
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let d = p[3];
    let heads = p[2];
    let kv = p[1];
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0] * heads * d) { return; }
    let t = i / (heads * d);
    let h = (i / d) % heads;
    let dd = i % d;
    let src_head = h / (heads / kv);
    y[i] = x[t * kv * d + src_head * d + dd];
}
"#;

/// ELU with alpha = 1: `x > 0 ? x : exp(x) - 1`.
pub const ELU_F32: &str = r#"
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> p: array<u32, 1>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0]) { return; }
    let v = x[i];
    x[i] = select(exp(v) - 1.0, v, v > 0.0);
}
"#;

// A register-blocked 64x64 tile (16x16 workgroup, 4x4 per thread, bank-padded
// shared tiles) was tried here and measured slower on the P104-100: 44 GFLOP/s
// against 86 for the simple kernel below, and a single 512x512 GEMV already costs
// 88 us on this card. Kept the simple kernel; revisit on real hardware.

/// Single-token GEMV: one warp per output row, lanes stride over K.
///
/// The 16x16 tiled kernel computes sixteen rows per tile and the LM's decode step
/// only ever needs one, so it did 16x the arithmetic in the hot loop. A warp per
/// row removes the waste: 512 rows become 64 workgroups of 8 warps.
/// Vectorized F32 GEMV for `k % 4 == 0`: 16-byte coalesced x/w loads and four
/// independent accumulator chains. `GEMV_F32` stays the fallback for odd `k`.
pub const GEMV_VEC4_F32: &str = r#"
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;
var<workgroup> red: array<array<f32, 32>, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let groups = p[2] / 4u;
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    if (row < p[1]) {
        let base = row * groups;
        var g = lane;
        loop {
            if (g >= groups) { break; }
            let wv = w[base + g];
            let xv = x[g];
            a0 = a0 + xv.x * wv.x;
            a1 = a1 + xv.y * wv.y;
            a2 = a2 + xv.z * wv.z;
            a3 = a3 + xv.w * wv.w;
            g = g + 32u;
        }
    }
    red[warp][lane] = (a0 + a1) + (a2 + a3);
    workgroupBarrier();
    if (lane == 0u && row < p[1]) {
        var sum = 0.0;
        for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + red[warp][j]; }
        if (p[3] == 1u) { sum = sum + b[row]; }
        y[row] = sum;
    }
}
"#;

pub const GEMV_F32: &str = r#"
// Shared with LINEAR_F32: 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;
var<workgroup> red: array<array<f32, 32>, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let kdim = p[2];
    var acc = 0.0;
    if (row < p[1]) {
        let base = row * kdim;
        var i = lane;
        loop {
            if (i >= kdim) { break; }
            acc = acc + x[i] * w[base + i];
            i = i + 32u;
        }
    }
    red[warp][lane] = acc;
    workgroupBarrier();
    if (lane == 0u && row < p[1]) {
        var sum = 0.0;
        for (var i = 0u; i < 32u; i = i + 1u) { sum = sum + red[warp][i]; }
        if (p[3] == 1u) { sum = sum + b[row]; }
        y[row] = sum;
    }
}
"#;

/// FP16-weight GEMV with f32 activations and accumulators.
///
/// Every `vec4<f16>` weight load is widened with `vec4<f32>()` before use.
pub const GEMV_F16_W: &str = r#"
enable f16;
// 0=m 1=n 2=k 3=has_bias
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 4>;
var<workgroup> red: array<array<f32, 32>, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let warp = lid.x / 32u;
    let lane = lid.x % 32u;
    let row = wid.x * 8u + warp;
    let groups = p[2] / 4u;
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    if (row < p[1]) {
        let base = row * groups;
        var g = lane;
        loop {
            if (g >= groups) { break; }
            let wv = vec4<f32>(w[base + g]);
            let xv = x[g];
            a0 = a0 + xv.x * wv.x;
            a1 = a1 + xv.y * wv.y;
            a2 = a2 + xv.z * wv.z;
            a3 = a3 + xv.w * wv.w;
            g = g + 32u;
        }
    }
    red[warp][lane] = (a0 + a1) + (a2 + a3);
    workgroupBarrier();
    if (lane == 0u && row < p[1]) {
        var sum = 0.0;
        for (var j = 0u; j < 32u; j = j + 1u) { sum = sum + red[warp][j]; }
        if (p[3] == 1u) { sum = sum + b[row]; }
        y[row] = sum;
    }
}
"#;

/// Subgroup variant of RMS_NORM_F32. The final combine is serial over subgroup
/// partials in subgroup-id order; correctness does not assume width 32.
pub const RMS_NORM_F32_SUBGROUP: &str = r#"
// 0=rows 1=cols 2=eps(bits) 3=0
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 4>;
var<workgroup> subred: array<f32, 16>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_size) sg: u32, @builtin(subgroup_invocation_id) sl: u32) {
    let cols = p[1];
    let lane = lid.x;
    let base = wid.x * cols;
    var acc = 0.0;
    var c = lane;
    loop {
        if (c >= cols) { break; }
        let v = x[base + c];
        acc = acc + v * v;
        c = c + 64u;
    }
    let reduced = subgroupAdd(acc);
    if (sl == 0u) {
        let sid = lane / sg;
        if (sid < 16u) { subred[sid] = reduced; }
    }
    workgroupBarrier();
    if (lane == 0u) {
        var total = 0.0;
        let ns = (63u + sg) / sg;
        for (var i = 0u; i < ns; i = i + 1u) { total = total + subred[i]; }
        subred[0] = inverseSqrt(total / f32(cols) + bitcast<f32>(p[2]));
    }
    workgroupBarrier();
    let inv = subred[0];
    c = lane;
    loop {
        if (c >= cols) { break; }
        y[base + c] = x[base + c] * inv * w[c];
        c = c + 64u;
    }
}
"#;

/// Sum of the sixteen audio embedding rows for one frame.
///
/// `out[d] = sum_cb table[cb * vocab + token[cb], d]`. Keeping this on the device
/// is what lets the generation loop sample without a host round-trip.
pub const EMBED_SUM_F32: &str = r#"
// 0=hidden 1=cb_offset 2=vocab 3=cb_count
@group(0) @binding(0) var<storage, read> table: array<f32>;
@group(0) @binding(1) var<storage, read> tokens: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let hidden = p[0];
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= hidden) { return; }
    var acc = 0.0;
    for (var j = 0u; j < p[3]; j = j + 1u) {
        let cb = p[1] + j;
        let row = cb * p[2] + tokens[cb];
        acc = acc + table[row * hidden + i];
    }
    out[i] = acc;
}
"#;

/// top-k sampler, port of `sample_topk` + `_multinomial_sample_one_no_sync`.
///
/// Mask EOS, divide by temperature, keep the top-k, then `argmax(probs / noise)`.
/// The cutoff is the exact k-th largest score, found by radix select on the
/// order-preserving u32 image of the f32 bits: four 8-bit passes, each one
/// O(vocab/256) scan plus a 256-bin walk, so ~50 element visits per lane
/// instead of the O(vocab^2) ranking this kernel used to do (2.8 ms a call,
/// 45 ms of a 59 ms depth frame; the whole decode loop samples 16 times).
/// max / sum / argmax then stay single strided passes; their reduction order is
/// unchanged from the parity-verified version, so results are bit-identical.
/// Subgroup-width-generic twin of `SAMPLE_TOPK_F32`. Replaces the three
/// thread-0 256-step scans with `subgroupMax` / `subgroupAdd` and a 64-entry
/// cross-subgroup merge. The argmax reduce keeps the exact lowest-index tie
/// break via `subgroupMin` on the indices of lanes holding the maximum.
pub const SAMPLE_TOPK_F32_SG: &str = r#"
// 0=vocab 1=topk 2=temperature(bits) 3=allow_eos*2 + out_offset 4=noise row offset
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> noise: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 5>;
var<workgroup> bins: array<atomic<u32>, 256>;
var<workgroup> part: array<f32, 256>;
var<workgroup> pidx: array<u32, 256>;
var<workgroup> state: array<u32, 2>;
var<workgroup> sub_val: array<f32, 64>;
// 256 lanes / subgroup size 4 is the widest cross-subgroup fan-in on the
// portability contract; the same array is reused by all three reductions.
var<workgroup> sub_idx: array<u32, 64>;

fn score(i: u32) -> f32 {
    if (i == 0u && (p[3] & 1u) == 0u) { return -1e5; }
    return logits[i] / bitcast<f32>(p[2]);
}
fn okey(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    if ((b & 0x80000000u) != 0u) { return ~b; }
    return b | 0x80000000u;
}
fn reduce_max(lane: u32, value: f32, sg: u32, sl: u32, is_active: bool) -> f32 {
    let best = subgroupMax(select(-1e30, value, is_active));
    if (sl == 0u) { sub_val[lane / sg] = best; }
    workgroupBarrier();
    var result = -1e30;
    for (var i = 0u; i < 256u / sg; i = i + 1u) { result = max(result, sub_val[i]); }
    workgroupBarrier();
    return result;
}
fn reduce_sum(lane: u32, value: f32, sg: u32, sl: u32, is_active: bool) -> f32 {
    let partial = subgroupAdd(select(0.0, value, is_active));
    if (sl == 0u) { sub_val[lane / sg] = partial; }
    workgroupBarrier();
    var result = 0.0;
    for (var i = 0u; i < 256u / sg; i = i + 1u) { result = result + sub_val[i]; }
    workgroupBarrier();
    return result;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(subgroup_size) sg: u32, @builtin(subgroup_invocation_id) sl: u32) {
    let lane = lid.x;
    let vocab = p[0];
    let topk = min(p[1], vocab);
    if (lane == 0u) {
        state[0] = 0u;
        state[1] = topk - 1u;
    }
    atomicStore(&bins[lane], 0u);
    workgroupBarrier();

    for (var digit_pass = 0u; digit_pass < 4u; digit_pass = digit_pass + 1u) {
        let shift = 24u - 8u * digit_pass;
        let prefix = state[0];
        var i = lane;
        loop {
            if (i >= vocab) { break; }
            let key = okey(score(i));
            if (((key >> shift) >> 8u) == prefix) { atomicAdd(&bins[(key >> shift) & 255u], 1u); }
            i = i + 256u;
        }
        workgroupBarrier();
        if (lane == 0u) {
            var acc = 0u;
            let rank = state[1];
            for (var d = 255u; ; d = d - 1u) {
                let c = atomicLoad(&bins[d]);
                if (acc + c > rank) {
                    state[0] = (prefix << 8u) | d;
                    state[1] = rank - acc;
                    break;
                }
                acc = acc + c;
            }
        }
        workgroupBarrier();
        atomicStore(&bins[lane], 0u);
        workgroupBarrier();
    }
    let cutoff = state[0];

    var local_max = -1e30;
    var i = lane;
    loop {
        if (i >= vocab) { break; }
        let v = score(i);
        if (okey(v) >= cutoff && v > local_max) { local_max = v; }
        i = i + 256u;
    }
    let maxv = reduce_max(lane, local_max, sg, sl, true);

    var local_sum = 0.0;
    i = lane;
    loop {
        if (i >= vocab) { break; }
        let v = score(i);
        if (okey(v) >= cutoff) { local_sum = local_sum + exp(v - maxv); }
        i = i + 256u;
    }
    let total = reduce_sum(lane, local_sum, sg, sl, true);

    var best_ratio = -1e30;
    var best = 0u;
    i = lane;
    loop {
        if (i >= vocab) { break; }
        let v = score(i);
        if (okey(v) >= cutoff) {
            let ratio = (exp(v - maxv) / total) / noise[p[4] + i];
            if (ratio > best_ratio) { best_ratio = ratio; best = i; }
        }
        i = i + 256u;
    }
    let sg_best = subgroupMax(best_ratio);
    let sg_index = subgroupMin(select(0xFFFFFFFFu, best, best_ratio == sg_best));
    if (sl == 0u) {
        let sid = lane / sg;
        sub_val[sid] = sg_best;
        sub_idx[sid] = sg_index;
    }
    workgroupBarrier();
    var pick_ratio = -1e30;
    var pick = 0xFFFFFFFFu;
    for (var k = 0u; k < 256u / sg; k = k + 1u) {
        let r = sub_val[k];
        let index = sub_idx[k];
        if (r > pick_ratio || (r == pick_ratio && index < pick)) {
            pick_ratio = r;
            pick = index;
        }
    }
    if (lane == 0u) { out[p[3] >> 1u] = pick; }
}
"#;
/// [`SAMPLE_TOPK_F32_SG`] with the embedding gather folded in.
///
/// The depth decoder always samples a codebook and then gathers that token's
/// embedding row; doing it here removes one dispatch per codebook (17 a frame)
/// and the two are in the same workgroup, so the row is read right after the
/// token is written. Pure copy, same values, same order — the projection that
/// reads the row is a later dispatch either way.
pub fn sample_topk_embed(sg: bool) -> String {
    let base = if sg { SAMPLE_TOPK_F32_SG } else { SAMPLE_TOPK_F32 };
    let mut text = base.replace(
        "@group(0) @binding(3) var<storage, read> p: array<u32, 5>;",
        "@group(0) @binding(3) var<storage, read> table: array<f32>;\n\
         @group(0) @binding(4) var<storage, read_write> embed_out: array<f32>;\n\
         @group(0) @binding(5) var<storage, read> p: array<u32, 6>;",
    );
    let gather = "    workgroupBarrier();\n    let cb = p[3] >> 1u;\n    let base = (cb * p[0] + out[cb]) * p[5];\n    for (var e = lid.x; e < p[5]; e = e + 256u) { embed_out[e] = table[base + e]; }\n";
    let end = text.rfind("\n}").expect("main's closing brace");
    text.insert_str(end + 1, gather);
    text
}

pub const SAMPLE_TOPK_F32: &str = r#"
// 0=vocab 1=topk 2=temperature(bits) 3=allow_eos*2 + out_offset 4=noise row offset
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> noise: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read> p: array<u32, 5>;
var<workgroup> bins: array<atomic<u32>, 256>;
var<workgroup> part: array<f32, 256>;
var<workgroup> pidx: array<u32, 256>;
// 0 = key prefix chosen so far, 1 = rank still to skip inside that prefix
var<workgroup> state: array<u32, 2>;

fn score(i: u32) -> f32 {
    if (i == 0u && (p[3] & 1u) == 0u) { return -1e5; }
    return logits[i] / bitcast<f32>(p[2]);
}

// Monotone map f32 -> u32: comparing keys orders the floats, ties and all.
fn okey(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    if ((b & 0x80000000u) != 0u) { return ~b; }
    return b | 0x80000000u;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let vocab = p[0];
    let topk = min(p[1], vocab);
    if (lane == 0u) {
        state[0] = 0u;
        state[1] = topk - 1u;
    }
    atomicStore(&bins[lane], 0u);
    workgroupBarrier();

    // Radix select, most significant digit first. `prefix` is the high digits
    // already fixed, so digit_pass p only counts keys inside that prefix; `rank` is
    // the number of keys still to skip inside it.
    for (var digit_pass = 0u; digit_pass < 4u; digit_pass = digit_pass + 1u) {
        let shift = 24u - 8u * digit_pass;
        let prefix = state[0];
        var i = lane;
        loop {
            if (i >= vocab) { break; }
            let key = okey(score(i));
            if (((key >> shift) >> 8u) == prefix) {
                atomicAdd(&bins[(key >> shift) & 255u], 1u);
            }
            i = i + 256u;
        }
        workgroupBarrier();
        if (lane == 0u) {
            var acc = 0u;
            let rank = state[1];
            for (var d = 255u; ; d = d - 1u) {
                let c = atomicLoad(&bins[d]);
                if (acc + c > rank) {
                    state[0] = (prefix << 8u) | d;
                    state[1] = rank - acc;
                    break;
                }
                acc = acc + c;
            }
        }
        workgroupBarrier();
        atomicStore(&bins[lane], 0u);
        workgroupBarrier();
    }
    let cutoff = state[0];

    // Parallel max over surviving scores.
    var local_max = -1e30;
    var i = lane;
    loop {
        if (i >= vocab) { break; }
        let v = score(i);
        if (okey(v) >= cutoff && v > local_max) { local_max = v; }
        i = i + 256u;
    }
    part[lane] = local_max;
    workgroupBarrier();
    if (lane == 0u) {
        var m = -1e30;
        for (var j = 0u; j < 256u; j = j + 1u) { m = max(m, part[j]); }
        part[0] = m;
    }
    workgroupBarrier();
    let maxv = part[0];

    // Parallel sum of exp(score - max) over survivors.
    var local_sum = 0.0;
    i = lane;
    loop {
        if (i >= vocab) { break; }
        let v = score(i);
        if (okey(v) >= cutoff) { local_sum = local_sum + exp(v - maxv); }
        i = i + 256u;
    }
    part[lane] = local_sum;
    workgroupBarrier();
    if (lane == 0u) {
        var sum = 0.0;
        for (var j = 0u; j < 256u; j = j + 1u) { sum = sum + part[j]; }
        part[0] = sum;
    }
    workgroupBarrier();
    let total = part[0];

    // argmax(probs / noise) over survivors: per-lane best, then a reduce that
    // breaks exact ties towards the lower index, i.e. the same token the old
    // serial scan produced.
    var best_ratio = -1e30;
    var best = 0u;
    i = lane;
    loop {
        if (i >= vocab) { break; }
        let v = score(i);
        if (okey(v) >= cutoff) {
            let ratio = (exp(v - maxv) / total) / noise[p[4] + i];
            if (ratio > best_ratio) { best_ratio = ratio; best = i; }
        }
        i = i + 256u;
    }
    part[lane] = best_ratio;
    pidx[lane] = best;
    workgroupBarrier();
    if (lane == 0u) {
        var pick_ratio = -1e30;
        var pick = 0u;
        for (var j = 0u; j < 256u; j = j + 1u) {
            let r = part[j];
            let index = pidx[j];
            if (r > pick_ratio || (r == pick_ratio && index < pick)) {
                pick_ratio = r;
                pick = index;
            }
        }
        out[p[3] >> 1u] = pick;
    }
}
"#;

/// Register-blocked channels-last conv: 8 timesteps x 4 channels per thread.
///
/// Weights are read once per eight FMAs (vs once per FMA in the naive kernel), so
/// the kernel needs ~500 GB/s of cache bandwidth at the card's 2.1 TFLOP/s instead
/// of the ~2 TB/s that made the simple version stall at 49 GFLOP/s. The 32
/// accumulators are named locals: an `array<f32, N>` spills out of registers on
/// this backend (see ctc-forced-aligner-wgpu's tile notes).
pub const CONV1D_REG_GPU: &str = r#"
// 0=cin 1=cout 2=ks 3=dilation 4=stride 5=pad 6=t_in 7=t_out
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 8>;

const TT: u32 = 128u;
const CT: u32 = 64u;
// Staged input channels (stride <= 2: the window fits 16 channels in 20 KB). The window length is `TT * stride + span`, so with the
// worst stride the codec uses (8) a chunk of 4 keeps the staging inside 18 KB of
// workgroup memory; sizing it for the largest case is what a constant `WIN`
// silently broke before (shared-memory overrun on strided layers).
// 8 channels per chunk, not 16: `stage` below has to stay inside the WebGPU
// downlevel limit of 16,384 B of workgroup memory (16 chunks x 320 samples was
// 20,480 B). The chunk size does not touch the arithmetic - each output still
// accumulates over ascending ci and ascending tap, only the chunk boundaries
// move - so the result is bit-identical.
const CI: u32 = 8u;
const WIN_MAX: u32 = 128u * 8u + 64u;

var<workgroup> stage: array<f32, 8 * 320>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) tid: u32,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let t0 = wid.x * TT;
    let co0 = wid.y * CT;
    let t_base = t0 + lid.y * 8u;
    let c_base = co0 + lid.x * 4u;
    let span = (p[2] - 1u) * p[3] + 1u;
    let win_len = TT * p[4] + span;

    var a00: f32 = 0.0;
    var a01: f32 = 0.0;
    var a02: f32 = 0.0;
    var a03: f32 = 0.0;
    var a10: f32 = 0.0;
    var a11: f32 = 0.0;
    var a12: f32 = 0.0;
    var a13: f32 = 0.0;
    var a20: f32 = 0.0;
    var a21: f32 = 0.0;
    var a22: f32 = 0.0;
    var a23: f32 = 0.0;
    var a30: f32 = 0.0;
    var a31: f32 = 0.0;
    var a32: f32 = 0.0;
    var a33: f32 = 0.0;
    var a40: f32 = 0.0;
    var a41: f32 = 0.0;
    var a42: f32 = 0.0;
    var a43: f32 = 0.0;
    var a50: f32 = 0.0;
    var a51: f32 = 0.0;
    var a52: f32 = 0.0;
    var a53: f32 = 0.0;
    var a60: f32 = 0.0;
    var a61: f32 = 0.0;
    var a62: f32 = 0.0;
    var a63: f32 = 0.0;
    var a70: f32 = 0.0;
    var a71: f32 = 0.0;
    var a72: f32 = 0.0;
    var a73: f32 = 0.0;

    let chunks = (p[0] + CI - 1u) / CI;
    for (var c0 = 0u; c0 < chunks; c0 = c0 + 1u) {
        for (var i = tid; i < CI * win_len; i = i + 256u) {
            let ci_local = i % CI;
            let j = i / CI;
            let ci = c0 * CI + ci_local;
            var value = 0.0;
            if (ci < p[0]) {
                let src = i32(t0 * p[4]) + i32(j) - i32(p[5]);
                if (src >= 0 && src < i32(p[6])) {
                    value = x[u32(src) * p[0] + ci];
                }
            }
            stage[ci_local * win_len + j] = value;
        }
        workgroupBarrier();

        for (var ci_local = 0u; ci_local < CI; ci_local = ci_local + 1u) {
            let ci = c0 * CI + ci_local;
            if (ci >= p[0]) { continue; }
            for (var tap = 0u; tap < p[2]; tap = tap + 1u) {
                var xv: array<f32, 8>;
                for (var i = 0u; i < 8u; i = i + 1u) {
                    xv[i] = stage[ci_local * win_len + (lid.y * 8u + i) * p[4] + tap * p[3]];
                }
                let wbase = (tap * p[0] + ci) * p[1] + c_base;
                let wv0 = w[wbase];
                let wv1 = w[wbase + 1u];
                let wv2 = w[wbase + 2u];
                let wv3 = w[wbase + 3u];
                a00 = a00 + xv[0] * wv0;
                a01 = a01 + xv[0] * wv1;
                a02 = a02 + xv[0] * wv2;
                a03 = a03 + xv[0] * wv3;
                a10 = a10 + xv[1] * wv0;
                a11 = a11 + xv[1] * wv1;
                a12 = a12 + xv[1] * wv2;
                a13 = a13 + xv[1] * wv3;
                a20 = a20 + xv[2] * wv0;
                a21 = a21 + xv[2] * wv1;
                a22 = a22 + xv[2] * wv2;
                a23 = a23 + xv[2] * wv3;
                a30 = a30 + xv[3] * wv0;
                a31 = a31 + xv[3] * wv1;
                a32 = a32 + xv[3] * wv2;
                a33 = a33 + xv[3] * wv3;
                a40 = a40 + xv[4] * wv0;
                a41 = a41 + xv[4] * wv1;
                a42 = a42 + xv[4] * wv2;
                a43 = a43 + xv[4] * wv3;
                a50 = a50 + xv[5] * wv0;
                a51 = a51 + xv[5] * wv1;
                a52 = a52 + xv[5] * wv2;
                a53 = a53 + xv[5] * wv3;
                a60 = a60 + xv[6] * wv0;
                a61 = a61 + xv[6] * wv1;
                a62 = a62 + xv[6] * wv2;
                a63 = a63 + xv[6] * wv3;
                a70 = a70 + xv[7] * wv0;
                a71 = a71 + xv[7] * wv1;
                a72 = a72 + xv[7] * wv2;
                a73 = a73 + xv[7] * wv3;
            }
        }
        workgroupBarrier();
    }

        let cc0 = c_base + 0u;
        let cc1 = c_base + 1u;
        let cc2 = c_base + 2u;
        let cc3 = c_base + 3u;
        if (t_base + 0u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 0u) * p[1] + cc0] = a00 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 0u) * p[1] + cc1] = a01 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 0u) * p[1] + cc2] = a02 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 0u) * p[1] + cc3] = a03 + b[cc3]; }
        }
        if (t_base + 1u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 1u) * p[1] + cc0] = a10 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 1u) * p[1] + cc1] = a11 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 1u) * p[1] + cc2] = a12 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 1u) * p[1] + cc3] = a13 + b[cc3]; }
        }
        if (t_base + 2u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 2u) * p[1] + cc0] = a20 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 2u) * p[1] + cc1] = a21 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 2u) * p[1] + cc2] = a22 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 2u) * p[1] + cc3] = a23 + b[cc3]; }
        }
        if (t_base + 3u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 3u) * p[1] + cc0] = a30 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 3u) * p[1] + cc1] = a31 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 3u) * p[1] + cc2] = a32 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 3u) * p[1] + cc3] = a33 + b[cc3]; }
        }
        if (t_base + 4u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 4u) * p[1] + cc0] = a40 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 4u) * p[1] + cc1] = a41 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 4u) * p[1] + cc2] = a42 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 4u) * p[1] + cc3] = a43 + b[cc3]; }
        }
        if (t_base + 5u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 5u) * p[1] + cc0] = a50 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 5u) * p[1] + cc1] = a51 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 5u) * p[1] + cc2] = a52 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 5u) * p[1] + cc3] = a53 + b[cc3]; }
        }
        if (t_base + 6u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 6u) * p[1] + cc0] = a60 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 6u) * p[1] + cc1] = a61 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 6u) * p[1] + cc2] = a62 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 6u) * p[1] + cc3] = a63 + b[cc3]; }
        }
        if (t_base + 7u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 7u) * p[1] + cc0] = a70 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 7u) * p[1] + cc1] = a71 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 7u) * p[1] + cc2] = a72 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 7u) * p[1] + cc3] = a73 + b[cc3]; }
        }
}
"#;
pub const CONV1D_REG_GPU_STRIDED: &str = r#"
// 0=cin 1=cout 2=ks 3=dilation 4=stride 5=pad 6=t_in 7=t_out
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 8>;

const TT: u32 = 128u;
const CT: u32 = 64u;
// Staged input channels. The window length is `TT * stride + span`, so with the
// worst stride the codec uses (8) a chunk of 4 keeps the staging inside 18 KB of
// workgroup memory; sizing it for the largest case is what a constant `WIN`
// silently broke before (shared-memory overrun on strided layers).
// 3 channels per chunk, not 4: `stage` below has to stay inside the WebGPU
// downlevel limit of 16,384 B of workgroup memory (4 chunks x 1152 samples was
// 18,432 B). The chunk size does not touch the arithmetic - each output still
// accumulates over ascending ci and ascending tap - so the result is
// bit-identical.
const CI: u32 = 3u;
const WIN_MAX: u32 = 128u * 8u + 64u;

var<workgroup> stage: array<f32, 3 * 1152>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) tid: u32,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let t0 = wid.x * TT;
    let co0 = wid.y * CT;
    let t_base = t0 + lid.y * 8u;
    let c_base = co0 + lid.x * 4u;
    let span = (p[2] - 1u) * p[3] + 1u;
    let win_len = TT * p[4] + span;

    var a00: f32 = 0.0;
    var a01: f32 = 0.0;
    var a02: f32 = 0.0;
    var a03: f32 = 0.0;
    var a10: f32 = 0.0;
    var a11: f32 = 0.0;
    var a12: f32 = 0.0;
    var a13: f32 = 0.0;
    var a20: f32 = 0.0;
    var a21: f32 = 0.0;
    var a22: f32 = 0.0;
    var a23: f32 = 0.0;
    var a30: f32 = 0.0;
    var a31: f32 = 0.0;
    var a32: f32 = 0.0;
    var a33: f32 = 0.0;
    var a40: f32 = 0.0;
    var a41: f32 = 0.0;
    var a42: f32 = 0.0;
    var a43: f32 = 0.0;
    var a50: f32 = 0.0;
    var a51: f32 = 0.0;
    var a52: f32 = 0.0;
    var a53: f32 = 0.0;
    var a60: f32 = 0.0;
    var a61: f32 = 0.0;
    var a62: f32 = 0.0;
    var a63: f32 = 0.0;
    var a70: f32 = 0.0;
    var a71: f32 = 0.0;
    var a72: f32 = 0.0;
    var a73: f32 = 0.0;

    let chunks = (p[0] + CI - 1u) / CI;
    for (var c0 = 0u; c0 < chunks; c0 = c0 + 1u) {
        for (var i = tid; i < CI * win_len; i = i + 256u) {
            let ci_local = i % CI;
            let j = i / CI;
            let ci = c0 * CI + ci_local;
            var value = 0.0;
            if (ci < p[0]) {
                let src = i32(t0 * p[4]) + i32(j) - i32(p[5]);
                if (src >= 0 && src < i32(p[6])) {
                    value = x[u32(src) * p[0] + ci];
                }
            }
            stage[ci_local * win_len + j] = value;
        }
        workgroupBarrier();

        for (var ci_local = 0u; ci_local < CI; ci_local = ci_local + 1u) {
            let ci = c0 * CI + ci_local;
            if (ci >= p[0]) { continue; }
            for (var tap = 0u; tap < p[2]; tap = tap + 1u) {
                var xv: array<f32, 8>;
                for (var i = 0u; i < 8u; i = i + 1u) {
                    xv[i] = stage[ci_local * win_len + (lid.y * 8u + i) * p[4] + tap * p[3]];
                }
                let wbase = (tap * p[0] + ci) * p[1] + c_base;
                let wv0 = w[wbase];
                let wv1 = w[wbase + 1u];
                let wv2 = w[wbase + 2u];
                let wv3 = w[wbase + 3u];
                a00 = a00 + xv[0] * wv0;
                a01 = a01 + xv[0] * wv1;
                a02 = a02 + xv[0] * wv2;
                a03 = a03 + xv[0] * wv3;
                a10 = a10 + xv[1] * wv0;
                a11 = a11 + xv[1] * wv1;
                a12 = a12 + xv[1] * wv2;
                a13 = a13 + xv[1] * wv3;
                a20 = a20 + xv[2] * wv0;
                a21 = a21 + xv[2] * wv1;
                a22 = a22 + xv[2] * wv2;
                a23 = a23 + xv[2] * wv3;
                a30 = a30 + xv[3] * wv0;
                a31 = a31 + xv[3] * wv1;
                a32 = a32 + xv[3] * wv2;
                a33 = a33 + xv[3] * wv3;
                a40 = a40 + xv[4] * wv0;
                a41 = a41 + xv[4] * wv1;
                a42 = a42 + xv[4] * wv2;
                a43 = a43 + xv[4] * wv3;
                a50 = a50 + xv[5] * wv0;
                a51 = a51 + xv[5] * wv1;
                a52 = a52 + xv[5] * wv2;
                a53 = a53 + xv[5] * wv3;
                a60 = a60 + xv[6] * wv0;
                a61 = a61 + xv[6] * wv1;
                a62 = a62 + xv[6] * wv2;
                a63 = a63 + xv[6] * wv3;
                a70 = a70 + xv[7] * wv0;
                a71 = a71 + xv[7] * wv1;
                a72 = a72 + xv[7] * wv2;
                a73 = a73 + xv[7] * wv3;
            }
        }
        workgroupBarrier();
    }

        let cc0 = c_base + 0u;
        let cc1 = c_base + 1u;
        let cc2 = c_base + 2u;
        let cc3 = c_base + 3u;
        if (t_base + 0u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 0u) * p[1] + cc0] = a00 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 0u) * p[1] + cc1] = a01 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 0u) * p[1] + cc2] = a02 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 0u) * p[1] + cc3] = a03 + b[cc3]; }
        }
        if (t_base + 1u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 1u) * p[1] + cc0] = a10 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 1u) * p[1] + cc1] = a11 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 1u) * p[1] + cc2] = a12 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 1u) * p[1] + cc3] = a13 + b[cc3]; }
        }
        if (t_base + 2u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 2u) * p[1] + cc0] = a20 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 2u) * p[1] + cc1] = a21 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 2u) * p[1] + cc2] = a22 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 2u) * p[1] + cc3] = a23 + b[cc3]; }
        }
        if (t_base + 3u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 3u) * p[1] + cc0] = a30 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 3u) * p[1] + cc1] = a31 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 3u) * p[1] + cc2] = a32 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 3u) * p[1] + cc3] = a33 + b[cc3]; }
        }
        if (t_base + 4u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 4u) * p[1] + cc0] = a40 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 4u) * p[1] + cc1] = a41 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 4u) * p[1] + cc2] = a42 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 4u) * p[1] + cc3] = a43 + b[cc3]; }
        }
        if (t_base + 5u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 5u) * p[1] + cc0] = a50 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 5u) * p[1] + cc1] = a51 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 5u) * p[1] + cc2] = a52 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 5u) * p[1] + cc3] = a53 + b[cc3]; }
        }
        if (t_base + 6u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 6u) * p[1] + cc0] = a60 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 6u) * p[1] + cc1] = a61 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 6u) * p[1] + cc2] = a62 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 6u) * p[1] + cc3] = a63 + b[cc3]; }
        }
        if (t_base + 7u < p[7]) {
            if (cc0 < p[1]) { y[(t_base + 7u) * p[1] + cc0] = a70 + b[cc0]; }
            if (cc1 < p[1]) { y[(t_base + 7u) * p[1] + cc1] = a71 + b[cc1]; }
            if (cc2 < p[1]) { y[(t_base + 7u) * p[1] + cc2] = a72 + b[cc2]; }
            if (cc3 < p[1]) { y[(t_base + 7u) * p[1] + cc3] = a73 + b[cc3]; }
        }
}
"#;

// ---- out-of-place elementwise variants ----
//
// These exist so the codec stops paying `dev.copy(x)` (a whole extra tensor
// pass) before an in-place activation. The arithmetic is character-for-character
// the in-place kernel's, so the result is bit-identical.

/// `dst = clamp(src, -1, 1)`: `wav.clamp(min=-1, max=1)` of the reference.
pub const CLAMP_F32: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 1>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= p[0]) { return; }
    y[i] = clamp(x[i], -1.0, 1.0);
}
"#;

/// SnakeBeta out of place, `[channels, time]` (see [`SNAKE_BETA_F32`] for the
/// arithmetic: alpha/beta arrive pre-exp'ed).
pub const SNAKE_BETA_F32_OUT: &str = r#"
// 0=channels 1=time
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> alpha: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= p[0] * p[1]) { return; }
    let c = idx / p[1];
    let v = x[idx];
    let s = sin(v * alpha[c]);
    y[idx] = v + s * s / beta[c];
}
"#;

/// SnakeBeta out of place, channels-last `[time, channels]` (see
/// [`SNAKE_BETA_CL_F32`]).
pub const SNAKE_BETA_CL_F32_OUT: &str = r#"
// 0=time 1=channels
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> alpha: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> p: array<u32, 2>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 128u;
    if (idx >= p[0] * p[1]) { return; }
    let c = idx % p[1];
    let v = x[idx];
    let s = sin(v * alpha[c]);
    y[idx] = v + s * s / beta[c];
}
"#;

/// Replicate pad of a `[channels, time]` tensor: `dst[c, pad + t] = src[c, t]`,
/// with the `pad` slots on the left copied from sample 0 and the `tail` slots on
/// the right copied from sample `time - 1`.
///
/// This is the codec's one `pad_mode="replicate"` module (`decoder.downsample`).
/// Doing it on the card keeps the 512 x 43 x 4-byte activation there: the host
/// round trip used to download the whole tensor, pad it and upload it again.
pub const REPLICATE_PAD_F32: &str = r#"
// 0=channels 1=time 2=pad 3=tail
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let channels = p[0];
    let time = p[1];
    let pad = p[2];
    let tail = p[3];
    let padded = time + pad + tail;
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= channels * padded) { return; }
    let c = i / padded;
    let slot = i % padded;
    // Left pad replicates sample 0, right tail replicates the last sample.
    var t = 0u;
    if (slot >= pad) { t = slot - pad; }
    if (t >= time) { t = time - 1u; }
    y[i] = x[c * time + t];
}
"#;

/// Replicate pad of a channels-last `[time, channels]` tensor.
pub const REPLICATE_PAD_CL_F32: &str = r#"
// 0=time 1=channels 2=pad 3=tail
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> p: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let time = p[0];
    let channels = p[1];
    let padded = time + p[2] + p[3];
    let i = gid.x + gid.y * nwg.x * 128u;
    if (i >= padded * channels) { return; }
    let t = i / channels;
    let c = i % channels;
    var src = 0u;
    if (t >= p[2]) { src = t - p[2]; }
    if (src >= time) { src = time - 1u; }
    y[i] = x[src * channels + c];
}
"#;

// ---------------------------------------------------------------------------
// Shader registry
// ---------------------------------------------------------------------------

/// Every WGSL source in this file, by Rust constant name.
///
/// The GPU self-check (`src/bin/gpu_check.rs`) validates each entry with Naga,
/// asserts the 16 KiB workgroup-memory limit and looks for a `workgroupBarrier()`
/// under divergent control flow; the pipeline cache fingerprints the whole set so
/// a stale `.pipeline_cache` from an older shader set is never loaded.
///
/// A unit test (`tests::registry_is_complete`) parses this file and fails if a
/// `pub const ... : &str` is missing here, so the list cannot silently rot.
pub const ALL_SHADERS: &[(&str, &str)] = &[
    ("RESIDUAL_F32", RESIDUAL_F32),
    ("LINEAR_F32", LINEAR_F32),
    ("LINEAR_ROW_F32", LINEAR_ROW_F32),
    ("GEMM_64X64_F32", GEMM_64X64_F32),
    ("GEMM_64X64_F16", GEMM_64X64_F16),
    ("GEMV_MULTI_F32", GEMV_MULTI_F32),
    ("RVQ_ARGMIN_SUB_F32", RVQ_ARGMIN_SUB_F32),
    ("CONV1D_F32", CONV1D_F32),
    ("SNAKE_BETA_F32", SNAKE_BETA_F32),
    ("SNAKE_BETA_CL_F32", SNAKE_BETA_CL_F32),
    ("ADD_F32", ADD_F32),
    ("GATHER_SUM_F32", GATHER_SUM_F32),
    ("TRANSPOSE_F32", TRANSPOSE_F32),
    ("TRANSPOSE_TILED_F32", TRANSPOSE_TILED_F32),
    ("RMS_NORM_F32", RMS_NORM_F32),
    ("LAYER_NORM_F32", LAYER_NORM_F32),
    ("SILU_MUL_F32", SILU_MUL_F32),
    ("SCALE_COLS_F32", SCALE_COLS_F32),
    ("ADD_SCALED_F32", ADD_SCALED_F32),
    ("ROPE_F32", ROPE_F32),
    ("ATTENTION_F32", ATTENTION_F32),
    ("FLASH_ATTENTION_F32", FLASH_ATTENTION_F32),
    ("FLASH_ATTENTION_F16", FLASH_ATTENTION_F16),
    ("FLASH_ATTENTION_SG_F32", FLASH_ATTENTION_SG_F32),
    ("ATTENTION_DECODE_COMPACT_F32", ATTENTION_DECODE_COMPACT_F32),
    ("CONV1D_DW_F32", CONV1D_DW_F32),
    ("CONV_TRANSPOSE_F32", CONV_TRANSPOSE_F32),
    ("PHASED_INTERLEAVE_F32", PHASED_INTERLEAVE_F32),
    ("GELU_F32", GELU_F32),
    ("COPY_RANGE_F32", COPY_RANGE_F32),
    ("FILL_F32", FILL_F32),
    ("COPY_F32", COPY_F32),
    ("QKV_ATTEND_F32", QKV_ATTEND_F32),
    ("QKV_ATTEND_COMPACT_F32", QKV_ATTEND_COMPACT_F32),
    ("QKV_ATTEND_COMPACT_SG_F32", QKV_ATTEND_COMPACT_SG_F32),
    ("GEMV_F32_SG", GEMV_F32_SG),
    ("GEMV_VEC4_F32_SG", GEMV_VEC4_F32_SG),
    ("GEMV_ADD_F32_SG", GEMV_ADD_F32_SG),
    ("NORM_GEMV_F32_SG", NORM_GEMV_F32_SG),
    ("NORM_GATEUP_F32_SG", NORM_GATEUP_F32_SG),
    ("SILU_DOWN_F32_SG", SILU_DOWN_F32_SG),
    ("GEMV_BF16_SG", GEMV_BF16_SG),
    ("GEMV_ADD_BF16_SG", GEMV_ADD_BF16_SG),
    ("NORM_GEMV_BF16_SG", NORM_GEMV_BF16_SG),
    ("NORM_GATEUP_BF16_SG", NORM_GATEUP_BF16_SG),
    ("SILU_DOWN_BF16_SG", SILU_DOWN_BF16_SG),
    ("CONV1D_CL_F32", CONV1D_CL_F32),
    ("CONV1D_CL_SNAKE_F32_T128", CONV1D_CL_SNAKE_F32_T128),
    ("CONV1D_CL_SNAKE_F16", CONV1D_CL_SNAKE_F16),
    ("CONV1D_CL_SNAKE_F16_T128", CONV1D_CL_SNAKE_F16_T128),
    ("GEMM_64X64_SNAKE_RES_F32", GEMM_64X64_SNAKE_RES_F32),
    ("GEMV_ADD_F32", GEMV_ADD_F32),
    ("NORM_GATEUP_F32", NORM_GATEUP_F32),
    ("NORM_GEMV_F32", NORM_GEMV_F32),
    ("SILU_DOWN_F32", SILU_DOWN_F32),
    ("GEMV_BF16_F32", GEMV_BF16_F32),
    ("RMS_NORM_F32_SUBGROUP", RMS_NORM_F32_SUBGROUP),
    ("NORM_GEMV_BF16_F32", NORM_GEMV_BF16_F32),
    ("GEMV_ADD_BF16_F32", GEMV_ADD_BF16_F32),
    ("NORM_GATEUP_BF16_F32", NORM_GATEUP_BF16_F32),
    ("SILU_DOWN_BF16_F32", SILU_DOWN_BF16_F32),
    ("WRITE_ROWS_F32", WRITE_ROWS_F32),
    ("ATTENTION_DECODE_F32", ATTENTION_DECODE_F32),
    ("ROPE_TABLED_F32", ROPE_TABLED_F32),
    ("REPEAT_KV_F32", REPEAT_KV_F32),
    ("ELU_F32", ELU_F32),
    ("GEMV_VEC4_F32", GEMV_VEC4_F32),
    ("GEMV_F16_W", GEMV_F16_W),
    ("GEMV_F32", GEMV_F32),
    ("EMBED_SUM_F32", EMBED_SUM_F32),
    ("SAMPLE_TOPK_F32", SAMPLE_TOPK_F32),
    ("SAMPLE_TOPK_F32_SG", SAMPLE_TOPK_F32_SG),
    ("CONV1D_REG_GPU", CONV1D_REG_GPU),
    ("CONV1D_REG_GPU_STRIDED", CONV1D_REG_GPU_STRIDED),
    ("CLAMP_F32", CLAMP_F32),
    ("SNAKE_BETA_F32_OUT", SNAKE_BETA_F32_OUT),
    ("SNAKE_BETA_CL_F32_OUT", SNAKE_BETA_CL_F32_OUT),
    ("REPLICATE_PAD_F32", REPLICATE_PAD_F32),
    ("REPLICATE_PAD_CL_F32", REPLICATE_PAD_CL_F32),
];

/// FNV-1a over every shader source, in registry order.
///
/// Part of the pipeline-cache file name: a cache built from a different shader
/// set must never be loaded, and the driver is not asked to notice.
pub fn source_fingerprint() -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for (name, source) in ALL_SHADERS {
        for byte in name.as_bytes().iter().chain(source.as_bytes()) {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
    }
    hash
}

/// Bytes of `var<workgroup>` storage one shader declares.
///
/// WebGPU's downlevel minimum is 16,384 B; exceeding it fails pipeline creation
/// on 16 KiB adapters (some Apple/Mali/Adreno parts) instead of anywhere near
/// the code the author would look at. Walked straight off the Naga module so a
/// new `var<workgroup>` cannot be missed by a text search.
pub fn workgroup_bytes(source: &str) -> Result<u32, String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let mut total = 0u32;
    for (_, var) in module.global_variables.iter() {
        if var.space != naga::AddressSpace::WorkGroup {
            continue;
        }
        total += type_size(&module.types, var.ty)?;
    }
    Ok(total)
}

fn scalar_bytes(scalar: naga::Scalar) -> u32 {
    u32::from(scalar.width) / 8
}

/// Size of one value of `ty`, `array` extents included.
fn type_size(
    types: &naga::UniqueArena<naga::Type>,
    ty: naga::Handle<naga::Type>,
) -> Result<u32, String> {
    use naga::TypeInner as I;
    Ok(match &types[ty].inner {
        I::Scalar(scalar) => scalar_bytes(*scalar),
        I::Atomic(scalar) => scalar_bytes(*scalar),
        I::Vector { size, scalar } => scalar_bytes(*scalar) * u32::from(*size),
        I::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let rows = u32::from(*rows) + (u32::from(*rows) & 1);
            scalar_bytes(*scalar) * rows * u32::from(*columns)
        }
        I::Array { size, stride, .. } => {
            let n = match size {
                naga::ArraySize::Constant(n) => u32::from(*n),
                other => return Err(format!("workgroup array of {other:?} is not a constant")),
            };
            n * (*stride)
        }
        I::Struct { members, span } => {
            let mut end = 0u32;
            for member in members {
                end = end.max(member.offset + type_size(types, member.ty)?);
            }
            end.max(*span)
        }
        other => return Err(format!("workgroup memory of type {other:?} is not handled")),
    })
}

/// Parse + validate one WGSL source the way `gpu_check` does.
///
/// `Capabilities` include `SUBGROUP` and `SHADER_FLOAT16` so the stage 2/3
/// shaders this repo will grow also validate here instead of only on hardware
/// that supports them.
pub fn validate_wgsl(source: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16
            | naga::valid::Capabilities::SUBGROUP
            | naga::valid::Capabilities::SUBGROUP_BARRIER,
    );
    validator
        .validate(&module)
        .map(|_| ())
        .map_err(|e| e.emit_to_string(source))
}

/// Line numbers (1-based) of `workgroupBarrier()` calls that sit inside a
/// branch some invocations of the same workgroup may not take.
///
/// The rule that matters: a barrier must be in *uniform* control flow. The
/// cheap, conservative test below flags a barrier that appears inside a block
/// opened by an `if` whose condition mentions a per-invocation value
/// (`row`, `lane`, `tid`, `gid`, `lid`, `idx`, `i`, `t`, `j`, ...) or whose
/// block is inside another such block. It is deliberately over-eager: a false
/// positive costs one comment, a false negative hangs a driver.
pub fn divergent_barriers(source: &str) -> Vec<usize> {
    // Condition-local names that differ between invocations of one workgroup.
    const PER_INVOCATION: &[&str] = &[
        "row",
        "lane",
        "tid",
        "lid",
        "gid",
        "idx",
        "local_invocation",
        "j",
        "i ",
        "i<",
        "i)",
        "t ",
        "t<",
        "t)",
        "k ",
        "kk",
        "c ",
        "c2",
        "c3",
        "q ",
        "slot",
        "warp",
        "channel",
    ];
    let mut hits = Vec::new();
    // Stack of (depth, opened-by-a-divergent-if).
    let mut stack: Vec<(i32, bool)> = vec![(0, false)];
    let mut depth: i32 = 0;
    for (number, raw) in source.lines().enumerate() {
        let line = raw.trim();
        if line.starts_with("//") {
            continue;
        }
        // Workgroup-level uniformity helpers: `if (lane == 0u)` guards a block
        // that no barrier may sit in, so the divergent flag is what we want.
        let opens_if =
            line.starts_with("if ") || line.starts_with("if(") || line.starts_with("} else if");
        let mut divergent_here = false;
        if opens_if {
            if let Some(cond) = line.split("if").nth(1) {
                let cond = cond.trim_start();
                if PER_INVOCATION.iter().any(|name| cond.contains(name)) {
                    divergent_here = true;
                }
            }
        }
        let current_divergent = stack.last().map(|(_, d)| *d).unwrap_or(false) || divergent_here;
        if line.contains("workgroupBarrier") && current_divergent {
            hits.push(number + 1);
        }
        let opened = line.matches('{').count() as i32;
        let closed = line.matches('}').count() as i32;
        for _ in 0..opened.max(0) {
            // A brace that opens on this line inherits this line's divergence.
            stack.push((depth, current_divergent));
            depth += 1;
        }
        for _ in 0..closed.max(0) {
            if stack.len() > 1 {
                stack.pop();
                depth -= 1;
            }
        }
    }
    hits
}

/// `true` when the source contains a WGSL `enable subgroups;` directive, which
/// Naga rejects (wgpu 30 enables subgroup operations through `Features`).
pub fn has_subgroups_directive(source: &str) -> bool {
    source
        .lines()
        .any(|line| line.trim().replace(' ', "") == "enablesubgroups;")
}
