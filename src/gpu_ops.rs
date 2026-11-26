//! wgpu launchers for the kernels in [`crate::shaders`].
//!
//! Nothing here knows about model structure: it takes buffers and shapes. The
//! device-independent API lives in [`crate::ops`].

use crate::ops::Conv1d;
use crate::{gpu::Gpu, shaders};
use wgpu::Buffer;

/// Workgroup grid for a flat kernel: x is capped at 65535, y carries the rest
/// (a single x dimension overflows on the last SEANet block, 18M elements).
fn grid(total: usize) -> (u32, u32, u32) {
    let groups = total.div_ceil(128).max(1);
    ((groups.min(65535)) as u32, groups.div_ceil(65535) as u32, 1)
}

/// `y[m,n] = x[m,k] · w[n,k]^T + bias[n]`.
///
/// Small products (the per-frame GEMVs) keep the simple kernel: a 64×64 tile for
/// m = 1 wastes 63/64 of its rows. Anything with a few dozen rows goes through the
/// register-blocked tile, which is where the prefill and the codec's projections sit.
pub fn linear(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    bias: Option<&Buffer>,
    y: &Buffer,
    m: usize,
    n: usize,
    k: usize,
) {
    let params = gpu.params_u32(&[m as u32, n as u32, k as u32, bias.is_some() as u32]);
    // A singleton zero buffer: the no-bias GEMV path allocated a fresh 1-float
    // Vulkan buffer per call (~90 per depth frame).
    let zero = gpu.dummy_bias();
    let b = bias.unwrap_or(&zero);
    // A register-blocked 64x64 tile was implemented and measured *slower* here
    // (44 vs 86 GFLOP/s at 2048^3; see examples/gpu_probe.rs for the card's
    // dispatch and GEMV cost). On this P104-100 a dispatch costs ~20 us and a
    // 512x512 GEMV 88 us, so the kernel schedule is not what limits us.
    if m == 1 {
        // One warp per output row: the tiled kernel would compute 16 rows and use 1.
        gpu.dispatch_params(
            "gemv_f32",
            shaders::GEMV_F32,
            "main",
            &[(0, x), (1, w), (2, b), (3, y)],
            &params,
            (n.div_ceil(8) as u32, 1, 1),
        );
        return;
    }
    if m <= 8 {
        // A few rows (the depth decoder's two-token prefill): the 16x16 tile would
        // compute 16 rows' worth of FMAs every frame. Same accumulation order.
        gpu.dispatch_params(
            "linear_row_f32",
            shaders::LINEAR_ROW_F32,
            "main",
            &[(0, x), (1, w), (2, b), (3, y)],
            &params,
            grid(m * n),
        );
        return;
    }
    gpu.dispatch_params(
        "linear_f32",
        shaders::LINEAR_F32,
        "main",
        &[(0, x), (1, w), (2, b), (3, y)],
        &params,
        (m.div_ceil(16) as u32, n.div_ceil(16) as u32, 1),
    );
}

/// Causal conv1d over `[channels, time]`.
pub fn conv1d(gpu: &Gpu, x: &Buffer, w: &Buffer, bias: &Buffer, y: &Buffer, p: &Conv1d) {
    let params = gpu.params_u32(&[
        p.cin as u32,
        p.cout as u32,
        p.ks as u32,
        p.dilation as u32,
        p.stride as u32,
        p.pad as u32,
        p.t_in as u32,
        p.t_out as u32,
    ]);
    let total = (p.cout * p.t_out) as u32;
    gpu.dispatch_params(
        "conv1d_f32",
        shaders::CONV1D_F32,
        "main",
        &[(0, x), (1, w), (2, bias), (3, y)],
        &params,
        grid(total as usize),
    );
}

/// SnakeBeta, in place, `[channels, time]`.
pub fn snake_beta(
    gpu: &Gpu,
    x: &Buffer,
    alpha: &Buffer,
    beta: &Buffer,
    channels: usize,
    time: usize,
) {
    let params = gpu.params_u32(&[channels as u32, time as u32]);
    gpu.dispatch_params(
        "snake_beta_f32",
        shaders::SNAKE_BETA_F32,
        "main",
        &[(0, x), (1, alpha), (2, beta)],
        &params,
        grid(channels * time),
    );
}

/// `y = a + b`.
pub fn add(gpu: &Gpu, a: &Buffer, b: &Buffer, y: &Buffer, len: usize) {
    let params = gpu.params_u32(&[len as u32]);
    gpu.dispatch_params(
        "add_f32",
        shaders::ADD_F32,
        "main",
        &[(0, a), (1, b), (2, y)],
        &params,
        grid(len),
    );
}

/// `y += x`, in place. Uses its own kernel: binding `y` as both read and
/// read_write in one dispatch is a wgpu validation error.
pub fn residual(gpu: &Gpu, y: &Buffer, x: &Buffer, len: usize) {
    let params = gpu.params_u32(&[len as u32]);
    gpu.dispatch_params(
        "residual_f32",
        crate::shaders::RESIDUAL_F32,
        "main",
        &[(0, y), (1, x)],
        &params,
        grid(len),
    );
}

/// RVQ dequantise-and-sum into a `[dim, frames]` tensor.
pub fn gather_sum(
    gpu: &Gpu,
    codes: &Buffer,
    tables: &Buffer,
    usage: &Buffer,
    out: &Buffer,
    dim: usize,
    frames: usize,
    k_start: usize,
    k_count: usize,
    codebook_size: usize,
    num_codebooks: usize,
) {
    let params = gpu.params_u32(&[
        dim as u32,
        frames as u32,
        k_start as u32,
        k_count as u32,
        codebook_size as u32,
        num_codebooks as u32,
        0,
        0,
    ]);
    gpu.dispatch_params(
        "gather_sum_f32",
        shaders::GATHER_SUM_F32,
        "main",
        &[(0, codes), (1, tables), (2, usage), (3, out)],
        &params,
        grid(dim * frames),
    );
}

/// `[rows, cols] -> [cols, rows]`.
pub fn transpose(gpu: &Gpu, x: &Buffer, y: &Buffer, rows: usize, cols: usize) {
    let params = gpu.params_u32(&[rows as u32, cols as u32, 0, 0]);
    gpu.dispatch_params(
        "transpose_f32",
        shaders::TRANSPOSE_F32,
        "main",
        &[(0, x), (1, y)],
        &params,
        (rows.div_ceil(16) as u32, cols.div_ceil(16) as u32, 1),
    );
}

/// Row-wise RMSNorm.
pub fn rms_norm(gpu: &Gpu, x: &Buffer, w: &Buffer, y: &Buffer, rows: usize, cols: usize, eps: f32) {
    let params = gpu.params_u32(&[rows as u32, cols as u32, eps.to_bits(), 0]);
    gpu.dispatch_params(
        "rms_norm_f32",
        shaders::RMS_NORM_F32,
        "main",
        &[(0, x), (1, w), (2, y)],
        &params,
        (rows as u32, 1, 1),
    );
}

/// Row-wise LayerNorm with affine parameters.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    b: &Buffer,
    y: &Buffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let params = gpu.params_u32(&[rows as u32, cols as u32, eps.to_bits(), 0]);
    gpu.dispatch_params(
        "layer_norm_f32",
        shaders::LAYER_NORM_F32,
        "main",
        &[(0, x), (1, w), (2, b), (3, y)],
        &params,
        (rows as u32, 1, 1),
    );
}

/// `y = silu(gate) * up`.
pub fn silu_mul(gpu: &Gpu, gate: &Buffer, up: &Buffer, y: &Buffer, len: usize) {
    let params = gpu.params_u32(&[len as u32]);
    gpu.dispatch_params(
        "silu_mul_f32",
        shaders::SILU_MUL_F32,
        "main",
        &[(0, gate), (1, up), (2, y)],
        &params,
        grid(len),
    );
}

/// In-place per-channel scale on `[rows, cols]`.
pub fn scale_cols(gpu: &Gpu, x: &Buffer, scale: &Buffer, rows: usize, cols: usize) {
    let params = gpu.params_u32(&[rows as u32, cols as u32]);
    gpu.dispatch_params(
        "scale_cols_f32",
        shaders::SCALE_COLS_F32,
        "main",
        &[(0, x), (1, scale)],
        &params,
        grid(rows * cols),
    );
}

/// `y = a + scale[c] * b`.
pub fn add_scaled(
    gpu: &Gpu,
    a: &Buffer,
    b: &Buffer,
    scale: &Buffer,
    y: &Buffer,
    rows: usize,
    cols: usize,
) {
    let params = gpu.params_u32(&[rows as u32, cols as u32]);
    gpu.dispatch_params(
        "add_scaled_f32",
        shaders::ADD_SCALED_F32,
        "main",
        &[(0, a), (1, b), (2, scale), (3, y)],
        &params,
        grid(rows * cols),
    );
}

/// Rotary embedding, in place.
pub fn rope(gpu: &Gpu, x: &Buffer, frames: usize, heads: usize, head_dim: usize, theta: f32) {
    let params = gpu.params_u32(&[
        frames as u32,
        heads as u32,
        head_dim as u32,
        theta.to_bits(),
    ]);
    let total = (frames * heads * (head_dim / 2)) as u32;
    gpu.dispatch_params(
        "rope_f32",
        shaders::ROPE_F32,
        "main",
        &[(0, x)],
        &params,
        grid(total as usize),
    );
}

/// Causal sliding-window attention over `[T, heads*head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    gpu: &Gpu,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    out: &Buffer,
    frames: usize,
    heads: usize,
    head_dim: usize,
    window: usize,
) {
    let params = gpu.params_u32(&[frames as u32, heads as u32, head_dim as u32, window as u32]);
    gpu.dispatch_params(
        "attention_f32",
        shaders::ATTENTION_F32,
        "main",
        &[(0, q), (1, k), (2, v), (3, out)],
        &params,
        ((frames * heads) as u32, 1, 1),
    );
}

/// Depthwise causal conv1d.
pub fn conv1d_depthwise(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    b: &Buffer,
    y: &Buffer,
    channels: usize,
    ks: usize,
    pad: usize,
    t_in: usize,
    t_out: usize,
) {
    // The shader declares `array<u32, 8>`; the binding must be that large.
    let params = gpu.params_u32(&[
        channels as u32,
        ks as u32,
        pad as u32,
        t_in as u32,
        t_out as u32,
        0,
        0,
        0,
    ]);
    let total = (channels * t_out) as u32;
    gpu.dispatch_params(
        "conv1d_dw_f32",
        shaders::CONV1D_DW_F32,
        "main",
        &[(0, x), (1, w), (2, b), (3, y)],
        &params,
        grid(total as usize),
    );
}

/// Transposed conv1d (upsampling).
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    b: &Buffer,
    y: &Buffer,
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    t_in: usize,
) {
    let t_out = t_in * stride;
    let params = gpu.params_u32(&[
        cin as u32,
        cout as u32,
        ks as u32,
        stride as u32,
        t_in as u32,
        t_out as u32,
        0,
        0,
    ]);
    let total = (cout * t_out) as u32;
    gpu.dispatch_params(
        "conv_transpose_f32",
        shaders::CONV_TRANSPOSE_F32,
        "main",
        &[(0, x), (1, w), (2, b), (3, y)],
        &params,
        grid(total as usize),
    );
}

/// Exact GELU, in place.
pub fn gelu(gpu: &Gpu, x: &Buffer, len: usize) {
    let params = gpu.params_u32(&[len as u32]);
    gpu.dispatch_params(
        "gelu_f32",
        shaders::GELU_F32,
        "main",
        &[(0, x)],
        &params,
        grid(len),
    );
}

/// `y = x`.
/// Fill `len` f32 with `value` on the device (no host traffic).
pub fn fill(gpu: &Gpu, y: &Buffer, len: usize, value: f32) {
    let params = gpu.params_u32(&[len as u32, value.to_bits()]);
    let groups = len.div_ceil(4);
    gpu.dispatch_params(
        "fill_f32",
        shaders::FILL_F32,
        "main",
        &[(0, y)],
        &params,
        grid(groups),
    );
}

/// `y[dst_off .. dst_off+len] = x[src_off .. src_off+len]`.
pub fn copy_range(gpu: &Gpu, x: &Buffer, src_off: usize, y: &Buffer, dst_off: usize, len: usize) {
    // 4 words: the params pool binds whole 16-byte blocks.
    let params = gpu.params_u32(&[len as u32, src_off as u32, dst_off as u32, 0]);
    gpu.dispatch_params(
        "copy_range_f32",
        shaders::COPY_RANGE_F32,
        "main",
        &[(0, x), (1, y)],
        &params,
        grid(len),
    );
}

pub fn copy(gpu: &Gpu, x: &Buffer, y: &Buffer, len: usize) {
    let params = gpu.params_u32(&[len as u32]);
    gpu.dispatch_params(
        "copy_f32",
        shaders::COPY_F32,
        "main",
        &[(0, x), (1, y)],
        &params,
        grid(len),
    );
}

/// Tiled 2-D transpose: y[c, r] = x[r, c], both sides coalesced.
pub fn transpose_tiled(gpu: &Gpu, x: &Buffer, y: &Buffer, rows: usize, cols: usize) {
    let params = gpu.params_u32(&[rows as u32, cols as u32]);
    gpu.dispatch_params(
        "transpose_tiled",
        shaders::TRANSPOSE_TILED_F32,
        "main",
        &[(0, x), (1, y)],
        &params,
        (
            (rows as u32).div_ceil(16).max(1),
            (cols as u32).div_ceil(16).max(1),
            1u32,
        ),
    );
}

// ---- arena kernels for the depth decode (ming nn.rs pattern) ----
// Each takes a &Kernel (bind group cached per key), a numeric cache key and a
// u32 params slice copied into the uniform arena.

pub fn a_rms(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    norm_w: &Buffer,
    y: &Buffer,
    rows: usize,
    hidden: usize,
    eps: f32,
) {
    // RMS_NORM_F32 body semantics: {rows, cols, eps_bits, pad}
    let uni: [u32; 4] = [rows as u32, hidden as u32, eps.to_bits(), 0];
    k.run_params(gpu, key, &uni, &[x, norm_w, y], (rows as u32, 1u32, 1u32));
}

pub fn a_gemv(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    w: &Buffer,
    zero: &Buffer,
    y: &Buffer,
    n: usize,
    kk: usize,
) {
    // FUSED_GEMV body semantics: {rows(m), cols(n), k, has_bias}
    let uni: [u32; 4] = [1, n as u32, kk as u32, 0];
    k.run_params(
        gpu,
        key,
        &uni,
        &[x, w, zero, y],
        ((n as u32).div_ceil(8), 1u32, 1u32),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn a_qkv_attend(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    qkv: &Buffer,
    cache_k: &Buffer,
    cache_v: &Buffer,
    attended: &Buffer,
    cos: &Buffer,
    sin: &Buffer,
    position: usize,
    heads: usize,
    q_rows: usize,
    kv_rows: usize,
) {
    let uni: [u32; 5] = [
        q_rows as u32,
        kv_rows as u32,
        64u32,
        position as u32,
        heads as u32,
    ];
    k.run(
        gpu,
        key,
        &uni,
        &[qkv, cache_k, cache_v, attended, cos, sin],
        (heads as u32, 1u32, 1u32),
    );
}

pub fn a_gemv_add(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    w: &Buffer,
    res: &Buffer,
    y: &Buffer,
    n: usize,
    kk: usize,
) {
    let uni: [u32; 2] = [n as u32, kk as u32];
    k.run(
        gpu,
        key,
        &uni,
        &[x, w, res, y],
        ((n as u32).div_ceil(8), 1u32, 1u32),
    );
}

pub fn a_norm_gateup(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    norm_w: &Buffer,
    gate_w: &Buffer,
    up_w: &Buffer,
    y: &Buffer,
    inter: usize,
    hidden: usize,
    eps: f32,
) {
    let uni: [u32; 3] = [inter as u32, hidden as u32, eps.to_bits()];
    k.run(
        gpu,
        key,
        &uni,
        &[x, norm_w, gate_w, up_w, y],
        (((2 * inter) as u32).div_ceil(64).max(1), 1u32, 1u32),
    );
}

pub fn a_silu_down(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    gate_up: &Buffer,
    down_w: &Buffer,
    x1: &Buffer,
    y: &Buffer,
    inter: usize,
    hidden: usize,
) {
    let uni: [u32; 2] = [inter as u32, hidden as u32];
    k.run(
        gpu,
        key,
        &uni,
        &[gate_up, down_w, x1, y],
        ((hidden as u32).div_ceil(8).max(1), 1u32, 1u32),
    );
}

/// Single-token GEMV with resident bf16 weights packed 2-per-u32.
pub fn a_gemv_bf16w(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    w: &Buffer,
    y: &Buffer,
    rows: usize,
    in_features: usize,
) {
    let uni: [u32; 2] = [rows as u32, (in_features / 2) as u32];
    k.run_params(
        gpu,
        key,
        &uni,
        &[w, x, y],
        ((rows as u32).div_ceil(8).max(1), 1u32, 1u32),
    );
}

pub fn a_rope(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    cos: &Buffer,
    sin: &Buffer,
    tokens: usize,
    heads: usize,
    head_dim: usize,
) {
    // in-place: x is the read_write binding; cos/sin read-only
    let wgs = (
        ((tokens * heads * (head_dim / 2)) as u32)
            .div_ceil(128)
            .max(1),
        1u32,
        1u32,
    );
    k.run_params(
        gpu,
        key,
        &[tokens as u32, heads as u32, head_dim as u32, 0u32],
        &[x, cos, sin],
        wgs,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn a_repeat_kv(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    y: &Buffer,
    tokens: usize,
    kv_heads: usize,
    heads: usize,
    head_dim: usize,
) {
    k.run_params(
        gpu,
        key,
        &[
            tokens as u32,
            kv_heads as u32,
            heads as u32,
            head_dim as u32,
        ],
        &[x, y],
        (1u32, 1u32, 1u32),
    );
}

pub fn a_write_rows(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    src: &Buffer,
    dst: &Buffer,
    cols: usize,
    position: usize,
) {
    k.run_params(
        gpu,
        key,
        &[cols as u32, position as u32, 1u32, 0u32],
        &[dst, src],
        (1u32, 1u32, 1u32),
    );
}

pub fn a_attention_decode(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    q: &Buffer,
    cache_k: &Buffer,
    cache_v: &Buffer,
    out: &Buffer,
    len: usize,
    heads: usize,
    head_dim: usize,
) {
    k.run_params(
        gpu,
        key,
        &[len as u32, heads as u32, head_dim as u32, 0u32],
        &[q, cache_k, cache_v, out],
        (heads as u32, 1u32, 1u32),
    );
}

pub fn a_add(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    a: &Buffer,
    b: &Buffer,
    y: &Buffer,
    len: usize,
) {
    k.run_params(gpu, key, &[len as u32], &[a, b, y], (1u32, 1u32, 1u32));
}

pub fn a_silu_mul(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    gate: &Buffer,
    up: &Buffer,
    y: &Buffer,
    len: usize,
) {
    k.run_params(gpu, key, &[len as u32], &[gate, up, y], (1u32, 1u32, 1u32));
}

// ---- fused decode launchers on cached-bind-group storage-params kernels ----
// Same fused shaders as the regular path, but dispatched through a Kernel whose
// bind group is cached per key. The caller must give each dispatch a key that is
// unique within the open submit batch (the per-key params buffer is overwritten
// on reuse), e.g. (layer, op, codebook-step).

pub fn f_rms(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    w: &Buffer,
    y: &Buffer,
    rows: usize,
    cols: usize,
    eps: f32,
) {
    k.run_params(
        gpu,
        key,
        &[rows as u32, cols as u32, eps.to_bits(), 0],
        &[x, w, y],
        (rows as u32, 1, 1),
    );
}

pub fn f_gemv(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    w: &Buffer,
    bias: &Buffer,
    y: &Buffer,
    n: usize,
    kk: usize,
) {
    k.run_params(
        gpu,
        key,
        &[1, n as u32, kk as u32, 0],
        &[x, w, bias, y],
        ((n as u32).div_ceil(8).max(1), 1, 1),
    );
}

#[allow(clippy::too_many_arguments)]
/// rms-norm + GEMV in one dispatch (f32 weights), 32 rows per workgroup.
pub fn f_norm_gemv_f32(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    norm_w: &Buffer,
    w: &Buffer,
    y: &Buffer,
    n: usize,
    kk: usize,
    eps: f32,
) {
    k.run_params(
        gpu,
        key,
        &[n as u32, kk as u32, eps.to_bits()],
        &[x, norm_w, w, y],
        ((n as u32).div_ceil(32).max(1), 1, 1),
    );
}

/// rms-norm + GEMV in one dispatch (bf16 weights): rows per workgroup is 32.
pub fn f_norm_gemv(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    norm_w: &Buffer,
    w: &Buffer,
    y: &Buffer,
    n: usize,
    kk: usize,
    eps: f32,
) {
    k.run_params(
        gpu,
        key,
        &[n as u32, kk as u32, eps.to_bits()],
        &[x, norm_w, w, y],
        ((n as u32).div_ceil(32).max(1), 1, 1),
    );
}

pub fn f_qkv_attend(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    qkv: &Buffer,
    cache_k: &Buffer,
    cache_v: &Buffer,
    attended: &Buffer,
    cos: &Buffer,
    sin: &Buffer,
    position: usize,
    heads: usize,
    q_rows: usize,
    kv_rows: usize,
) {
    k.run_params(
        gpu,
        key,
        &[
            q_rows as u32,
            kv_rows as u32,
            64,
            position as u32,
            heads as u32,
        ],
        &[qkv, cache_k, cache_v, attended, cos, sin],
        (heads as u32, 1, 1),
    );
}

pub fn f_gemv_add(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    w: &Buffer,
    res: &Buffer,
    y: &Buffer,
    n: usize,
    kk: usize,
) {
    k.run_params(
        gpu,
        key,
        &[n as u32, kk as u32],
        &[x, w, res, y],
        ((n as u32).div_ceil(8).max(1), 1, 1),
    );
}

pub fn f_norm_gateup(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    x: &Buffer,
    norm_w: &Buffer,
    gate_w: &Buffer,
    up_w: &Buffer,
    y: &Buffer,
    inter: usize,
    hidden: usize,
    eps: f32,
) {
    // Rows per workgroup is a latency lever here, not a bandwidth one: the depth
    // decode is a dependent dispatch chain, so a 512-workgroup grid finishes
    // later than a 128-workgroup one even though it streams faster in isolation.
    const ROWS_PER_GROUP: u32 = 32;
    k.run_params(
        gpu,
        key,
        &[inter as u32, hidden as u32, eps.to_bits()],
        &[x, norm_w, gate_w, up_w, y],
        (((2 * inter) as u32).div_ceil(ROWS_PER_GROUP).max(1), 1, 1),
    );
}

pub fn f_silu_down(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    gate_up: &Buffer,
    down_w: &Buffer,
    x1: &Buffer,
    y: &Buffer,
    inter: usize,
    hidden: usize,
) {
    k.run_params(
        gpu,
        key,
        &[inter as u32, hidden as u32],
        &[gate_up, down_w, x1, y],
        ((hidden as u32).div_ceil(8).max(1), 1, 1),
    );
}

/// Fused decode-step attention block (one workgroup per query head).
#[allow(clippy::too_many_arguments)]
pub fn qkv_attend_f32(
    gpu: &Gpu,
    qkv: &Buffer,
    cache_k: &Buffer,
    cache_v: &Buffer,
    attended: &Buffer,
    cos: &Buffer,
    sin: &Buffer,
    position: usize,
    heads: usize,
    q_rows: usize,
) {
    let kv_rows = q_rows / 4; // heads / kv_heads == 4 in the LM geometry
    let params = gpu.params_u32(&[
        q_rows as u32,
        kv_rows as u32,
        64u32,
        position as u32,
        heads as u32,
    ]);
    gpu.dispatch_params(
        "qkv_attend_f32",
        shaders::QKV_ATTEND_F32,
        "main",
        &[
            (0, qkv),
            (1, cache_k),
            (2, cache_v),
            (3, attended),
            (4, cos),
            (5, sin),
        ],
        &params,
        (heads as u32, 1, 1),
    );
}

/// GEMV with the residual add fused into the epilogue.
pub fn gemv_add_f32(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    res: &Buffer,
    y: &Buffer,
    n: usize,
    k: usize,
) {
    let params = gpu.params_u32(&[n as u32, k as u32]);
    gpu.dispatch_params(
        "gemv_add_f32",
        shaders::GEMV_ADD_F32,
        "main",
        &[(0, x), (1, w), (2, res), (3, y)],
        &params,
        (n.div_ceil(8) as u32, 1, 1),
    );
}

/// RMSNorm fused into the gate+up projection (one dispatch).
pub fn norm_gateup_f32(
    gpu: &Gpu,
    x: &Buffer,
    norm_w: &Buffer,
    gate_w: &Buffer,
    up_w: &Buffer,
    y: &Buffer,
    inter: usize,
    hidden: usize,
    eps: f32,
) {
    let params = gpu.params_u32(&[inter as u32, hidden as u32, eps.to_bits()]);
    gpu.dispatch_params(
        "norm_gateup_f32",
        shaders::NORM_GATEUP_F32,
        "main",
        &[(0, x), (1, norm_w), (2, gate_w), (3, up_w), (4, y)],
        &params,
        ((2 * inter as u32).div_ceil(8).max(1), 1u32, 1u32),
    );
}

/// silu-mul fused into the down projection with the residual add.
pub fn silu_down_f32(
    gpu: &Gpu,
    gate_up: &Buffer,
    down_w: &Buffer,
    x1: &Buffer,
    out: &Buffer,
    inter: usize,
    hidden: usize,
) {
    let params = gpu.params_u32(&[inter as u32, hidden as u32]);
    gpu.dispatch_params(
        "silu_down_f32",
        shaders::SILU_DOWN_F32,
        "main",
        &[(0, gate_up), (1, down_w), (2, x1), (3, out)],
        &params,
        ((hidden as u32).div_ceil(8).max(1), 1u32, 1u32),
    );
}

/// Copy `rows` rows of `src` into `dst` at row `offset`.
pub fn write_rows(gpu: &Gpu, dst: &Buffer, src: &Buffer, cols: usize, offset: usize, rows: usize) {
    let params = gpu.params_u32(&[cols as u32, offset as u32, rows as u32, 0]);
    gpu.dispatch_params(
        "write_rows_f32",
        shaders::WRITE_ROWS_F32,
        "main",
        &[(0, dst), (1, src)],
        &params,
        grid(cols * rows),
    );
}

/// Single-query attention over a KV cache.
pub fn attention_decode(
    gpu: &Gpu,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    out: &Buffer,
    len: usize,
    heads: usize,
    head_dim: usize,
) {
    let params = gpu.params_u32(&[len as u32, heads as u32, head_dim as u32, 0]);
    gpu.dispatch_params(
        "attention_decode_f32",
        shaders::ATTENTION_DECODE_F32,
        "main",
        &[(0, q), (1, k), (2, v), (3, out)],
        &params,
        (heads as u32, 1, 1),
    );
}

/// Rotary embedding from a cos/sin table.
pub fn rope_tabled(
    gpu: &Gpu,
    x: &Buffer,
    cos: &Buffer,
    sin: &Buffer,
    frames: usize,
    heads: usize,
    head_dim: usize,
) {
    let params = gpu.params_u32(&[frames as u32, heads as u32, head_dim as u32, 0]);
    let total = frames * heads * (head_dim / 2);
    gpu.dispatch_params(
        "rope_tabled_f32",
        shaders::ROPE_TABLED_F32,
        "main",
        &[(0, x), (1, cos), (2, sin)],
        &params,
        grid(total),
    );
}

/// Grouped-query KV repeat.
pub fn repeat_kv(
    gpu: &Gpu,
    x: &Buffer,
    y: &Buffer,
    frames: usize,
    kv_heads: usize,
    heads: usize,
    head_dim: usize,
) {
    let params = gpu.params_u32(&[
        frames as u32,
        kv_heads as u32,
        heads as u32,
        head_dim as u32,
    ]);
    gpu.dispatch_params(
        "repeat_kv_f32",
        shaders::REPEAT_KV_F32,
        "main",
        &[(0, x), (1, y)],
        &params,
        grid(frames * heads * head_dim),
    );
}

/// ELU (alpha 1), in place.
pub fn elu(gpu: &Gpu, x: &Buffer, len: usize) {
    let params = gpu.params_u32(&[len as u32]);
    gpu.dispatch_params(
        "elu_f32",
        shaders::ELU_F32,
        "main",
        &[(0, x)],
        &params,
        grid(len),
    );
}

/// Sum of the sixteen audio embedding rows for one frame.
pub fn embed_sum(
    gpu: &Gpu,
    table: &Buffer,
    tokens: &Buffer,
    out: &Buffer,
    hidden: usize,
    cb_offset: usize,
    cb_count: usize,
    vocab: usize,
) {
    let params = gpu.params_u32(&[
        hidden as u32,
        cb_offset as u32,
        vocab as u32,
        cb_count as u32,
    ]);
    gpu.dispatch_params(
        "embed_sum_f32",
        shaders::EMBED_SUM_F32,
        "main",
        &[(0, table), (1, tokens), (2, out)],
        &params,
        (hidden.div_ceil(128) as u32, 1, 1),
    );
}

/// top-k sample into `out[0]`.
#[allow(clippy::too_many_arguments)]
pub fn sample_topk(
    gpu: &Gpu,
    logits: &Buffer,
    noise: &Buffer,
    out: &Buffer,
    vocab: usize,
    topk: usize,
    temperature: f32,
    allow_eos: bool,
    out_offset: usize,
) {
    sample_topk_offset(
        gpu,
        logits,
        noise,
        out,
        vocab,
        topk,
        temperature,
        allow_eos,
        out_offset,
        0,
    );
}

/// Same, reading the exponential draws from `noise[noise_offset..]` so one
/// `[CODEBOOKS, vocab]` buffer can stay bound for a whole frame.
#[allow(clippy::too_many_arguments)]
pub fn sample_topk_offset(
    gpu: &Gpu,
    logits: &Buffer,
    noise: &Buffer,
    out: &Buffer,
    vocab: usize,
    topk: usize,
    temperature: f32,
    allow_eos: bool,
    out_offset: usize,
    noise_offset: usize,
) {
    let params = gpu.params_u32(&[
        vocab as u32,
        topk as u32,
        temperature.to_bits(),
        ((out_offset as u32) << 1) | allow_eos as u32,
        noise_offset as u32,
    ]);
    gpu.dispatch_params(
        "sample_topk_f32",
        shaders::SAMPLE_TOPK_F32,
        "main",
        &[(0, logits), (1, noise), (2, out)],
        &params,
        (1, 1, 1),
    );
}

/// SnakeBeta in place on a channels-last `[time, channels]` tensor.
pub fn snake_beta_cl(
    gpu: &Gpu,
    x: &Buffer,
    alpha: &Buffer,
    beta: &Buffer,
    time: usize,
    channels: usize,
) {
    let params = gpu.params_u32(&[time as u32, channels as u32]);
    gpu.dispatch_params(
        "snake_beta_cl_f32",
        shaders::SNAKE_BETA_CL_F32,
        "main",
        &[(0, x), (1, alpha), (2, beta)],
        &params,
        grid(time * channels),
    );
}

/// SnakeBeta, out of place, channels-last `[time, channels]` (same arithmetic).
pub fn snake_beta_cl_out(
    gpu: &Gpu,
    x: &Buffer,
    alpha: &Buffer,
    beta: &Buffer,
    y: &Buffer,
    time: usize,
    channels: usize,
) {
    let params = gpu.params_u32(&[time as u32, channels as u32]);
    gpu.dispatch_params(
        "snake_beta_cl_out",
        shaders::SNAKE_BETA_CL_F32_OUT,
        "main",
        &[(0, x), (1, alpha), (2, beta), (3, y)],
        &params,
        grid(time * channels),
    );
}

/// SnakeBeta, out of place, channels-first `[channels, time]` (same arithmetic).
pub fn snake_beta_out(
    gpu: &Gpu,
    x: &Buffer,
    alpha: &Buffer,
    beta: &Buffer,
    y: &Buffer,
    channels: usize,
    time: usize,
) {
    let params = gpu.params_u32(&[channels as u32, time as u32]);
    gpu.dispatch_params(
        "snake_beta_out",
        shaders::SNAKE_BETA_F32_OUT,
        "main",
        &[(0, x), (1, alpha), (2, beta), (3, y)],
        &params,
        grid(channels * time),
    );
}

/// `y = clamp(x, -1, 1)` (the reference's `wav.clamp(min=-1, max=1)`).
pub fn clamp(gpu: &Gpu, x: &Buffer, y: &Buffer, len: usize) {
    let params = gpu.params_u32(&[len as u32]);
    gpu.dispatch_params(
        "clamp_f32",
        shaders::CLAMP_F32,
        "main",
        &[(0, x), (1, y)],
        &params,
        grid(len),
    );
}

/// Replicate-pad a `[channels, time]` tensor by `pad` samples on the left and
/// `tail` on the right (the codec's one `pad_mode="replicate"` module).
pub fn replicate_pad(
    gpu: &Gpu,
    x: &Buffer,
    y: &Buffer,
    channels: usize,
    time: usize,
    pad: usize,
    tail: usize,
) {
    let params = gpu.params_u32(&[channels as u32, time as u32, pad as u32, tail as u32]);
    gpu.dispatch_params(
        "replicate_pad_f32",
        shaders::REPLICATE_PAD_F32,
        "main",
        &[(0, x), (1, y)],
        &params,
        grid(channels * (time + pad + tail)),
    );
}

/// Register-blocked channels-last conv (8x8 per thread). Same contract as
/// `conv1d_cl`; dispatched by the codec for stride <= 2 shapes.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_reg8(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    bias: &Buffer,
    y: &Buffer,
    cin: usize,
    cout: usize,
    ks: usize,
    dilation: usize,
    stride: usize,
    pad: usize,
    t_in: usize,
    t_out: usize,
) {
    let params = gpu.params_u32(&[
        cin as u32,
        cout as u32,
        ks as u32,
        dilation as u32,
        stride as u32,
        pad as u32,
        t_in as u32,
        t_out as u32,
    ]);
    let groups = (t_out.div_ceil(64) as u32, cout.div_ceil(64) as u32, 1);
    gpu.dispatch_params(
        "conv1d_reg8",
        shaders::CONV1D_REG8_F32,
        "main",
        &[(0, x), (1, w), (2, bias), (3, y)],
        &params,
        groups,
    );
}

/// Scatter the phased transposed-conv result `[t_in, cout*stride]` into
/// `[cout, t_in*stride]` (`out[co][m*stride + q] = y[m][co*stride + q]`).
#[allow(clippy::too_many_arguments)]
pub fn phased_interleave(
    gpu: &Gpu,
    y: &Buffer,
    out: &Buffer,
    rows: usize,
    stride: usize,
    t_in: usize,
) {
    let params = gpu.params_u32(&[rows as u32, stride as u32, t_in as u32, 0]);
    gpu.dispatch_params(
        "phased_interleave",
        shaders::PHASED_INTERLEAVE_F32,
        "main",
        &[(0, y), (1, out)],
        &params,
        grid((rows / stride) * t_in),
    );
}

/// Channels-last conv with packed weights `[tap*cin+ci][cout]`.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_cl(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    bias: &Buffer,
    y: &Buffer,
    cin: usize,
    cout: usize,
    ks: usize,
    dilation: usize,
    stride: usize,
    pad: usize,
    t_in: usize,
    t_out: usize,
) {
    let params = gpu.params_u32(&[
        cin as u32,
        cout as u32,
        ks as u32,
        dilation as u32,
        stride as u32,
        pad as u32,
        t_in as u32,
        t_out as u32,
    ]);
    let groups = (t_out.div_ceil(128) as u32, cout.div_ceil(64) as u32, 1);
    // Short windows stage 16 channels; strided layers need 4 to stay in 18 KB.
    if stride <= 2 {
        gpu.dispatch_params(
            "conv1d_reg_gpu",
            shaders::CONV1D_REG_GPU,
            "main",
            &[(0, x), (1, w), (2, bias), (3, y)],
            &params,
            groups,
        );
    } else {
        gpu.dispatch_params(
            "conv1d_reg_gpu_strided",
            shaders::CONV1D_REG_GPU_STRIDED,
            "main",
            &[(0, x), (1, w), (2, bias), (3, y)],
            &params,
            groups,
        );
    }
}

// ---------------------------------------------------------------------------
// GPU-vs-CPU operator self-check (`m5-tts-gpu-check` / `cargo test --release`)
// ---------------------------------------------------------------------------
//
// Every check below runs the same inputs through the wgpu kernel and through the
// hand-written CPU twin (or, where there is no twin, an f64 reference written
// here) and compares the two. The tolerance is relative with an absolute floor:
// `|a - b| / max(1, |b|) < 1e-4`. The kernels accumulate in the same order as
// their twins, so in practice the error is a few f32 ulps; a regression in the
// lane/row mapping shows up immediately as an out-of-tolerance row.

/// Result of one GPU self-check run.
pub struct CheckReport {
    pub passed: usize,
    pub failures: usize,
    pub failed: Vec<String>,
}

impl CheckReport {
    fn new() -> Self {
        Self {
            passed: 0,
            failures: 0,
            failed: Vec::new(),
        }
    }

    fn record(&mut self, name: &str, result: Result<String, String>) {
        match result {
            Ok(note) => {
                self.passed += 1;
                if note.is_empty() {
                    println!("PASS  {name}");
                } else {
                    println!("PASS  {name}  ({note})");
                }
            }
            Err(err) => {
                self.failures += 1;
                println!("FAIL  {name}  ({err})");
                self.failed.push(format!("{name}: {err}"));
            }
        }
    }
}

impl Default for CheckReport {
    fn default() -> Self {
        Self::new()
    }
}

/// Deterministic pseudo-random f32 in `[-1, 1)`.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 32) as u32
    }
    fn f32(&mut self) -> f32 {
        let unit = self.next_u32() as f32 / u32::MAX as f32;
        unit * 2.0 - 1.0
    }
    fn vec(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.f32()).collect()
    }
    fn positive(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| (self.f32() * 0.5 + 1.0) * scale).collect()
    }
    /// `Exp(1)` draws: the sampler's noise distribution.
    fn exp1(&mut self, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| {
                let unit = self.next_u32() as f32 / u32::MAX as f32;
                -(1.0 - unit).ln()
            })
            .collect()
    }
}

/// `max |a - b| / max(1, |b|)`; `None` when the shapes disagree or a value is NaN.
fn relative_error(got: &[f32], want: &[f32]) -> Option<f32> {
    if got.len() != want.len() {
        return None;
    }
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(want) {
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        worst = worst.max((a - b).abs() / b.abs().max(1.0));
    }
    Some(worst)
}

fn expect_close(name: &str, got: &[f32], want: &[f32]) -> Result<String, String> {
    match relative_error(got, want) {
        None => Err(format!(
            "{name}: shape mismatch or non-finite ({} vs {} values)",
            got.len(),
            want.len()
        )),
        Some(err) if err >= 1e-4 => Err(format!("{name}: relative error {err:.3e} >= 1e-4")),
        Some(err) => Ok(format!("max rel err {err:.2e}")),
    }
}

/// Round f32 to bf16 (nearest-even) and return both the raw bytes and the
/// 2-per-u32 words the bf16 kernels read. Both sides see the rounded value.
fn pack_bf16(values: &[f32]) -> (Vec<u8>, Vec<u32>) {
    let halves: Vec<half::bf16> = values.iter().map(|v| half::bf16::from_f32(*v)).collect();
    let mut bytes = Vec::with_capacity(halves.len() * 2);
    for h in &halves {
        bytes.extend_from_slice(&h.to_bits().to_le_bytes());
    }
    let mut words = Vec::with_capacity(halves.len() / 2);
    for pair in bytes.as_chunks::<4>().0 {
        words.push(u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]));
    }
    (bytes, words)
}

/// f64 reference for `QKV_ATTEND_F32`: rotate-half RoPE, KV append, softmax over
/// the written rows. Returns `(attended, cache_k, cache_v)`.
#[allow(clippy::too_many_arguments)]
fn qkv_attend_reference(
    qkv: &[f32],
    cache_k: &[f32],
    cache_v: &[f32],
    cos: &[f32],
    sin: &[f32],
    position: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let group = heads / kv_heads;
    let mut ck: Vec<f64> = cache_k.iter().map(|v| *v as f64).collect();
    let mut cv: Vec<f64> = cache_v.iter().map(|v| *v as f64).collect();
    let mut out = vec![0.0f32; q_dim];
    let scale = 1.0 / (head_dim as f64).sqrt();
    for head in 0..heads {
        let kvh = head / group;
        let qo = head * head_dim;
        let mut q: Vec<f64> = (0..head_dim).map(|t| qkv[qo + t] as f64).collect();
        let mut k: Vec<f64> = (0..head_dim)
            .map(|t| qkv[q_dim + kvh * head_dim + t] as f64)
            .collect();
        let v: Vec<f64> = (0..head_dim)
            .map(|t| qkv[q_dim + kv_dim + kvh * head_dim + t] as f64)
            .collect();
        for t in 0..head_dim / 2 {
            let c = cos[position * head_dim + t] as f64;
            let s = sin[position * head_dim + t] as f64;
            let (ha, hb) = (q[t], q[t + head_dim / 2]);
            q[t] = ha * c - hb * s;
            q[t + head_dim / 2] = hb * c + ha * s;
            let (ka, kb) = (k[t], k[t + head_dim / 2]);
            k[t] = ka * c - kb * s;
            k[t + head_dim / 2] = kb * c + ka * s;
        }
        let off = position * q_dim + qo;
        for t in 0..head_dim {
            ck[off + t] = k[t];
            cv[off + t] = v[t];
        }
        let len = position + 1;
        let scores: Vec<f64> = (0..len)
            .map(|j| {
                let mut acc = 0.0;
                for i in 0..head_dim {
                    acc += q[i] * ck[j * q_dim + qo + i];
                }
                acc * scale
            })
            .collect();
        let maxs = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|s| (s - maxs).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for t in 0..head_dim {
            let mut acc = 0.0;
            for j in 0..len {
                acc += exps[j] / sum * cv[j * q_dim + qo + t];
            }
            out[qo + t] = acc as f32;
        }
    }
    (
        out,
        ck.iter().map(|v| *v as f32).collect(),
        cv.iter().map(|v| *v as f32).collect(),
    )
}

/// Run every GPU-vs-CPU operator check on `gpu`. The caller serialises it (one
/// GPU process at a time).
pub fn self_check(gpu: &Gpu) -> CheckReport {
    let mut report = CheckReport::new();
    const EPS: f32 = 1e-5;
    let hidden = crate::lm::HIDDEN;
    let inter = crate::lm::INTERMEDIATE;
    let mut rng = Rng::new(0x5EED_1234);

    // ---- rms_norm / layer_norm -------------------------------------------
    {
        let (rows, cols) = (4, 512);
        let x = rng.vec(rows * cols);
        let w = rng.positive(cols, 1.0);
        let b = rng.vec(cols);
        let xb = gpu.upload("check.rms.x", &x);
        let wb = gpu.upload("check.rms.w", &w);
        let yb = gpu.empty("check.rms.y", rows * cols);
        rms_norm(gpu, &xb, &wb, &yb, rows, cols, EPS);
        let got = gpu.download(&yb, rows * cols);
        let mut want = vec![0.0f32; rows * cols];
        crate::cpu_ops::rms_norm(&x, &w, &mut want, rows, cols, EPS);
        report.record("rms_norm (4x512)", expect_close("rms_norm", &got, &want));

        let bb = gpu.upload("check.ln.b", &b);
        let yb = gpu.empty("check.ln.y", rows * cols);
        layer_norm(gpu, &xb, &wb, &bb, &yb, rows, cols, EPS);
        let got = gpu.download(&yb, rows * cols);
        let mut want = vec![0.0f32; rows * cols];
        crate::cpu_ops::layer_norm(&x, &w, &b, &mut want, rows, cols, EPS);
        report.record(
            "layer_norm (4x512)",
            expect_close("layer_norm", &got, &want),
        );
    }

    // ---- linear: m = 1 (GEMV), 4 (row kernel), 20 (tiled) ----------------
    for (m, n, k) in [
        (1usize, 512usize, 512usize),
        (4, 96, 512),
        (20, 64, 256),
        (1, 2051, 512),
    ] {
        let x = rng.vec(m * k);
        let w = rng.vec(n * k);
        let bias = rng.vec(n);
        let xb = gpu.upload("check.linear.x", &x);
        let wb = gpu.upload("check.linear.w", &w);
        let bb = gpu.upload("check.linear.b", &bias);
        let yb = gpu.empty("check.linear.y", m * n);
        linear(gpu, &xb, &wb, Some(&bb), &yb, m, n, k);
        let got = gpu.download(&yb, m * n);
        let mut want = vec![0.0f32; m * n];
        crate::cpu_ops::linear(&x, &w, Some(&bias), &mut want, (m, n, k));
        report.record(
            &format!("linear (m={m}, n={n}, k={k})"),
            expect_close("linear", &got, &want),
        );
    }

    // ---- fused f32 decode kernels ----------------------------------------
    {
        // n = 2051 = 64 x 32 + 3 exercises the tail workgroup of the fused
        // norm+GEMV: the one whose barrier used to sit inside `if (row < n)`.
        let n = crate::lm::AUDIO_VOCAB;
        let x = rng.vec(hidden);
        let norm_w = rng.positive(hidden, 1.0);
        let w = rng.vec(n * hidden);
        let xb = gpu.upload("check.ng.x", &x);
        let nwb = gpu.upload("check.ng.nw", &norm_w);
        let wb = gpu.upload("check.ng.w", &w);
        let yb = gpu.empty("check.ng.y", n);
        let kernel =
            gpu.kernel_params("check.norm_gemv_f32", shaders::NORM_GEMV_F32, "ro,ro,ro,rw");
        f_norm_gemv_f32(&kernel, gpu, 1, &xb, &nwb, &wb, &yb, n, hidden, EPS);
        let got = gpu.download(&yb, n);
        let mut want = vec![0.0f32; n];
        crate::cpu_ops::rms_norm_gemv(&x, &norm_w, &w, None, &mut want, hidden, n, EPS);
        report.record(
            "norm_gemv f32 (n=2051)",
            expect_close("norm_gemv", &got, &want),
        );

        let res = rng.vec(n);
        let rb = gpu.upload("check.ga.res", &res);
        let yb = gpu.empty("check.ga.y", n);
        let kernel = gpu.kernel_params("check.gemv_add_f32", shaders::GEMV_ADD_F32, "ro,ro,ro,rw");
        f_gemv_add(&kernel, gpu, 1, &xb, &wb, &rb, &yb, n, hidden);
        let got = gpu.download(&yb, n);
        let mut want = vec![0.0f32; n];
        crate::cpu_ops::gemv_add(&x, &w, &res, &mut want, hidden, n);
        report.record(
            "gemv_add f32 (n=2051)",
            expect_close("gemv_add", &got, &want),
        );
    }
    {
        let x = rng.vec(hidden);
        let norm_w = rng.positive(hidden, 1.0);
        let gate_w = rng.vec(inter * hidden);
        let up_w = rng.vec(inter * hidden);
        let xb = gpu.upload("check.gu.x", &x);
        let nwb = gpu.upload("check.gu.nw", &norm_w);
        let gw = gpu.upload("check.gu.g", &gate_w);
        let uw = gpu.upload("check.gu.u", &up_w);
        let yb = gpu.empty("check.gu.y", 2 * inter);
        norm_gateup_f32(gpu, &xb, &nwb, &gw, &uw, &yb, inter, hidden, EPS);
        let got = gpu.download(&yb, 2 * inter);
        let mut want = vec![0.0f32; 2 * inter];
        crate::cpu_ops::rms_norm_gemv(
            &x,
            &norm_w,
            &gate_w,
            None,
            &mut want[..inter],
            hidden,
            inter,
            EPS,
        );
        crate::cpu_ops::rms_norm_gemv(
            &x,
            &norm_w,
            &up_w,
            None,
            &mut want[inter..],
            hidden,
            inter,
            EPS,
        );
        report.record(
            "norm_gateup f32 (2x2048)",
            expect_close("norm_gateup", &got, &want),
        );

        let gate_up = rng.vec(2 * inter);
        let down_w = rng.vec(hidden * inter);
        let x1 = rng.vec(hidden);
        let gub = gpu.upload("check.sd.gu", &gate_up);
        let dw = gpu.upload("check.sd.w", &down_w);
        let x1b = gpu.upload("check.sd.x1", &x1);
        let outb = gpu.empty("check.sd.out", hidden);
        silu_down_f32(gpu, &gub, &dw, &x1b, &outb, inter, hidden);
        let got = gpu.download(&outb, hidden);
        let mut want = vec![0.0f32; hidden];
        crate::cpu_ops::silu_gemv(
            &gate_up[..inter],
            &gate_up[inter..],
            &down_w,
            &x1,
            &mut want,
            inter,
            hidden,
        );
        report.record("silu_down f32", expect_close("silu_down", &got, &want));
    }

    // ---- bf16-weight fused decode kernels --------------------------------
    {
        let n = crate::lm::AUDIO_VOCAB;
        let x = rng.vec(hidden);
        let norm_w = rng.positive(hidden, 1.0);
        let w = rng.vec(n * hidden);
        let (w_bytes, w_words) = pack_bf16(&w);
        let xb = gpu.upload("check.ngb.x", &x);
        let nwb = gpu.upload("check.ngb.nw", &norm_w);
        let wb = gpu.upload_u32("check.ngb.w", &w_words);
        let yb = gpu.empty("check.ngb.y", n);
        let kernel = gpu.kernel_params(
            "check.norm_gemv_bf16",
            shaders::NORM_GEMV_BF16_F32,
            "ro,ro,ro,rw",
        );
        f_norm_gemv(&kernel, gpu, 1, &xb, &nwb, &wb, &yb, n, hidden, EPS);
        let got = gpu.download(&yb, n);
        let mut want = vec![0.0f32; n];
        crate::cpu_ops::rms_norm_gemv_bf16(&x, &norm_w, &w_bytes, None, &mut want, hidden, n, EPS);
        report.record(
            "norm_gemv bf16 (n=2051)",
            expect_close("norm_gemv_bf16", &got, &want),
        );

        let res = rng.vec(n);
        let rb = gpu.upload("check.gab.res", &res);
        let yb = gpu.empty("check.gab.y", n);
        let kernel = gpu.kernel_params(
            "check.gemv_add_bf16",
            shaders::GEMV_ADD_BF16_F32,
            "ro,ro,ro,rw",
        );
        f_gemv_add(&kernel, gpu, 1, &xb, &wb, &rb, &yb, n, hidden);
        let got = gpu.download(&yb, n);
        let mut want = vec![0.0f32; n];
        crate::cpu_ops::gemv_add_bf16(&x, &w_bytes, &res, &mut want, hidden, n);
        report.record(
            "gemv_add bf16 (n=2051)",
            expect_close("gemv_add_bf16", &got, &want),
        );

        // Plain bf16 GEMV. The fused launcher passes `has_bias = 0` (the decode
        // graph supplies a zero bias buffer), so the reference is a bare dot.
        let bias = vec![0.0f32; n];
        let bb = gpu.upload("check.gb.b", &bias);
        let yb = gpu.empty("check.gb.y", n);
        let kernel = gpu.kernel_params("check.gemv_bf16", shaders::GEMV_BF16_F32, "ro,ro,ro,rw");
        f_gemv(&kernel, gpu, 1, &xb, &wb, &bb, &yb, n, hidden);
        let got = gpu.download(&yb, n);
        let mut want = vec![0.0f32; n];
        // No CPU twin for the plain bf16 GEMV: an f64 dot product over the same
        // bf16 values is the reference.
        let bf: Vec<f32> = w_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        for (row, slot) in want.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for c in 0..hidden {
                acc += x[c] as f64 * bf[row * hidden + c] as f64;
            }
            *slot = (acc + bias[row] as f64) as f32;
        }
        report.record("gemv_bf16 (n=2051)", expect_close("gemv_bf16", &got, &want));
    }
    {
        let x = rng.vec(hidden);
        let norm_w = rng.positive(hidden, 1.0);
        let gate_w = rng.vec(inter * hidden);
        let up_w = rng.vec(inter * hidden);
        let (gate_bytes, gate_words) = pack_bf16(&gate_w);
        let (up_bytes, up_words) = pack_bf16(&up_w);
        let xb = gpu.upload("check.gub.x", &x);
        let nwb = gpu.upload("check.gub.nw", &norm_w);
        let gw = gpu.upload_u32("check.gub.g", &gate_words);
        let uw = gpu.upload_u32("check.gub.u", &up_words);
        let yb = gpu.empty("check.gub.y", 2 * inter);
        let kernel = gpu.kernel_params(
            "check.norm_gateup_bf16",
            shaders::NORM_GATEUP_BF16_F32,
            "ro,ro,ro,ro,rw",
        );
        f_norm_gateup(
            &kernel, gpu, 1, &xb, &nwb, &gw, &uw, &yb, inter, hidden, EPS,
        );
        let got = gpu.download(&yb, 2 * inter);
        let mut want = vec![0.0f32; 2 * inter];
        crate::cpu_ops::rms_norm_gemv_bf16(
            &x,
            &norm_w,
            &gate_bytes,
            None,
            &mut want[..inter],
            hidden,
            inter,
            EPS,
        );
        crate::cpu_ops::rms_norm_gemv_bf16(
            &x,
            &norm_w,
            &up_bytes,
            None,
            &mut want[inter..],
            hidden,
            inter,
            EPS,
        );
        report.record(
            "norm_gateup bf16",
            expect_close("norm_gateup_bf16", &got, &want),
        );

        let gate_up = rng.vec(2 * inter);
        let down_w = rng.vec(hidden * inter);
        let (down_bytes, down_words) = pack_bf16(&down_w);
        let x1 = rng.vec(hidden);
        let gub = gpu.upload("check.sdb.gu", &gate_up);
        let dw = gpu.upload_u32("check.sdb.w", &down_words);
        let x1b = gpu.upload("check.sdb.x1", &x1);
        let outb = gpu.empty("check.sdb.out", hidden);
        let kernel = gpu.kernel_params(
            "check.silu_down_bf16",
            shaders::SILU_DOWN_BF16_F32,
            "ro,ro,ro,rw",
        );
        f_silu_down(&kernel, gpu, 1, &gub, &dw, &x1b, &outb, inter, hidden);
        let got = gpu.download(&outb, hidden);
        let mut want = vec![0.0f32; hidden];
        crate::cpu_ops::silu_gemv_bf16(
            &gate_up[..inter],
            &gate_up[inter..],
            &down_bytes,
            &x1,
            &mut want,
            inter,
            hidden,
        );
        report.record(
            "silu_down bf16",
            expect_close("silu_down_bf16", &got, &want),
        );
    }

    // ---- qkv_attend: rope + KV append + decode attention -----------------
    {
        let heads = crate::lm::HEADS;
        let head_dim = crate::lm::HEAD_DIM;
        let kv_heads = crate::lm::KV_HEADS;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let capacity = 64usize;
        let position = 7usize;
        let qkv = rng.vec(q_dim + 2 * kv_dim);
        let cache_k = rng.vec(capacity * q_dim);
        let cache_v = rng.vec(capacity * q_dim);
        let (cos, sin) = crate::lm::backbone::rope_table(&(0..capacity).collect::<Vec<_>>());
        let qkvb = gpu.upload("check.qa.qkv", &qkv);
        let kc = gpu.upload("check.qa.k", &cache_k);
        let vc = gpu.upload("check.qa.v", &cache_v);
        let outb = gpu.empty("check.qa.out", q_dim);
        let cosb = gpu.upload("check.qa.cos", &cos);
        let sinb = gpu.upload("check.qa.sin", &sin);
        qkv_attend_f32(
            gpu, &qkvb, &kc, &vc, &outb, &cosb, &sinb, position, heads, q_dim,
        );
        let got = gpu.download(&outb, q_dim);
        let (want, want_k, want_v) = qkv_attend_reference(
            &qkv, &cache_k, &cache_v, &cos, &sin, position, heads, kv_heads, head_dim,
        );
        report.record("qkv_attend f32", expect_close("qkv_attend", &got, &want));
        let got_k = gpu.download(&kc, capacity * q_dim);
        let got_v = gpu.download(&vc, capacity * q_dim);
        report.record(
            "qkv_attend cache append",
            expect_close("cache_k", &got_k, &want_k)
                .and_then(|note| expect_close("cache_v", &got_v, &want_v).map(|_| note)),
        );
    }

    // ---- attention: full causal and sliding window ------------------------
    for window in [usize::MAX, 3] {
        let (frames, heads, head_dim) = (8usize, 2usize, 64usize);
        let cols = heads * head_dim;
        let q = rng.vec(frames * cols);
        let k = rng.vec(frames * cols);
        let v = rng.vec(frames * cols);
        let qb = gpu.upload("check.att.q", &q);
        let kb = gpu.upload("check.att.k", &k);
        let vb = gpu.upload("check.att.v", &v);
        let outb = gpu.empty("check.att.out", frames * cols);
        attention(gpu, &qb, &kb, &vb, &outb, frames, heads, head_dim, window);
        let got = gpu.download(&outb, frames * cols);
        let mut want = vec![0.0f32; frames * cols];
        crate::cpu_ops::attention(&q, &k, &v, &mut want, frames, heads, head_dim, window);
        let label = if window == usize::MAX {
            "causal"
        } else {
            "sliding"
        };
        report.record(
            &format!("attention ({label})"),
            expect_close("attention", &got, &want),
        );

        let q1 = rng.vec(cols);
        let q1b = gpu.upload("check.dec.q", &q1);
        let outb = gpu.empty("check.dec.out", cols);
        attention_decode(gpu, &q1b, &kb, &vb, &outb, frames, heads, head_dim);
        let got = gpu.download(&outb, cols);
        let mut want = vec![0.0f32; cols];
        crate::cpu_ops::attention_decode(&q1, &k, &v, &mut want, frames, heads, head_dim);
        report.record(
            &format!("attention_decode ({label} cache)"),
            expect_close("attention_decode", &got, &want),
        );
    }

    // ---- conv1d: reg8 for stride 1, the strided kernel for 4/5/6/8 -------
    for (ks, dilation) in [
        (1usize, 1usize),
        (3, 1),
        (7, 1),
        (3, 3),
        (7, 3),
        (1, 9),
        (3, 9),
        (7, 9),
    ] {
        let (cin, cout, t_in) = (16usize, 24usize, 70usize);
        let pad = (ks - 1) * dilation;
        let x = rng.vec(t_in * cin);
        let raw_w = rng.vec(cout * cin * ks);
        let packed = crate::cpu_ops::pack_conv_weights(&raw_w, cout, cin, ks);
        let bias = rng.vec(cout);
        let xb = gpu.upload("check.conv.x", &x);
        let wb = gpu.upload("check.conv.w", &packed);
        let bb = gpu.upload("check.conv.b", &bias);
        let yb = gpu.empty("check.conv.y", t_in * cout);
        conv1d_reg8(
            gpu, &xb, &wb, &bb, &yb, cin, cout, ks, dilation, 1, pad, t_in, t_in,
        );
        let got = gpu.download(&yb, t_in * cout);
        let mut want = vec![0.0f32; t_in * cout];
        crate::cpu_ops::conv1d_channels_last(
            &x, &packed, &bias, &mut want, cin, cout, ks, dilation, 1, pad, t_in, t_in,
        );
        report.record(
            &format!("conv1d_reg8 (ks={ks}, d={dilation})"),
            expect_close("conv1d_reg8", &got, &want),
        );
    }
    for stride in [4usize, 5, 6, 8] {
        let (cin, cout, t_in) = (12usize, 16usize, 40usize);
        let ks = 2 * stride;
        let t_out = t_in.div_ceil(stride);
        let pad = ks - stride;
        let x = rng.vec(t_in * cin);
        let raw_w = rng.vec(cout * cin * ks);
        let packed = crate::cpu_ops::pack_conv_weights(&raw_w, cout, cin, ks);
        let bias = rng.vec(cout);
        let xb = gpu.upload("check.cs.x", &x);
        let wb = gpu.upload("check.cs.w", &packed);
        let bb = gpu.upload("check.cs.b", &bias);
        let yb = gpu.empty("check.cs.y", t_out * cout);
        conv1d_cl(
            gpu, &xb, &wb, &bb, &yb, cin, cout, ks, 1, stride, pad, t_in, t_out,
        );
        let got = gpu.download(&yb, t_out * cout);
        let mut want = vec![0.0f32; t_out * cout];
        crate::cpu_ops::conv1d_channels_last(
            &x, &packed, &bias, &mut want, cin, cout, ks, 1, stride, pad, t_in, t_out,
        );
        report.record(
            &format!("conv1d strided (stride={stride})"),
            expect_close("conv1d_strided", &got, &want),
        );
    }

    // ---- snake_beta, channels-last, out of place -------------------------
    {
        let (time, channels) = (64usize, 48usize);
        let x = rng.vec(time * channels);
        let alpha = rng.vec(channels);
        let beta = rng.vec(channels);
        let ea: Vec<f32> = alpha.iter().map(|v| v.exp()).collect();
        let eb: Vec<f32> = beta.iter().map(|v| v.exp() + 1e-9).collect();
        let xb = gpu.upload("check.snake.x", &x);
        let eab = gpu.upload("check.snake.a", &ea);
        let ebb = gpu.upload("check.snake.b", &eb);
        let yb = gpu.empty("check.snake.y", time * channels);
        snake_beta_cl_out(gpu, &xb, &eab, &ebb, &yb, time, channels);
        let got = gpu.download(&yb, time * channels);
        let mut want = x.clone();
        crate::cpu_ops::snake_beta_channels_last(&mut want, &alpha, &beta, channels);
        report.record("snake_beta_cl", expect_close("snake_beta", &got, &want));
    }

    // ---- top-k sampler: the token must match exactly, not approximately --
    for topk in [1usize, 10, 50] {
        let vocab = crate::lm::AUDIO_VOCAB;
        let logits = rng.vec(vocab);
        let noise = rng.exp1(vocab);
        let lb = gpu.upload("check.topk.logits", &logits);
        let nb = gpu.upload("check.topk.noise", &noise);
        let outb = gpu.upload_u32("check.topk.out", &[u32::MAX; 1]);
        for allow_eos in [true, false] {
            sample_topk(gpu, &lb, &nb, &outb, vocab, topk, 0.9, allow_eos, 0);
            let got = gpu.download_u32(&outb, 1)[0];
            let result = match crate::lm::sample::sample_topk(&logits, 0.9, topk, allow_eos, &noise)
            {
                Ok(want) if want == got => Ok(String::new()),
                Ok(want) => Err(format!("GPU picked {got}, CPU picked {want}")),
                Err(err) => Err(format!("cpu sampler: {err}")),
            };
            report.record(&format!("sample_topk (k={topk}, eos={allow_eos})"), result);
        }
    }

    report
}
