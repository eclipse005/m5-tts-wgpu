//! wgpu launchers for the kernels in [`crate::shaders`].
//!
//! Nothing here knows about model structure: it takes buffers and shapes. The
//! device-independent API lives in [`crate::ops`].

use crate::ops::Conv1d;
use crate::{gpu::Gpu, shaders};
use wgpu::Buffer;

/// Whether the default-on subgroup kernels may be used on this adapter.
/// `M5_NO_SUBGROUP=1` forces the portable shared-memory path for A/B testing.
pub fn subgroup_enabled(gpu: &Gpu) -> bool {
    gpu.caps().has_subgroup && std::env::var_os("M5_NO_SUBGROUP").is_none()
}

/// Warp32 row-per-subgroup kernels require exactly 32-lane subgroups; wider or
/// generic adapters stay on the portable shared-memory kernels.
///
/// `M5_FORCE_WARP32=1` pins the tier for adapters whose subgroup range contains
/// 32 but is not exactly `(32, 32)` — Apple reports `4..64`, so the measured
/// `@builtin(subgroup_size)` is the only way to know. Keep it as an override
/// rather than widening the tier test: Intel's ranges also contain 32.
pub fn warp32_subgroup_enabled(gpu: &Gpu) -> bool {
    subgroup_enabled(gpu)
        && (gpu.caps().subgroup_tier == crate::gpu::SubgroupTier::Warp32
            || std::env::var_os("M5_FORCE_WARP32").is_some())
}

/// Whether this adapter can run native `enable f16;` kernels.
///
/// `M5_NO_F16` is an A/B/testing escape hatch only; `has_f16` is never used as
/// a proxy for subgroup support, SM count, tile size or any other capability.
pub fn f16_enabled(gpu: &Gpu) -> bool {
    gpu.caps().has_f16 && std::env::var_os("M5_NO_F16").is_none()
}

/// Convert a checked F32 weight blob to native F16 bits.
///
/// Returns `None` rather than saturating when a value is non-finite or outside
/// F16's finite range; callers must fall back to their F32 kernel.
pub fn f32_to_f16_checked(data: &[f32]) -> Option<Vec<u16>> {
    data.iter()
        .map(|value| {
            if value.is_finite() && value.abs() <= 65504.0 {
                Some(half::f16::from_f32(*value).to_bits())
            } else {
                None
            }
        })
        .collect()
}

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
    if m == 1 {
        if k.is_multiple_of(4) {
            let shader = if warp32_subgroup_enabled(gpu) {
                shaders::GEMV_VEC4_F32_SG
            } else {
                shaders::GEMV_VEC4_F32
            };
            gpu.dispatch_params(
                "gemv_vec4_f32",
                shader,
                "main",
                &[(0, x), (1, w), (2, b), (3, y)],
                &params,
                (n.div_ceil(8) as u32, 1, 1),
            );
        } else {
            // One warp per output row: the tiled kernel would compute 16 rows
            // and use 1. The scalar kernel also handles non-vec4 K widths.
            gpu.dispatch_params(
                "gemv_f32",
                shaders::GEMV_F32,
                "main",
                &[(0, x), (1, w), (2, b), (3, y)],
                &params,
                (n.div_ceil(8) as u32, 1, 1),
            );
        }
        return;
    }
    if m >= 2 && k.is_multiple_of(4) {
        gpu.dispatch_params(
            "gemm_64x64_f32",
            shaders::GEMM_64X64_F32,
            "main",
            &[(0, x), (1, w), (2, b), (3, y)],
            &params,
            (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1),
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

/// F16-weight GEMM (`m >= 16`, `k % 4 == 0`).
///
/// Weight buffer holds native f16 vec4s; activations/bias/accumulators stay f32.
pub fn linear_f16_w(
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
    let zero = gpu.dummy_bias();
    let b = bias.unwrap_or(&zero);
    gpu.dispatch_params(
        "gemm_64x64_f16_w",
        shaders::GEMM_64X64_F16,
        "main",
        &[(0, x), (1, w), (2, b), (3, y)],
        &params,
        (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1),
    );
}

/// FlashAttention with native-F16 K/V and F32 online softmax state.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_f16(
    gpu: &Gpu,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    out: &Buffer,
    frames: usize,
    heads: usize,
    head_dim: usize,
    window: usize,
    kv_heads: usize,
) {
    let params = gpu.params_u32(&[
        frames as u32,
        heads as u32,
        head_dim as u32,
        window as u32,
        kv_heads as u32,
    ]);
    gpu.dispatch_params(
        "flash_attention_f16",
        shaders::FLASH_ATTENTION_F16,
        "main",
        &[(0, q), (1, k), (2, v), (3, out)],
        &params,
        ((frames * heads) as u32, 1, 1),
    );
}

/// F16-weight GEMV launcher (`m == 1`, `k % 4 == 0`).
pub fn gemv_f16_w(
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
    let zero = gpu.dummy_bias();
    let b = bias.unwrap_or(&zero);
    gpu.dispatch_params(
        "gemv_f16_w",
        shaders::GEMV_F16_W,
        "main",
        &[(0, x), (1, w), (2, b), (3, y)],
        &params,
        (n.div_ceil(8) as u32, 1, 1),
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

/// One RVQ layer: lowest-index argmin and in-place residual subtraction.
#[allow(clippy::too_many_arguments)]
pub fn rvq_argmin_sub(
    gpu: &Gpu,
    dots: &Buffer,
    norm2: &Buffer,
    table: &Buffer,
    residual: &Buffer,
    codes: &Buffer,
    frames: usize,
    dim: usize,
    codebook_size: usize,
    cb_index: usize,
    num_quantizers: usize,
) {
    let params = gpu.params_u32(&[
        frames as u32,
        dim as u32,
        codebook_size as u32,
        cb_index as u32,
        num_quantizers as u32,
    ]);
    gpu.dispatch_params(
        "rvq_argmin_sub",
        shaders::RVQ_ARGMIN_SUB_F32,
        "main",
        &[(0, dots), (1, norm2), (2, table), (3, residual), (4, codes)],
        &params,
        (frames as u32, 1, 1),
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
    let params = gpu.params_u32(&[
        frames as u32,
        heads as u32,
        head_dim as u32,
        window as u32,
        0,
    ]);
    let (key, shader) = if head_dim == 64 && subgroup_enabled(gpu) {
        ("flash_attention_sg_f32", shaders::FLASH_ATTENTION_SG_F32)
    } else if head_dim == 64 {
        ("flash_attention_f32", shaders::FLASH_ATTENTION_F32)
    } else {
        ("attention_f32", shaders::ATTENTION_F32)
    };
    gpu.dispatch_params(
        key,
        shader,
        "main",
        &[(0, q), (1, k), (2, v), (3, out)],
        &params,
        ((frames * heads) as u32, 1, 1),
    );
}

/// Causal attention over a compact GQA cache `[T, kv_heads*D]`: p[4]=kv_heads
/// selects the compact indexing in `ATTENTION_F32` (0 keeps codec callers on
/// the expanded layout).
#[allow(clippy::too_many_arguments)]
pub fn attention_compact_gqa(
    gpu: &Gpu,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    out: &Buffer,
    frames: usize,
    heads: usize,
    head_dim: usize,
    kv_heads: usize,
    window: usize,
) {
    let params = gpu.params_u32(&[
        frames as u32,
        heads as u32,
        head_dim as u32,
        window as u32,
        kv_heads as u32,
    ]);
    let (key, shader) = if head_dim == 64 && subgroup_enabled(gpu) {
        ("flash_attention_sg_f32", shaders::FLASH_ATTENTION_SG_F32)
    } else if head_dim == 64 {
        ("flash_attention_f32", shaders::FLASH_ATTENTION_F32)
    } else {
        ("attention_f32", shaders::ATTENTION_F32)
    };
    gpu.dispatch_params(
        key,
        shader,
        "main",
        &[(0, q), (1, k), (2, v), (3, out)],
        &params,
        ((frames * heads) as u32, 1, 1),
    );
}

/// Single-query attention over a compact GQA cache `[T, kv_heads*D]`.
/// Same reduction order as `ATTENTION_DECODE_F32`, with kv stride/head indexed
/// by p[3] (kv_heads) instead of the expanded q-head stride.
#[allow(clippy::too_many_arguments)]
pub fn attention_compact_decode(
    gpu: &Gpu,
    q: &Buffer,
    k: &Buffer,
    v: &Buffer,
    out: &Buffer,
    len: usize,
    heads: usize,
    head_dim: usize,
    kv_heads: usize,
) {
    // Reuse ATTENTION_F32 with one query row: it maps each head to its kv head
    // and computes causal scores over rows 0..=0, i.e. the full compact cache
    // up to `len` when called with `frames = len` and the query as the last row.
    // A dedicated decode kernel with a kv_stride parameter is used instead.
    let params = gpu.params_u32(&[
        len as u32,
        heads as u32,
        head_dim as u32,
        kv_heads as u32,
        0u32,
    ]);
    gpu.dispatch_params(
        "attention_decode_compact_f32",
        shaders::ATTENTION_DECODE_COMPACT_F32,
        "main",
        &[(0, q), (1, k), (2, v), (3, out)],
        &params,
        (heads as u32, 1, 1),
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
    log_conv("convT1d", cin, cout, ks, t_out, stride);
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
    let uni: [u32; 6] = [
        q_rows as u32,
        kv_rows as u32,
        64u32,
        position as u32,
        heads as u32,
        0u32,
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

pub fn f_embed_sum(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    table: &Buffer,
    tokens: &Buffer,
    out: &Buffer,
    hidden: usize,
    cb_offset: usize,
    cb_count: usize,
    vocab: usize,
) {
    k.run_params(
        gpu,
        key,
        &[
            hidden as u32,
            cb_offset as u32,
            vocab as u32,
            cb_count as u32,
        ],
        &[table, tokens, out],
        (hidden.div_ceil(128).max(1) as u32, 1, 1),
    );
}

/// top-k sampler on a cached bind group. The reduction order and tie-break are
/// those of `SAMPLE_TOPK_F32`; only the params buffer is reused.
#[allow(clippy::too_many_arguments)]
pub fn f_sample_topk_offset(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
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
    k.run_params(
        gpu,
        key,
        &[
            vocab as u32,
            topk as u32,
            temperature.to_bits(),
            ((out_offset as u32) << 1) | allow_eos as u32,
            noise_offset as u32,
        ],
        &[logits, noise, out],
        (1, 1, 1),
    );
}

/// [`f_sample_topk_offset`] with the sampled token's embedding row gathered in
/// the same dispatch (`hidden` words from the table row).
#[allow(clippy::too_many_arguments)]
pub fn f_sample_topk_embed(
    k: &crate::gpu::Kernel,
    gpu: &Gpu,
    key: u64,
    logits: &Buffer,
    noise: &Buffer,
    out: &Buffer,
    table: &Buffer,
    embed: &Buffer,
    vocab: usize,
    topk: usize,
    temperature: f32,
    allow_eos: bool,
    out_offset: usize,
    noise_offset: usize,
    hidden: usize,
) {
    k.run_params(
        gpu,
        key,
        &[
            vocab as u32,
            topk as u32,
            temperature.to_bits(),
            ((out_offset as u32) << 1) | allow_eos as u32,
            noise_offset as u32,
            hidden as u32,
        ],
        &[logits, noise, out, table, embed],
        (1, 1, 1),
    );
}

/// F32 GEMV with cached bind group: vectorized on Warp32 subgroup adapters,
/// 16-byte loads on portable adapters when `k % 4 == 0`, scalar fallback else.
pub fn f_gemv_cached(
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
            1u32, // compact GQA cache [cap, kv_heads*head_dim]
        ],
        &[qkv, cache_k, cache_v, attended, cos, sin],
        (heads as u32, 1, 1),
    );
}

/// Single-dispatch compact-GQA attention launcher (portable or subgroup).
#[allow(clippy::too_many_arguments)]
pub fn f_qkv_attend_compact(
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
            0u32,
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

/// Subgroup RMS_NORM launcher: one workgroup per row. Fallback is `rms_norm`.
pub fn f_rms_subgroup(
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
        (rows.max(1) as u32, 1, 1),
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
        0u32,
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

/// Fused decode-step attention over a compact `[cap, kv_heads*D]` cache.
#[allow(clippy::too_many_arguments)]
pub fn qkv_attend_compact_f32(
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
    kv_rows: usize,
) {
    let key = ((position as u64) << 16) | 0xCAFEu64;
    if subgroup_enabled(gpu) {
        let kernel = gpu.kernel_params(
            "bb.qkv_attend_compact_sg",
            shaders::QKV_ATTEND_COMPACT_SG_F32,
            "ro,rw,rw,rw,ro,ro",
        );
        f_qkv_attend_compact(
            &kernel, gpu, key, qkv, cache_k, cache_v, attended, cos, sin, position, heads, q_rows,
            kv_rows,
        );
    } else {
        let kernel = gpu.kernel_params(
            "bb.qkv_attend_compact",
            shaders::QKV_ATTEND_COMPACT_F32,
            "ro,rw,rw,rw,ro,ro",
        );
        f_qkv_attend_compact(
            &kernel, gpu, key, qkv, cache_k, cache_v, attended, cos, sin, position, heads, q_rows,
            kv_rows,
        );
    }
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
    sample_topk_offset_shader(
        gpu,
        logits,
        noise,
        out,
        vocab,
        topk,
        temperature,
        allow_eos,
        out_offset,
        noise_offset,
        None,
    );
}

/// Explicit shader override for the S2.6 self-check: the runtime picks the
/// subgroup twin when available, but the check still exercises both paths.
#[allow(clippy::too_many_arguments)]
pub fn sample_topk_offset_shader(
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
    shader: Option<&'static str>,
) {
    let params = gpu.params_u32(&[
        vocab as u32,
        topk as u32,
        temperature.to_bits(),
        ((out_offset as u32) << 1) | allow_eos as u32,
        noise_offset as u32,
    ]);
    let shader = shader.unwrap_or_else(|| {
        if subgroup_enabled(gpu) {
            shaders::SAMPLE_TOPK_F32_SG
        } else {
            shaders::SAMPLE_TOPK_F32
        }
    });
    gpu.dispatch_params(
        "sample_topk_f32",
        shader,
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

/// Replicate-pad a channels-last `[time, channels]` tensor.
pub fn replicate_pad_cl(
    gpu: &Gpu,
    x: &Buffer,
    y: &Buffer,
    time: usize,
    channels: usize,
    pad: usize,
    tail: usize,
) {
    let params = gpu.params_u32(&[time as u32, channels as u32, pad as u32, tail as u32]);
    gpu.dispatch_params(
        "replicate_pad_cl_f32",
        shaders::REPLICATE_PAD_CL_F32,
        "main",
        &[(0, x), (1, y)],
        &params,
        grid((time + pad + tail) * channels),
    );
}

/// Register-blocked channels-last conv (8x8 per thread). Same contract as
/// `conv1d_cl`; dispatched by the codec for stride <= 2 shapes.
#[allow(clippy::too_many_arguments)]
/// `M5_PROFILE_CONV=1` prints every convolution's geometry and FLOPs, which is
/// how the codec's conv mix was audited on the GPU.
fn log_conv(kind: &str, cin: usize, cout: usize, ks: usize, t_out: usize, stride: usize) {
    if std::env::var_os("M5_PROFILE_CONV").is_some() {
        let macs = cin as u64 * cout as u64 * ks as u64 * t_out as u64;
        eprintln!(
            "conv {kind:<10} cin={cin:<4} cout={cout:<4} ks={ks} s={stride} t_out={t_out:<6} {:.1} MMAC",
            macs as f64 / 1e6
        );
    }
}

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
    log_conv("conv1d_reg8", cin, cout, ks, t_out, stride);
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
        "conv1d_cl",
        shaders::CONV1D_CL_F32,
        "main",
        &[(0, x), (1, w), (2, bias), (3, y)],
        &params,
        groups,
    );
}

/// Channels-last causal conv with SnakeBeta fused into the staging loader.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_cl_snake(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    bias: &Buffer,
    alpha: &Buffer,
    beta: &Buffer,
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
    gpu.dispatch_params(
        "conv1d_cl_snake_t128",
        shaders::CONV1D_CL_SNAKE_F32_T128,
        "main",
        &[(0, x), (1, w), (2, bias), (3, alpha), (4, beta), (5, y)],
        &params,
        groups,
    );
}

/// Channels-last causal conv with F16 weights (optionally fused SnakeBeta).
pub fn conv1d_cl_snake_f16_w(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    bias: &Buffer,
    alpha: &Buffer,
    beta: &Buffer,
    y: &Buffer,
    cin: usize,
    cout: usize,
    ks: usize,
    dilation: usize,
    stride: usize,
    pad: usize,
    t_in: usize,
    t_out: usize,
    snake: bool,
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
        snake as u32,
    ]);
    let groups = (t_out.div_ceil(128) as u32, cout.div_ceil(64) as u32, 1);
    gpu.dispatch_params(
        "conv1d_cl_snake_f16_w",
        shaders::CONV1D_CL_SNAKE_F16_T128,
        "main",
        &[(0, x), (1, w), (2, bias), (3, alpha), (4, beta), (5, y)],
        &params,
        groups,
    );
}

/// Fused SnakeBeta -> 1x1 GEMM -> bias -> residual, `[m,k] x [n,k]^T`.
pub fn gemm_64x64_snake_res(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    bias: &Buffer,
    alpha: &Buffer,
    beta: &Buffer,
    res: &Buffer,
    y: &Buffer,
    m: usize,
    n: usize,
    k: usize,
) {
    let params = gpu.params_u32(&[m as u32, n as u32, k as u32, 1]);
    gpu.dispatch_params(
        "gemm_64x64_snake_res",
        shaders::GEMM_64X64_SNAKE_RES_F32,
        "main",
        &[
            (0, x),
            (1, w),
            (2, bias),
            (3, alpha),
            (4, beta),
            (5, res),
            (6, y),
        ],
        &params,
        (m.div_ceil(64) as u32, n.div_ceil(64) as u32, 1),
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
    log_conv("conv1d_cl", cin, cout, ks, t_out, stride);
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
        ck[off..off + head_dim].copy_from_slice(&k[..head_dim]);
        cv[off..off + head_dim].copy_from_slice(&v[..head_dim]);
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

/// n-head repeat for the compact-GQA self-check (f64-free, exact copy).
/// Exact host twin of the WGSL `start = select(0, qpos+1-window, qpos+1>window)`.
fn select_start(row_plus_one: usize, window: usize) -> usize {
    row_plus_one.saturating_sub(window)
}

fn cpu_ops_lite_repeat(x: &[f32], y: &mut [f32], frames: usize, heads: usize, head_dim: usize) {
    let kv_heads = heads / 4;
    let group = heads / kv_heads;
    for t in 0..frames {
        for h in 0..heads {
            let src = (t * kv_heads + h / group) * head_dim;
            let dst = (t * heads + h) * head_dim;
            y[dst..dst + head_dim].copy_from_slice(&x[src..src + head_dim]);
        }
    }
}

/// f64 reference for compact-QA: same math as `qkv_attend_reference` but with a
/// `[cap, kv_heads*D]` cache and one writer per KV group.
#[allow(clippy::too_many_arguments)]
fn qkv_attend_reference_compact(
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
        let ko = kvh * head_dim;
        let mut q: Vec<f64> = (0..head_dim).map(|t| qkv[qo + t] as f64).collect();
        let mut k: Vec<f64> = (0..head_dim).map(|t| qkv[q_dim + ko + t] as f64).collect();
        let v: Vec<f64> = (0..head_dim)
            .map(|t| qkv[q_dim + kv_dim + ko + t] as f64)
            .collect();
        for t in 0..head_dim / 2 {
            let c = cos[position * head_dim + t] as f64;
            let sn = sin[position * head_dim + t] as f64;
            let (ha, hb) = (q[t], q[t + head_dim / 2]);
            q[t] = ha * c - hb * sn;
            q[t + head_dim / 2] = hb * c + ha * sn;
            let (ka, kb) = (k[t], k[t + head_dim / 2]);
            k[t] = ka * c - kb * sn;
            k[t + head_dim / 2] = kb * c + ka * sn;
        }
        if head % group == 0 {
            for t in 0..head_dim {
                ck[position * kv_dim + ko + t] = k[t];
                cv[position * kv_dim + ko + t] = v[t];
            }
        }
        let len = position + 1;
        let scores: Vec<f64> = (0..len)
            .map(|j| {
                let mut acc = 0.0;
                for i in 0..head_dim {
                    acc += q[i] * ck[j * kv_dim + ko + i];
                }
                acc * scale
            })
            .collect();
        let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
        let sum: f64 = exps.iter().sum();
        for t in 0..head_dim {
            let mut acc = 0.0;
            for j in 0..len {
                acc += exps[j] / sum * cv[j * kv_dim + ko + t];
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

        if gpu.caps().has_subgroup {
            let sy = gpu.empty("check.rms.sg", rows * cols);
            let sgk = gpu.kernel_params(
                "check.rms_subgroup",
                shaders::RMS_NORM_F32_SUBGROUP,
                "ro,ro,rw",
            );
            f_rms_subgroup(&sgk, gpu, 1, &xb, &wb, &sy, rows, cols, EPS);
            let sg_got = gpu.download(&sy, rows * cols);
            let mut sg_want = vec![0.0f32; rows * cols];
            crate::cpu_ops::rms_norm(&x, &w, &mut sg_want, rows, cols, EPS);
            report.record(
                "rms_norm subgroup vs portable",
                expect_close("rms_norm_sg", &sg_got, &sg_want),
            );
        }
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

    // ---- tiled GEMM (coalesced vec4 loads) and multi-row GEMV -------------
    for (m, n, k, with_bias) in [
        (17usize, 73usize, 132usize, true),
        (17, 73, 132, false),
        (98, 512, 512, true),
        (98, 512, 512, false),
        (512, 96, 96, true),
        (5, 512, 512, true),
    ] {
        let x = rng.vec(m * k);
        let w = rng.vec(n * k);
        let bias = rng.vec(n);
        let xb = gpu.upload("check.tile.x", &x);
        let wb = gpu.upload("check.tile.w", &w);
        let bb = gpu.upload("check.tile.b", &bias);
        let yb = gpu.empty("check.tile.y", m * n);
        let bias_ref = if with_bias {
            Some(bias.as_slice())
        } else {
            None
        };
        linear(
            gpu,
            &xb,
            &wb,
            if with_bias { Some(&bb) } else { None },
            &yb,
            m,
            n,
            k,
        );
        let got = gpu.download(&yb, m * n);
        let mut want = vec![0.0f32; m * n];
        crate::cpu_ops::linear(&x, &w, bias_ref, &mut want, (m, n, k));
        report.record(
            &format!("linear tile (m={m}, n={n}, k={k}, bias={with_bias})"),
            expect_close("linear tile", &got, &want),
        );
    }

    // ---- RVQ argmin + residual subtraction (exact token match) -----------
    {
        let (frames, dim, cb, layers) = (5usize, 16usize, 32usize, 2usize);
        let residual0 = rng.vec(frames * dim);
        let mut tables = Vec::new();
        for _ in 0..layers {
            let t = rng.vec(cb * dim);
            let n: Vec<f32> = t
                .chunks_exact(dim)
                .map(|e| e.iter().map(|v| v * v).sum())
                .collect();
            let tb = gpu.upload("check.rvq.table", &t);
            let nb = gpu.upload("check.rvq.norm2", &n);
            tables.push((tb, nb, t));
        }
        let codes = gpu.upload_u32("check.rvq.codes", &vec![0u32; frames * layers]);
        let mut host = residual0.clone();
        for (l, (tb, nb, t)) in tables.iter().enumerate() {
            let dots: Vec<f32> = (0..frames)
                .flat_map(|f| {
                    let row = &host[f * dim..(f + 1) * dim];
                    (0..cb).map(move |j| (0..dim).map(|d| row[d] * t[j * dim + d]).sum::<f32>())
                })
                .collect();
            let db = gpu.upload("check.rvq.dots", &dots);
            let rb = gpu.upload("check.rvq.res", &host);
            rvq_argmin_sub(gpu, &db, nb, tb, &rb, &codes, frames, dim, cb, l, layers);
            gpu.sync();
            host = gpu.download(&rb, frames * dim);
        }
        let got = gpu.download_u32(&codes, frames * layers);
        // Exact squared-distance reference with strict lowest-index tie-break.
        let mut want = vec![0u32; frames * layers];
        let mut ref_res = residual0.clone();
        for l in 0..layers {
            for f in 0..frames {
                let (mut best, mut bd) = (0usize, f64::INFINITY);
                for j in 0..cb {
                    let d: f64 = (0..dim)
                        .map(|k| {
                            let x = ref_res[f * dim + k] as f64 - tables[l].2[j * dim + k] as f64;
                            x * x
                        })
                        .sum();
                    if d < bd {
                        bd = d;
                        best = j;
                    }
                }
                want[f * layers + l] = best as u32;
                for k in 0..dim {
                    ref_res[f * dim + k] -= tables[l].2[best * dim + k];
                }
            }
        }
        let exact = got == want;
        let max_diff = host
            .iter()
            .zip(&ref_res)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        report.record(
            "rvq_argmin_sub (exact tokens + residual)",
            if exact && max_diff < 1e-4 {
                Ok(format!("tokens exact, max residual err {max_diff:.2e}"))
            } else {
                Err(format!(
                    "tokens {:?} vs {:?}, residual err {max_diff:.2e}",
                    got, want
                ))
            },
        );
    }

    // ---- channels-last conv (plain / fused SnakeBeta) and fused residual GEMM
    for (ks, dilation, cout) in [
        (1usize, 1usize, 96usize),
        (3, 1, 96),
        (7, 1, 96),
        (7, 3, 96),
        (7, 9, 96),
        (7, 1, 1),
    ] {
        let (t, cin, pad) = (48usize, 32usize, (ks - 1) * dilation);
        let x = rng.vec(t * cin);
        let raw_w = rng.vec(cout * cin * ks);
        let w = crate::cpu_ops::pack_conv_weights(&raw_w, cout, cin, ks);
        let bias = rng.vec(cout);
        let xb = gpu.upload("check.clconv.x", &x);
        let wb = gpu.upload("check.clconv.w", &w);
        let bb = gpu.upload("check.clconv.b", &bias);
        let yb = gpu.empty("check.clconv.y", t * cout);
        conv1d_cl(
            gpu, &xb, &wb, &bb, &yb, cin, cout, ks, dilation, 1, pad, t, t,
        );
        let got = gpu.download(&yb, t * cout);
        let mut want = vec![0.0f32; t * cout];
        crate::cpu_ops::conv1d_channels_last(
            &x, &w, &bias, &mut want, cin, cout, ks, dilation, 1, pad, t, t,
        );
        report.record(
            &format!("conv1d_cl (ks={ks}, d={dilation}, cout={cout})"),
            expect_close("conv1d_cl", &got, &want),
        );

        if ks != 1 {
            let alpha = rng.vec(cin);
            let beta = rng.positive(cin, 0.5);
            let ea: Vec<f32> = alpha.iter().map(|v| v.exp()).collect();
            let eb: Vec<f32> = beta.iter().map(|v| v.exp() + 1e-9).collect();
            let mut snaked = x.clone();
            crate::cpu_ops::snake_beta_channels_last(&mut snaked, &alpha, &beta, cin);
            let mut want = vec![0.0f32; t * cout];
            crate::cpu_ops::conv1d_channels_last(
                &snaked, &w, &bias, &mut want, cin, cout, ks, dilation, 1, pad, t, t,
            );
            let ab = gpu.upload("check.clconv.a", &ea);
            let eb = gpu.upload("check.clconv.e", &eb);
            let yb = gpu.empty("check.clconv.snake.y", t * cout);
            conv1d_cl_snake(
                gpu, &xb, &wb, &bb, &ab, &eb, &yb, cin, cout, ks, dilation, 1, pad, t, t,
            );
            let got = gpu.download(&yb, t * cout);
            report.record(
                &format!("conv1d_cl_snake (ks={ks}, d={dilation}, cout={cout})"),
                expect_close("conv1d_cl_snake", &got, &want),
            );
        }
    }
    {
        let (m, n, k) = (70usize, 70usize, 32usize);
        let x = rng.vec(m * k);
        let w = rng.vec(n * k);
        let bias = rng.vec(n);
        let alpha = rng.vec(k);
        let beta = rng.positive(k, 0.5);
        let res = rng.vec(m * n);
        let xb = gpu.upload("check.gsr.x", &x);
        let wb = gpu.upload("check.gsr.w", &w);
        let bb = gpu.upload("check.gsr.b", &bias);
        let ab = gpu.upload("check.gsr.a", &alpha);
        let eb = gpu.upload("check.gsr.e", &beta);
        let rb = gpu.upload("check.gsr.r", &res);
        let yb = gpu.empty("check.gsr.y", m * n);
        gemm_64x64_snake_res(gpu, &xb, &wb, &bb, &ab, &eb, &rb, &yb, m, n, k);
        let got = gpu.download(&yb, m * n);
        let mut want = vec![0.0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f64;
                for d in 0..k {
                    let xv = x[r * k + d] as f64;
                    let av = alpha[d] as f64;
                    let bv = beta[d] as f64;
                    let sn = (xv * av).sin();
                    acc += (xv + sn * sn / bv) * w[c * k + d] as f64;
                }
                want[r * n + c] = acc + bias[c] as f64 + res[r * n + c] as f64;
            }
        }
        let want: Vec<f32> = want.into_iter().map(|v| v as f32).collect();
        report.record(
            "gemm_64x64_snake_res (70x70x32)",
            expect_close("gemm_snake_res", &got, &want),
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

        let oga = gpu.empty("check.oga.y", n);
        let ogak = gpu.kernel_params(
            "check.gemv_add_bf16_ordered",
            shaders::GEMV_ADD_BF16_F32,
            "ro,ro,ro,rw",
        );
        f_gemv_add(&ogak, gpu, 1, &xb, &wb, &rb, &oga, n, hidden);
        let ogot = gpu.download(&oga, n);
        let bf_wide: Vec<f32> = w_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let mut owant = vec![0.0f32; n];
        crate::cpu_ops::gemv_add(&x, &bf_wide, &res, &mut owant, hidden, n);
        report.record(
            "gemv_add bf16 ordered",
            expect_close("gemv_add_bf16_ordered", &ogot, &owant),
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

        // Ordered bf16 GEMV: widened in the same scalar order as GEMV_F32, so
        // greedy argmax decisions cannot move.
        let ob = gpu.upload_u32("check.gbo.w", &w_words);
        let obias = gpu.upload("check.gbo.b", &bias);
        let oy = gpu.empty("check.gbo.y", n);
        let okernel = gpu.kernel_params(
            "check.gemv_bf16_ordered",
            shaders::GEMV_BF16_F32,
            "ro,ro,ro,rw",
        );
        f_gemv(&okernel, gpu, 1, &xb, &ob, &obias, &oy, n, hidden);
        let ogot = gpu.download(&oy, n);
        let mut owant = vec![0.0f32; n];
        for (row, slot) in owant.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for c in 0..hidden {
                acc += x[c] * bf[row * hidden + c];
            }
            *slot = acc;
        }
        report.record(
            "gemv bf16 ordered",
            expect_close("gemv_bf16_ordered", &ogot, &owant),
        );

        // Ordered fused norm+GEMV: compare against an f32 CPU dot over the
        // same widened weights, using the same norm reduction.
        let onormb = gpu.upload("check.ongb.nw", &norm_w);
        let oqkv = gpu.empty("check.ongb.y", n);
        let ongk = gpu.kernel_params(
            "check.norm_gemv_bf16_ordered",
            shaders::NORM_GEMV_BF16_F32,
            "ro,ro,ro,rw",
        );
        f_norm_gemv(&ongk, gpu, 1, &xb, &onormb, &ob, &oqkv, n, hidden, EPS);
        let ogot = gpu.download(&oqkv, n);
        let mut owant2 = vec![0.0f32; n];
        crate::cpu_ops::rms_norm_gemv(&x, &norm_w, &bf, None, &mut owant2, hidden, n, EPS);
        report.record(
            "norm_gemv bf16 ordered",
            expect_close("norm_gemv_bf16_ordered", &ogot, &owant2),
        );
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

        let ogub = gpu.empty("check.ogub.y", 2 * inter);
        let oguk = gpu.kernel_params(
            "check.norm_gateup_bf16_ordered",
            shaders::NORM_GATEUP_BF16_F32,
            "ro,ro,ro,ro,rw",
        );
        f_norm_gateup(
            &oguk, gpu, 1, &xb, &nwb, &gw, &uw, &ogub, inter, hidden, EPS,
        );
        let ogot = gpu.download(&ogub, 2 * inter);
        let mut owant = vec![0.0f32; 2 * inter];
        let gate_bf: Vec<f32> = gate_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let up_bf: Vec<f32> = up_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        crate::cpu_ops::rms_norm_gemv(
            &x,
            &norm_w,
            &gate_bf,
            None,
            &mut owant[..inter],
            hidden,
            inter,
            EPS,
        );
        crate::cpu_ops::rms_norm_gemv(
            &x,
            &norm_w,
            &up_bf,
            None,
            &mut owant[inter..],
            hidden,
            inter,
            EPS,
        );
        report.record(
            "norm_gateup bf16 ordered",
            expect_close("norm_gateup_bf16_ordered", &ogot, &owant),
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

        let osd = gpu.empty("check.osd.out", hidden);
        let osdk = gpu.kernel_params(
            "check.silu_down_bf16_ordered",
            shaders::SILU_DOWN_BF16_F32,
            "ro,ro,ro,rw",
        );
        f_silu_down(&osdk, gpu, 1, &gub, &dw, &x1b, &osd, inter, hidden);
        let ogot = gpu.download(&osd, hidden);
        let down_bf: Vec<f32> = down_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let mut owant = vec![0.0f32; hidden];
        crate::cpu_ops::silu_gemv(
            &gate_up[..inter],
            &gate_up[inter..],
            &down_bf,
            &x1,
            &mut owant,
            inter,
            hidden,
        );
        report.record(
            "silu_down bf16 ordered",
            expect_close("silu_down_bf16_ordered", &ogot, &owant),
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

    // ---- compact GQA qkv_attend: cache append + attended vs f64 CPU -------
    {
        let heads = crate::lm::HEADS;
        let head_dim = crate::lm::HEAD_DIM;
        let kv_heads = crate::lm::KV_HEADS;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let capacity = 64usize;
        let position = 7usize;
        let qkv = rng.vec(q_dim + 2 * kv_dim);
        let cache_k = rng.vec(capacity * kv_dim);
        let cache_v = rng.vec(capacity * kv_dim);
        let (cos, sin) = crate::lm::backbone::rope_table(&(0..capacity).collect::<Vec<_>>());
        let qkvb = gpu.upload("check.cqa.qkv", &qkv);
        let kc = gpu.upload("check.cqa.k", &cache_k);
        let vc = gpu.upload("check.cqa.v", &cache_v);
        let outb = gpu.empty("check.cqa.out", q_dim);
        let cosb = gpu.upload("check.cqa.cos", &cos);
        let sinb = gpu.upload("check.cqa.sin", &sin);
        let kernel = gpu.kernel_params(
            "check.cqa",
            shaders::QKV_ATTEND_COMPACT_F32,
            "ro,rw,rw,rw,ro,ro",
        );
        f_qkv_attend_compact(
            &kernel, gpu, 1, &qkvb, &kc, &vc, &outb, &cosb, &sinb, position, heads, q_dim, kv_dim,
        );
        let got = gpu.download(&outb, q_dim);
        let (want, want_k, want_v) = qkv_attend_reference_compact(
            &qkv, &cache_k, &cache_v, &cos, &sin, position, heads, kv_heads, head_dim,
        );
        report.record(
            "qkv_attend compact GQA",
            expect_close("compact qkv", &got, &want),
        );
        let got_k = gpu.download(&kc, capacity * kv_dim);
        let got_v = gpu.download(&vc, capacity * kv_dim);
        report.record(
            "qkv_attend compact cache append",
            expect_close("compact cache_k", &got_k, &want_k)
                .and_then(|note| expect_close("compact cache_v", &got_v, &want_v).map(|_| note)),
        );
    }
    // ---- compact GQA KV cache: prefill + decode vs expanded layout --------
    {
        let (frames, heads, head_dim, kv_heads) = (8usize, 8usize, 64usize, 2usize);
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let q = rng.vec(frames * q_dim);
        let k = rng.vec(frames * kv_dim);
        let v = rng.vec(frames * kv_dim);
        let mut k_exp = vec![0.0f32; frames * q_dim];
        let mut v_exp = vec![0.0f32; frames * q_dim];
        cpu_ops_lite_repeat(&k, &mut k_exp, frames, heads, head_dim);
        cpu_ops_lite_repeat(&v, &mut v_exp, frames, heads, head_dim);
        let (qb, kb, vb) = (
            gpu.upload("check.cg.q", &q),
            gpu.upload("check.cg.k", &k),
            gpu.upload("check.cg.v", &v),
        );
        let ob = gpu.empty("check.cg.out", frames * q_dim);
        attention_compact_gqa(
            gpu,
            &qb,
            &kb,
            &vb,
            &ob,
            frames,
            heads,
            head_dim,
            kv_heads,
            usize::MAX,
        );
        let got = gpu.download(&ob, frames * q_dim);
        let mut want = vec![0.0f32; frames * q_dim];
        crate::cpu_ops::attention(
            &q,
            &k_exp,
            &v_exp,
            &mut want,
            frames,
            heads,
            head_dim,
            usize::MAX,
        );
        report.record(
            "attention compact GQA prefill",
            expect_close("compact prefill", &got, &want),
        );

        let q1 = rng.vec(q_dim);
        let qb1 = gpu.upload("check.cgd.q", &q1);
        let ob1 = gpu.empty("check.cgd.out", q_dim);
        attention_compact_decode(gpu, &qb1, &kb, &vb, &ob1, frames, heads, head_dim, kv_heads);
        let got = gpu.download(&ob1, q_dim);
        let mut want = vec![0.0f32; q_dim];
        crate::cpu_ops::attention_decode(&q1, &k_exp, &v_exp, &mut want, frames, heads, head_dim);
        report.record(
            "attention compact GQA decode",
            expect_close("compact decode", &got, &want),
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

    // ---- S2.6: online-softmax attention across multi-tile positions -------
    {
        let (heads, head_dim, kv_heads) =
            (crate::lm::HEADS, crate::lm::HEAD_DIM, crate::lm::KV_HEADS);
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let capacity = 512usize;
        let qkv = rng.vec(q_dim + 2 * kv_dim);
        let (cos, sin) = crate::lm::backbone::rope_table(&(0..capacity).collect::<Vec<_>>());
        let qkvb = gpu.upload("check.s26.qkv", &qkv);
        let cosb = gpu.upload("check.s26.cos", &cos);
        let sinb = gpu.upload("check.s26.sin", &sin);
        for (shader_name, shader) in [
            ("QKV_ATTEND_COMPACT_F32", shaders::QKV_ATTEND_COMPACT_F32),
            (
                "QKV_ATTEND_COMPACT_SG_F32",
                shaders::QKV_ATTEND_COMPACT_SG_F32,
            ),
        ] {
            if shader_name.contains("_SG_") && !gpu.caps().has_subgroup {
                continue;
            }
            // Build the cache with the same kernel under test, one row per
            // position, so both sides see identical prior K/V rows.
            let cache_k = vec![0.0f32; capacity * kv_dim];
            let cache_v = vec![0.0f32; capacity * kv_dim];
            let kc = gpu.upload("check.s26.k", &cache_k);
            let vc = gpu.upload("check.s26.v", &cache_v);
            let mut ck_ref = cache_k.clone();
            let mut cv_ref = cache_v.clone();
            let scratch = gpu.empty("check.s26.att.scratch", q_dim);
            let kernel = gpu.kernel_params("check.s26.att", shader, "ro,rw,rw,rw,ro,ro");
            for pre in 0..=500usize {
                let pre_key = 0x8000_0000u64 | pre as u64;
                f_qkv_attend_compact(
                    &kernel, gpu, pre_key, &qkvb, &kc, &vc, &scratch, &cosb, &sinb, pre, heads,
                    q_dim, kv_dim,
                );
                let (_, krow, vrow) = qkv_attend_reference_compact(
                    &qkv, &ck_ref, &cv_ref, &cos, &sin, pre, heads, kv_heads, head_dim,
                );
                ck_ref = krow;
                cv_ref = vrow;
                if [0usize, 15, 63, 64, 150, 500].contains(&pre) {
                    let outb = gpu.empty("check.s26.att", q_dim);
                    let att_key = 0x9000_0000u64 | pre as u64;
                    f_qkv_attend_compact(
                        &kernel, gpu, att_key, &qkvb, &kc, &vc, &outb, &cosb, &sinb, pre, heads,
                        q_dim, kv_dim,
                    );
                    let got = gpu.download(&outb, q_dim);
                    let (want, _, _) = qkv_attend_reference_compact(
                        &qkv, &ck_ref, &cv_ref, &cos, &sin, pre, heads, kv_heads, head_dim,
                    );
                    report.record(
                        &format!("{shader_name} (pos={pre})"),
                        expect_close(shader_name, &got, &want),
                    );
                }
            }
        }
    }

    // ---- S2.6: Warp32 row-per-warp vectorized kernels vs CPU/f64 ----------
    if warp32_subgroup_enabled(gpu) {
        let n = crate::lm::AUDIO_VOCAB;
        let vec_x = rng.vec(hidden);
        let vec_w = rng.vec(n * hidden);
        let vec_bias = vec![0.0f32; n];
        let vec_xb = gpu.upload("check.s26.vx", &vec_x);
        let vec_wb = gpu.upload("check.s26.vw", &vec_w);
        let vec_bb = gpu.upload("check.s26.vb", &vec_bias);
        let vec_yb = gpu.empty("check.s26.vy", n);
        let vec_k = gpu.kernel_params("check.s26.vec4", shaders::GEMV_VEC4_F32_SG, "ro,ro,ro,rw");
        f_gemv(
            &vec_k, gpu, 1, &vec_xb, &vec_wb, &vec_bb, &vec_yb, n, hidden,
        );
        let mut vec_want = vec![0.0f32; n];
        crate::cpu_ops::linear(
            &vec_x,
            &vec_w,
            Some(&vec_bias),
            &mut vec_want,
            (1, n, hidden),
        );
        report.record(
            "gemv_vec4_f32 SG (n=2051)",
            expect_close("gemv_vec4_sg", &gpu.download(&vec_yb, n), &vec_want),
        );

        let res = rng.vec(n);
        let resb = gpu.upload("check.s26.ga.res", &res);
        let ga_yb = gpu.empty("check.s26.ga.y", n);
        let ga_k = gpu.kernel_params("check.s26.ga", shaders::GEMV_ADD_F32_SG, "ro,ro,ro,rw");
        f_gemv_add(&ga_k, gpu, 1, &vec_xb, &vec_wb, &resb, &ga_yb, n, hidden);
        let mut ga_want = vec![0.0f32; n];
        crate::cpu_ops::gemv_add(&vec_x, &vec_w, &res, &mut ga_want, hidden, n);
        report.record(
            "gemv_add_f32 SG (n=2051)",
            expect_close("gemv_add_sg", &gpu.download(&ga_yb, n), &ga_want),
        );

        let norm_w = rng.positive(hidden, 1.0);
        let nwb = gpu.upload("check.s26.ng.nw", &norm_w);
        let ng_yb = gpu.empty("check.s26.ng.y", n);
        let ng_k = gpu.kernel_params("check.s26.ng", shaders::NORM_GEMV_F32_SG, "ro,ro,ro,rw");
        f_norm_gemv_f32(
            &ng_k, gpu, 1, &vec_xb, &nwb, &vec_wb, &ng_yb, n, hidden, EPS,
        );
        let mut ng_want = vec![0.0f32; n];
        crate::cpu_ops::rms_norm_gemv(&vec_x, &norm_w, &vec_w, None, &mut ng_want, hidden, n, EPS);
        report.record(
            "norm_gemv_f32 SG (n=2051)",
            expect_close("norm_gemv_sg", &gpu.download(&ng_yb, n), &ng_want),
        );

        let gate_w = rng.vec(inter * hidden);
        let up_w = rng.vec(inter * hidden);
        let gw = gpu.upload("check.s26.gu.g", &gate_w);
        let uw = gpu.upload("check.s26.gu.u", &up_w);
        let gu_yb = gpu.empty("check.s26.gu.y", 2 * inter);
        let gu_k = gpu.kernel_params(
            "check.s26.gu",
            shaders::NORM_GATEUP_F32_SG,
            "ro,ro,ro,ro,rw",
        );
        f_norm_gateup(
            &gu_k, gpu, 1, &vec_xb, &nwb, &gw, &uw, &gu_yb, inter, hidden, EPS,
        );
        let mut gu_want = vec![0.0f32; 2 * inter];
        crate::cpu_ops::rms_norm_gemv(
            &vec_x,
            &norm_w,
            &gate_w,
            None,
            &mut gu_want[..inter],
            hidden,
            inter,
            EPS,
        );
        crate::cpu_ops::rms_norm_gemv(
            &vec_x,
            &norm_w,
            &up_w,
            None,
            &mut gu_want[inter..],
            hidden,
            inter,
            EPS,
        );
        report.record(
            "norm_gateup_f32 SG",
            expect_close("norm_gateup_sg", &gpu.download(&gu_yb, 2 * inter), &gu_want),
        );

        let gate_up = rng.vec(2 * inter);
        let down_w = rng.vec(hidden * inter);
        let x1 = rng.vec(hidden);
        let gub = gpu.upload("check.s26.sd.gu", &gate_up);
        let dw = gpu.upload("check.s26.sd.w", &down_w);
        let x1b = gpu.upload("check.s26.sd.x1", &x1);
        let sd_yb = gpu.empty("check.s26.sd.y", hidden);
        let sd_k = gpu.kernel_params("check.s26.sd", shaders::SILU_DOWN_F32_SG, "ro,ro,ro,rw");
        f_silu_down(&sd_k, gpu, 1, &gub, &dw, &x1b, &sd_yb, inter, hidden);
        let mut sd_want = vec![0.0f32; hidden];
        crate::cpu_ops::silu_gemv(
            &gate_up[..inter],
            &gate_up[inter..],
            &down_w,
            &x1,
            &mut sd_want,
            inter,
            hidden,
        );
        report.record(
            "silu_down_f32 SG",
            expect_close("silu_down_sg", &gpu.download(&sd_yb, hidden), &sd_want),
        );

        // BF16 Warp32 variants. The CPU reference widens the packed weights.
        let (wbf_bytes, wbf_words) = pack_bf16(&vec_w);
        let wbf_b = gpu.upload_u32("check.s26.bw", &wbf_words);
        let bf: Vec<f32> = wbf_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let bv_yb = gpu.empty("check.s26.bv.y", n);
        let bv_k = gpu.kernel_params("check.s26.bv", shaders::GEMV_BF16_SG, "ro,ro,ro,rw");
        f_gemv(&bv_k, gpu, 1, &vec_xb, &wbf_b, &vec_bb, &bv_yb, n, hidden);
        let mut bv_want = vec![0.0f32; n];
        for (row, slot) in bv_want.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for c in 0..hidden {
                acc += vec_x[c] as f64 * bf[row * hidden + c] as f64;
            }
            *slot = acc as f32;
        }
        report.record(
            "gemv_bf16 SG (n=2051)",
            expect_close("gemv_bf16_sg", &gpu.download(&bv_yb, n), &bv_want),
        );

        let bng_yb = gpu.empty("check.s26.bng.y", n);
        let bng_k = gpu.kernel_params("check.s26.bng", shaders::NORM_GEMV_BF16_SG, "ro,ro,ro,rw");
        f_norm_gemv(
            &bng_k, gpu, 1, &vec_xb, &nwb, &wbf_b, &bng_yb, n, hidden, EPS,
        );
        let mut bng_want = vec![0.0f32; n];
        crate::cpu_ops::rms_norm_gemv(&vec_x, &norm_w, &bf, None, &mut bng_want, hidden, n, EPS);
        report.record(
            "norm_gemv_bf16 SG (n=2051)",
            expect_close("norm_gemv_bf16_sg", &gpu.download(&bng_yb, n), &bng_want),
        );

        let bag_yb = gpu.empty("check.s26.bag.y", n);
        let bag_k = gpu.kernel_params("check.s26.bag", shaders::GEMV_ADD_BF16_SG, "ro,ro,ro,rw");
        f_gemv_add(&bag_k, gpu, 1, &vec_xb, &wbf_b, &resb, &bag_yb, n, hidden);
        let mut bag_want = vec![0.0f32; n];
        crate::cpu_ops::gemv_add_bf16(&vec_x, &wbf_bytes, &res, &mut bag_want, hidden, n);
        report.record(
            "gemv_add_bf16 SG (n=2051)",
            expect_close("gemv_add_bf16_sg", &gpu.download(&bag_yb, n), &bag_want),
        );

        let (gb_bytes, gb_words) = pack_bf16(&gate_w);
        let (gu_bytes, gu_words) = pack_bf16(&up_w);
        let gb_b = gpu.upload_u32("check.s26.bgu.g", &gb_words);
        let gu_b = gpu.upload_u32("check.s26.bgu.u", &gu_words);
        let bgu_yb = gpu.empty("check.s26.bgu.y", 2 * inter);
        let bgu_k = gpu.kernel_params(
            "check.s26.bgu",
            shaders::NORM_GATEUP_BF16_SG,
            "ro,ro,ro,ro,rw",
        );
        f_norm_gateup(
            &bgu_k, gpu, 1, &vec_xb, &nwb, &gb_b, &gu_b, &bgu_yb, inter, hidden, EPS,
        );
        let gate_bf: Vec<f32> = gb_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let up_bf: Vec<f32> = gu_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect();
        let mut bgu_want = vec![0.0f32; 2 * inter];
        crate::cpu_ops::rms_norm_gemv(
            &vec_x,
            &norm_w,
            &gate_bf,
            None,
            &mut bgu_want[..inter],
            hidden,
            inter,
            EPS,
        );
        crate::cpu_ops::rms_norm_gemv(
            &vec_x,
            &norm_w,
            &up_bf,
            None,
            &mut bgu_want[inter..],
            hidden,
            inter,
            EPS,
        );
        report.record(
            "norm_gateup_bf16 SG",
            expect_close(
                "norm_gateup_bf16_sg",
                &gpu.download(&bgu_yb, 2 * inter),
                &bgu_want,
            ),
        );

        let (sdb_bytes, sdb_words) = pack_bf16(&down_w);
        let sdb_b = gpu.upload_u32("check.s26.bsd.w", &sdb_words);
        let bsd_yb = gpu.empty("check.s26.bsd.y", hidden);
        let bsd_k = gpu.kernel_params("check.s26.bsd", shaders::SILU_DOWN_BF16_SG, "ro,ro,ro,rw");
        f_silu_down(&bsd_k, gpu, 1, &gub, &sdb_b, &x1b, &bsd_yb, inter, hidden);
        let mut bsd_want = vec![0.0f32; hidden];
        crate::cpu_ops::silu_gemv_bf16(
            &gate_up[..inter],
            &gate_up[inter..],
            &sdb_bytes,
            &x1,
            &mut bsd_want,
            inter,
            hidden,
        );
        report.record(
            "silu_down_bf16 SG",
            expect_close(
                "silu_down_bf16_sg",
                &gpu.download(&bsd_yb, hidden),
                &bsd_want,
            ),
        );
    }

    // ---- 3C: native-F16 launchers are constructible on F16 adapters ------
    if f16_enabled(gpu) {
        let (m, n, k) = (64usize, 64usize, 64usize);
        let x = rng.vec(m * k);
        let w = rng.vec(n * k);
        let bits = f32_to_f16_checked(&w).expect("self-check weights fit f16");
        let xb = gpu.upload("check.f16.x", &x);
        let wb = gpu.upload_u16("check.f16.w", &bits);
        let bb = gpu.dummy_bias();
        let yb = gpu.empty("check.f16.y", m * n);
        linear_f16_w(gpu, &xb, &wb, Some(&bb), &yb, m, n, k);
        report.record("linear_f16_w dispatch", Ok("queued".to_string()));
        let x1 = rng.vec(k);
        let x1b = gpu.upload("check.f16.gemv.x", &x1);
        let y1b = gpu.empty("check.f16.gemv.y", n);
        gemv_f16_w(gpu, &x1b, &wb, None, &y1b, 1, n, k);
        report.record("gemv_f16_w dispatch", Ok("queued".to_string()));
        let (frames, heads, head_dim) = (8usize, 2usize, 64usize);
        let qdim = frames * heads * head_dim;
        let q = rng.vec(qdim);
        let qb = gpu.upload("check.f16.att.q", &q);
        let kb = gpu.upload_u16("check.f16.att.k", &bits[..qdim.min(bits.len())]);
        let vb = gpu.upload_u16("check.f16.att.v", &bits[..qdim.min(bits.len())]);
        let ob = gpu.empty("check.f16.att.out", qdim);
        flash_attention_f16(gpu, &qb, &kb, &vb, &ob, frames, heads, head_dim, 8, 0);
        report.record("flash_attention_f16 dispatch", Ok("queued".to_string()));
    }

    // ---- 3B.2: tiled online-softmax attention vs f64 CPU reference -------
    for (name, shader) in [
        ("FLASH_ATTENTION_F32", shaders::FLASH_ATTENTION_F32),
        ("FLASH_ATTENTION_SG_F32", shaders::FLASH_ATTENTION_SG_F32),
    ] {
        let scenarios = [
            (128usize, 2usize, 64usize, 0usize, 128u32), // causal, full window
            (300, 2, 64, 0, 250u32),                     // sliding window 250 at T=300
            (96, 8, 64, 2, 96u32),                       // compact GQA, full window
        ];
        for (frames, heads, head_dim, kv_heads, window) in scenarios {
            let q_dim = heads * head_dim;
            let kv_dim = if kv_heads == 0 {
                q_dim
            } else {
                kv_heads * head_dim
            };
            let q = rng.vec(frames * q_dim);
            let k = rng.vec(frames * kv_dim);
            let v = rng.vec(frames * kv_dim);
            let qb = gpu.upload("check.flash.q", &q);
            let kb = gpu.upload("check.flash.k", &k);
            let vb = gpu.upload("check.flash.v", &v);
            let outb = gpu.empty("check.flash.out", frames * q_dim);
            let params = gpu.params_u32(&[
                frames as u32,
                heads as u32,
                head_dim as u32,
                window,
                kv_heads as u32,
            ]);
            gpu.dispatch_params(
                name,
                shader,
                "main",
                &[(0, &qb), (1, &kb), (2, &vb), (3, &outb)],
                &params,
                ((frames * heads) as u32, 1, 1),
            );
            let got = gpu.download(&outb, frames * q_dim);
            let mut want = vec![0.0f64; frames * q_dim];
            let scale = 1.0 / (head_dim as f64).sqrt();
            let group = heads.checked_div(kv_heads).unwrap_or(1);
            for row in 0..frames {
                let window = window as usize;
                let start = select_start(row + 1, window);
                for head in 0..heads {
                    let kvh = if kv_heads == 0 { head } else { head / group };
                    let qo = (row * heads + head) * head_dim;
                    let qrow = &q[qo..qo + head_dim];
                    let mut scores = Vec::with_capacity(row + 1 - start);
                    for pos in start..=row {
                        let ko =
                            (pos * (if kv_heads == 0 { heads } else { kv_heads }) + kvh) * head_dim;
                        let dot: f64 = qrow
                            .iter()
                            .zip(&k[ko..ko + head_dim])
                            .map(|(a, b)| *a as f64 * *b as f64)
                            .sum();
                        scores.push(dot * scale);
                    }
                    let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f64 = exps.iter().sum();
                    for (j, weight) in exps.iter().enumerate() {
                        let pos = start + j;
                        let vo =
                            (pos * (if kv_heads == 0 { heads } else { kv_heads }) + kvh) * head_dim;
                        for (dim, out) in want[qo..qo + head_dim].iter_mut().enumerate() {
                            *out += weight / sum * v[vo + dim] as f64;
                        }
                    }
                }
            }
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (*a as f64 - *b).abs() / b.abs().max(1.0))
                .fold(0.0f64, f64::max);
            report.record(
                &format!("{name} (T={frames}, w={window}, kv={kv_heads})"),
                if err < 1e-4 {
                    Ok(format!("max rel err {err:.2e}"))
                } else {
                    Err(format!("max rel err {err:.2e} >= 1e-4"))
                },
            );
        }
    }

    // ---- S2.6: Kernel cache must rebind when the same key gets new buffers -
    {
        let src = gpu.upload("check.rebind.src", &[7.0f32, 9.0]);
        let first = gpu.empty("check.rebind.first", 2);
        let second = gpu.empty("check.rebind.second", 2);
        let k = gpu.kernel_params("check.rebind", shaders::COPY_F32, "ro,rw");
        let params = [2u32];
        k.run_params(gpu, 0x7777, &params, &[&src, &first], (1, 1, 1));
        k.run_params(gpu, 0x7777, &params, &[&src, &second], (1, 1, 1));
        let got_first = gpu.download(&first, 2);
        let got_second = gpu.download(&second, 2);
        report.record(
            "kernel cache rebind",
            if got_first == [7.0, 9.0] && got_second == [7.0, 9.0] {
                Ok("both output buffers written".to_string())
            } else {
                Err(format!("first {got_first:?}, second {got_second:?}"))
            },
        );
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
    if gpu.caps().has_subgroup {
        for topk in [1usize, 10, 50] {
            let vocab = crate::lm::AUDIO_VOCAB;
            let logits = rng.vec(vocab);
            let noise = rng.exp1(vocab);
            let lb = gpu.upload("check.topk.sg.logits", &logits);
            let nb = gpu.upload("check.topk.sg.noise", &noise);
            let outb = gpu.upload_u32("check.topk.sg.out", &[u32::MAX; 1]);
            for allow_eos in [true, false] {
                sample_topk_offset_shader(
                    gpu,
                    &lb,
                    &nb,
                    &outb,
                    vocab,
                    topk,
                    0.9,
                    allow_eos,
                    0,
                    0,
                    Some(shaders::SAMPLE_TOPK_F32_SG),
                );
                let got = gpu.download_u32(&outb, 1)[0];
                let result =
                    match crate::lm::sample::sample_topk(&logits, 0.9, topk, allow_eos, &noise) {
                        Ok(want) if want == got => Ok(String::new()),
                        Ok(want) => Err(format!("SG GPU picked {got}, CPU picked {want}")),
                        Err(err) => Err(format!("cpu sampler: {err}")),
                    };
                report.record(
                    &format!("sample_topk SG (k={topk}, eos={allow_eos})"),
                    result,
                );
            }
        }
        // Equal logits and equal noise: the lowest index must win the argmax.
        let vocab = crate::lm::AUDIO_VOCAB;
        let logits = vec![1.0f32; vocab];
        let noise = vec![1.0f32; vocab];
        let lb = gpu.upload("check.topk.tie.logits", &logits);
        let nb = gpu.upload("check.topk.tie.noise", &noise);
        let outb = gpu.upload_u32("check.topk.tie.out", &[u32::MAX; 1]);
        sample_topk_offset_shader(
            gpu,
            &lb,
            &nb,
            &outb,
            vocab,
            50,
            1.0,
            true,
            0,
            0,
            Some(shaders::SAMPLE_TOPK_F32_SG),
        );
        let got = gpu.download_u32(&outb, 1)[0];
        report.record(
            "sample_topk SG tie-break",
            if got == 0 {
                Ok(String::new())
            } else {
                Err(format!("lowest index: expected 0, got {got}"))
            },
        );
    }

    report
}
