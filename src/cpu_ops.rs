//! Hand-written f32 kernels: the CPU twin of the WGSL pipeline.
//!
//! Plain loops with rayon over the independent axis. No NN framework, no BLAS:
//! the shapes here are small enough that a cache-friendly loop beats the call
//! overhead, and keeping the code explicit makes GPU/CPU parity checkable.

use rayon::prelude::*;

/// Below this many elements a rayon fork costs more than the loop it parallelises
/// (measured: a fork is ~10-20 us, a 2k-element elementwise pass is ~2 us). The
/// LM's per-frame ops sit far below this line, which is why a frame of ~1160 ops
/// spent most of its time on fork-join rather than arithmetic.
const PAR_MIN: usize = 8192;

#[inline]
fn wide_enough(n: usize) -> bool {
    n >= PAR_MIN
}

/// Four independent dot products against one `x`, for targets without AVX2.
///
/// Floating point is not reassociated here (and must not be): each output keeps
/// the plain ascending-`k`, multiply-then-add chain, so the results are
/// bit-identical to the per-output `.sum()` the callers used before. What the
/// blocking buys is *interleaving*: one chain is a serial dependency on the add
/// latency, four chains give the FPU four independent accumulators and let one
/// `x` load feed all of them. Written for `[n, k]` weights, starting at output
/// `first`, for `count` outputs.
#[inline]
fn dots_plain(x: &[f32], w: &[f32], k: usize, first: usize, count: usize, out: &mut [f32]) {
    debug_assert_eq!(count, out.len());
    let mut o = 0;
    while o + 4 <= count {
        let b = first + o;
        let w0 = &w[b * k..(b + 1) * k];
        let w1 = &w[(b + 1) * k..(b + 2) * k];
        let w2 = &w[(b + 2) * k..(b + 3) * k];
        let w3 = &w[(b + 3) * k..(b + 4) * k];
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..k {
            let v = x[i];
            a0 += v * w0[i];
            a1 += v * w1[i];
            a2 += v * w2[i];
            a3 += v * w3[i];
        }
        out[o] = a0;
        out[o + 1] = a1;
        out[o + 2] = a2;
        out[o + 3] = a3;
        o += 4;
    }
    while o < count {
        let b = first + o;
        let row = &w[b * k..(b + 1) * k];
        let mut acc = 0.0f32;
        for i in 0..k {
            acc += x[i] * row[i];
        }
        out[o] = acc;
        o += 1;
    }
}

/// `y[m,n] = sum_k x[m,k] * w[n,k] + bias[n]`, weight rows are `[out, in]`.
pub fn linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    (m, n, k): (usize, usize, usize),
) {
    // `ops` validates shapes; the assertion documents the contract.
    debug_assert_eq!((x.len(), w.len(), y.len()), (m * k, n * k, m * n));
    // Decode is m = 1: parallelising over rows would leave one thread doing all
    // the work, so spread that case across the output columns instead. This is the
    // difference between ~0.6 and ~10 GFLOP/s for the per-frame GEMMs.
    if m == 1 {
        let xr = &x[..k];
        if avx2_available() {
            let body = |(c, slot): (usize, &mut f32)| {
                let wr = &w[c * k..(c + 1) * k];
                // SAFETY: guarded by `avx2_available()`.
                let dot = unsafe { dot_avx2(xr, wr, k) };
                *slot = dot + bias.map(|b| b[c]).unwrap_or(0.0);
            };
            y.par_iter_mut().enumerate().with_min_len(16).for_each(body);
        } else {
            // No AVX2: the old path was one serial `.sum()` chain per output,
            // which is add-latency bound. Four outputs per task interleave four
            // chains without touching the order (`dots_plain`).
            y.par_chunks_mut(4).enumerate().for_each(|(chunk, out)| {
                let first = chunk * 4;
                dots_plain(xr, w, k, first, out.len(), out);
                if let Some(b) = bias {
                    for (j, slot) in out.iter_mut().enumerate() {
                        *slot += b[first + j];
                    }
                }
            });
        }
        return;
    }
    let row = |r: usize, out: &mut [f32]| {
        let xr = &x[r * k..(r + 1) * k];
        // AVX2 dots per output column: the scalar inner loop ran the codec's
        // pre_transformer GEMMs at ~70 GFLOP/s. Weights (<= 12 MB at these
        // shapes) re-read from L3 per row, which L3 bandwidth absorbs.
        if avx2_available() {
            for (c, slot) in out.iter_mut().enumerate() {
                let wr = &w[c * k..(c + 1) * k];
                // SAFETY: guarded by `avx2_available()`.
                let dot = unsafe { dot_avx2(xr, wr, k) };
                *slot = dot + bias.map(|b| b[c]).unwrap_or(0.0);
            }
        } else {
            dots_plain(xr, w, k, 0, out.len(), out);
            if let Some(b) = bias {
                for (c, slot) in out.iter_mut().enumerate() {
                    *slot += b[c];
                }
            }
        }
    };
    y.par_chunks_mut(n)
        .enumerate()
        .for_each(|(r, out)| row(r, out));
}

/// Causal conv1d, `[channels, time]`, `y = conv(x) + bias`.
///
/// Cache-blocked: one time block of the input window is staged once and reused by
/// every output channel, and the inner loop walks the staged window contiguously
/// with the weight in a register. The naive per-output form re-read the same
/// window `cout` times and was the whole codec's bottleneck.
#[allow(clippy::too_many_arguments)]
pub fn conv1d(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    y: &mut [f32],
    (cin, cout, ks, dilation, stride, pad, t_in, t_out): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
) {
    // A/B'd via seanet_probe variant 1 at the block-4 shape (same-process):
    // 128 -> 107 ms, 512 -> 60 ms (406 GFLOP/s): staging forks amortise while
    // the staged window (96 ch x 518 x 4 B = 200 KB) stays under L2.
    let bt: usize = 512;
    let span = (ks - 1) * dilation + 1;
    for t0 in (0..t_out).step_by(bt) {
        let tn = bt.min(t_out - t0);
        let start = t0 as isize * stride as isize - pad as isize;
        let len = (tn - 1) * stride + span;
        // Window for this block, zero-padded outside the input.
        let mut window = vec![0.0f32; cin * len];
        window
            .par_chunks_mut(len)
            .enumerate()
            .take(cin)
            .for_each(|(ci, row)| {
                for (j, slot) in row.iter_mut().enumerate() {
                    let src = start + j as isize;
                    if src >= 0 && (src as usize) < t_in {
                        *slot = x[ci * t_in + src as usize];
                    }
                }
            });

        let window = &window;
        // Stride-1 convolutions (every SEANet residual/pointwise tap) are vectorised
        // over time: the staged window is contiguous, so the inner loop becomes a
        // straight FMA chain. Strided convs keep the scalar path.
        let vectorised = stride == 1 && avx2_available();
        // Four output channels per pass: one window load then feeds four FMAs, which
        // is what lifts this out of the "re-read the window for every co" regime
        // (~60 GFLOP/s in situ versus 212 standalone).
        const CO: usize = 4;
        if vectorised && cout % CO == 0 {
            y.par_chunks_mut(t_out * CO)
                .enumerate()
                .for_each(|(block, out_block)| {
                    let co0 = block * CO;
                    let mut acc = vec![0.0f32; CO * tn];
                    for ci in 0..cin {
                        let base = ci * len;
                        let rows: [&[f32]; CO] = std::array::from_fn(|r| {
                            let start = (co0 + r) * cin * ks + ci * ks;
                            &w[start..start + ks]
                        });
                        // SAFETY: guarded by `avx2_available()`.
                        unsafe {
                            conv_block4_avx2(
                                &window[base..base + len],
                                &rows,
                                &mut acc,
                                tn,
                                ks,
                                dilation,
                            )
                        };
                    }
                    for r in 0..CO {
                        let lane = &acc[r * tn..(r + 1) * tn];
                        let dst = &mut out_block[r * t_out + t0..r * t_out + t0 + tn];
                        for (slot, value) in dst.iter_mut().zip(lane) {
                            *slot = value + bias[co0 + r];
                        }
                    }
                });
            continue;
        }
        y.par_chunks_mut(t_out)
            .enumerate()
            .take(cout)
            .for_each(|(co, out)| {
                let mut acc = vec![0.0f32; tn];
                for ci in 0..cin {
                    let base = ci * len;
                    let wrow = &w[(co * cin + ci) * ks..(co * cin + ci) * ks + ks];
                    if vectorised {
                        // SAFETY: guarded by `avx2_available()` above.
                        unsafe {
                            conv_block_avx2(
                                &window[base..base + len],
                                wrow,
                                &mut acc,
                                tn,
                                ks,
                                dilation,
                            )
                        };
                    } else {
                        // Slice-paired loop: equal-length `zip` is what lets the compiler
                        // vectorise on every target (x86 baseline SSE2, ARM NEON), not
                        // just where the hand-written AVX2 path is available.
                        // Two taps per pass over the accumulator, each `acc[t]`
                        // still seeing tap k then k+1 with a separate multiply
                        // and add (the same sequence, fewer passes; measured -
                        // 20% on the codec's conv layers).
                        let mut k = 0;
                        while k + 2 <= ks {
                            let (w0, w1) = (wrow[k], wrow[k + 1]);
                            let off0 = base + k * dilation;
                            let off1 = base + (k + 1) * dilation;
                            if stride == 1 {
                                let s0 = &window[off0..off0 + tn];
                                let s1 = &window[off1..off1 + tn];
                                for (t, slot) in acc.iter_mut().enumerate() {
                                    *slot += s0[t] * w0;
                                    *slot += s1[t] * w1;
                                }
                            } else {
                                let s0 = &window[off0..off0 + (tn - 1) * stride + 1];
                                let s1 = &window[off1..off1 + (tn - 1) * stride + 1];
                                for (t, slot) in acc.iter_mut().enumerate() {
                                    *slot += s0[t * stride] * w0;
                                    *slot += s1[t * stride] * w1;
                                }
                            }
                            k += 2;
                        }
                        while k < ks {
                            let wv = wrow[k];
                            let off = base + k * dilation;
                            if stride == 1 {
                                let src = &window[off..off + tn];
                                for (slot, value) in acc.iter_mut().zip(src) {
                                    *slot += value * wv;
                                }
                            } else {
                                // Last tapped sample is (tn-1)*stride + off, not tn*stride.
                                let src = &window[off..off + (tn - 1) * stride + 1];
                                for (slot, value) in acc.iter_mut().zip(src.chunks(stride)) {
                                    *slot += value[0] * wv;
                                }
                            }
                            k += 1;
                        }
                    }
                }
                for (j, slot) in acc.iter().enumerate() {
                    out[t0 + j] = slot + bias[co];
                }
            });
    }
}

/// SnakeBeta out of place: `y = x + sin(exp(a) x)^2 / (exp(b) + 1e-9)`.
///
/// Fused into one pass: the previous version copied the tensor and then ran the
/// activation over it, which on the last SEANet block is a redundant 41 MB copy.
pub fn snake_beta_into(
    x: &[f32],
    y: &mut [f32],
    alpha: &[f32],
    beta: &[f32],
    channels: usize,
    time: usize,
) {
    if beta.len() < channels || alpha.len() < channels {
        return;
    }
    y.par_chunks_mut(time)
        .zip(x.par_chunks(time))
        .enumerate()
        .take(channels)
        .with_min_len(1)
        .for_each(|(c, (out, src))| {
            let a = alpha[c].exp();
            let b = beta[c].exp() + 1e-9;
            for (slot, v) in out.iter_mut().zip(src) {
                let s = (*v * a).sin();
                *slot = v + s * s / b;
            }
        });
}

/// SnakeBeta in place (kept for callers that already own a copy).
pub fn snake_beta(x: &mut [f32], alpha: &[f32], beta: &[f32], channels: usize, time: usize) {
    if beta.len() < channels || alpha.len() < channels {
        return;
    }
    x.par_chunks_mut(time)
        .enumerate()
        .take(channels)
        .for_each(|(c, row)| {
            let a = alpha[c].exp();
            let b = beta[c].exp() + 1e-9;
            for v in row.iter_mut() {
                let s = (*v * a).sin();
                *v += s * s / b;
            }
        });
}

/// `y = a + b`.
pub fn add(a: &[f32], b: &[f32], y: &mut [f32]) {
    if wide_enough(y.len()) {
        y.par_iter_mut()
            .zip(a.par_iter().zip(b.par_iter()))
            .with_min_len(16)
            .for_each(|(o, (x, z))| *o = x + z);
    } else {
        for ((o, x), z) in y.iter_mut().zip(a).zip(b) {
            *o = x + z;
        }
    }
}

/// `y += x` (residual connections in the codec).
pub fn residual(y: &mut [f32], x: &[f32]) {
    if wide_enough(y.len()) {
        y.par_iter_mut()
            .zip(x.par_iter())
            .with_min_len(16)
            .for_each(|(o, v)| *o += v);
    } else {
        for (o, v) in y.iter_mut().zip(x) {
            *o += v;
        }
    }
}

/// RVQ dequantise-and-sum: `out[d,t] = sum_k table[k][code[t,k]][d] / clamp(usage, eps)`.
///
/// Tables are addressed *relative to the group* (`cb - k_start`), because
/// `rvq_rest` ships one table per codebook and we stack only its own fifteen.
#[allow(clippy::too_many_arguments)]
pub fn gather_sum(
    codes: &[u32],
    tables: &[f32],
    usage: &[f32],
    out: &mut [f32],
    (dim, frames, k_start, k_count, codebook_size, num_codebooks): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
) {
    // Output is `[dim, frames]`, so the linear index is `d * frames + t`.
    out.par_iter_mut().enumerate().for_each(|(idx, slot_out)| {
        let d = idx / frames;
        let t = idx % frames;
        let mut acc = 0.0f32;
        for k in 0..k_count {
            let cb = k_start + k;
            let code = codes[t * num_codebooks + cb] as usize;
            let slot = k * codebook_size + code;
            acc += tables[slot * dim + d] / usage[slot].max(1e-5);
        }
        *slot_out = acc;
    });
}

/// `[rows, cols] -> [cols, rows]`.
pub fn transpose(x: &[f32], y: &mut [f32], rows: usize, cols: usize) {
    y.par_chunks_mut(rows).enumerate().for_each(|(c, out)| {
        for (r, slot) in out.iter_mut().enumerate() {
            *slot = x[r * cols + c];
        }
    });
}

/// Row-wise RMSNorm.
pub fn rms_norm(x: &[f32], w: &[f32], y: &mut [f32], rows: usize, cols: usize, eps: f32) {
    let body = |(r, out): (usize, &mut [f32])| {
        let row = &x[r * cols..(r + 1) * cols];
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for c in 0..cols {
            out[c] = row[c] * inv * w[c];
        }
    };
    // One row (the LM's decode case) has nothing to parallelise.
    if wide_enough(rows * cols) {
        y.par_chunks_mut(cols).enumerate().for_each(body);
    } else {
        y.chunks_mut(cols).enumerate().for_each(body);
    }
}

/// Row-wise LayerNorm with affine parameters.
pub fn layer_norm(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    y: &mut [f32],
    rows: usize,
    cols: usize,
    eps: f32,
) {
    let body = |(r, out): (usize, &mut [f32])| {
        let row = &x[r * cols..(r + 1) * cols];
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..cols {
            out[c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    };
    if wide_enough(rows * cols) {
        y.par_chunks_mut(cols).enumerate().for_each(body);
    } else {
        y.chunks_mut(cols).enumerate().for_each(body);
    }
}

/// `y = silu(gate) * up`.
pub fn silu_mul(gate: &[f32], up: &[f32], y: &mut [f32]) {
    let body = |(o, (g, u)): (&mut f32, (&f32, &f32))| *o = (g / (1.0 + (-g).exp())) * u;
    if wide_enough(y.len()) {
        y.par_iter_mut()
            .zip(gate.par_iter().zip(up.par_iter()))
            .with_min_len(16)
            .for_each(body);
    } else {
        y.iter_mut().zip(gate.iter().zip(up)).for_each(body);
    }
}

/// In-place per-channel scale on `[rows, cols]`.
pub fn scale_cols(x: &mut [f32], scale: &[f32], cols: usize) {
    let body = |row: &mut [f32]| {
        for (c, v) in row.iter_mut().enumerate() {
            *v *= scale[c];
        }
    };
    if wide_enough(x.len()) {
        x.par_chunks_mut(cols).with_min_len(1).for_each(body);
    } else {
        x.chunks_mut(cols).for_each(body);
    }
}

/// `y = a + scale[c] * b`.
pub fn add_scaled(a: &[f32], b: &[f32], scale: &[f32], y: &mut [f32], cols: usize) {
    let body = |(r, out): (usize, &mut [f32])| {
        let a = &a[r * cols..(r + 1) * cols];
        let b = &b[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c] = a[c] + scale[c] * b[c];
        }
    };
    if wide_enough(y.len()) {
        y.par_chunks_mut(cols).enumerate().for_each(body);
    } else {
        y.chunks_mut(cols).enumerate().for_each(body);
    }
}

/// Rotary position embedding, rotate-half form.
pub fn rope(x: &mut [f32], frames: usize, heads: usize, head_dim: usize, theta: f32) {
    assert_eq!(x.len(), frames * heads * head_dim, "rope input");
    let half = head_dim / 2;
    let stride = heads * head_dim;
    let body = |(t, row): (usize, &mut [f32])| {
        for h in 0..heads {
            let base = h * head_dim;
            for j in 0..half {
                let freq = theta.powf(-2.0 * j as f32 / head_dim as f32);
                let angle = t as f32 * freq;
                let (s, c) = angle.sin_cos();
                let a = row[base + j];
                let b = row[base + j + half];
                row[base + j] = a * c - b * s;
                row[base + j + half] = b * c + a * s;
            }
        }
    };
    if wide_enough(x.len()) {
        x.par_chunks_mut(stride)
            .enumerate()
            .take(frames)
            .for_each(body);
    } else {
        x.chunks_mut(stride).enumerate().take(frames).for_each(body);
    }
}

/// Causal sliding-window attention over `[T, heads*head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    frames: usize,
    heads: usize,
    head_dim: usize,
    window: usize,
) {
    let stride = heads * head_dim;
    assert_eq!(q.len(), frames * stride, "attention q");
    assert_eq!(k.len() % stride, 0, "attention k rows");
    assert_eq!(v.len(), k.len(), "attention v rows");
    assert_eq!(out.len(), frames * stride, "attention output");
    let scale = 1.0 / (head_dim as f32).sqrt();
    out.par_chunks_mut(stride)
        .enumerate()
        .take(frames)
        .for_each(|(t, row)| {
            let start = (t + 1).saturating_sub(window);
            let span = t + 1 - start;
            let mut scores = vec![0.0f32; span];
            for (h, head) in (0..heads).enumerate() {
                let qo = head * head_dim;
                let mut maxs = f32::NEG_INFINITY;
                for (j, kpos) in (start..=t).enumerate() {
                    let ko = kpos * stride + qo;
                    let mut acc = 0.0f32;
                    for i in 0..head_dim {
                        acc += q[t * stride + qo + i] * k[ko + i];
                    }
                    scores[j] = acc * scale;
                    maxs = maxs.max(scores[j]);
                }
                let sum: f32 = scores
                    .iter_mut()
                    .map(|s| {
                        *s = (*s - maxs).exp();
                        *s
                    })
                    .sum();
                let inv = 1.0 / sum;
                for i in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (j, kpos) in (start..=t).enumerate() {
                        acc += scores[j] * inv * v[kpos * stride + qo + i];
                    }
                    row[h * head_dim + i] = acc;
                }
            }
        });
}

/// Depthwise causal conv1d (`groups == channels`).
pub fn conv1d_depthwise(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    y: &mut [f32],
    channels: usize,
    ks: usize,
    pad: usize,
    t_in: usize,
    t_out: usize,
) {
    y.par_chunks_mut(t_out)
        .enumerate()
        .take(channels)
        .for_each(|(c, out)| {
            for (t, slot) in out.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for k in 0..ks {
                    let src = t as isize + k as isize - pad as isize;
                    if src >= 0 && (src as usize) < t_in {
                        acc += x[c * t_in + src as usize] * w[c * ks + k];
                    }
                }
                *slot = acc + b[c];
            }
        });
}

/// Transposed conv1d with `[in, out, kernel]` weights, output length `t_in * stride`.
///
/// Phase decomposition: output `q*S + r` receives the taps `k = r, r+S, r+2S, ...`,
/// i.e. `x[ci, q - m] * w[ci, co, r + m*S]` for tap index `m`. That is two taps when
/// `kernel == 2 * stride` (every SEANet upsampler) and one when `kernel == stride`
/// (the latent upsamplers). The naive gather read `taps x cin` strided values per
/// output; this walks time contiguously instead.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    y: &mut [f32],
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    t_in: usize,
) {
    debug_assert!(
        ks >= stride && ks <= 2 * stride,
        "unexpected kernel/stride {ks}/{stride}"
    );
    let taps = ks.div_ceil(stride);
    let t_out = t_in * stride;
    const BLOCK: usize = 512;
    const CO: usize = 4;

    // `out_block` always starts at row `co0`, so the body indexes rows relative.
    let body = |co0: usize, rows: usize, out_block: &mut [f32]| {
        // One accumulator plane per (channel, phase).
        let mut acc = vec![0.0f32; CO * stride * BLOCK];
        for q0 in (0..t_in).step_by(BLOCK) {
            let len = BLOCK.min(t_in - q0);
            for slot in acc.iter_mut() {
                *slot = 0.0;
            }
            for ci in 0..cin {
                let xrow = &x[ci * t_in..(ci + 1) * t_in];
                for tap in 0..taps {
                    for r in 0..stride {
                        let k = r + tap * stride;
                        if k >= ks {
                            continue;
                        }
                        // Four output channels share one x read: the previous version
                        // re-read x for every co and streamed ~1 GB per block.
                        for c in 0..rows {
                            // ConvTranspose1d stores [cin, cout, ks].
                            let wv = w[(ci * cout + co0 + c) * ks + k];
                            let off = (c * stride + r) * BLOCK;
                            let lane = &mut acc[off..off + len];
                            for (q, slot) in lane.iter_mut().enumerate() {
                                let index = q0 + q;
                                if index >= tap {
                                    *slot += xrow[index - tap] * wv;
                                }
                            }
                        }
                    }
                }
            }
            for r in 0..stride {
                for c in 0..rows {
                    let off = (c * stride + r) * BLOCK;
                    let lane = &acc[off..off + len];
                    for (q, value) in lane.iter().enumerate() {
                        out_block[c * t_out + (q0 + q) * stride + r] = value + b[co0 + c];
                    }
                }
            }
        }
    };
    if cout.is_multiple_of(CO) {
        y.par_chunks_mut(t_out * CO)
            .enumerate()
            .for_each(|(block, out)| body(block * CO, CO, out));
    } else {
        y.par_chunks_mut(t_out * CO)
            .enumerate()
            .for_each(|(block, out)| {
                let co0 = block * CO;
                body(co0, (cout - co0).min(CO), out);
            });
    }
}

/// ConvTranspose1d with `ks == 2*stride` (every codec upsampling block) computed
/// as `stride` kernel-2 causal convolutions sharing the input, then an interleave.
///
/// Output sample `t = m*stride + q` only reads input samples `m` and `m-1` with
/// kernel taps `q` and `q+stride`, so phase `q` is a contiguous stride-1 conv over
/// the whole input. Loop order follows the memory hierarchy: shapes whose weights
/// exceed L3 run channel-outer reading the original `[cin, cout, ks]` layout
/// directly (one 64 B line per (ci, co) serves every phase — no repack pass);
/// the rest go through the tuned `conv1d` kernels (~280 GFLOP/s). Both cost one
/// full-size intermediate plus an interleave pass, and both replace the
/// hand-rolled scatter loop (~80 GFLOP/s). The intermediate is row-major in
/// `[co, q]`: row `co*stride + q`.
pub fn conv_transpose1d_phased(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    y: &mut [f32],
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    t_in: usize,
) {
    debug_assert_eq!(
        ks,
        2 * stride,
        "phased form needs ks == 2*stride, got {ks}/{stride}"
    );
    let t_out = t_in * stride;
    let rows_total = cout * stride;
    let mut tmp = vec![0.0f32; rows_total * t_in];

    if rows_total * cin * 2 * 4 > 24 << 20 {
        conv_transpose_phased_co_outer(x, w, b, &mut tmp, cin, cout, ks, stride, t_in);
    } else {
        // Repack into conv1d rows: row `co*stride + q` = [x[m-1] | x[m]] taps =
        // [W[ci,co,q+stride] | W[ci,co,q]].
        let mut w2 = vec![0.0f32; rows_total * cin * 2];
        for co in 0..cout {
            for q in 0..stride {
                let dst = (co * stride + q) * cin * 2;
                for ci in 0..cin {
                    let src = (ci * cout + co) * ks;
                    w2[dst + ci * 2] = w[src + q + stride];
                    w2[dst + ci * 2 + 1] = w[src + q];
                }
            }
        }
        let b2: Vec<f32> = (0..rows_total).map(|row| b[row / stride]).collect();
        conv1d(
            x,
            &w2,
            &b2,
            &mut tmp,
            (cin, rows_total, 2, 1, 1, 1, t_in, t_in),
        );
    }

    // `y[co, m*stride + q] = tmp[(co*stride + q)*t_in + m]`. A small staging tile
    // keeps both sides' streams contiguous instead of striding `t_in` floats
    // between successive elements.
    if stride == 1 {
        y.copy_from_slice(&tmp);
        return;
    }
    const TILE: usize = 64;
    y.par_chunks_mut(t_out).enumerate().for_each(|(co, row)| {
        let mut stage = vec![0.0f32; stride * TILE];
        for m0 in (0..t_in).step_by(TILE) {
            let len = TILE.min(t_in - m0);
            for q in 0..stride {
                let src = &tmp[(co * stride + q) * t_in + m0..][..len];
                stage[q * TILE..q * TILE + len].copy_from_slice(src);
            }
            for m in 0..len {
                for q in 0..stride {
                    row[(m0 + m) * stride + q] = stage[q * TILE + m];
                }
            }
        }
    });
}

/// Channel-outer phase convolution for shapes whose weights exceed L3
/// ([`conv_transpose1d_phased`] dispatches here).
///
/// One task per `CO` output channels; each walks the whole time span, so its
/// weight slab (CO x ks x 4 B per ci) stays resident while `x` is shared through
/// L3 — the weights stream exactly once, unlike a time-outer walk that re-reads
/// them once per time block. Reads the original `[cin, cout, ks]` layout: the
/// line holding (ci, co) carries every phase's taps, so there is no repack.
/// `tmp` rows are `[co, q]` = `co*stride + q`.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose_phased_co_outer(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    tmp: &mut [f32],
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    t_in: usize,
) {
    const CO: usize = 4;
    // One chunk = CO output channels x all their phase rows.
    tmp.par_chunks_mut(t_in * CO * stride)
        .enumerate()
        .for_each(|(block, out_chunk)| {
            let co0 = block * CO;
            let cos = CO.min(cout - co0);
            // Bias first, then accumulate the two-tap conv over every input channel.
            for r in 0..cos {
                let bv = b[co0 + r];
                for q in 0..stride {
                    let acc = &mut out_chunk[(r * stride + q) * t_in..(r * stride + q + 1) * t_in];
                    acc.iter_mut().for_each(|slot| *slot = bv);
                }
            }
            for ci in 0..cin {
                let xr = &x[ci * t_in..(ci + 1) * t_in];
                for r in 0..cos {
                    // One 64 B line holds all `ks` taps for (ci, co): reused by every
                    // phase of this output channel.
                    let line = &w[(ci * cout + co0 + r) * ks..][..ks];
                    for q in 0..stride {
                        let w0 = line[q + stride]; // multiplies x[m-1]
                        let w1 = line[q]; // multiplies x[m]
                        let acc =
                            &mut out_chunk[(r * stride + q) * t_in..(r * stride + q + 1) * t_in];
                        // y[m] = x[m-1]*w0 + x[m]*w1; equal-length zips vectorise on
                        // any target ISA (same trick as conv1d's fallback).
                        acc[0] += xr[0] * w1;
                        if t_in > 1 {
                            let prev = &xr[..t_in - 1];
                            let cur = &xr[1..];
                            for (a, (p, c)) in acc[1..].iter_mut().zip(prev.iter().zip(cur)) {
                                *a += p * w0 + c * w1;
                            }
                        }
                    }
                }
            }
        });
}

/// Exact GELU: `0.5 x (1 + erf(x / sqrt 2))`.
pub fn gelu(x: &mut [f32]) {
    x.par_iter_mut().with_min_len(16).for_each(|v| {
        *v = 0.5 * *v * (1.0 + erf(*v * std::f32::consts::FRAC_1_SQRT_2));
    });
}

/// Abramowitz & Stegun 7.1.26, max error ~1.5e-7 (matches the WGSL version).
fn erf(v: f32) -> f32 {
    let sign = if v >= 0.0 { 1.0 } else { -1.0 };
    let ax = v.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// Copy `src.len() / cols` rows of `src` into `dst` at row `offset`.
pub fn write_rows(dst: &mut [f32], src: &[f32], cols: usize, offset: usize) {
    assert!(cols > 0, "write_rows: cols must be positive");
    assert_eq!(src.len() % cols, 0, "write_rows: source is not row-aligned");
    let rows = src.len() / cols;
    assert!(
        (offset + rows) * cols <= dst.len(),
        "write_rows: {rows} rows at {offset} overflow a {}-row destination",
        dst.len() / cols
    );
    let start = offset * cols;
    dst[start..start + src.len()].copy_from_slice(src);
}

/// Single-query attention over a compact GQA KV cache of `len` rows: query head
/// `h` reads KV head `h / (heads / kv_heads)`. K/V are laid out as `[len,
/// kv_heads * head_dim]`; scores accumulate over `i` in ascending order and
/// values over `j`, matching expand-then-attend bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn attention_decode_gqa(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    len: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) {
    assert_eq!(q.len(), heads * head_dim, "attention_decode_gqa q");
    assert_eq!(out.len(), heads * head_dim, "attention_decode_gqa output");
    let kv_cols = kv_heads * head_dim;
    assert_eq!(k.len() % kv_cols, 0, "attention_decode_gqa k rows");
    assert_eq!(v.len(), k.len(), "attention_decode_gqa v rows");
    assert!(
        len * kv_cols <= k.len(),
        "attention_decode_gqa needs {len} cache rows, got {}",
        k.len() / kv_cols
    );
    assert!(
        kv_heads > 0 && heads >= kv_heads && heads.is_multiple_of(kv_heads),
        "attention_decode_gqa heads {heads} / kv_heads {kv_heads}"
    );

    let rep = heads / kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    out.par_chunks_mut(head_dim)
        .enumerate()
        .take(heads)
        .for_each(|(head, dst)| {
            let qo = head * head_dim;
            let ko = (head / rep) * head_dim;
            let mut scores = vec![0.0f32; len];
            let mut maxs = f32::NEG_INFINITY;
            for (j, score) in scores.iter_mut().enumerate() {
                let base = j * kv_cols + ko;
                let mut acc = 0.0f32;
                for i in 0..head_dim {
                    acc += q[qo + i] * k[base + i];
                }
                *score = acc * scale;
                maxs = maxs.max(*score);
            }
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - maxs).exp();
                sum += *score;
            }
            let inv = 1.0 / sum;
            for i in 0..head_dim {
                let mut acc = 0.0f32;
                for (j, score) in scores.iter().enumerate() {
                    acc += score * v[j * kv_cols + ko + i];
                }
                dst[i] = acc * inv;
            }
        });
}

/// Single-query attention over a KV cache of `len` rows.
pub fn attention_decode(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    len: usize,
    heads: usize,
    head_dim: usize,
) {
    assert_eq!(q.len(), heads * head_dim, "attention_decode q");
    assert_eq!(out.len(), heads * head_dim, "attention_decode output");
    let stride = heads * head_dim;
    assert_eq!(k.len() % stride, 0, "attention_decode k rows");
    assert_eq!(v.len(), k.len(), "attention_decode v rows");
    assert!(
        len * stride <= k.len(),
        "attention_decode needs {len} cache rows, got {}",
        k.len() / stride
    );
    let scale = 1.0 / (head_dim as f32).sqrt();
    out.par_chunks_mut(head_dim)
        .enumerate()
        .take(heads)
        .for_each(|(head, dst)| {
            let qo = head * head_dim;
            let mut scores = vec![0.0f32; len];
            let mut maxs = f32::NEG_INFINITY;
            for (j, score) in scores.iter_mut().enumerate() {
                let ko = j * stride + qo;
                let mut acc = 0.0f32;
                for i in 0..head_dim {
                    acc += q[qo + i] * k[ko + i];
                }
                *score = acc * scale;
                maxs = maxs.max(*score);
            }
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - maxs).exp();
                sum += *score;
            }
            let inv = 1.0 / sum;
            for i in 0..head_dim {
                let mut acc = 0.0f32;
                for (j, score) in scores.iter().enumerate() {
                    acc += score * v[j * stride + qo + i];
                }
                dst[i] = acc * inv;
            }
        });
}

/// Fused decode-step attention block: RMS-norm -> q/k/v projection -> rope ->
/// KV-cache append -> attention, one parallel region over query heads.
///
/// The production chain paid four rayon barriers per layer for work totalling
/// ~1.5 MMAC; this collapses the first three stages into one fork (one per head
/// instead of per GEMV). The heads sharing a KV head re-project its 128 k/v rows
/// (0.26 MMAC duplicated — far cheaper than a barrier). Cache layout, rope and
/// score accumulation order are identical to [`rms_norm_gemv_bf16`] +
/// [`rope_tabled`] + [`repeat_kv`] + [`write_rows`] + [`attention_decode`], so
/// results are bit-identical.
#[allow(clippy::too_many_arguments)]
pub fn qkv_attend_bf16(
    x: &[f32],
    norm_w: &[f32],
    qkv_w: &[u8],
    cache_k: &mut [f32],
    cache_v: &mut [f32],
    attended: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    position: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    cols: usize,
    eps: f32,
) {
    let q_rows = heads * head_dim;
    let kv_rows = kv_heads * head_dim;
    let stride = kv_heads * head_dim; // compact GQA cache layout
    let scale = 1.0 / (head_dim as f32).sqrt();
    assert!(
        kv_heads > 0 && heads >= kv_heads && heads.is_multiple_of(kv_heads),
        "qkv_attend_bf16 heads {heads} / kv_heads {kv_heads}"
    );
    assert_eq!(x.len(), cols, "qkv_attend_bf16 x");
    assert_eq!(norm_w.len(), cols, "qkv_attend_bf16 norm weight");
    assert_eq!(attended.len(), q_rows, "qkv_attend_bf16 output");
    assert_eq!(cos.len(), head_dim, "qkv_attend_bf16 cos");
    assert_eq!(sin.len(), head_dim, "qkv_attend_bf16 sin");
    let qkv_rows = q_rows + 2 * kv_rows;
    assert_eq!(qkv_w.len(), qkv_rows * cols * 2, "qkv_attend_bf16 weights");
    assert_eq!(cache_k.len() % stride, 0, "qkv_attend_bf16 k cache rows");
    assert_eq!(cache_v.len(), cache_k.len(), "qkv_attend_bf16 v cache rows");
    assert!(
        (position + 1) * stride <= cache_k.len(),
        "qkv_attend_bf16 needs {} cache rows, got {}",
        position + 1,
        cache_k.len() / stride
    );
    let kv_per_head = heads / kv_heads;

    let mut normed = vec![0.0f32; cols];
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / cols as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for c in 0..cols {
        normed[c] = x[c] * inv * norm_w[c];
    }

    // Split the cache: rows before `position` are read-only history, the current
    // row is written per head at disjoint slots.
    let len_hist = position;
    let (hist_k, cur_k) = cache_k.split_at_mut(position * stride);
    let (hist_v, cur_v) = cache_v.split_at_mut(position * stride);
    // One writer per KV head: precompute k/v once, then let every query head
    // read the shared slots. `for_each_mut` allows the single initial write.
    let mut kv_slots = Vec::with_capacity(kv_heads);
    for kvh in 0..kv_heads {
        let ko = kvh * head_dim;
        let mut k = vec![0.0f32; head_dim];
        let mut v = vec![0.0f32; head_dim];
        for (i, kvv) in k.iter_mut().enumerate() {
            let row = (q_rows + ko + i) * cols * 2;
            *kvv = dot_bf16(&normed, &qkv_w[row..row + cols * 2], cols);
        }
        for (i, kvv) in v.iter_mut().enumerate() {
            let row = (q_rows + kv_rows + ko + i) * cols * 2;
            *kvv = dot_bf16(&normed, &qkv_w[row..row + cols * 2], cols);
        }
        for j in 0..head_dim / 2 {
            let (c, sn) = (cos[j], sin[j]);
            let (ka, kb) = (k[j], k[j + head_dim / 2]);
            k[j] = ka * c - kb * sn;
            k[j + head_dim / 2] = kb * c + ka * sn;
        }
        cur_k[ko..ko + head_dim].copy_from_slice(&k);
        cur_v[ko..ko + head_dim].copy_from_slice(&v);
        kv_slots.push((k, v));
    }
    attended
        .par_chunks_mut(head_dim)
        .enumerate()
        .take(heads)
        .for_each(|(h, out)| {
            let kvh = h / kv_per_head;
            let kv_head_off = kvh * head_dim;
            let (k_slot, v_slot) = &kv_slots[kvh];
            let qo = h * head_dim;
            let mut q = vec![0.0f32; head_dim];
            for (i, qv) in q.iter_mut().enumerate() {
                let row = (qo + i) * cols * 2;
                *qv = dot_bf16(&normed, &qkv_w[row..row + cols * 2], cols);
            }
            // Rope this query head in place (rotate-half, table-driven).
            for j in 0..head_dim / 2 {
                let (c, sn) = (cos[j], sin[j]);
                let (a, b) = (q[j], q[j + head_dim / 2]);
                q[j] = a * c - b * sn;
                q[j + head_dim / 2] = b * c + a * sn;
            }
            // Attend over rows 0..=position: history from the cache, the current row
            // (just appended) from this task's own slot.
            let mut scores = vec![0.0f32; len_hist + 1];
            let mut maxs = f32::NEG_INFINITY;
            for (j, score) in scores.iter_mut().enumerate().take(len_hist) {
                let ko = j * stride + kv_head_off;
                let mut acc = 0.0f32;
                for i in 0..head_dim {
                    acc += q[i] * hist_k[ko + i];
                }
                *score = acc * scale;
                maxs = maxs.max(*score);
            }
            {
                let mut acc = 0.0f32;
                for i in 0..head_dim {
                    acc += q[i] * k_slot[i];
                }
                let cur = acc * scale;
                scores[len_hist] = cur;
                maxs = maxs.max(cur);
            }
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - maxs).exp();
                sum += *score;
            }
            let inv = 1.0 / sum;
            for i in 0..head_dim {
                let mut acc = 0.0f32;
                for (j, score) in scores.iter().enumerate() {
                    let vv = if j < len_hist {
                        &hist_v[j * stride + kv_head_off + i]
                    } else {
                        &v_slot[i]
                    };
                    acc += score * vv;
                }
                out[i] = acc * inv;
            }
        });
}

/// Rotary embedding from a cos/sin table, in place.
pub fn rope_tabled(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    frames: usize,
    heads: usize,
    head_dim: usize,
) {
    let half = head_dim / 2;
    let stride = heads * head_dim;
    assert_eq!(x.len(), frames * stride, "rope_tabled input");
    assert_eq!(cos.len(), frames * head_dim, "rope_tabled cos");
    assert_eq!(sin.len(), frames * head_dim, "rope_tabled sin");
    let body = |(t, row): (usize, &mut [f32])| {
        for h in 0..heads {
            let base = h * head_dim;
            for j in 0..half {
                let c = cos[t * head_dim + j];
                let s = sin[t * head_dim + j];
                let a = row[base + j];
                let b = row[base + j + half];
                row[base + j] = a * c - b * s;
                row[base + j + half] = b * c + a * s;
            }
        }
    };
    if wide_enough(x.len()) {
        x.par_chunks_mut(stride)
            .enumerate()
            .take(frames)
            .for_each(body);
    } else {
        x.chunks_mut(stride).enumerate().take(frames).for_each(body);
    }
}

/// Grouped-query KV repeat.
pub fn repeat_kv(
    x: &[f32],
    y: &mut [f32],
    frames: usize,
    kv_heads: usize,
    heads: usize,
    head_dim: usize,
) {
    let rep = heads / kv_heads;
    let src_stride = kv_heads * head_dim;
    let dst_stride = heads * head_dim;
    assert!(
        kv_heads > 0 && heads >= kv_heads && heads.is_multiple_of(kv_heads),
        "repeat_kv heads {heads} / kv_heads {kv_heads}"
    );
    assert_eq!(x.len(), frames * src_stride, "repeat_kv source");
    assert_eq!(y.len(), frames * dst_stride, "repeat_kv destination");
    y.par_chunks_mut(dst_stride)
        .enumerate()
        .take(frames)
        .for_each(|(t, row)| {
            for h in 0..heads {
                let src = &x[t * src_stride + (h / rep) * head_dim..][..head_dim];
                row[h * head_dim..(h + 1) * head_dim].copy_from_slice(src);
            }
        });
}

/// ELU (alpha 1), in place.
pub fn elu(x: &mut [f32]) {
    x.par_iter_mut().with_min_len(16).for_each(|v| {
        if *v <= 0.0 {
            *v = v.exp() - 1.0;
        }
    });
}

// ---------------------------------------------------------------------------
// Portable stand-ins for the AVX2 helpers.
//
// `avx2_available()` is always false on targets without AVX2, so these are never
// executed there; they exist so the call sites compile on every architecture
// (Apple Silicon, ARM Linux) and stay correct if one of them ever is reached.
// ---------------------------------------------------------------------------

/// 8-lane FMA dot product, horizontally reduced at the end.
#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
unsafe fn dot_avx2(a: &[f32], b: &[f32], k: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..k {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
unsafe fn conv_block_avx2(
    window: &[f32],
    w: &[f32],
    acc: &mut [f32],
    tn: usize,
    ks: usize,
    dilation: usize,
) {
    for t in 0..tn {
        for k in 0..ks {
            acc[t] += window[t + k * dilation] * w[k];
        }
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
unsafe fn conv_block4_avx2(
    window: &[f32],
    w: &[&[f32]; 4],
    acc: &mut [f32],
    tn: usize,
    ks: usize,
    dilation: usize,
) {
    for (r, row) in w.iter().enumerate() {
        for t in 0..tn {
            for k in 0..ks {
                acc[r * tn + t] += window[t + k * dilation] * row[k];
            }
        }
    }
}

/// One timestep of [`conv1d_channels_last`], eight output channels per FMA.
#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_row_avx2(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    row: &mut [f32],
    cin: usize,
    cout: usize,
    blocks: usize,
    ks: usize,
    dilation: usize,
    stride: usize,
    pad: usize,
    t_in: usize,
    t: usize,
) {
    for block in 0..blocks {
        let co = block * 8;
        let mut acc = [0.0f32; 8];
        if !bias.is_empty() {
            acc.copy_from_slice(&bias[co..co + 8]);
        }
        for tap in 0..ks {
            let src = (t * stride + tap * dilation) as isize - pad as isize;
            if src < 0 || src as usize >= t_in {
                continue;
            }
            let xrow = src as usize * cin;
            for ci in 0..cin {
                let a = x[xrow + ci];
                for (lane, slot) in acc.iter_mut().enumerate() {
                    *slot += a * w[(tap * cin + ci) * cout + co + lane];
                }
            }
        }
        row[co..co + 8].copy_from_slice(&acc);
    }
}

/// One output timestep of [`conv_transpose1d_channels_last`], eight channels per FMA.
#[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
unsafe fn transpose_row_avx2(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    row: &mut [f32],
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    t_in: usize,
    j: usize,
) {
    let _ = t_in;
    let q = j / stride;
    let r = j % stride;
    for co in (0..cout).step_by(8) {
        let mut acc = [0.0f32; 8];
        if !bias.is_empty() {
            acc.copy_from_slice(&bias[co..co + 8]);
        }
        let mut tap = 0usize;
        let mut k = r;
        while k < ks {
            if q >= tap {
                let xrow = (q - tap) * cin;
                for ci in 0..cin {
                    let a = x[xrow + ci];
                    for (lane, slot) in acc.iter_mut().enumerate() {
                        *slot += a * w[(k * cin + ci) * cout + co + lane];
                    }
                }
            }
            tap += 1;
            k += stride;
        }
        row[co..co + 8].copy_from_slice(&acc);
    }
}

/// 8-lane FMA dot product, horizontally reduced at the end.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32], k: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= k {
        let av = _mm256_loadu_ps(a.as_ptr().add(i));
        let bv = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(av, bv, acc);
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    let mut sum: f32 = lanes.iter().sum();
    while i < k {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

/// True when the CPU can run the AVX2 + FMA path.
///
/// Every kernel has a portable scalar path for CPUs without AVX2 (ARM, older
/// x86); `M5_NO_SIMD=1` forces it so the fallback stays tested — it is the path a
/// non-AVX2 machine runs, not dead code.
fn avx2_available() -> bool {
    // Detected once: this is called inside per-row loops (millions of times per
    // frame), and `env::var_os` takes the process environment lock — putting the
    // `M5_NO_SIMD` check here uncached made the LM 9x slower.
    static DETECTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DETECTED.get_or_init(|| {
        if std::env::var_os("M5_NO_SIMD").is_some() {
            return false;
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
        {
            false
        }
    })
}

/// `acc += window[k*dilation + j] * w[k]` for the whole time block, 8 lanes at a
/// time. Stride-1 only.
///
/// Time is the outer loop so the accumulator stays in a register across all taps;
/// with the tap loop outside, every FMA needed a load and a store of the same
/// accumulator and ran at a third of this rate.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv_block_avx2(
    window: &[f32],
    w: &[f32],
    acc: &mut [f32],
    tn: usize,
    ks: usize,
    dilation: usize,
) {
    use std::arch::x86_64::*;
    let acc_ptr = acc.as_mut_ptr();
    let win_ptr = window.as_ptr();
    let mut j = 0usize;
    while j + 8 <= tn {
        let mut a = _mm256_loadu_ps(acc_ptr.add(j));
        for k in 0..ks {
            let wv = _mm256_set1_ps(*w.get_unchecked(k));
            let x = _mm256_loadu_ps(win_ptr.add(k * dilation + j));
            a = _mm256_fmadd_ps(x, wv, a);
        }
        _mm256_storeu_ps(acc_ptr.add(j), a);
        j += 8;
    }
    // Tail: scalar.
    while j < tn {
        let mut sum = *acc_ptr.add(j);
        for k in 0..ks {
            sum += *win_ptr.add(k * dilation + j) * *w.get_unchecked(k);
        }
        *acc_ptr.add(j) = sum;
        j += 1;
    }
}

/// Four-row stride-1 conv block: one window vector load feeds four FMAs.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv_block4_avx2(
    window: &[f32],
    w: &[&[f32]; 4],
    acc: &mut [f32],
    tn: usize,
    ks: usize,
    dilation: usize,
) {
    use std::arch::x86_64::*;
    let win = window.as_ptr();
    let acc_ptr = acc.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= tn {
        let mut a0 = _mm256_loadu_ps(acc_ptr.add(j));
        let mut a1 = _mm256_loadu_ps(acc_ptr.add(tn + j));
        let mut a2 = _mm256_loadu_ps(acc_ptr.add(2 * tn + j));
        let mut a3 = _mm256_loadu_ps(acc_ptr.add(3 * tn + j));
        for k in 0..ks {
            let x = _mm256_loadu_ps(win.add(k * dilation + j));
            a0 = _mm256_fmadd_ps(x, _mm256_set1_ps(*w[0].get_unchecked(k)), a0);
            a1 = _mm256_fmadd_ps(x, _mm256_set1_ps(*w[1].get_unchecked(k)), a1);
            a2 = _mm256_fmadd_ps(x, _mm256_set1_ps(*w[2].get_unchecked(k)), a2);
            a3 = _mm256_fmadd_ps(x, _mm256_set1_ps(*w[3].get_unchecked(k)), a3);
        }
        _mm256_storeu_ps(acc_ptr.add(j), a0);
        _mm256_storeu_ps(acc_ptr.add(tn + j), a1);
        _mm256_storeu_ps(acc_ptr.add(2 * tn + j), a2);
        _mm256_storeu_ps(acc_ptr.add(3 * tn + j), a3);
        j += 8;
    }
    while j < tn {
        for (r, wr) in w.iter().enumerate().take(4) {
            let mut sum = *acc_ptr.add(r * tn + j);
            for k in 0..ks {
                sum += *win.add(k * dilation + j) * *wr.get_unchecked(k);
            }
            *acc_ptr.add(r * tn + j) = sum;
        }
        j += 1;
    }
}

// ---------------------------------------------------------------------------
// Fused decode kernels
//
// The LM's per-frame loop is a chain of tiny ops (512-2048 elements each). Every
// `par_*` call is a fork-join (~10-20 us on this machine) while the arithmetic is
// 1-5 us, so a layer spent most of its time in the scheduler. These three fuse the
// layer's op chains into one parallel region each, 14 forks -> 5, and skip the
// intermediate allocations.
// ---------------------------------------------------------------------------

/// `y = W @ rms_norm(x) + bias`: norm and the (one or three) projections in one pass.
///
/// `x` is a single row (`cols` values); `w` is `[rows, cols]` (several projections
/// can be concatenated into one weight matrix).
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_gemv(
    x: &[f32],
    norm_w: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    y: &mut [f32],
    cols: usize,
    rows: usize,
    eps: f32,
) {
    assert!(cols > 0, "rms_norm_gemv: cols must be positive");
    assert_eq!(x.len(), cols, "rms_norm_gemv input");
    assert_eq!(norm_w.len(), cols, "rms_norm_gemv norm weight");
    assert_eq!(y.len(), rows, "rms_norm_gemv output");
    assert_eq!(w.len(), rows * cols, "rms_norm_gemv weight");
    if let Some(b) = bias {
        assert_eq!(b.len(), rows, "rms_norm_gemv bias");
    }
    // Norm preamble: 512 elements, cheaper serial than a fork.
    let mut normed = vec![0.0f32; cols];
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / cols as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for c in 0..cols {
        normed[c] = x[c] * inv * norm_w[c];
    }
    if avx2_available() {
        let dot = |r: usize| -> f32 {
            let row = &w[r * cols..(r + 1) * cols];
            // SAFETY: guarded by `avx2_available()`.
            let acc = unsafe { dot_avx2(&normed, row, cols) };
            acc + bias.map(|b| b[r]).unwrap_or(0.0)
        };
        y.par_iter_mut()
            .enumerate()
            .with_min_len(16)
            .for_each(|(r, slot)| *slot = dot(r));
    } else {
        y.par_chunks_mut(4).enumerate().for_each(|(chunk, out)| {
            let first = chunk * 4;
            dots_plain(&normed, w, cols, first, out.len(), out);
            if let Some(b) = bias {
                for (j, slot) in out.iter_mut().enumerate() {
                    *slot += b[first + j];
                }
            }
        });
    }
}

/// `y = W @ x + residual`: projection and residual add in one pass.
pub fn gemv_add(x: &[f32], w: &[f32], residual: &[f32], y: &mut [f32], k: usize, n: usize) {
    assert_eq!(x.len(), k, "gemv_add input");
    assert_eq!(y.len(), n, "gemv_add output");
    assert_eq!(residual.len(), n, "gemv_add residual");
    assert_eq!(w.len(), n * k, "gemv_add weight");
    if avx2_available() {
        let dot = |r: usize| -> f32 {
            let row = &w[r * k..(r + 1) * k];
            // SAFETY: guarded by `avx2_available()`.
            let acc = unsafe { dot_avx2(x, row, k) };
            acc + residual[r]
        };
        y.par_iter_mut()
            .enumerate()
            .with_min_len(16)
            .for_each(|(r, slot)| *slot = dot(r));
    } else {
        y.par_chunks_mut(4).enumerate().for_each(|(chunk, out)| {
            let first = chunk * 4;
            dots_plain(x, w, k, first, out.len(), out);
            for (j, slot) in out.iter_mut().enumerate() {
                *slot += residual[first + j];
            }
        });
    }
}

/// `y = W @ (silu(gate) * up)`: the SwiGLU activation and the down projection fused.
pub fn silu_gemv(
    gate: &[f32],
    up: &[f32],
    w: &[f32],
    residual: &[f32],
    y: &mut [f32],
    inter: usize,
    n: usize,
) {
    assert_eq!(gate.len(), inter, "silu_gemv gate");
    assert_eq!(up.len(), inter, "silu_gemv up");
    assert_eq!(residual.len(), n, "silu_gemv residual");
    assert_eq!(y.len(), n, "silu_gemv output");
    assert_eq!(w.len(), n * inter, "silu_gemv weight");
    let mut act = vec![0.0f32; inter];
    for i in 0..inter {
        let g = gate[i];
        act[i] = (g / (1.0 + (-g).exp())) * up[i];
    }
    if avx2_available() {
        let dot = |r: usize| -> f32 {
            let row = &w[r * inter..(r + 1) * inter];
            // SAFETY: guarded by `avx2_available()`.
            let acc = unsafe { dot_avx2(&act, row, inter) };
            acc + residual[r]
        };
        y.par_iter_mut()
            .enumerate()
            .with_min_len(16)
            .for_each(|(r, slot)| *slot = dot(r));
    } else {
        y.par_chunks_mut(4).enumerate().for_each(|(chunk, out)| {
            let first = chunk * 4;
            dots_plain(&act, w, inter, first, out.len(), out);
            for (j, slot) in out.iter_mut().enumerate() {
                *slot += residual[first + j];
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Channels-last convolution (the general design, not a per-layer patch)
//
// oneDNN and every fast conv engine work channels-last because it makes the
// reduction axis contiguous: for one output element the (tap, channel) pairs are
// adjacent in memory, so the inner loop is a plain SIMD FMA chain. In `[C, T]`
// layout every tap is a separate strided stream and the weights get re-walked per
// output channel, which is why the channels-first kernel sat at ~60 GFLOP/s.
//
// Weights are packed once at load as `[(tap * cin + ci) * cout + co]`, so for a
// fixed reduction index the `cout` values are contiguous.
// ---------------------------------------------------------------------------

/// Pack `[cout, cin, ks]` weights into the channels-last GEMM layout
/// `[tap * cin + ci][co]`, adding the bias later (biases stay separate).
pub fn pack_conv_weights(w: &[f32], cout: usize, cin: usize, ks: usize) -> Vec<f32> {
    let mut packed = vec![0.0f32; ks * cin * cout];
    // One task per destination row: the decoder's block-1 convolutions alone pack
    // 4.1 M weights, and serial this pass cost ~50 ms per weight on the way to the
    // card (it showed up as "setup" inside the first convolution of each block).
    packed
        .par_chunks_mut(cout)
        .enumerate()
        .for_each(|(row, out)| {
            let tap = row / cin;
            let ci = row % cin;
            for (co, value) in out.iter_mut().enumerate() {
                *value = w[(co * cin + ci) * ks + tap];
            }
        });
    packed
}

/// Pack `[cin, cout, ks]` weights (PyTorch's `ConvTranspose1d` layout) into the
/// same `[tap * cin + ci][co]` matrix the forward conv uses.
pub fn pack_conv_transpose_weights(w: &[f32], cin: usize, cout: usize, ks: usize) -> Vec<f32> {
    let mut packed = vec![0.0f32; ks * cin * cout];
    for ci in 0..cin {
        for co in 0..cout {
            for tap in 0..ks {
                packed[(tap * cin + ci) * cout + co] = w[(ci * cout + co) * ks + tap];
            }
        }
    }
    packed
}

/// Pack `[cin, cout, ks]` ConvTranspose weights into the phased layout
/// `[(co*stride + q) * taps*cin + tap*cin + ci]` (`taps = ks / stride`) for the
/// GPU phased kernel: one contiguous row per `(co, q)` pair, tap-major inside.
pub fn pack_conv_transpose_phased(
    w: &[f32],
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
) -> Vec<f32> {
    // Layout: [(tap*cin + ci) * rows_total + (co*stride + q)] - ci-major, so a
    // workgroup's 32 (co,q) slots read one contiguous w2 line per (ci, tap)
    // instead of 32 cache lines (the GPU twin of the CPU co-outer lesson).
    let taps = ks / stride;
    let rows = cout * stride;
    let mut out = vec![0.0f32; rows * taps * cin];
    // Taps are stored in reverse: the phased form sums `x[m - tap] * w[tap]`,
    // while the register-blocked causal conv this feeds sums
    // `x[t - (taps - 1) + k] * w[k]`, so row block `k` carries the model's tap
    // `taps - 1 - k`. Nothing else reads this layout.
    out.par_chunks_mut(rows).enumerate().for_each(|(row, dst)| {
        let tap = taps - 1 - row / cin;
        let ci = row % cin;
        for co in 0..cout {
            let src = &w[(ci * cout + co) * ks + tap * stride..][..stride];
            dst[co * stride..co * stride + stride].copy_from_slice(src);
        }
    });
    out
}

/// Pack `[cin, cout, ks]` ConvTranspose weights for the channels-last decoder.
///
/// Rows are `phase * cout + co` instead of `co * stride + phase`, so a
/// `[t_in, stride*cout]` conv result is bit-for-bit a CL `[t_in*stride, cout]`
/// tensor: no `PHASED_INTERLEAVE` pass and no transpose anywhere in SEANet.
/// Taps are reversed for the same reason as [`pack_conv_transpose_phased`].
pub fn pack_conv_transpose_phased_cl(
    w: &[f32],
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
) -> Vec<f32> {
    let taps = ks / stride;
    let rows = cout * stride;
    let mut out = vec![0.0f32; rows * taps * cin];
    // Same ci-major layout as `pack_conv_transpose_phased`, but the output-row
    // index is `phase * cout + co` instead of `co * stride + phase`. The conv
    // result `[t_in, rows]` is then bit-for-bit CL `[t_in*stride, cout]`.
    out.par_chunks_mut(rows).enumerate().for_each(|(row, dst)| {
        let tap = taps - 1 - row / cin;
        let ci = row % cin;
        for phase in 0..stride {
            for co in 0..cout {
                let src = (ci * cout + co) * ks + tap * stride + phase;
                dst[phase * cout + co] = w[src];
            }
        }
    });
    out
}

/// Channels-last causal conv1d.
///
/// `x` is `[t_in, cin]`, `y` is `[t_out, cout]`, `w` is the packed weight matrix
/// from [`pack_conv_weights`]. One thread owns one timestep and eight output
/// channels, so the reduction is a broadcast-plus-FMA chain: `x[t, ci]` is a
/// scalar, the next eight weights are one contiguous vector load, and the
/// accumulator stays in a register for the whole reduction.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_channels_last(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    y: &mut [f32],
    cin: usize,
    cout: usize,
    ks: usize,
    dilation: usize,
    stride: usize,
    pad: usize,
    t_in: usize,
    t_out: usize,
) {
    debug_assert_eq!(w.len(), ks * cin * cout);
    debug_assert_eq!(y.len(), t_out * cout);
    let blocks = cout / 8;
    let vectorised = avx2_available() && cout.is_multiple_of(8);
    if vectorised {
        // One task per timestep; inside, the eight-channel blocks are independent.
        y.par_chunks_mut(cout)
            .enumerate()
            .take(t_out)
            .for_each(|(t, row)| {
                // SAFETY: guarded by `avx2_available()`; `row` is `cout` floats and the
                // weight matrix is fully bounds-checked by construction.
                unsafe {
                    conv_row_avx2(
                        x, w, bias, row, cin, cout, blocks, ks, dilation, stride, pad, t_in, t,
                    )
                };
            });
        return;
    }
    for (t, row) in y.chunks_mut(cout).enumerate().take(t_out) {
        for (co, slot) in row.iter_mut().enumerate() {
            let mut acc = bias[co];
            for tap in 0..ks {
                let src = (t * stride + tap * dilation) as isize - pad as isize;
                if src < 0 || (src as usize) >= t_in {
                    continue;
                }
                let xrow = &x[src as usize * cin..(src as usize + 1) * cin];
                let wbase = tap * cin * cout;
                for ci in 0..cin {
                    acc += xrow[ci] * w[wbase + ci * cout + co];
                }
            }
            *slot = acc;
        }
    }
}

/// One timestep of [`conv1d_channels_last`], eight output channels per FMA.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_row_avx2(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    row: &mut [f32],
    cin: usize,
    cout: usize,
    blocks: usize,
    ks: usize,
    dilation: usize,
    stride: usize,
    pad: usize,
    t_in: usize,
    t: usize,
) {
    use std::arch::x86_64::*;
    for block in 0..blocks {
        let co = block * 8;
        let mut acc = if !bias.is_empty() {
            _mm256_loadu_ps(bias.as_ptr().add(co))
        } else {
            _mm256_setzero_ps()
        };
        for tap in 0..ks {
            let src = (t * stride + tap * dilation) as isize - pad as isize;
            if src < 0 || (src as usize) >= t_in {
                continue;
            }
            let xrow = x.as_ptr().add(src as usize * cin);
            let wbase = tap * cin * cout + co;
            for ci in 0..cin {
                let a = _mm256_set1_ps(*xrow.add(ci));
                let wv = _mm256_loadu_ps(w.as_ptr().add(wbase + ci * cout));
                acc = _mm256_fmadd_ps(a, wv, acc);
            }
        }
        _mm256_storeu_ps(row.as_mut_ptr().add(co), acc);
    }
}

/// SnakeBeta on channels-last activations (`[t, channels]`).
pub fn snake_beta_channels_last(x: &mut [f32], alpha: &[f32], beta: &[f32], channels: usize) {
    let a: Vec<f32> = alpha.iter().map(|v| v.exp()).collect();
    let b: Vec<f32> = beta.iter().map(|v| v.exp() + 1e-9).collect();
    let body = |block: &mut [f32]| {
        for (i, v) in block.iter_mut().enumerate() {
            let c = i % channels;
            let s = (*v * a[c]).sin();
            *v += s * s / b[c];
        }
    };
    if wide_enough(x.len()) {
        // Chunk by rows-in-bulk, not by single rows: 182k one-row tasks cost more
        // in scheduling than the sine work itself.
        x.par_chunks_mut(channels * 64).for_each(body);
    } else {
        x.chunks_mut(channels * 64).for_each(body);
    }
}

/// Transposed conv1d on channels-last activations.
///
/// `y[q*stride + r, co]` gets `sum_m x[q - m, ci] * w[(r + m*stride) * cin + ci][co]`.
/// One thread owns one output timestep and eight channels, so the reduction is the
/// same broadcast-plus-vector-FMA chain the forward conv uses.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d_channels_last(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    y: &mut [f32],
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    t_in: usize,
) {
    debug_assert_eq!(w.len(), ks * cin * cout);
    let t_out = t_in * stride;
    debug_assert_eq!(y.len(), t_out * cout);
    if avx2_available() && cout.is_multiple_of(8) {
        y.par_chunks_mut(cout)
            .enumerate()
            .take(t_out)
            .for_each(|(j, row)| {
                // SAFETY: guarded by `avx2_available()`.
                unsafe { transpose_row_avx2(x, w, bias, row, cin, cout, ks, stride, t_in, j) };
            });
        return;
    }
    for (j, row) in y.chunks_mut(cout).enumerate().take(t_out) {
        let q = j / stride;
        let r = j % stride;
        for (co, slot) in row.iter_mut().enumerate() {
            let mut acc = bias[co];
            let mut tap = 0usize;
            let mut k = r;
            while k < ks {
                if q >= tap {
                    let xrow = &x[(q - tap) * cin..(q - tap + 1) * cin];
                    let wbase = k * cin * cout;
                    for ci in 0..cin {
                        acc += xrow[ci] * w[wbase + ci * cout + co];
                    }
                }
                tap += 1;
                k += stride;
            }
            *slot = acc;
        }
    }
}

/// One output timestep of [`conv_transpose1d_channels_last`], eight channels per FMA.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn transpose_row_avx2(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    row: &mut [f32],
    cin: usize,
    cout: usize,
    ks: usize,
    stride: usize,
    t_in: usize,
    j: usize,
) {
    use std::arch::x86_64::*;
    let q = j / stride;
    let r = j % stride;
    let _ = t_in;
    for co in (0..cout).step_by(8) {
        let mut acc = if !bias.is_empty() {
            _mm256_loadu_ps(bias.as_ptr().add(co))
        } else {
            _mm256_setzero_ps()
        };
        let mut tap = 0usize;
        let mut k = r;
        while k < ks {
            if q >= tap {
                let xrow = x.as_ptr().add((q - tap) * cin);
                let wbase = k * cin * cout + co;
                for ci in 0..cin {
                    let a = _mm256_set1_ps(*xrow.add(ci));
                    let wv = _mm256_loadu_ps(w.as_ptr().add(wbase + ci * cout));
                    acc = _mm256_fmadd_ps(a, wv, acc);
                }
            }
            tap += 1;
            k += stride;
        }
        _mm256_storeu_ps(row.as_mut_ptr().add(co), acc);
    }
}

// ---------------------------------------------------------------------------
// bf16 weights, widened inside the kernel
//
// The VoiceClone checkpoint stores bf16, and lifting it to f32 at load doubles the
// bytes every GEMV has to pull from memory — which is what the decode loop is
// bound on (75 layer passes per frame stream ~1.1 GB against a 30 MB L3). bf16 ->
// f32 is a lossless shift, so widening per use keeps the arithmetic bit-identical
// while halving the traffic.
// ---------------------------------------------------------------------------

/// Widen one bf16 pair (little-endian) into two f32s.
#[inline]
fn bf16_pair(bytes: &[u8]) -> (f32, f32) {
    let lo = u16::from_le_bytes([bytes[0], bytes[1]]);
    let hi = u16::from_le_bytes([bytes[2], bytes[3]]);
    (
        f32::from_bits((lo as u32) << 16),
        f32::from_bits((hi as u32) << 16),
    )
}

/// `dot(x, bf16 weight row)`, eight weights per FMA when AVX2 is available.
fn dot_bf16(x: &[f32], bytes: &[u8], k: usize) -> f32 {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if avx2_available() {
            // SAFETY: guarded by `avx2_available()`.
            return unsafe { dot_bf16_avx2(x, bytes, k) };
        }
    }
    dot_bf16_scalar(x, bytes, k)
}

/// bf16 -> f32 is a 16-bit shift, so eight weights widen with one instruction pair
/// and feed one FMA; the scalar version does two conversions per pair.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_avx2(x: &[f32], bytes: &[u8], k: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= k {
        let raw = _mm_loadu_si128(bytes.as_ptr().add(i * 2) as *const __m128i);
        let weights = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
        let activations = _mm256_loadu_ps(x.as_ptr().add(i));
        acc = _mm256_fmadd_ps(activations, weights, acc);
        i += 8;
    }
    let mut lanes = [0.0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    let mut sum: f32 = lanes.iter().sum();
    while i < k {
        let bits =
            u16::from_le_bytes([*bytes.get_unchecked(i * 2), *bytes.get_unchecked(i * 2 + 1)]);
        sum += *x.get_unchecked(i) * f32::from_bits((bits as u32) << 16);
        i += 1;
    }
    sum
}

fn dot_bf16_scalar(x: &[f32], bytes: &[u8], k: usize) -> f32 {
    let mut acc = 0.0f32;
    let mut i = 0usize;
    while i + 2 <= k {
        let (a, b) = bf16_pair(&bytes[i * 2..i * 2 + 4]);
        acc += x[i] * a + x[i + 1] * b;
        i += 2;
    }
    while i < k {
        let bits = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
        acc += x[i] * f32::from_bits((bits as u32) << 16);
        i += 1;
    }
    acc
}

/// bf16 twin of [`rms_norm_gemv`]: norm, then project from bf16 weights.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_gemv_bf16(
    x: &[f32],
    norm_w: &[f32],
    w: &[u8],
    bias: Option<&[f32]>,
    y: &mut [f32],
    cols: usize,
    _rows: usize,
    eps: f32,
) {
    assert!(cols > 0, "rms_norm_gemv_bf16: cols must be positive");
    assert_eq!(x.len(), cols, "rms_norm_gemv_bf16 input");
    assert_eq!(norm_w.len(), cols, "rms_norm_gemv_bf16 norm weight");
    assert_eq!(y.len(), _rows, "rms_norm_gemv_bf16 output");
    assert_eq!(w.len(), _rows * cols * 2, "rms_norm_gemv_bf16 weight");
    if let Some(b) = bias {
        assert_eq!(b.len(), _rows, "rms_norm_gemv_bf16 bias");
    }
    let mut normed = vec![0.0f32; cols];
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / cols as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for c in 0..cols {
        normed[c] = x[c] * inv * norm_w[c];
    }
    let dot = |r: usize| -> f32 {
        let row = &w[r * cols * 2..(r + 1) * cols * 2];
        dot_bf16(&normed, row, cols) + bias.map(|b| b[r]).unwrap_or(0.0)
    };
    y.par_iter_mut()
        .enumerate()
        .with_min_len(16)
        .for_each(|(r, slot)| *slot = dot(r));
}

/// bf16 twin of [`gemv_add`].
pub fn gemv_add_bf16(x: &[f32], w: &[u8], residual: &[f32], y: &mut [f32], k: usize, _n: usize) {
    assert_eq!(x.len(), k, "gemv_add_bf16 input");
    assert_eq!(residual.len(), _n, "gemv_add_bf16 residual");
    assert_eq!(y.len(), _n, "gemv_add_bf16 output");
    assert_eq!(w.len(), _n * k * 2, "gemv_add_bf16 weight");
    let dot = |r: usize| -> f32 {
        let row = &w[r * k * 2..(r + 1) * k * 2];
        dot_bf16(x, row, k) + residual[r]
    };
    y.par_iter_mut()
        .enumerate()
        .with_min_len(16)
        .for_each(|(r, slot)| *slot = dot(r));
}

/// bf16 twin of [`silu_gemv`].
pub fn silu_gemv_bf16(
    gate: &[f32],
    up: &[f32],
    w: &[u8],
    residual: &[f32],
    y: &mut [f32],
    inter: usize,
    _n: usize,
) {
    assert_eq!(gate.len(), inter, "silu_gemv_bf16 gate");
    assert_eq!(up.len(), inter, "silu_gemv_bf16 up");
    assert_eq!(residual.len(), _n, "silu_gemv_bf16 residual");
    assert_eq!(y.len(), _n, "silu_gemv_bf16 output");
    assert_eq!(w.len(), _n * inter * 2, "silu_gemv_bf16 weight");
    let mut act = vec![0.0f32; inter];
    for i in 0..inter {
        let g = gate[i];
        act[i] = (g / (1.0 + (-g).exp())) * up[i];
    }
    let dot = |r: usize| -> f32 {
        let row = &w[r * inter * 2..(r + 1) * inter * 2];
        dot_bf16(&act, row, inter) + residual[r]
    };
    y.par_iter_mut()
        .enumerate()
        .with_min_len(16)
        .for_each(|(r, slot)| *slot = dot(r));
}

/// SnakeBeta fused into the conv input, optional residual fused into the output.
///
/// A SEANet residual unit is `snake -> conv7 -> snake -> conv1 -> +x`, i.e. ten
/// passes over a 41 MB activation on the largest block (the decode is DRAM-bound,
/// measured 158 GMAC/s against PyTorch's 232). Staging the *activated* window per
/// time block and writing the residual sum in the same pass halves that: the snake
/// no longer needs its own read+write, and the add does not either.
#[allow(clippy::too_many_arguments)]
pub fn snake_conv1d(
    x: &[f32],
    alpha: &[f32],
    beta: &[f32],
    w: &[f32],
    bias: &[f32],
    residual: Option<&[f32]>,
    y: &mut [f32],
    (cin, cout, ks, dilation, stride, pad, t_in, t_out): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
) {
    let prof = std::env::var_os("M5_PROFILE_LAYERS").is_some();
    let started = std::time::Instant::now();
    // A/B'd via examples/seanet_probe in one process, both production shapes:
    // 128 samples per block made the per-block window staging and rayon forks
    // ~45% of the kernel at block 4 (92 vs 52 ms) and block 1 is fastest here
    // too (34 vs 29 ms, 1.1 TFLOP/s). 1024 plateaus.
    let bt: usize = 512;
    let span = (ks - 1) * dilation + 1;
    let a: Vec<f32> = alpha.iter().map(|v| v.exp()).collect();
    let b: Vec<f32> = beta.iter().map(|v| v.exp() + 1e-9).collect();

    for t0 in (0..t_out).step_by(bt) {
        let tn = bt.min(t_out - t0);
        let start = t0 as isize * stride as isize - pad as isize;
        let len = (tn - 1) * stride + span;
        let mut window = vec![0.0f32; cin * len];
        window
            .par_chunks_mut(len)
            .enumerate()
            .take(cin)
            .for_each(|(ci, row)| {
                let (ca, cb) = (a[ci], b[ci]);
                for (j, slot) in row.iter_mut().enumerate() {
                    let src = start + j as isize;
                    if src >= 0 && (src as usize) < t_in {
                        let v = x[ci * t_in + src as usize];
                        let s = (v * ca).sin();
                        *slot = v + s * s / cb;
                    }
                }
            });

        let window = &window;
        let vectorised = stride == 1 && avx2_available();
        const CO: usize = 4;
        if vectorised && cout % CO == 0 {
            y.par_chunks_mut(t_out * CO)
                .enumerate()
                .for_each(|(block, out_block)| {
                    let co0 = block * CO;
                    let mut acc = vec![0.0f32; CO * tn];
                    for ci in 0..cin {
                        let base = ci * len;
                        let rows: [&[f32]; CO] = std::array::from_fn(|r| {
                            let s = (co0 + r) * cin * ks + ci * ks;
                            &w[s..s + ks]
                        });
                        // SAFETY: guarded by `avx2_available()`.
                        unsafe {
                            conv_block4_avx2(
                                &window[base..base + len],
                                &rows,
                                &mut acc,
                                tn,
                                ks,
                                dilation,
                            )
                        };
                    }
                    for r in 0..CO {
                        let lane = &acc[r * tn..(r + 1) * tn];
                        let co = co0 + r;
                        let dst = &mut out_block[r * t_out + t0..r * t_out + t0 + tn];
                        match residual {
                            Some(res) => {
                                for (q, slot) in dst.iter_mut().enumerate() {
                                    *slot = lane[q] + bias[co] + res[co * t_out + t0 + q];
                                }
                            }
                            None => {
                                for (q, slot) in dst.iter_mut().enumerate() {
                                    *slot = lane[q] + bias[co];
                                }
                            }
                        }
                    }
                });
            continue;
        }
        // Scalar fallback (strided, unaligned channel counts, or no AVX2). It must
        // still parallelise over output channels: forgetting that made the
        // non-AVX2 path 45x slower than the vector one, not "a bit slower".
        y.par_chunks_mut(t_out)
            .enumerate()
            .take(cout)
            .for_each(|(co, out)| {
                let window = &window;
                let wrow = &w[co * cin * ks..(co + 1) * cin * ks];
                // Tap-outer, time-inner with paired slices: the same shape that lets
                // `conv1d`'s fallback vectorise on any target.
                let mut acc = vec![0.0f32; tn];
                for ci in 0..cin {
                    let base = ci * len;
                    let wr = &wrow[ci * ks..(ci + 1) * ks];
                    // Two taps per pass over the accumulator. Each `acc[t]` still
                    // sees tap k then k+1, in that order, with a separate multiply
                    // and add — the same sequence the one-tap loop ran. It halves
                    // the passes over `acc` and gives the loop two independent
                    // updates per element (measured 9.7 -> 26.0 GMAC/s on an M4).
                    let mut k = 0;
                    while k + 2 <= ks {
                        let w0 = wr[k];
                        let w1 = wr[k + 1];
                        let off0 = base + k * dilation;
                        let off1 = base + (k + 1) * dilation;
                        if stride == 1 {
                            let s0 = &window[off0..off0 + tn];
                            let s1 = &window[off1..off1 + tn];
                            for (t, slot) in acc.iter_mut().enumerate() {
                                *slot += s0[t] * w0;
                                *slot += s1[t] * w1;
                            }
                        } else {
                            let s0 = &window[off0..off0 + (tn - 1) * stride + 1];
                            let s1 = &window[off1..off1 + (tn - 1) * stride + 1];
                            for (t, slot) in acc.iter_mut().enumerate() {
                                *slot += s0[t * stride] * w0;
                                *slot += s1[t * stride] * w1;
                            }
                        }
                        k += 2;
                    }
                    while k < ks {
                        let wv = wr[k];
                        let off = base + k * dilation;
                        if stride == 1 {
                            let src = &window[off..off + tn];
                            for (slot, value) in acc.iter_mut().zip(src) {
                                *slot += value * wv;
                            }
                        } else {
                            let src = &window[off..off + (tn - 1) * stride + 1];
                            for (slot, value) in acc.iter_mut().zip(src.chunks(stride)) {
                                *slot += value[0] * wv;
                            }
                        }
                        k += 1;
                    }
                }
                for (q, slot) in out[t0..t0 + tn].iter_mut().enumerate() {
                    *slot =
                        acc[q] + bias[co] + residual.map(|r| r[co * t_out + t0 + q]).unwrap_or(0.0);
                }
            });
    }
    if prof {
        eprintln!(
            "snake_conv1d cin={cin} cout={cout} ks={ks} d={dilation} s={stride} t_in={t_in} t_out={t_out}: {:.1} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
    }
}

#[cfg(test)]
mod perf_tests {
    #[test]
    fn fused_kernels_have_sane_throughput() {
        // 4096 x 512 = 2.1M MAC; anything above a millisecond is a scheduling bug.
        let (hidden, inter) = (512usize, 2048usize);
        let x = vec![0.1f32; hidden];
        let norm_w = vec![1.0f32; hidden];
        let w = vec![0.01f32; 2 * inter * hidden];
        let mut out = vec![0.0f32; 2 * inter];
        let start = std::time::Instant::now();
        super::rms_norm_gemv(&x, &norm_w, &w, None, &mut out, hidden, 2 * inter, 1e-5);
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        eprintln!("rms_norm_gemv 4096x512: {elapsed:.3} ms");
        assert!(elapsed < 5.0, "fused gemv took {elapsed:.1} ms");
    }
}
