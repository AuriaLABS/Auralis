//! CPU kernels used by Engine experiments.
//!
//! Reference implementations stay intentionally simple. Candidate kernels must
//! prove numerical equivalence and measured value before replacing a reference
//! path in the model.

/// Reference forward matrix multiplication `A * B` into an existing buffer.
///
/// The loop order matches the current model implementation: `i -> k -> j`.
pub fn matmul_reference_into(
    a: &[f32],
    rows: usize,
    inner: usize,
    b: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    assert_eq!(a.len(), rows * inner);
    assert_eq!(b.len(), inner * cols);
    assert_eq!(out.len(), rows * cols);
    out.fill(0.0);

    for i in 0..rows {
        for k in 0..inner {
            let av = a[i * inner + k];
            for j in 0..cols {
                out[i * cols + j] += av * b[k * cols + j];
            }
        }
    }
}

/// Forward `A * B` using pre-sliced contiguous rows.
///
/// Every output element still accumulates `k=0..inner` in exactly the same
/// order as [`matmul_reference_into`]. Only address calculation/bounds-check
/// structure changes, so bit-for-bit equality is expected.
pub fn matmul_row_slices_into(
    a: &[f32],
    rows: usize,
    inner: usize,
    b: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    assert_eq!(a.len(), rows * inner);
    assert_eq!(b.len(), inner * cols);
    assert_eq!(out.len(), rows * cols);
    out.fill(0.0);

    for i in 0..rows {
        let a_row = &a[i * inner..(i + 1) * inner];
        let out_row = &mut out[i * cols..(i + 1) * cols];
        for k in 0..inner {
            let av = a_row[k];
            let b_row = &b[k * cols..(k + 1) * cols];
            for (dst, &weight) in out_row.iter_mut().zip(b_row) {
                *dst += av * weight;
            }
        }
    }
}

/// Reference `dY * B^T` into an existing output buffer.
pub fn matmul_b_t_reference_into(
    dy: &[f32],
    rows: usize,
    out_cols: usize,
    b: &[f32],
    result_cols: usize,
    out: &mut [f32],
) {
    assert_eq!(dy.len(), rows * out_cols);
    assert_eq!(b.len(), result_cols * out_cols);
    assert_eq!(out.len(), rows * result_cols);
    for i in 0..rows {
        for k in 0..result_cols {
            let mut s = 0.0f32;
            for j in 0..out_cols {
                s += dy[i * out_cols + j] * b[k * out_cols + j];
            }
            out[i * result_cols + k] = s;
        }
    }
}

/// Reference additive `dY * B^T` used when several branches feed one buffer.
pub fn matmul_b_t_reference_add_into(
    dy: &[f32],
    rows: usize,
    out_cols: usize,
    b: &[f32],
    result_cols: usize,
    out: &mut [f32],
) {
    assert_eq!(dy.len(), rows * out_cols);
    assert_eq!(b.len(), result_cols * out_cols);
    assert_eq!(out.len(), rows * result_cols);
    for i in 0..rows {
        for k in 0..result_cols {
            let mut s = 0.0f32;
            for j in 0..out_cols {
                s += dy[i * out_cols + j] * b[k * out_cols + j];
            }
            out[i * result_cols + k] += s;
        }
    }
}

/// Slice-based `dY * B^T` with the exact same per-cell `j` accumulation order.
pub fn matmul_b_t_row_slices_into(
    dy: &[f32],
    rows: usize,
    out_cols: usize,
    b: &[f32],
    result_cols: usize,
    out: &mut [f32],
) {
    assert_eq!(dy.len(), rows * out_cols);
    assert_eq!(b.len(), result_cols * out_cols);
    assert_eq!(out.len(), rows * result_cols);

    for i in 0..rows {
        let dy_row = &dy[i * out_cols..(i + 1) * out_cols];
        let out_row = &mut out[i * result_cols..(i + 1) * result_cols];
        for k in 0..result_cols {
            let b_row = &b[k * out_cols..(k + 1) * out_cols];
            let mut s = 0.0f32;
            for (&grad, &weight) in dy_row.iter().zip(b_row) {
                s += grad * weight;
            }
            out_row[k] = s;
        }
    }
}

/// Additive slice-based `dY * B^T`, preserving the exact `j` sum order.
pub fn matmul_b_t_row_slices_add_into(
    dy: &[f32],
    rows: usize,
    out_cols: usize,
    b: &[f32],
    result_cols: usize,
    out: &mut [f32],
) {
    assert_eq!(dy.len(), rows * out_cols);
    assert_eq!(b.len(), result_cols * out_cols);
    assert_eq!(out.len(), rows * result_cols);

    for i in 0..rows {
        let dy_row = &dy[i * out_cols..(i + 1) * out_cols];
        let out_row = &mut out[i * result_cols..(i + 1) * result_cols];
        for k in 0..result_cols {
            let b_row = &b[k * out_cols..(k + 1) * out_cols];
            let mut s = 0.0f32;
            for (&grad, &weight) in dy_row.iter().zip(b_row) {
                s += grad * weight;
            }
            out_row[k] += s;
        }
    }
}

/// Reference causal multi-head attention forward pass matching `model.rs`.
pub fn attention_forward_reference_into(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    d: usize,
    n_head: usize,
    out: &mut [f32],
    probs: &mut [f32],
) {
    assert_eq!(q.len(), t * d);
    assert_eq!(k.len(), t * d);
    assert_eq!(v.len(), t * d);
    assert_eq!(out.len(), t * d);
    assert_eq!(probs.len(), n_head * t * t);
    assert!(n_head > 0 && d % n_head == 0);
    out.fill(0.0);
    probs.fill(0.0);

    let hd = d / n_head;
    let scale = 1.0 / (hd as f32).sqrt();
    for h in 0..n_head {
        let hoff = h * hd;
        for i in 0..t {
            let mut max_score = f32::NEG_INFINITY;
            for j in 0..=i {
                let mut s = 0.0;
                for z in 0..hd {
                    s += q[i * d + hoff + z] * k[j * d + hoff + z];
                }
                s *= scale;
                let idx = (h * t + i) * t + j;
                probs[idx] = s;
                max_score = max_score.max(s);
            }
            let mut sum = 0.0;
            for j in 0..=i {
                let idx = (h * t + i) * t + j;
                let e = (probs[idx] - max_score).exp();
                probs[idx] = e;
                sum += e;
            }
            let inv = 1.0 / sum.max(1e-20);
            for j in 0..=i {
                let pidx = (h * t + i) * t + j;
                probs[pidx] *= inv;
                let p = probs[pidx];
                for z in 0..hd {
                    out[i * d + hoff + z] += p * v[j * d + hoff + z];
                }
            }
        }
    }
}

thread_local! {
    /// Per-thread buffer for the transposed head of K or V in attention.
    static HEAD_SCRATCH: std::cell::Cell<Vec<f32>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Takes this thread's head buffer, resized to `len`; allocates only when it
/// has to grow. Return it with [`give_back_head_scratch`].
fn take_head_scratch(len: usize) -> Vec<f32> {
    let mut buf = HEAD_SCRATCH.with(|cell| cell.take());
    buf.resize(len, 0.0);
    buf
}

fn give_back_head_scratch(buf: Vec<f32>) {
    HEAD_SCRATCH.with(|cell| cell.set(buf));
}

/// Copies head columns `hoff..hoff + hd` of a `t x d` matrix into `dst` as
/// `hd x t`, so that `dst[c * t + j] = src[j * d + hoff + c]`.
fn transpose_head_into(src: &[f32], t: usize, d: usize, hoff: usize, hd: usize, dst: &mut [f32]) {
    debug_assert_eq!(dst.len(), hd * t);
    for j in 0..t {
        let row = &src[j * d + hoff..j * d + hoff + hd];
        for (c, &x) in row.iter().enumerate() {
            dst[c * t + j] = x;
        }
    }
}

/// `out[j] = sum_c a[c] * bt[c * t + j]` for `j < out.len()`, each sum
/// starting at `0.0` with `c` ascending: the same order as a per-`j` dot
/// product over `c`, so every value is bitwise equal to that loop. Running
/// all `j` together lets the independent sums proceed side by side.
fn causal_scores_from_transposed(a: &[f32], bt: &[f32], t: usize, out: &mut [f32]) {
    let n = out.len();
    out.fill(0.0);
    for (c, &ac) in a.iter().enumerate() {
        let row = &bt[c * t..c * t + n];
        for (dst, &b) in out.iter_mut().zip(row) {
            *dst += ac * b;
        }
    }
}

/// Slice-based causal attention preserving every `z` and `j` accumulation order.
pub fn attention_forward_row_slices_into(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    d: usize,
    n_head: usize,
    out: &mut [f32],
    probs: &mut [f32],
) {
    assert_eq!(q.len(), t * d);
    assert_eq!(k.len(), t * d);
    assert_eq!(v.len(), t * d);
    assert_eq!(out.len(), t * d);
    assert_eq!(probs.len(), n_head * t * t);
    assert!(n_head > 0 && d % n_head == 0);
    out.fill(0.0);
    probs.fill(0.0);

    let hd = d / n_head;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut kt = take_head_scratch(hd * t);
    for h in 0..n_head {
        let hoff = h * hd;
        transpose_head_into(k, t, d, hoff, hd, &mut kt);
        for i in 0..t {
            let q_head = &q[i * d + hoff..i * d + hoff + hd];
            let prob_start = (h * t + i) * t;
            let prob_row = &mut probs[prob_start..prob_start + t];
            let mut max_score = f32::NEG_INFINITY;
            causal_scores_from_transposed(q_head, &kt, t, &mut prob_row[..=i]);
            for s in &mut prob_row[..=i] {
                *s *= scale;
                max_score = max_score.max(*s);
            }

            let mut sum = 0.0f32;
            for score in &mut prob_row[..=i] {
                let e = (*score - max_score).exp();
                *score = e;
                sum += e;
            }
            let inv = 1.0 / sum.max(1e-20);
            let out_head = &mut out[i * d + hoff..i * d + hoff + hd];
            for j in 0..=i {
                prob_row[j] *= inv;
                let p = prob_row[j];
                let v_head = &v[j * d + hoff..j * d + hoff + hd];
                for (dst, &vv) in out_head.iter_mut().zip(v_head) {
                    *dst += p * vv;
                }
            }
        }
    }
    give_back_head_scratch(kt);
}

/// Slice-based causal attention with an ALiBi linear bias per head.
///
/// `head_slopes[h] * (key_position - query_position)` is added to each
/// causal attention logit before softmax. Future positions remain masked by the
/// causal loop rather than represented by sentinel logits.
pub fn attention_forward_row_slices_alibi_into(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    d: usize,
    n_head: usize,
    head_slopes: &[f32],
    out: &mut [f32],
    probs: &mut [f32],
) {
    assert_eq!(q.len(), t * d);
    assert_eq!(k.len(), t * d);
    assert_eq!(v.len(), t * d);
    assert_eq!(out.len(), t * d);
    assert_eq!(probs.len(), n_head * t * t);
    assert_eq!(head_slopes.len(), n_head);
    assert!(n_head > 0 && d % n_head == 0);
    out.fill(0.0);
    probs.fill(0.0);

    let hd = d / n_head;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut kt = take_head_scratch(hd * t);
    for h in 0..n_head {
        let hoff = h * hd;
        transpose_head_into(k, t, d, hoff, hd, &mut kt);
        let slope = head_slopes[h];
        for i in 0..t {
            let q_head = &q[i * d + hoff..i * d + hoff + hd];
            let prob_start = (h * t + i) * t;
            let prob_row = &mut probs[prob_start..prob_start + t];
            let mut max_score = f32::NEG_INFINITY;
            causal_scores_from_transposed(q_head, &kt, t, &mut prob_row[..=i]);
            for (j, s) in prob_row[..=i].iter_mut().enumerate() {
                *s *= scale;
                *s += slope * (j as f32 - i as f32);
                max_score = max_score.max(*s);
            }

            let mut sum = 0.0f32;
            for score in &mut prob_row[..=i] {
                let e = (*score - max_score).exp();
                *score = e;
                sum += e;
            }
            let inv = 1.0 / sum.max(1e-20);
            let out_head = &mut out[i * d + hoff..i * d + hoff + hd];
            for j in 0..=i {
                prob_row[j] *= inv;
                let p = prob_row[j];
                let v_head = &v[j * d + hoff..j * d + hoff + hd];
                for (dst, &vv) in out_head.iter_mut().zip(v_head) {
                    *dst += p * vv;
                }
            }
        }
    }
    give_back_head_scratch(kt);
}

/// Reference causal multi-head attention backward pass matching `model.rs`.
pub fn attention_backward_reference_into(
    dout: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    probs: &[f32],
    t: usize,
    d: usize,
    n_head: usize,
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    dp: &mut [f32],
) {
    assert_eq!(dout.len(), t * d);
    assert_eq!(q.len(), t * d);
    assert_eq!(k.len(), t * d);
    assert_eq!(v.len(), t * d);
    assert_eq!(probs.len(), n_head * t * t);
    assert_eq!(dq.len(), t * d);
    assert_eq!(dk.len(), t * d);
    assert_eq!(dv.len(), t * d);
    assert_eq!(dp.len(), t);
    assert!(n_head > 0 && d % n_head == 0);
    dq.fill(0.0);
    dk.fill(0.0);
    dv.fill(0.0);
    dp.fill(0.0);

    let hd = d / n_head;
    let scale = 1.0 / (hd as f32).sqrt();
    for h in 0..n_head {
        let hoff = h * hd;
        for i in 0..t {
            dp[..=i].fill(0.0);
            for j in 0..=i {
                let p = probs[(h * t + i) * t + j];
                for z in 0..hd {
                    let go = dout[i * d + hoff + z];
                    dp[j] += go * v[j * d + hoff + z];
                    dv[j * d + hoff + z] += p * go;
                }
            }
            let mut dot = 0.0;
            for j in 0..=i {
                dot += dp[j] * probs[(h * t + i) * t + j];
            }
            for j in 0..=i {
                let p = probs[(h * t + i) * t + j];
                let ds = p * (dp[j] - dot) * scale;
                for z in 0..hd {
                    let qi = q[i * d + hoff + z];
                    let kj = k[j * d + hoff + z];
                    dq[i * d + hoff + z] += ds * kj;
                    dk[j * d + hoff + z] += ds * qi;
                }
            }
        }
    }
}

/// Slice-based attention backward preserving the exact `h -> i -> j -> z` order.
pub fn attention_backward_row_slices_into(
    dout: &[f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    probs: &[f32],
    t: usize,
    d: usize,
    n_head: usize,
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    dp: &mut [f32],
) {
    assert_eq!(dout.len(), t * d);
    assert_eq!(q.len(), t * d);
    assert_eq!(k.len(), t * d);
    assert_eq!(v.len(), t * d);
    assert_eq!(probs.len(), n_head * t * t);
    assert_eq!(dq.len(), t * d);
    assert_eq!(dk.len(), t * d);
    assert_eq!(dv.len(), t * d);
    assert_eq!(dp.len(), t);
    assert!(n_head > 0 && d % n_head == 0);
    dq.fill(0.0);
    dk.fill(0.0);
    dv.fill(0.0);
    dp.fill(0.0);

    let hd = d / n_head;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut vt = take_head_scratch(hd * t);
    for h in 0..n_head {
        let hoff = h * hd;
        transpose_head_into(v, t, d, hoff, hd, &mut vt);
        for i in 0..t {
            dp[..=i].fill(0.0);
            let dout_head = &dout[i * d + hoff..i * d + hoff + hd];
            let q_head = &q[i * d + hoff..i * d + hoff + hd];
            let prob_start = (h * t + i) * t;
            let prob_row = &probs[prob_start..prob_start + t];

            causal_scores_from_transposed(dout_head, &vt, t, &mut dp[..=i]);
            for j in 0..=i {
                let p = prob_row[j];
                let dv_head = &mut dv[j * d + hoff..j * d + hoff + hd];
                for (dst, &go) in dv_head.iter_mut().zip(dout_head) {
                    *dst += p * go;
                }
            }

            let mut dot = 0.0f32;
            for j in 0..=i {
                dot += dp[j] * prob_row[j];
            }

            let dq_head = &mut dq[i * d + hoff..i * d + hoff + hd];
            for j in 0..=i {
                let p = prob_row[j];
                let ds = p * (dp[j] - dot) * scale;
                let k_head = &k[j * d + hoff..j * d + hoff + hd];
                let dk_head = &mut dk[j * d + hoff..j * d + hoff + hd];
                for z in 0..hd {
                    let qi = q_head[z];
                    let kj = k_head[z];
                    dq_head[z] += ds * kj;
                    dk_head[z] += ds * qi;
                }
            }
        }
    }
    give_back_head_scratch(vt);
}

/// Environment variable that selects the kernel numeric mode (ADR 0002).
pub const KERNELS_ENV: &str = "AURALIS_KERNELS";

/// Numeric mode of the tolerant kernels (ADR 0002).
///
/// `Exact` (the default) keeps every kernel bitwise equal to its scalar
/// reference. `Fast` lets the kernels that declare a tolerance use it: the
/// GELU `tanh` ([`tanh_fast`]) and, only in builds compiled with FMA, the
/// fused multiply-add matmul tile. Both modes are deterministic: the same
/// binary and input give the same bits on every run and thread count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelMode {
    Exact,
    Fast,
}

impl KernelMode {
    pub fn id(self) -> &'static str {
        match self {
            KernelMode::Exact => "exact",
            KernelMode::Fast => "fast",
        }
    }

    /// `None`, `exact` and `reference` select `Exact`; `fast` selects
    /// `Fast`. Anything else is an error rather than a silent default.
    pub fn parse(value: Option<&str>) -> Result<KernelMode, String> {
        match value.map(str::trim) {
            None | Some("") | Some("exact") | Some("reference") => Ok(KernelMode::Exact),
            Some("fast") => Ok(KernelMode::Fast),
            Some(other) => Err(format!(
                "{KERNELS_ENV}={other:?} no es válido; usa exact, reference o fast"
            )),
        }
    }

    /// Reads [`KERNELS_ENV`].
    pub fn from_env() -> Result<KernelMode, String> {
        KernelMode::parse(std::env::var(KERNELS_ENV).ok().as_deref())
    }
}

/// Whether this build has the FMA matmul tile available to `Fast` mode.
pub const FMA_AVAILABLE: bool = cfg!(target_feature = "fma");

static KERNEL_MODE_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Current process-wide kernel mode; `Exact` until [`set_kernel_mode`].
pub fn kernel_mode() -> KernelMode {
    if KERNEL_MODE_FAST.load(std::sync::atomic::Ordering::Relaxed) {
        KernelMode::Fast
    } else {
        KernelMode::Exact
    }
}

/// Sets the process-wide kernel mode. Set it once at startup, before any
/// training or evaluation, so a whole run uses one mode.
pub fn set_kernel_mode(mode: KernelMode) {
    KERNEL_MODE_FAST.store(mode == KernelMode::Fast, std::sync::atomic::Ordering::Relaxed);
}

/// Declared maximum absolute error of [`tanh_fast`] against the exact
/// `tanh`, for every finite `f32` input (ADR 0002). Measured maximum: about
/// 4.5e-7.
pub const TANH_FAST_MAX_ABS_ERROR: f32 = 1e-6;

/// Rational approximation of `tanh` for `Fast` mode: a degree-13 odd
/// numerator over a degree-6 even denominator, with the input clamped to
/// `±7.905311`, where `tanh` already rounds to `±1` in `f32`. Branch-free, so
/// loops over it vectorize. Error at most [`TANH_FAST_MAX_ABS_ERROR`].
#[inline]
pub fn tanh_fast(x: f32) -> f32 {
    const CLAMP: f32 = 7.905_311;
    const A1: f32 = 4.893_524_6e-3;
    const A3: f32 = 6.372_619_3e-4;
    const A5: f32 = 1.485_722_4e-5;
    const A7: f32 = 5.122_297e-8;
    const A9: f32 = -8.604_672e-11;
    const A11: f32 = 2.000_188e-13;
    const A13: f32 = -2.760_768_5e-16;
    const B0: f32 = 4.893_525e-3;
    const B2: f32 = 2.268_434_6e-3;
    const B4: f32 = 1.185_347e-4;
    const B6: f32 = 1.198_258_4e-6;
    let x = x.clamp(-CLAMP, CLAMP);
    let x2 = x * x;
    let p = x * (A1 + x2 * (A3 + x2 * (A5 + x2 * (A7 + x2 * (A9 + x2 * (A11 + x2 * A13))))));
    let q = B0 + x2 * (B2 + x2 * (B4 + x2 * B6));
    p / q
}

/// Declared bound of the FMA matmul tile against the exact tile, per output
/// cell (ADR 0002): `|fast - exact| <= inner * FMA_MATMUL_REL_BOUND *
/// sum_k |a[i][k] * b[k][j]|`. Each step of either loop rounds once or twice
/// by at most 2^-24 relative; the bound allows one unit per step.
pub const FMA_MATMUL_REL_BOUND: f32 = 1.0 / 16_777_216.0;

/// Register-tile height and width of [`matmul_tiled_into`].
///
/// Chosen at compile time for the register file: with AVX (16 registers of
/// 8 floats) a 6 x 16 block uses 12 accumulators, enough to hide add latency;
/// with SSE2 only (16 registers of 4 floats) a 2 x 16 block already fills it
/// and larger ones spill. The tile shape never changes the per-cell order, so
/// both builds give the same bits.
#[cfg(target_feature = "avx")]
pub const TILE_ROWS: usize = 6;
#[cfg(not(target_feature = "avx"))]
pub const TILE_ROWS: usize = 2;
pub const TILE_COLS: usize = 16;

/// Height of the narrower tile used for rows left over after the
/// `TILE_ROWS` blocks, before the single-row tail.
const EDGE_TILE_ROWS: usize = 2;

/// `A * B` with a `TILE_ROWS x TILE_COLS` block of `out` kept in registers
/// while `k` runs, bit-for-bit equal to [`matmul_reference_into`].
///
/// Every output cell starts at `0.0` and adds `a[i][k] * b[k][j]` for
/// `k = 0..inner` in ascending order, exactly like the reference and
/// [`matmul_row_slices_into`]. The tile only avoids loading and storing the
/// output row on every `k`. Rows left over after the full tiles use a
/// two-row tile, then the row-slice loop, all with the same per-cell order.
pub fn matmul_tiled_into(
    a: &[f32],
    rows: usize,
    inner: usize,
    b: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    assert_eq!(a.len(), rows * inner);
    assert_eq!(b.len(), inner * cols);
    assert_eq!(out.len(), rows * cols);
    if FMA_AVAILABLE && kernel_mode() == KernelMode::Fast {
        matmul_tiles::<true>(a, rows, inner, b, cols, out);
    } else {
        matmul_tiles::<false>(a, rows, inner, b, cols, out);
    }
}

/// The tile loop of [`matmul_tiled_into`]; `FMA` fuses each multiply-add
/// (`Fast` mode in FMA builds) and is otherwise the exact order.
fn matmul_tiles<const FMA: bool>(
    a: &[f32],
    rows: usize,
    inner: usize,
    b: &[f32],
    cols: usize,
    out: &mut [f32],
) {
    let full_rows = rows - rows % TILE_ROWS;
    for i in (0..full_rows).step_by(TILE_ROWS) {
        tile_row_block::<TILE_ROWS, FMA>(a, inner, b, cols, out, i);
    }
    let mut i = full_rows;
    if TILE_ROWS > EDGE_TILE_ROWS {
        while i + EDGE_TILE_ROWS <= rows {
            tile_row_block::<EDGE_TILE_ROWS, FMA>(a, inner, b, cols, out, i);
            i += EDGE_TILE_ROWS;
        }
    }
    for r in i..rows {
        row_slice_tail(a, inner, b, cols, out, r, 0);
    }
}

/// Output rows `i..i + R`: `R x TILE_COLS` register tiles across the full
/// column blocks, then the row-slice loop for the remaining columns.
fn tile_row_block<const R: usize, const FMA: bool>(
    a: &[f32],
    inner: usize,
    b: &[f32],
    cols: usize,
    out: &mut [f32],
    i: usize,
) {
    let full_cols = cols - cols % TILE_COLS;
    for j in (0..full_cols).step_by(TILE_COLS) {
        let mut acc = [[0.0f32; TILE_COLS]; R];
        for k in 0..inner {
            let b_tile: &[f32; TILE_COLS] = b[k * cols + j..k * cols + j + TILE_COLS]
                .try_into()
                .expect("tile slice has TILE_COLS elements");
            for (r, acc_row) in acc.iter_mut().enumerate() {
                let av = a[(i + r) * inner + k];
                if FMA {
                    for (dst, &w) in acc_row.iter_mut().zip(b_tile) {
                        *dst = av.mul_add(w, *dst);
                    }
                } else {
                    for (dst, &w) in acc_row.iter_mut().zip(b_tile) {
                        *dst += av * w;
                    }
                }
            }
        }
        for (r, acc_row) in acc.iter().enumerate() {
            out[(i + r) * cols + j..(i + r) * cols + j + TILE_COLS].copy_from_slice(acc_row);
        }
    }
    if full_cols < cols {
        for r in i..i + R {
            row_slice_tail(a, inner, b, cols, out, r, full_cols);
        }
    }
}

/// Columns `from..cols` of output row `r`, row-slice order (0.0, then k up).
fn row_slice_tail(a: &[f32], inner: usize, b: &[f32], cols: usize, out: &mut [f32], r: usize, from: usize) {
    let out_row = &mut out[r * cols + from..(r + 1) * cols];
    out_row.fill(0.0);
    for k in 0..inner {
        let av = a[r * inner + k];
        for (dst, &w) in out_row.iter_mut().zip(&b[k * cols + from..(k + 1) * cols]) {
            *dst += av * w;
        }
    }
}

/// Rows below which the transposed/axpy kernels fall back to the dot-product
/// form: with very few rows the transpose costs more than it saves.
pub const AXPY_MIN_ROWS: usize = 4;

/// `dY * B^T` in axpy form over a transposed copy of `B`, bit-for-bit equal to
/// [`matmul_b_t_reference_into`].
///
/// Every output cell starts at `0.0` and adds `dy[i][j] * b[k][j]` for
/// `j = 0..out_cols` in ascending order, exactly like the dot-product
/// reference. Only the loop nest changes: the innermost loop runs over
/// independent output cells (`k`), so it vectorizes without reassociating any
/// sum.
pub fn matmul_b_t_axpy_into(
    dy: &[f32],
    rows: usize,
    out_cols: usize,
    b: &[f32],
    result_cols: usize,
    out: &mut [f32],
) {
    assert_eq!(dy.len(), rows * out_cols);
    assert_eq!(b.len(), result_cols * out_cols);
    assert_eq!(out.len(), rows * result_cols);
    if rows < AXPY_MIN_ROWS {
        return matmul_b_t_row_slices_into(dy, rows, out_cols, b, result_cols, out);
    }
    // dY (rows x out_cols) * B^T (out_cols x result_cols): per cell, 0.0 then
    // j ascending, the same order as the dot-product reference.
    with_scratch(Some((b, result_cols, out_cols)), 0, |bt, _| {
        matmul_tiled_into(dy, rows, out_cols, bt, result_cols, out);
    })
}

/// Additive `dY * B^T`, bit-for-bit equal to [`matmul_b_t_reference_add_into`]:
/// each cell's sum is built from `0.0` in a scratch row and then added once.
pub fn matmul_b_t_axpy_add_into(
    dy: &[f32],
    rows: usize,
    out_cols: usize,
    b: &[f32],
    result_cols: usize,
    out: &mut [f32],
) {
    assert_eq!(dy.len(), rows * out_cols);
    assert_eq!(b.len(), result_cols * out_cols);
    assert_eq!(out.len(), rows * result_cols);
    if rows < AXPY_MIN_ROWS {
        return matmul_b_t_row_slices_add_into(dy, rows, out_cols, b, result_cols, out);
    }
    with_scratch(Some((b, result_cols, out_cols)), rows * result_cols, |bt, sums| {
        matmul_tiled_into(dy, rows, out_cols, bt, result_cols, sums);
        for (dst, &s) in out.iter_mut().zip(sums.iter()) {
            *dst += s;
        }
    })
}

/// Additive `A^T * dY` into `dB`, bit-for-bit equal to
/// [`matmul_grad_b_reference`] (which walks `A` by columns).
///
/// Each cell's sum is accumulated from `0.0` over `i` in ascending order in a
/// zeroed scratch, row by row (contiguous, vectorizable), and then added to
/// `dB` once.
pub fn matmul_grad_b_rowwise_add(
    a: &[f32],
    rows: usize,
    inner: usize,
    dy: &[f32],
    cols: usize,
    db: &mut [f32],
) {
    assert_eq!(a.len(), rows * inner);
    assert_eq!(dy.len(), rows * cols);
    assert_eq!(db.len(), inner * cols);
    // A^T (inner x rows) * dY (rows x cols): per cell, 0.0 then i ascending,
    // the same order as the column-walking reference.
    with_scratch(Some((a, rows, inner)), inner * cols, |at, sums| {
        matmul_tiled_into(at, inner, rows, dy, cols, sums);
        for (dst, &s) in db.iter_mut().zip(sums.iter()) {
            *dst += s;
        }
    })
}

/// `A^T * dY` into a zeroed `dB`, bit-for-bit equal to
/// [`matmul_grad_b_rowwise_zeroed`] (per cell: 0.0, then `i` ascending).
pub fn matmul_grad_b_tiled_zeroed(
    a: &[f32],
    rows: usize,
    inner: usize,
    dy: &[f32],
    cols: usize,
    db: &mut [f32],
) {
    assert_eq!(a.len(), rows * inner);
    assert_eq!(dy.len(), rows * cols);
    assert_eq!(db.len(), inner * cols);
    debug_assert!(db.iter().all(|&x| x == 0.0));
    with_scratch(Some((a, rows, inner)), 0, |at, _| {
        matmul_tiled_into(at, inner, rows, dy, cols, db);
    })
}

thread_local! {
    /// Per-thread scratch for the axpy kernels: a transposed `B` and a sums
    /// buffer. Reused across calls so large temporaries are not reallocated
    /// (and page-faulted) on every matmul, nor contended between threads.
    static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Runs `f(transposed_b, sums)` with per-thread buffers resized (and the sums
/// zeroed) for this call. Falls back to fresh buffers if re-entered.
fn with_scratch<R>(b: Option<(&[f32], usize, usize)>, sums_len: usize, f: impl FnOnce(&[f32], &mut [f32]) -> R) -> R {
    let run = |bt: &mut Vec<f32>, sums: &mut Vec<f32>| {
        if let Some((m, rows, cols)) = b {
            bt.resize(rows * cols, 0.0);
            for r in 0..rows {
                for (c, &x) in m[r * cols..(r + 1) * cols].iter().enumerate() {
                    bt[c * rows + r] = x;
                }
            }
        } else {
            bt.clear();
        }
        sums.clear();
        sums.resize(sums_len, 0.0);
        f(bt, sums)
    };
    SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => {
            let (bt, sums) = &mut *guard;
            run(bt, sums)
        }
        Err(_) => run(&mut Vec::new(), &mut Vec::new()),
    })
}

/// Reference gradient for the right-hand matrix in `A * B`.
///
/// Adds `A^T * dY` into `dB`. This preserves the original scalar loop order.
pub fn matmul_grad_b_reference(
    a: &[f32],
    rows: usize,
    inner: usize,
    dy: &[f32],
    cols: usize,
    db: &mut [f32],
) {
    assert_eq!(a.len(), rows * inner);
    assert_eq!(dy.len(), rows * cols);
    assert_eq!(db.len(), inner * cols);

    for k in 0..inner {
        for j in 0..cols {
            let mut s = 0.0f32;
            for i in 0..rows {
                s += a[i * inner + k] * dy[i * cols + j];
            }
            db[k * cols + j] += s;
        }
    }
}

/// Cache-friendly `A^T * dY` for a zeroed `dB` buffer.
///
/// For every output cell, rows are still accumulated in ascending `i` order,
/// exactly like [`matmul_grad_b_reference`]. The loop nest is reordered across
/// independent output cells so `dY` and each `dB` row are traversed contiguously.
///
/// Engine's backward workspace clears every parameter-gradient buffer before a
/// sample, so this zeroed-output contract matches the hot path we want to test.
pub fn matmul_grad_b_rowwise_zeroed(
    a: &[f32],
    rows: usize,
    inner: usize,
    dy: &[f32],
    cols: usize,
    db: &mut [f32],
) {
    assert_eq!(a.len(), rows * inner);
    assert_eq!(dy.len(), rows * cols);
    assert_eq!(db.len(), inner * cols);
    debug_assert!(db.iter().all(|&x| x == 0.0));

    for i in 0..rows {
        let a_row = &a[i * inner..(i + 1) * inner];
        let dy_row = &dy[i * cols..(i + 1) * cols];
        for k in 0..inner {
            let av = a_row[k];
            let db_row = &mut db[k * cols..(k + 1) * cols];
            for j in 0..cols {
                db_row[j] += av * dy_row[j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        attention_backward_reference_into, attention_backward_row_slices_into,
        attention_forward_reference_into, attention_forward_row_slices_into,
        matmul_b_t_reference_add_into, matmul_b_t_reference_into,
        matmul_b_t_row_slices_add_into, matmul_b_t_row_slices_into,
        matmul_grad_b_reference, matmul_grad_b_rowwise_zeroed, matmul_reference_into,
        matmul_row_slices_into, matmul_b_t_axpy_into, matmul_b_t_axpy_add_into,
        matmul_grad_b_rowwise_add, AXPY_MIN_ROWS, matmul_tiled_into, matmul_grad_b_tiled_zeroed,
        TILE_COLS, TILE_ROWS,
    };

    #[test]
    fn tiled_matmul_is_bitwise_equal_to_the_reference_on_every_edge() {
        let mut shapes: Vec<(usize, usize, usize)> = SHAPES.to_vec();
        // Full tiles, partial row tile, partial column tile, both, and tiny.
        shapes.extend([
            (TILE_ROWS * 3, 9, TILE_COLS * 2),
            (TILE_ROWS * 3 + 1, 9, TILE_COLS * 2),
            (TILE_ROWS * 2, 5, TILE_COLS * 2 + 3),
            (TILE_ROWS * 2 + 1, 5, TILE_COLS + 7),
            // Leftover rows that take the two-row edge tile and the tail.
            (TILE_ROWS * 2 + 2, 7, TILE_COLS * 2),
            (TILE_ROWS * 2 + 3, 7, TILE_COLS + 5),
            (TILE_ROWS + 5, 4, TILE_COLS * 3),
            (128, 11, 64),
            (1, 1, 1),
            (TILE_ROWS, 0, TILE_COLS),
        ]);
        for (n, &(rows, inner, cols)) in shapes.iter().enumerate() {
            let a = data(rows * inner, n + 7);
            let b = data(inner * cols, n + 31);
            let mut want = vec![0.0; rows * cols];
            let mut got = vec![f32::NAN; rows * cols];
            matmul_reference_into(&a, rows, inner, &b, cols, &mut want);
            matmul_tiled_into(&a, rows, inner, &b, cols, &mut got);
            assert_eq!(bits(&got), bits(&want), "{rows}x{inner}x{cols}");

            let mut zeroed_want = vec![0.0; inner * cols];
            let mut zeroed_got = vec![0.0; inner * cols];
            let dy = data(rows * cols, n + 5);
            matmul_grad_b_rowwise_zeroed(&a, rows, inner, &dy, cols, &mut zeroed_want);
            matmul_grad_b_tiled_zeroed(&a, rows, inner, &dy, cols, &mut zeroed_got);
            assert_eq!(bits(&zeroed_got), bits(&zeroed_want), "grad_b zeroed {rows}x{inner}x{cols}");
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    const SHAPES: [(usize, usize, usize); 8] =
        [(1, 7, 5), (3, 4, 9), (4, 1, 1), (5, 33, 17), (16, 64, 48), (31, 7, 129), (128, 32, 96), (64, 256, 100)];

    #[test]
    fn axpy_b_t_is_bitwise_equal_to_the_dot_product_reference() {
        for (n, &(rows, out_cols, result_cols)) in SHAPES.iter().enumerate() {
            let dy = data(rows * out_cols, n + 1);
            let b = data(result_cols * out_cols, n + 50);
            let mut want = vec![0.0; rows * result_cols];
            let mut got = vec![f32::NAN; rows * result_cols];
            matmul_b_t_reference_into(&dy, rows, out_cols, &b, result_cols, &mut want);
            matmul_b_t_axpy_into(&dy, rows, out_cols, &b, result_cols, &mut got);
            assert_eq!(bits(&got), bits(&want), "{rows}x{out_cols}x{result_cols}");

            let start = data(rows * result_cols, n + 90);
            let (mut want, mut got) = (start.clone(), start);
            matmul_b_t_reference_add_into(&dy, rows, out_cols, &b, result_cols, &mut want);
            matmul_b_t_axpy_add_into(&dy, rows, out_cols, &b, result_cols, &mut got);
            assert_eq!(bits(&got), bits(&want), "add {rows}x{out_cols}x{result_cols}");
        }
        assert!(SHAPES.iter().any(|s| s.0 < AXPY_MIN_ROWS) && SHAPES.iter().any(|s| s.0 >= AXPY_MIN_ROWS));
    }

    #[test]
    fn rowwise_grad_b_add_is_bitwise_equal_to_the_column_reference() {
        for (n, &(rows, inner, cols)) in SHAPES.iter().enumerate() {
            let a = data(rows * inner, n + 3);
            let dy = data(rows * cols, n + 70);
            let start = data(inner * cols, n + 11);
            let (mut want, mut got) = (start.clone(), start);
            matmul_grad_b_reference(&a, rows, inner, &dy, cols, &mut want);
            matmul_grad_b_rowwise_add(&a, rows, inner, &dy, cols, &mut got);
            assert_eq!(bits(&got), bits(&want), "{rows}x{inner}x{cols}");
        }
    }

    #[test]
    fn axpy_kernels_keep_non_finite_values_like_the_reference() {
        let (rows, out_cols, result_cols) = (6, 5, 4);
        let mut dy = data(rows * out_cols, 1);
        dy[7] = f32::INFINITY;
        let b = data(result_cols * out_cols, 2);
        let mut want = vec![0.0; rows * result_cols];
        let mut got = vec![0.0; rows * result_cols];
        matmul_b_t_reference_into(&dy, rows, out_cols, &b, result_cols, &mut want);
        matmul_b_t_axpy_into(&dy, rows, out_cols, &b, result_cols, &mut got);
        assert_eq!(bits(&got), bits(&want));
    }

    fn data(n: usize, salt: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let raw = ((i * 37 + salt * 19 + i / 3) % 101) as f32;
                (raw - 50.0) / 31.0
            })
            .collect()
    }

    fn assert_grad_b_exact(rows: usize, inner: usize, cols: usize) {
        let a = data(rows * inner, 1);
        let dy = data(rows * cols, 7);
        let mut reference = vec![0.0; inner * cols];
        let mut rowwise = vec![0.0; inner * cols];

        matmul_grad_b_reference(&a, rows, inner, &dy, cols, &mut reference);
        matmul_grad_b_rowwise_zeroed(&a, rows, inner, &dy, cols, &mut rowwise);

        assert_eq!(rowwise, reference);
    }

    fn assert_matmul_exact(rows: usize, inner: usize, cols: usize) {
        let a = data(rows * inner, 3);
        let b = data(inner * cols, 13);
        let mut reference = vec![f32::NAN; rows * cols];
        let mut sliced = vec![f32::NAN; rows * cols];

        matmul_reference_into(&a, rows, inner, &b, cols, &mut reference);
        matmul_row_slices_into(&a, rows, inner, &b, cols, &mut sliced);

        assert_eq!(sliced, reference);
    }

    fn assert_matmul_b_t_exact(rows: usize, out_cols: usize, result_cols: usize) {
        let dy = data(rows * out_cols, 5);
        let b = data(result_cols * out_cols, 23);
        let mut reference = vec![f32::NAN; rows * result_cols];
        let mut sliced = vec![f32::NAN; rows * result_cols];
        matmul_b_t_reference_into(&dy, rows, out_cols, &b, result_cols, &mut reference);
        matmul_b_t_row_slices_into(&dy, rows, out_cols, &b, result_cols, &mut sliced);
        assert_eq!(sliced, reference);

        let initial = data(rows * result_cols, 31);
        let mut reference_add = initial.clone();
        let mut sliced_add = initial;
        matmul_b_t_reference_add_into(
            &dy,
            rows,
            out_cols,
            &b,
            result_cols,
            &mut reference_add,
        );
        matmul_b_t_row_slices_add_into(
            &dy,
            rows,
            out_cols,
            &b,
            result_cols,
            &mut sliced_add,
        );
        assert_eq!(sliced_add, reference_add);
    }

    fn assert_attention_forward_exact(t: usize, d: usize, n_head: usize) {
        let q = data(t * d, 37);
        let k = data(t * d, 41);
        let v = data(t * d, 43);
        let mut reference_out = vec![f32::NAN; t * d];
        let mut sliced_out = vec![f32::NAN; t * d];
        let mut reference_probs = vec![f32::NAN; n_head * t * t];
        let mut sliced_probs = vec![f32::NAN; n_head * t * t];

        attention_forward_reference_into(
            &q,
            &k,
            &v,
            t,
            d,
            n_head,
            &mut reference_out,
            &mut reference_probs,
        );
        attention_forward_row_slices_into(
            &q,
            &k,
            &v,
            t,
            d,
            n_head,
            &mut sliced_out,
            &mut sliced_probs,
        );

        assert_eq!(sliced_probs, reference_probs);
        assert_eq!(sliced_out, reference_out);
    }

    fn assert_attention_backward_exact(t: usize, d: usize, n_head: usize) {
        let q = data(t * d, 37);
        let k = data(t * d, 41);
        let v = data(t * d, 43);
        let dout = data(t * d, 47);
        let mut forward_out = vec![0.0; t * d];
        let mut probs = vec![0.0; n_head * t * t];
        attention_forward_reference_into(
            &q,
            &k,
            &v,
            t,
            d,
            n_head,
            &mut forward_out,
            &mut probs,
        );

        let mut reference_dq = vec![f32::NAN; t * d];
        let mut reference_dk = vec![f32::NAN; t * d];
        let mut reference_dv = vec![f32::NAN; t * d];
        let mut reference_dp = vec![f32::NAN; t];
        let mut sliced_dq = vec![f32::NAN; t * d];
        let mut sliced_dk = vec![f32::NAN; t * d];
        let mut sliced_dv = vec![f32::NAN; t * d];
        let mut sliced_dp = vec![f32::NAN; t];

        attention_backward_reference_into(
            &dout,
            &q,
            &k,
            &v,
            &probs,
            t,
            d,
            n_head,
            &mut reference_dq,
            &mut reference_dk,
            &mut reference_dv,
            &mut reference_dp,
        );
        attention_backward_row_slices_into(
            &dout,
            &q,
            &k,
            &v,
            &probs,
            t,
            d,
            n_head,
            &mut sliced_dq,
            &mut sliced_dk,
            &mut sliced_dv,
            &mut sliced_dp,
        );

        assert_eq!(sliced_dq, reference_dq);
        assert_eq!(sliced_dk, reference_dk);
        assert_eq!(sliced_dv, reference_dv);
        assert_eq!(sliced_dp, reference_dp);
    }

    #[test]
    fn rowwise_grad_b_kernel_matches_reference_bit_for_bit() {
        for (rows, inner, cols) in [
            (1, 1, 1),
            (4, 3, 5),
            (7, 8, 3),
            (32, 32, 32),
            (32, 32, 96),
            (32, 96, 32),
            (32, 32, 100),
        ] {
            assert_grad_b_exact(rows, inner, cols);
        }
    }

    #[test]
    fn row_slice_matmul_matches_reference_bit_for_bit() {
        for (rows, inner, cols) in [
            (1, 1, 1),
            (4, 3, 5),
            (7, 8, 3),
            (32, 32, 32),
            (32, 32, 96),
            (32, 96, 32),
            (32, 32, 100),
        ] {
            assert_matmul_exact(rows, inner, cols);
        }
    }

    #[test]
    fn row_slice_matmul_b_t_matches_reference_bit_for_bit() {
        for (rows, out_cols, result_cols) in [
            (1, 1, 1),
            (4, 3, 5),
            (7, 8, 3),
            (32, 100, 32),
            (32, 32, 96),
            (32, 96, 32),
            (32, 32, 32),
        ] {
            assert_matmul_b_t_exact(rows, out_cols, result_cols);
        }
    }

    #[test]
    fn row_slice_attention_forward_matches_reference_bit_for_bit() {
        for (t, d, n_head) in [(1, 4, 1), (4, 8, 2), (7, 8, 2), (32, 32, 4)] {
            assert_attention_forward_exact(t, d, n_head);
        }
    }

    #[test]
    fn row_slice_attention_backward_matches_reference_bit_for_bit() {
        for (t, d, n_head) in [(1, 4, 1), (4, 8, 2), (7, 8, 2), (32, 32, 4)] {
            assert_attention_backward_exact(t, d, n_head);
        }
    }

    #[test]
    fn reference_grad_b_keeps_additive_contract() {
        let rows = 3;
        let inner = 2;
        let cols = 4;
        let a = data(rows * inner, 2);
        let dy = data(rows * cols, 5);
        let mut once = vec![0.0; inner * cols];
        matmul_grad_b_reference(&a, rows, inner, &dy, cols, &mut once);

        let mut twice = once.clone();
        matmul_grad_b_reference(&a, rows, inner, &dy, cols, &mut twice);
        for (a, b) in twice.iter().zip(&once) {
            assert_eq!(*a, *b + *b);
        }
    }
}
