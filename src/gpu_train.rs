//! #68 second slice: the full training step of the reference model (the C1
//! configuration) on the GPU — forward, mean cross-entropy and backward —
//! producing the same mean minibatch loss and gradient as
//! [`crate::batch::backward_batch_into`], within a declared tolerance.
//!
//! Supported model: LayerNorm, learned absolute positions, dense multi-head
//! attention (`n_kv_head == n_head`, no window), no recurrence or memory. Any
//! other configuration is refused, never approximated.
//!
//! Layout: every f32 lives in one storage buffer — parameters (in
//! [`Gpt::collect_params`] order), gradients in the same order, then the
//! activations of the step. Token ids and the per-token row lists for the
//! embedding gradient live in a u32 buffer. The step is a fixed list of
//! dispatches recorded once; a training step uploads the batch, replays it in
//! one submission and reads the gradient back.
//!
//! Numerics (ADR 0002): every value is computed by one GPU thread that sums in
//! a fixed order, so a step is deterministic for a given GPU and driver. The
//! sums are ordered differently from the CPU path (the batch is one matrix,
//! not sequence by sequence), so this path is *tolerant*: `tests/gpu_train.rs`
//! compares loss and every gradient against the exact CPU path with
//! [`GPU_TRAIN_LOSS_REL_TOL`] and [`GPU_TRAIN_GRAD_TOL`].

use crate::gpu_wgpu::{GpuContext, GpuError};
use crate::model::{Gpt, NormalizationKind};
use crate::position::PositionKind;

/// Declared relative tolerance of the GPU minibatch loss against the CPU one.
pub const GPU_TRAIN_LOSS_REL_TOL: f32 = 1e-5;

/// Declared gradient tolerance: per element,
/// `|gpu - cpu| <= GPU_TRAIN_GRAD_TOL * (|cpu| + max_abs(cpu tensor))`.
pub const GPU_TRAIN_GRAD_TOL: f32 = 1e-4;

const NONE: u32 = u32::MAX;
/// Products with at least this many 128×128 output tiles use `matmul_big`.
const MATMUL_BIG_TILES: u32 = 8;

/// Workgroups of the first stage of the gradient norm.
const NORM_PARTS: u32 = 512;

/// Products whose output takes fewer 64×64 workgroups than this split `k`
/// into chunks (split-K), so long-`k` gradient products still fill the GPU.
const SPLIT_K_BELOW: u32 = 256;
/// Shortest `k` chunk worth a split.
const SPLIT_K_MIN_CHUNK: u32 = 256;
/// f32 slots for split-K partial products.
const SPLIT_K_SCRATCH: u32 = 1 << 21;

/// Split-K plan for a product with `tiles` output workgroups, inner size
/// `inner`, `cells` outputs and `scratch` f32 slots for partial products:
/// `(chunks, chunk)`, with `chunk` a multiple of
/// the 16-wide k block. `(1, 0)` means no split.
fn split_k(tiles: u32, inner: u32, cells: u32, scratch: u32) -> (u32, u32) {
    if tiles >= SPLIT_K_BELOW || inner < 2 * SPLIT_K_MIN_CHUNK {
        return (1, 0);
    }
    let want = SPLIT_K_BELOW.div_ceil(tiles);
    let most = (inner / SPLIT_K_MIN_CHUNK).min(scratch / cells.max(1));
    let chunks = want.min(most);
    if chunks < 2 {
        return (1, 0);
    }
    let chunk = inner.div_ceil(chunks).div_ceil(16) * 16;
    (inner.div_ceil(chunk), chunk)
}
const WG: u32 = 64;

const TRAIN_WGSL: &str = r#"
struct U { a: vec4<u32>, b: vec4<u32>, c: vec4<u32>, d: vec4<u32> }

// The step's f32 tensors live in up to seven storage buffers (each at most
// 2 GiB). An offset's top 3 bits pick the buffer, the low 29 the element.
@group(0) @binding(0) var<storage, read_write> m0: array<f32>;
@group(0) @binding(1) var<storage, read_write> m1: array<f32>;
@group(0) @binding(2) var<storage, read_write> m2: array<f32>;
@group(0) @binding(3) var<storage, read_write> m3: array<f32>;
@group(0) @binding(6) var<storage, read_write> m4: array<f32>;
@group(0) @binding(7) var<storage, read_write> m5: array<f32>;
@group(0) @binding(8) var<storage, read_write> m6: array<f32>;
@group(0) @binding(4) var<storage, read> ints: array<u32>;
@group(0) @binding(5) var<uniform> u: U;

fn ld(o: u32) -> f32 {
    let i = o & 0x1fffffffu;
    switch (o >> 29u) {
        case 0u: { return m0[i]; }
        case 1u: { return m1[i]; }
        case 2u: { return m2[i]; }
        case 3u: { return m3[i]; }
        case 4u: { return m4[i]; }
        case 5u: { return m5[i]; }
        default: { return m6[i]; }
    }
}
fn st(o: u32, v: f32) {
    let i = o & 0x1fffffffu;
    switch (o >> 29u) {
        case 0u: { m0[i] = v; }
        case 1u: { m1[i] = v; }
        case 2u: { m2[i] = v; }
        case 3u: { m3[i] = v; }
        case 4u: { m4[i] = v; }
        case 5u: { m5[i] = v; }
        default: { m6[i] = v; }
    }
}

const NONE: u32 = 0xffffffffu;

fn flat(g: vec3<u32>, n: vec3<u32>) -> u32 { return g.x + g.y * n.x * 64u; }

// ---- matmul: out = [add +] (A·B [+ bias]) [+ out]
// a = (rows, inner, cols, form) b = (a_off, b_off, o_off, bias_off)
// c = (add_off, accumulate, k_chunk, scratch) d = (chunks, scale bits or 0)
// Split-K: with scratch != NONE, workgroup z sums k in [z·k_chunk, (z+1)·k_chunk)
// into scratch and matmul_reduce adds the chunks in order, then the epilogue.
// Register-blocked: a 16×16 workgroup computes a 64×64 tile, each thread the
// 4×4 cells (l.y + 16r, l.x + 16c). Every cell still sums k = 0, 1, … in order.
const BM: u32 = 64u;
const BK: u32 = 16u;
var<workgroup> sa: array<f32, 1024>; // [BK][BM]
var<workgroup> sb: array<f32, 1024>; // [BK][BM]
// Column reductions (colsum, ln_bwd_params): a 16×16 workgroup owns 16
// columns; lane l.y sums rows l.y, l.y + 16, … and lane 0 adds the 16
// partial sums in order. Fixed order, so deterministic.
var<workgroup> red_a: array<array<f32, 16>, 16>;
var<workgroup> red_b: array<array<f32, 16>, 16>;

fn mm_a(i: u32, k: u32, ke: u32) -> f32 {
    if (i >= u.a.x || k >= ke) { return 0.0; }
    if (u.a.w == 2u) { return ld(u.b.x + k * u.a.x + i); }
    return ld(u.b.x + i * u.a.y + k);
}
fn mm_b(k: u32, j: u32, ke: u32) -> f32 {
    if (k >= ke || j >= u.a.z) { return 0.0; }
    if (u.a.w == 1u) { return ld(u.b.y + j * u.a.y + k); }
    return ld(u.b.y + k * u.a.z + j);
}
fn mm_store(i: u32, j: u32, acc: f32) {
    if (i >= u.a.x || j >= u.a.z) { return; }
    let o = u.b.z + i * u.a.z + j;
    var v = acc;
    // d.y: optional scale of the product (0 = none), before bias and adds.
    if (u.d.y != 0u) { v = v * bitcast<f32>(u.d.y); }
    if (u.b.w != NONE) { v = v + ld(u.b.w + j); }
    if (u.c.x != NONE) { v = ld(u.c.x + i * u.a.z + j) + v; }
    if (u.c.y == 1u) { v = ld(o) + v; }
    st(o, v);
}
@compute @workgroup_size(16, 16)
fn matmul(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let tid = l.y * 16u + l.x;
    let row0 = w.y * BM;
    let col0 = w.x * BM;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var kb = 0u;
    var ke = u.a.y;
    if (u.c.w != NONE) {
        kb = w.z * u.c.z;
        ke = min(u.a.y, kb + u.c.z);
    }
    let tiles = (ke - kb + BK - 1u) / BK;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k0 = kb + t * BK;
        for (var r = 0u; r < 4u; r = r + 1u) {
            let e = tid + r * 256u;
            // Walk memory contiguously in whichever layout A and B are stored.
            var ii = e / BK;
            var ka = e % BK;
            if (u.a.w == 2u) { ii = e % BM; ka = e / BM; }
            sa[ka * BM + ii] = mm_a(row0 + ii, k0 + ka, ke);
            var jj = e % BM;
            var kk_b = e / BM;
            if (u.a.w == 1u) { jj = e / BK; kk_b = e % BK; }
            sb[kk_b * BM + jj] = mm_b(k0 + kk_b, col0 + jj, ke);
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            let bo = kk * BM + l.x;
            let bv = vec4<f32>(sb[bo], sb[bo + 16u], sb[bo + 32u], sb[bo + 48u]);
            let ao = kk * BM + l.y;
            acc0 = acc0 + sa[ao] * bv;
            acc1 = acc1 + sa[ao + 16u] * bv;
            acc2 = acc2 + sa[ao + 32u] * bv;
            acc3 = acc3 + sa[ao + 48u] * bv;
        }
        workgroupBarrier();
    }
    let i = row0 + l.y;
    let j = col0 + l.x;
    for (var c = 0u; c < 4u; c = c + 1u) {
        mm_out(w.z, i, j + 16u * c, acc0[c]);
        mm_out(w.z, i + 16u, j + 16u * c, acc1[c]);
        mm_out(w.z, i + 32u, j + 16u * c, acc2[c]);
        mm_out(w.z, i + 48u, j + 16u * c, acc3[c]);
    }
}
fn mm_out(z: u32, i: u32, j: u32, acc: f32) {
    if (u.c.w == NONE) { mm_store(i, j, acc); return; }
    if (i >= u.a.x || j >= u.a.z) { return; }
    st(u.c.w + z * u.a.x * u.a.z + i * u.a.z + j, acc);
}
// Adds the split-K chunks of each cell in chunk order, then the epilogue.
@compute @workgroup_size(64)
fn matmul_reduce(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let k = flat(g, n);
    let cells = u.a.x * u.a.z;
    if (k >= cells) { return; }
    var acc = 0.0;
    for (var z = 0u; z < u.d.x; z = z + 1u) { acc = acc + ld(u.c.w + z * cells + k); }
    mm_store(k / u.a.z, k % u.a.z, acc);
}

// ---- optimizer on the GPU (resident training) ----
// Gradient norm in two fixed-order stages: workgroup w sums the squares of
// grads[w·chunk, (w+1)·chunk) (lane l takes every 256th, then a tree), and
// one workgroup adds the partial sums the same way.
var<workgroup> red: array<f32, 256>;
fn tree(l: u32) {
    for (var st = 128u; st > 0u; st = st >> 1u) {
        if (l < st) { red[l] = red[l] + red[l + st]; }
        workgroupBarrier();
    }
}
// a = (n, grads, parts, chunk)
@compute @workgroup_size(256)
fn sumsq_part(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let start = w.x * u.a.w;
    let end = min(u.a.x, start + u.a.w);
    var s = 0.0;
    for (var i = start + l.x; i < end; i = i + 256u) { let g = ld(u.a.y + i); s = s + g * g; }
    red[l.x] = s;
    workgroupBarrier();
    tree(l.x);
    if (l.x == 0u) { st(u.a.z + w.x, red[0]); }
}
// a = (parts_count, parts, out)
@compute @workgroup_size(256)
fn sumsq_final(@builtin(local_invocation_id) l: vec3<u32>) {
    var s = 0.0;
    for (var i = l.x; i < u.a.x; i = i + 256u) { s = s + ld(u.a.y + i); }
    red[l.x] = s;
    workgroupBarrier();
    tree(l.x);
    if (l.x == 0u) { st(u.a.z, red[0]); }
}
// Clipping and Adam, as crate::optim::Adam::update on clipped gradients.
// Parameters at 0. a = (n, m, v, norm²) b = (grads, prefix, prefix LR scale)
// c = (lr, β1, β2, ε) d = (1−β1ᵗ, 1−β2ᵗ, clip). Slots below `prefix` use lr × scale.
@compute @workgroup_size(64)
fn adam(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let i = flat(g, n);
    if (i >= u.a.x) { return; }
    let norm = sqrt(ld(u.a.w));
    let clip = bitcast<f32>(u.d.z);
    var gi = ld(u.b.x + i);
    if (norm > clip) { gi = gi * (clip / norm); }
    var lr = bitcast<f32>(u.c.x);
    if (i < u.b.y) { lr = lr * bitcast<f32>(u.b.z); }
    let b1 = bitcast<f32>(u.c.y);
    let b2 = bitcast<f32>(u.c.z);
    let eps = bitcast<f32>(u.c.w);
    let mi = b1 * ld(u.a.y + i) + (1.0 - b1) * gi;
    let vi = b2 * ld(u.a.z + i) + (1.0 - b2) * gi * gi;
    st(u.a.y + i, mi);
    st(u.a.z + i, vi);
    let mhat = mi / bitcast<f32>(u.d.x);
    let vhat = vi / bitcast<f32>(u.d.y);
    st(i, ld(i) - lr * mhat / (sqrt(vhat) + eps));
}

// ---- attention as per-(batch, head) products, with matmul's 64×64 tiles.
// a = (rows, inner, cols, form) b = (a_off, b_off, o_off, modes)
// c = (t, heads, hd, 0) d.x = scale bits. Workgroup z = batch·heads + head.
// An operand is either a head slice of a [batch·t, heads·hd] tensor (mode 0:
// rows are tokens, columns the head's components) or one of batch·heads
// square t×t matrices (mode 1). modes: bit 0 A, bit 1 B, bit 2 out.
// Every cell sums k in order; the masked (zero) entries add exact zeros, so
// the results equal the per-row attention kernels.
fn bm_addr(base: u32, square: bool, z: u32, r: u32, c: u32) -> u32 {
    let t = u.c.x;
    if (square) { return base + z * t * t + r * t + c; }
    let heads = u.c.y;
    let hd = u.c.z;
    let b = z / heads;
    let h = z % heads;
    return base + (b * t + r) * (heads * hd) + h * hd + c;
}
fn bm_a(z: u32, i: u32, k: u32) -> f32 {
    if (i >= u.a.x || k >= u.a.y) { return 0.0; }
    let sq = (u.b.w & 1u) != 0u;
    if (u.a.w == 2u) { return ld(bm_addr(u.b.x, sq, z, k, i)); }
    return ld(bm_addr(u.b.x, sq, z, i, k));
}
fn bm_b(z: u32, k: u32, j: u32) -> f32 {
    if (k >= u.a.y || j >= u.a.z) { return 0.0; }
    let sq = (u.b.w & 2u) != 0u;
    if (u.a.w == 1u) { return ld(bm_addr(u.b.y, sq, z, j, k)); }
    return ld(bm_addr(u.b.y, sq, z, k, j));
}
fn bm_store(z: u32, i: u32, j: u32, acc: f32) {
    if (i >= u.a.x || j >= u.a.z) { return; }
    st(bm_addr(u.b.z, (u.b.w & 4u) != 0u, z, i, j), acc * bitcast<f32>(u.d.x));
}
@compute @workgroup_size(16, 16)
fn bmm(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let tid = l.y * 16u + l.x;
    let z = w.z;
    let row0 = w.y * BM;
    let col0 = w.x * BM;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    let tiles = (u.a.y + BK - 1u) / BK;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k0 = t * BK;
        for (var r = 0u; r < 4u; r = r + 1u) {
            let e = tid + r * 256u;
            var ii = e / BK;
            var ka = e % BK;
            if (u.a.w == 2u) { ii = e % BM; ka = e / BM; }
            sa[ka * BM + ii] = bm_a(z, row0 + ii, k0 + ka);
            var jj = e % BM;
            var kb = e / BM;
            if (u.a.w == 1u) { jj = e / BK; kb = e % BK; }
            sb[kb * BM + jj] = bm_b(z, k0 + kb, col0 + jj);
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            let bo = kk * BM + l.x;
            let bv = vec4<f32>(sb[bo], sb[bo + 16u], sb[bo + 32u], sb[bo + 48u]);
            let ao = kk * BM + l.y;
            acc0 = acc0 + sa[ao] * bv;
            acc1 = acc1 + sa[ao + 16u] * bv;
            acc2 = acc2 + sa[ao + 32u] * bv;
            acc3 = acc3 + sa[ao + 48u] * bv;
        }
        workgroupBarrier();
    }
    let i = row0 + l.y;
    let j = col0 + l.x;
    for (var c = 0u; c < 4u; c = c + 1u) {
        bm_store(z, i, j + 16u * c, acc0[c]);
        bm_store(z, i + 16u, j + 16u * c, acc1[c]);
        bm_store(z, i + 32u, j + 16u * c, acc2[c]);
        bm_store(z, i + 48u, j + 16u * c, acc3[c]);
    }
}

// Same product with 128×128 tiles for large outputs: each thread computes
// 8×8 cells, rows 4·l.y + 0..3 and 64 + 4·l.y + 0..3 (columns alike), read
// from shared memory as vec4. Same k order per cell, same split-K and
// epilogue as `matmul`.
const BB: u32 = 128u;
var<workgroup> ta4: array<vec4<f32>, 512>; // [BK][32], rows 4q..4q+3 in vec4 q
var<workgroup> tb4: array<vec4<f32>, 512>;
@compute @workgroup_size(16, 16)
fn matmul_big(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let tid = l.y * 16u + l.x;
    let row0 = w.y * BB;
    let col0 = w.x * BB;
    var c00 = vec4<f32>(0.0);
    var c01 = vec4<f32>(0.0);
    var c10 = vec4<f32>(0.0);
    var c11 = vec4<f32>(0.0);
    var c20 = vec4<f32>(0.0);
    var c21 = vec4<f32>(0.0);
    var c30 = vec4<f32>(0.0);
    var c31 = vec4<f32>(0.0);
    var c40 = vec4<f32>(0.0);
    var c41 = vec4<f32>(0.0);
    var c50 = vec4<f32>(0.0);
    var c51 = vec4<f32>(0.0);
    var c60 = vec4<f32>(0.0);
    var c61 = vec4<f32>(0.0);
    var c70 = vec4<f32>(0.0);
    var c71 = vec4<f32>(0.0);
    var kb = 0u;
    var ke = u.a.y;
    if (u.c.w != NONE) {
        kb = w.z * u.c.z;
        ke = min(u.a.y, kb + u.c.z);
    }
    let tiles = (ke - kb + BK - 1u) / BK;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k0 = kb + t * BK;
        for (var r = 0u; r < 8u; r = r + 1u) {
            let e = tid + r * 256u;
            var ii = e / BK;
            var ka = e % BK;
            if (u.a.w == 2u) { ii = e % BB; ka = e / BB; }
            ta4[ka * 32u + ii / 4u][ii % 4u] = mm_a(row0 + ii, k0 + ka, ke);
            var jj = e % BB;
            var kk_b = e / BB;
            if (u.a.w == 1u) { jj = e / BK; kk_b = e % BK; }
            tb4[kk_b * 32u + jj / 4u][jj % 4u] = mm_b(k0 + kk_b, col0 + jj, ke);
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            let a0 = ta4[kk * 32u + l.y];
            let a1 = ta4[kk * 32u + 16u + l.y];
            let b0 = tb4[kk * 32u + l.x];
            let b1 = tb4[kk * 32u + 16u + l.x];
            c00 = c00 + a0[0u] * b0;
            c01 = c01 + a0[0u] * b1;
            c10 = c10 + a0[1u] * b0;
            c11 = c11 + a0[1u] * b1;
            c20 = c20 + a0[2u] * b0;
            c21 = c21 + a0[2u] * b1;
            c30 = c30 + a0[3u] * b0;
            c31 = c31 + a0[3u] * b1;
            c40 = c40 + a1[0u] * b0;
            c41 = c41 + a1[0u] * b1;
            c50 = c50 + a1[1u] * b0;
            c51 = c51 + a1[1u] * b1;
            c60 = c60 + a1[2u] * b0;
            c61 = c61 + a1[2u] * b1;
            c70 = c70 + a1[3u] * b0;
            c71 = c71 + a1[3u] * b1;
        }
        workgroupBarrier();
    }
    let i0 = row0 + 4u * l.y;
    let j0 = col0 + 4u * l.x;
    mm_out(w.z, i0 + 0u, j0 + 0u, c00[0u]);
    mm_out(w.z, i0 + 0u, j0 + 1u, c00[1u]);
    mm_out(w.z, i0 + 0u, j0 + 2u, c00[2u]);
    mm_out(w.z, i0 + 0u, j0 + 3u, c00[3u]);
    mm_out(w.z, i0 + 0u, j0 + 64u + 0u, c01[0u]);
    mm_out(w.z, i0 + 0u, j0 + 64u + 1u, c01[1u]);
    mm_out(w.z, i0 + 0u, j0 + 64u + 2u, c01[2u]);
    mm_out(w.z, i0 + 0u, j0 + 64u + 3u, c01[3u]);
    mm_out(w.z, i0 + 1u, j0 + 0u, c10[0u]);
    mm_out(w.z, i0 + 1u, j0 + 1u, c10[1u]);
    mm_out(w.z, i0 + 1u, j0 + 2u, c10[2u]);
    mm_out(w.z, i0 + 1u, j0 + 3u, c10[3u]);
    mm_out(w.z, i0 + 1u, j0 + 64u + 0u, c11[0u]);
    mm_out(w.z, i0 + 1u, j0 + 64u + 1u, c11[1u]);
    mm_out(w.z, i0 + 1u, j0 + 64u + 2u, c11[2u]);
    mm_out(w.z, i0 + 1u, j0 + 64u + 3u, c11[3u]);
    mm_out(w.z, i0 + 2u, j0 + 0u, c20[0u]);
    mm_out(w.z, i0 + 2u, j0 + 1u, c20[1u]);
    mm_out(w.z, i0 + 2u, j0 + 2u, c20[2u]);
    mm_out(w.z, i0 + 2u, j0 + 3u, c20[3u]);
    mm_out(w.z, i0 + 2u, j0 + 64u + 0u, c21[0u]);
    mm_out(w.z, i0 + 2u, j0 + 64u + 1u, c21[1u]);
    mm_out(w.z, i0 + 2u, j0 + 64u + 2u, c21[2u]);
    mm_out(w.z, i0 + 2u, j0 + 64u + 3u, c21[3u]);
    mm_out(w.z, i0 + 3u, j0 + 0u, c30[0u]);
    mm_out(w.z, i0 + 3u, j0 + 1u, c30[1u]);
    mm_out(w.z, i0 + 3u, j0 + 2u, c30[2u]);
    mm_out(w.z, i0 + 3u, j0 + 3u, c30[3u]);
    mm_out(w.z, i0 + 3u, j0 + 64u + 0u, c31[0u]);
    mm_out(w.z, i0 + 3u, j0 + 64u + 1u, c31[1u]);
    mm_out(w.z, i0 + 3u, j0 + 64u + 2u, c31[2u]);
    mm_out(w.z, i0 + 3u, j0 + 64u + 3u, c31[3u]);
    mm_out(w.z, i0 + 64u, j0 + 0u, c40[0u]);
    mm_out(w.z, i0 + 64u, j0 + 1u, c40[1u]);
    mm_out(w.z, i0 + 64u, j0 + 2u, c40[2u]);
    mm_out(w.z, i0 + 64u, j0 + 3u, c40[3u]);
    mm_out(w.z, i0 + 64u, j0 + 64u + 0u, c41[0u]);
    mm_out(w.z, i0 + 64u, j0 + 64u + 1u, c41[1u]);
    mm_out(w.z, i0 + 64u, j0 + 64u + 2u, c41[2u]);
    mm_out(w.z, i0 + 64u, j0 + 64u + 3u, c41[3u]);
    mm_out(w.z, i0 + 65u, j0 + 0u, c50[0u]);
    mm_out(w.z, i0 + 65u, j0 + 1u, c50[1u]);
    mm_out(w.z, i0 + 65u, j0 + 2u, c50[2u]);
    mm_out(w.z, i0 + 65u, j0 + 3u, c50[3u]);
    mm_out(w.z, i0 + 65u, j0 + 64u + 0u, c51[0u]);
    mm_out(w.z, i0 + 65u, j0 + 64u + 1u, c51[1u]);
    mm_out(w.z, i0 + 65u, j0 + 64u + 2u, c51[2u]);
    mm_out(w.z, i0 + 65u, j0 + 64u + 3u, c51[3u]);
    mm_out(w.z, i0 + 66u, j0 + 0u, c60[0u]);
    mm_out(w.z, i0 + 66u, j0 + 1u, c60[1u]);
    mm_out(w.z, i0 + 66u, j0 + 2u, c60[2u]);
    mm_out(w.z, i0 + 66u, j0 + 3u, c60[3u]);
    mm_out(w.z, i0 + 66u, j0 + 64u + 0u, c61[0u]);
    mm_out(w.z, i0 + 66u, j0 + 64u + 1u, c61[1u]);
    mm_out(w.z, i0 + 66u, j0 + 64u + 2u, c61[2u]);
    mm_out(w.z, i0 + 66u, j0 + 64u + 3u, c61[3u]);
    mm_out(w.z, i0 + 67u, j0 + 0u, c70[0u]);
    mm_out(w.z, i0 + 67u, j0 + 1u, c70[1u]);
    mm_out(w.z, i0 + 67u, j0 + 2u, c70[2u]);
    mm_out(w.z, i0 + 67u, j0 + 3u, c70[3u]);
    mm_out(w.z, i0 + 67u, j0 + 64u + 0u, c71[0u]);
    mm_out(w.z, i0 + 67u, j0 + 64u + 1u, c71[1u]);
    mm_out(w.z, i0 + 67u, j0 + 64u + 2u, c71[2u]);
    mm_out(w.z, i0 + 67u, j0 + 64u + 3u, c71[3u]);
}


// matmul_big with two changes to the loads only: the next k-tile is read into
// registers while the current one is multiplied, and tiles that lie wholly
// inside A and B are read without bounds checks. Shared memory ends up with
// the same values and every cell sums the same products in the same order, so
// the result is bit for bit that of matmul_big.
// (i, k) of A's and (j, k) of B's element e of a 128×16 tile, walking memory
// contiguously in each layout, as matmul_big does.
fn pf_a_idx(e: u32) -> vec2<u32> {
    if (u.a.w == 2u) { return vec2<u32>(e % BB, e / BB); }
    return vec2<u32>(e / BK, e % BK);
}
fn pf_b_idx(e: u32) -> vec2<u32> {
    if (u.a.w == 1u) { return vec2<u32>(e / BK, e % BK); }
    return vec2<u32>(e % BB, e / BB);
}
fn pf_load(ra: ptr<function, array<f32, 8>>, rb: ptr<function, array<f32, 8>>, tid: u32,
           row0: u32, col0: u32, k0: u32, ke: u32, inside: bool) {
    let full = inside && k0 + BK <= ke;
    for (var r = 0u; r < 8u; r = r + 1u) {
        let ea = pf_a_idx(tid + r * 256u);
        let eb = pf_b_idx(tid + r * 256u);
        let i = row0 + ea.x;
        let ka = k0 + ea.y;
        let j = col0 + eb.x;
        let kb = k0 + eb.y;
        if (full) {
            if (u.a.w == 2u) { (*ra)[r] = ld(u.b.x + ka * u.a.x + i); } else { (*ra)[r] = ld(u.b.x + i * u.a.y + ka); }
            if (u.a.w == 1u) { (*rb)[r] = ld(u.b.y + j * u.a.y + kb); } else { (*rb)[r] = ld(u.b.y + kb * u.a.z + j); }
        } else {
            (*ra)[r] = mm_a(i, ka, ke);
            (*rb)[r] = mm_b(kb, j, ke);
        }
    }
}
@compute @workgroup_size(16, 16)
fn matmul_big_pf(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let tid = l.y * 16u + l.x;
    let row0 = w.y * BB;
    let col0 = w.x * BB;
    var c00 = vec4<f32>(0.0);
    var c01 = vec4<f32>(0.0);
    var c10 = vec4<f32>(0.0);
    var c11 = vec4<f32>(0.0);
    var c20 = vec4<f32>(0.0);
    var c21 = vec4<f32>(0.0);
    var c30 = vec4<f32>(0.0);
    var c31 = vec4<f32>(0.0);
    var c40 = vec4<f32>(0.0);
    var c41 = vec4<f32>(0.0);
    var c50 = vec4<f32>(0.0);
    var c51 = vec4<f32>(0.0);
    var c60 = vec4<f32>(0.0);
    var c61 = vec4<f32>(0.0);
    var c70 = vec4<f32>(0.0);
    var c71 = vec4<f32>(0.0);
    var kb = 0u;
    var ke = u.a.y;
    if (u.c.w != NONE) {
        kb = w.z * u.c.z;
        ke = min(u.a.y, kb + u.c.z);
    }
    let tiles = (ke - kb + BK - 1u) / BK;
    let inside = row0 + BB <= u.a.x && col0 + BB <= u.a.z;
    var ra: array<f32, 8>;
    var rb: array<f32, 8>;
    if (tiles > 0u) { pf_load(&ra, &rb, tid, row0, col0, kb, ke, inside); }
    for (var t = 0u; t < tiles; t = t + 1u) {
        for (var r = 0u; r < 8u; r = r + 1u) {
            let ea = pf_a_idx(tid + r * 256u);
            ta4[ea.y * 32u + ea.x / 4u][ea.x % 4u] = ra[r];
            let eb = pf_b_idx(tid + r * 256u);
            tb4[eb.y * 32u + eb.x / 4u][eb.x % 4u] = rb[r];
        }
        workgroupBarrier();
        // The next tile's loads are in flight while this one is multiplied.
        if (t + 1u < tiles) { pf_load(&ra, &rb, tid, row0, col0, kb + (t + 1u) * BK, ke, inside); }
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            let a0 = ta4[kk * 32u + l.y];
            let a1 = ta4[kk * 32u + 16u + l.y];
            let b0 = tb4[kk * 32u + l.x];
            let b1 = tb4[kk * 32u + 16u + l.x];
            c00 = c00 + a0[0u] * b0;
            c01 = c01 + a0[0u] * b1;
            c10 = c10 + a0[1u] * b0;
            c11 = c11 + a0[1u] * b1;
            c20 = c20 + a0[2u] * b0;
            c21 = c21 + a0[2u] * b1;
            c30 = c30 + a0[3u] * b0;
            c31 = c31 + a0[3u] * b1;
            c40 = c40 + a1[0u] * b0;
            c41 = c41 + a1[0u] * b1;
            c50 = c50 + a1[1u] * b0;
            c51 = c51 + a1[1u] * b1;
            c60 = c60 + a1[2u] * b0;
            c61 = c61 + a1[2u] * b1;
            c70 = c70 + a1[3u] * b0;
            c71 = c71 + a1[3u] * b1;
        }
        workgroupBarrier();
    }
    let i0 = row0 + 4u * l.y;
    let j0 = col0 + 4u * l.x;
    mm_out(w.z, i0 + 0u, j0 + 0u, c00[0u]);
    mm_out(w.z, i0 + 0u, j0 + 1u, c00[1u]);
    mm_out(w.z, i0 + 0u, j0 + 2u, c00[2u]);
    mm_out(w.z, i0 + 0u, j0 + 3u, c00[3u]);
    mm_out(w.z, i0 + 0u, j0 + 64u + 0u, c01[0u]);
    mm_out(w.z, i0 + 0u, j0 + 64u + 1u, c01[1u]);
    mm_out(w.z, i0 + 0u, j0 + 64u + 2u, c01[2u]);
    mm_out(w.z, i0 + 0u, j0 + 64u + 3u, c01[3u]);
    mm_out(w.z, i0 + 1u, j0 + 0u, c10[0u]);
    mm_out(w.z, i0 + 1u, j0 + 1u, c10[1u]);
    mm_out(w.z, i0 + 1u, j0 + 2u, c10[2u]);
    mm_out(w.z, i0 + 1u, j0 + 3u, c10[3u]);
    mm_out(w.z, i0 + 1u, j0 + 64u + 0u, c11[0u]);
    mm_out(w.z, i0 + 1u, j0 + 64u + 1u, c11[1u]);
    mm_out(w.z, i0 + 1u, j0 + 64u + 2u, c11[2u]);
    mm_out(w.z, i0 + 1u, j0 + 64u + 3u, c11[3u]);
    mm_out(w.z, i0 + 2u, j0 + 0u, c20[0u]);
    mm_out(w.z, i0 + 2u, j0 + 1u, c20[1u]);
    mm_out(w.z, i0 + 2u, j0 + 2u, c20[2u]);
    mm_out(w.z, i0 + 2u, j0 + 3u, c20[3u]);
    mm_out(w.z, i0 + 2u, j0 + 64u + 0u, c21[0u]);
    mm_out(w.z, i0 + 2u, j0 + 64u + 1u, c21[1u]);
    mm_out(w.z, i0 + 2u, j0 + 64u + 2u, c21[2u]);
    mm_out(w.z, i0 + 2u, j0 + 64u + 3u, c21[3u]);
    mm_out(w.z, i0 + 3u, j0 + 0u, c30[0u]);
    mm_out(w.z, i0 + 3u, j0 + 1u, c30[1u]);
    mm_out(w.z, i0 + 3u, j0 + 2u, c30[2u]);
    mm_out(w.z, i0 + 3u, j0 + 3u, c30[3u]);
    mm_out(w.z, i0 + 3u, j0 + 64u + 0u, c31[0u]);
    mm_out(w.z, i0 + 3u, j0 + 64u + 1u, c31[1u]);
    mm_out(w.z, i0 + 3u, j0 + 64u + 2u, c31[2u]);
    mm_out(w.z, i0 + 3u, j0 + 64u + 3u, c31[3u]);
    mm_out(w.z, i0 + 64u, j0 + 0u, c40[0u]);
    mm_out(w.z, i0 + 64u, j0 + 1u, c40[1u]);
    mm_out(w.z, i0 + 64u, j0 + 2u, c40[2u]);
    mm_out(w.z, i0 + 64u, j0 + 3u, c40[3u]);
    mm_out(w.z, i0 + 64u, j0 + 64u + 0u, c41[0u]);
    mm_out(w.z, i0 + 64u, j0 + 64u + 1u, c41[1u]);
    mm_out(w.z, i0 + 64u, j0 + 64u + 2u, c41[2u]);
    mm_out(w.z, i0 + 64u, j0 + 64u + 3u, c41[3u]);
    mm_out(w.z, i0 + 65u, j0 + 0u, c50[0u]);
    mm_out(w.z, i0 + 65u, j0 + 1u, c50[1u]);
    mm_out(w.z, i0 + 65u, j0 + 2u, c50[2u]);
    mm_out(w.z, i0 + 65u, j0 + 3u, c50[3u]);
    mm_out(w.z, i0 + 65u, j0 + 64u + 0u, c51[0u]);
    mm_out(w.z, i0 + 65u, j0 + 64u + 1u, c51[1u]);
    mm_out(w.z, i0 + 65u, j0 + 64u + 2u, c51[2u]);
    mm_out(w.z, i0 + 65u, j0 + 64u + 3u, c51[3u]);
    mm_out(w.z, i0 + 66u, j0 + 0u, c60[0u]);
    mm_out(w.z, i0 + 66u, j0 + 1u, c60[1u]);
    mm_out(w.z, i0 + 66u, j0 + 2u, c60[2u]);
    mm_out(w.z, i0 + 66u, j0 + 3u, c60[3u]);
    mm_out(w.z, i0 + 66u, j0 + 64u + 0u, c61[0u]);
    mm_out(w.z, i0 + 66u, j0 + 64u + 1u, c61[1u]);
    mm_out(w.z, i0 + 66u, j0 + 64u + 2u, c61[2u]);
    mm_out(w.z, i0 + 66u, j0 + 64u + 3u, c61[3u]);
    mm_out(w.z, i0 + 67u, j0 + 0u, c70[0u]);
    mm_out(w.z, i0 + 67u, j0 + 1u, c70[1u]);
    mm_out(w.z, i0 + 67u, j0 + 2u, c70[2u]);
    mm_out(w.z, i0 + 67u, j0 + 3u, c70[3u]);
    mm_out(w.z, i0 + 67u, j0 + 64u + 0u, c71[0u]);
    mm_out(w.z, i0 + 67u, j0 + 64u + 1u, c71[1u]);
    mm_out(w.z, i0 + 67u, j0 + 64u + 2u, c71[2u]);
    mm_out(w.z, i0 + 67u, j0 + 64u + 3u, c71[3u]);
}

// ---- embed: a = (rows, t, d, x_ints) b = (tok_emb, pos_emb, out)
@compute @workgroup_size(64)
fn embed(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let k = flat(g, n);
    let d = u.a.z;
    if (k >= u.a.x * d) { return; }
    let r = k / d;
    let j = k % d;
    let tok = ints[u.a.w + r];
    st(u.b.z + k, ld(u.b.x + tok * d + j) + ld(u.b.y + (r % u.a.y) * d + j));
}

// ---- layernorm forward, one 64-lane workgroup per row (as attn_fwd): lane l
// takes columns l, l + 64, … and the sums reduce in shared memory in a fixed
// tree, so the result is deterministic.
// a = (rows, d) b = (x, gamma, beta, y) c = (xhat, inv)
@compute @workgroup_size(64)
fn ln_fwd(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>,
          @builtin(local_invocation_id) li: vec3<u32>) {
    let r = attn_row(w, n);
    let l = li.x;
    let d = u.a.y;
    if (r >= u.a.x) { return; }
    let x = u.b.x + r * d;
    var s = 0.0;
    for (var j = l; j < d; j = j + 64u) { s = s + ld(x + j); }
    let mean = arow_sum(l, s) / f32(d);
    var vs = 0.0;
    for (var j = l; j < d; j = j + 64u) { let z = ld(x + j) - mean; vs = vs + z * z; }
    let inv = 1.0 / sqrt(arow_sum(l, vs) / f32(d) + 1e-5);
    if (l == 0u) { st(u.c.y + r, inv); }
    for (var j = l; j < d; j = j + 64u) {
        let h = (ld(x + j) - mean) * inv;
        st(u.c.x + r * d + j, h);
        st(u.b.w + r * d + j, h * ld(u.b.y + j) + ld(u.b.z + j));
    }
}

// ---- layernorm backward to the input, one 64-lane workgroup per row:
// a = (rows, d) b = (dy, xhat, inv, gamma) c = (dx)
@compute @workgroup_size(64)
fn ln_bwd_x(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
    let r = attn_row(w, n);
    let l = li.x;
    let d = u.a.y;
    if (r >= u.a.x) { return; }
    var sg = 0.0;
    var sgx = 0.0;
    for (var j = l; j < d; j = j + 64u) {
        let z = ld(u.b.x + r * d + j) * ld(u.b.w + j);
        sg = sg + z;
        sgx = sgx + z * ld(u.b.y + r * d + j);
    }
    sg = arow_sum(l, sg);
    sgx = arow_sum(l, sgx);
    let scale = ld(u.b.z + r) / f32(d);
    for (var j = l; j < d; j = j + 64u) {
        let z = ld(u.b.x + r * d + j) * ld(u.b.w + j);
        st(u.c.x + r * d + j, scale * (f32(d) * z - sg - ld(u.b.y + r * d + j) * sgx));
    }
}

// ---- layernorm parameter gradients, one thread per column: a = (rows, d) b = (dy, xhat, dgamma, dbeta)
@compute @workgroup_size(16, 16)
fn ln_bwd_params(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let j = w.x * 16u + l.x;
    let d = u.a.y;
    var sg = 0.0;
    var sb = 0.0;
    if (j < d) {
        for (var r = l.y; r < u.a.x; r = r + 16u) {
            let dy = ld(u.b.x + r * d + j);
            sg = sg + dy * ld(u.b.y + r * d + j);
            sb = sb + dy;
        }
    }
    red_a[l.y][l.x] = sg;
    red_b[l.y][l.x] = sb;
    workgroupBarrier();
    if (l.y == 0u && j < d) {
        var tg = 0.0;
        var tb = 0.0;
        for (var q = 0u; q < 16u; q = q + 1u) { tg = tg + red_a[q][l.x]; tb = tb + red_b[q][l.x]; }
        st(u.b.z + j, ld(u.b.z + j) + tg);
        st(u.b.w + j, ld(u.b.w + j) + tb);
    }
}

// ---- column sum into a gradient: a = (rows, cols) b = (x, out)
@compute @workgroup_size(16, 16)
fn colsum(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let j = w.x * 16u + l.x;
    var s = 0.0;
    if (j < u.a.y) {
        for (var r = l.y; r < u.a.x; r = r + 16u) { s = s + ld(u.b.x + r * u.a.y + j); }
    }
    red_a[l.y][l.x] = s;
    workgroupBarrier();
    if (l.y == 0u && j < u.a.y) {
        var t = 0.0;
        for (var q = 0u; q < 16u; q = q + 1u) { t = t + red_a[q][l.x]; }
        st(u.b.y + j, ld(u.b.y + j) + t);
    }
}

// ---- attention. a = (batch, t, heads, hd) b = (q, k, v, out_or_dout) c = (probs, ds, dq_or_dk, dv) d.x = scale bits
fn row_off(b: u32, i: u32, h: u32) -> u32 { return (b * u.a.y + i) * (u.a.z * u.a.w) + h * u.a.w; }
fn p_off(b: u32, h: u32, i: u32) -> u32 { return ((b * u.a.z + h) * u.a.y + i) * u.a.y; }

// The softmax rows: one workgroup of 64 lanes per (batch, head, query row
// i). Lane l takes columns l, l + 64, …, so neighbouring lanes read
// neighbouring scores; the row max and sum are reduced in shared memory in a
// fixed tree order, so the result does not depend on timing.
var<workgroup> arow: array<f32, 64>;

fn attn_row(w: vec3<u32>, n: vec3<u32>) -> u32 { return w.x + w.y * n.x; }

fn arow_max(l: u32, v: f32) -> f32 {
    arow[l] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (l < s) { arow[l] = max(arow[l], arow[l + s]); }
        workgroupBarrier();
    }
    let r = arow[0];
    workgroupBarrier();
    return r;
}

fn arow_sum(l: u32, v: f32) -> f32 {
    arow[l] = v;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
        if (l < s) { arow[l] = arow[l] + arow[l + s]; }
        workgroupBarrier();
    }
    let r = arow[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(64)
fn attn_fwd(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let k = attn_row(w, n);
    let t = u.a.y;
    let heads = u.a.z;
    if (k >= u.a.x * heads * t) { return; }
    let l = li.x;
    let b = k / (heads * t);
    let h = (k / t) % heads;
    let i = k % t;
    // Scores come from bmm (scaled); this is the causal softmax.
    let base = u.c.x + p_off(b, h, i);
    var mx = -3.4028235e38;
    for (var j = l; j <= i; j = j + 64u) { mx = max(mx, ld(base + j)); }
    let m = arow_max(l, mx);
    var sum = 0.0;
    for (var j = l; j <= i; j = j + 64u) {
        let e = exp(ld(base + j) - m);
        st(base + j, e);
        sum = sum + e;
    }
    let inv = 1.0 / max(arow_sum(l, sum), 1e-20);
    for (var j = l; j < t; j = j + 64u) {
        if (j <= i) { st(base + j, ld(base + j) * inv); } else { st(base + j, 0.0); }
    }
}

// dS from dP, one workgroup per (batch, head, query row i), as attn_fwd.
@compute @workgroup_size(64)
fn attn_bwd_q(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
    let k = attn_row(w, n);
    let t = u.a.y;
    let heads = u.a.z;
    if (k >= u.a.x * heads * t) { return; }
    let l = li.x;
    let b = k / (heads * t);
    let h = (k / t) % heads;
    let i = k % t;
    // dP = dOut·Vᵀ comes from bmm (unscaled) in ds; this turns it into dS.
    let scale = bitcast<f32>(u.d.x);
    let po = p_off(b, h, i);
    let p = u.c.x + po;
    let d = u.c.y + po;
    var part = 0.0;
    for (var j = l; j <= i; j = j + 64u) { part = part + ld(d + j) * ld(p + j); }
    let dot = arow_sum(l, part);
    for (var j = l; j < t; j = j + 64u) {
        if (j <= i) { st(d + j, ld(p + j) * (ld(d + j) - dot) * scale); } else { st(d + j, 0.0); }
    }
}


// ---- GELU (tanh form): a = (n) b = (pre -> derivative, act)
@compute @workgroup_size(64)
fn gelu(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let k = flat(g, n);
    if (k >= u.a.x) { return; }
    let x = ld(u.b.x + k);
    let c = 0.7978846;
    let uu = c * (x + 0.044715 * x * x * x);
    let th = tanh(clamp(uu, -15.0, 15.0));
    st(u.b.y + k, 0.5 * x * (1.0 + th));
    let du = c * (1.0 + 3.0 * 0.044715 * x * x);
    st(u.b.x + k, 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * du);
}

// ---- elementwise: a = (n, op) b = (x, y, out); op 0: out = x + y, op 1: out = x * y
@compute @workgroup_size(64)
fn elementwise(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let k = flat(g, n);
    if (k >= u.a.x) { return; }
    let x = ld(u.b.x + k);
    let y = ld(u.b.y + k);
    if (u.a.y == 0u) { st(u.b.z + k, x + y); } else { st(u.b.z + k, x * y); }
}

// ---- softmax cross-entropy, one thread per row: a = (rows, vocab, y_ints, row_scale) b = (logits -> dlogits, loss)
// The gradient of row r is scaled by row_scale[r] (1/rows for the plain mean;
// w_r / (Σw of its sequence · batch) for weighted losses).
@compute @workgroup_size(64)
fn xent(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let r = flat(g, n);
    if (r >= u.a.x) { return; }
    let v = u.a.y;
    let o = u.b.x + r * v;
    var mx = -3.4028235e38;
    for (var j = 0u; j < v; j = j + 1u) { mx = max(mx, ld(o + j)); }
    var sum = 0.0;
    for (var j = 0u; j < v; j = j + 1u) { let e = exp(ld(o + j) - mx); st(o + j, e); sum = sum + e; }
    let inv = 1.0 / max(sum, 1e-20);
    for (var j = 0u; j < v; j = j + 1u) { st(o + j, ld(o + j) * inv); }
    let y = ints[u.a.z + r];
    st(u.b.y + r, -log(max(ld(o + y), 1e-20)));
    st(o + y, ld(o + y) - 1.0);
    let s = ld(u.a.w + r);
    for (var j = 0u; j < v; j = j + 1u) { st(o + j, ld(o + j) * s); }
}

// ---- token embedding gradient: a = (vocab, d, csr_ints, rows_ints) b = (dx, gtok)
@compute @workgroup_size(64)
fn emb_tok(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let k = flat(g, n);
    let d = u.a.y;
    if (k >= u.a.x * d) { return; }
    let v = k / d;
    let j = k % d;
    var acc = 0.0;
    for (var e = ints[u.a.z + v]; e < ints[u.a.z + v + 1u]; e = e + 1u) {
        acc = acc + ld(u.b.x + ints[u.a.w + e] * d + j);
    }
    st(u.b.y + k, ld(u.b.y + k) + acc);
}

// ---- position embedding gradient: a = (batch, t, d) b = (dx, gpos)
@compute @workgroup_size(64)
fn emb_pos(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) n: vec3<u32>) {
    let k = flat(g, n);
    let d = u.a.z;
    let t = u.a.y;
    if (k >= t * d) { return; }
    let p = k / d;
    let j = k % d;
    var acc = 0.0;
    for (var b = 0u; b < u.a.x; b = b + 1u) { acc = acc + ld(u.b.x + (b * t + p) * d + j); }
    st(u.b.y + k, ld(u.b.y + k) + acc);
}
"#;


/// WGSL of `matmul_big_direct`: `matmul_big_pf` with the global reads of a
/// whole-tile step done straight from the storage buffer that holds A (or
/// B), picked once per tile with a uniform switch, and with strides fixed
/// per layout, instead of `ld`'s seven-way switch and the layout tests on
/// every element. Shared memory gets the same values in the same places and
/// the products are summed in the same order, so the result is bit for bit
/// that of `matmul_big`. Partial tiles read through `mm_a`/`mm_b` as before.
fn matmul_direct_wgsl() -> String {
    let mut s = String::new();
    for (prefix, n) in [("dl", 8), ("bl", 4)] {
        for (name, var) in [("a", "ra"), ("b", "rb")] {
            s.push_str(&format!(
                "fn {prefix}_{name}({var}: ptr<function, array<f32, {n}>>, o: u32, stride: u32) {{\n    let i = o & 0x1fffffffu;\n    switch (o >> 29u) {{\n"
            ));
            for m in 0..7 {
                let case = if m == 6 { "default".to_string() } else { format!("case {m}u") };
                s.push_str(&format!(
                    "        {case}: {{ for (var r = 0u; r < {n}u; r = r + 1u) {{ (*{var})[r] = m{m}[i + r * stride]; }} }}\n"
                ));
            }
            s.push_str("    }\n}\n");
        }
    }
    s.push_str(MATMUL_DIRECT_WGSL);
    s.push_str(BMM_DIRECT_WGSL);
    s
}

const MATMUL_DIRECT_WGSL: &str = r#"
// Element r of this thread's 8 in a 128×16 tile of A: (i, k) = (ia + 16r, ka)
// row-major, (ia, ka + 2r) in form 2. Of B: (jb + 16r, kb) in form 1,
// (jb, kb + 2r) otherwise. The same elements pf_a_idx / pf_b_idx give.
fn dl_load(ra: ptr<function, array<f32, 8>>, rb: ptr<function, array<f32, 8>>, tid: u32,
           row0: u32, col0: u32, k0: u32, ke: u32, inside: bool) {
    if (inside && k0 + BK <= ke) {
        if (u.a.w == 2u) {
            dl_a(ra, u.b.x + (k0 + tid / BB) * u.a.x + row0 + tid % BB, 2u * u.a.x);
        } else {
            dl_a(ra, u.b.x + (row0 + tid / BK) * u.a.y + k0 + tid % BK, 16u * u.a.y);
        }
        if (u.a.w == 1u) {
            dl_b(rb, u.b.y + (col0 + tid / BK) * u.a.y + k0 + tid % BK, 16u * u.a.y);
        } else {
            dl_b(rb, u.b.y + (k0 + tid / BB) * u.a.z + col0 + tid % BB, 2u * u.a.z);
        }
        return;
    }
    for (var r = 0u; r < 8u; r = r + 1u) {
        let ea = pf_a_idx(tid + r * 256u);
        let eb = pf_b_idx(tid + r * 256u);
        (*ra)[r] = mm_a(row0 + ea.x, k0 + ea.y, ke);
        (*rb)[r] = mm_b(k0 + eb.y, col0 + eb.x, ke);
    }
}
@compute @workgroup_size(16, 16)
fn matmul_big_direct(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let tid = l.y * 16u + l.x;
    let row0 = w.y * BB;
    let col0 = w.x * BB;
    var c00 = vec4<f32>(0.0);
    var c01 = vec4<f32>(0.0);
    var c10 = vec4<f32>(0.0);
    var c11 = vec4<f32>(0.0);
    var c20 = vec4<f32>(0.0);
    var c21 = vec4<f32>(0.0);
    var c30 = vec4<f32>(0.0);
    var c31 = vec4<f32>(0.0);
    var c40 = vec4<f32>(0.0);
    var c41 = vec4<f32>(0.0);
    var c50 = vec4<f32>(0.0);
    var c51 = vec4<f32>(0.0);
    var c60 = vec4<f32>(0.0);
    var c61 = vec4<f32>(0.0);
    var c70 = vec4<f32>(0.0);
    var c71 = vec4<f32>(0.0);
    var kb = 0u;
    var ke = u.a.y;
    if (u.c.w != NONE) {
        kb = w.z * u.c.z;
        ke = min(u.a.y, kb + u.c.z);
    }
    let tiles = (ke - kb + BK - 1u) / BK;
    let inside = row0 + BB <= u.a.x && col0 + BB <= u.a.z;
    // Shared-memory slots of this thread's elements: vec4 index and lane.
    var sa0 = (tid % BK) * 32u + (tid / BK) / 4u;
    var sa_step = 4u;
    var la = (tid / BK) % 4u;
    if (u.a.w == 2u) { sa0 = (tid / BB) * 32u + (tid % BB) / 4u; sa_step = 64u; la = (tid % BB) % 4u; }
    var sb0 = (tid / BB) * 32u + (tid % BB) / 4u;
    var sb_step = 64u;
    var lb = (tid % BB) % 4u;
    if (u.a.w == 1u) { sb0 = (tid % BK) * 32u + (tid / BK) / 4u; sb_step = 4u; lb = (tid / BK) % 4u; }
    var ra: array<f32, 8>;
    var rb: array<f32, 8>;
    if (tiles > 0u) { dl_load(&ra, &rb, tid, row0, col0, kb, ke, inside); }
    for (var t = 0u; t < tiles; t = t + 1u) {
        for (var r = 0u; r < 8u; r = r + 1u) {
            ta4[sa0 + r * sa_step][la] = ra[r];
            tb4[sb0 + r * sb_step][lb] = rb[r];
        }
        workgroupBarrier();
        if (t + 1u < tiles) { dl_load(&ra, &rb, tid, row0, col0, kb + (t + 1u) * BK, ke, inside); }
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            let a0 = ta4[kk * 32u + l.y];
            let a1 = ta4[kk * 32u + 16u + l.y];
            let b0 = tb4[kk * 32u + l.x];
            let b1 = tb4[kk * 32u + 16u + l.x];
            c00 = c00 + a0[0u] * b0;
            c01 = c01 + a0[0u] * b1;
            c10 = c10 + a0[1u] * b0;
            c11 = c11 + a0[1u] * b1;
            c20 = c20 + a0[2u] * b0;
            c21 = c21 + a0[2u] * b1;
            c30 = c30 + a0[3u] * b0;
            c31 = c31 + a0[3u] * b1;
            c40 = c40 + a1[0u] * b0;
            c41 = c41 + a1[0u] * b1;
            c50 = c50 + a1[1u] * b0;
            c51 = c51 + a1[1u] * b1;
            c60 = c60 + a1[2u] * b0;
            c61 = c61 + a1[2u] * b1;
            c70 = c70 + a1[3u] * b0;
            c71 = c71 + a1[3u] * b1;
        }
        workgroupBarrier();
    }
    let i0 = row0 + 4u * l.y;
    let j0 = col0 + 4u * l.x;
    let rows = array<vec4<f32>, 16>(c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51, c60, c61, c70, c71);
    for (var q = 0u; q < 16u; q = q + 1u) {
        let i = i0 + (q / 2u) % 4u + 64u * (q / 8u);
        let j = j0 + 64u * (q % 2u);
        let v = rows[q];
        mm_out(w.z, i, j + 0u, v[0u]);
        mm_out(w.z, i, j + 1u, v[1u]);
        mm_out(w.z, i, j + 2u, v[2u]);
        mm_out(w.z, i, j + 3u, v[3u]);
    }
}
"#;


/// WGSL of `bmm_direct`: `bmm` with the reads of a whole tile straight from
/// the buffer, as in `matmul_big_direct`: the address of each operand's
/// (batch, head) block, its row stride and the buffer are worked out once per
/// tile instead of `bm_addr`'s divisions and `ld`'s switch per element, and
/// the next tile is read while the current one is multiplied. Same values in
/// the same places of shared memory and the same sum per cell, so the same
/// bits as `bmm`; partial tiles read through `bm_a` / `bm_b`.
const BMM_DIRECT_WGSL: &str = r#"
// Start of the (batch, head) block z of an operand and its row stride.
fn bd_base(base: u32, square: bool, z: u32) -> vec2<u32> {
    let t = u.c.x;
    if (square) { return vec2<u32>(base + z * t * t, t); }
    let hh = u.c.y * u.c.z;
    return vec2<u32>(base + (z / u.c.y) * t * hh + (z % u.c.y) * u.c.z, hh);
}
fn bd_load(ra: ptr<function, array<f32, 4>>, rb: ptr<function, array<f32, 4>>, tid: u32, z: u32,
           row0: u32, col0: u32, k0: u32, inside: bool) {
    if (inside && k0 + BK <= u.a.y) {
        let a = bd_base(u.b.x, (u.b.w & 1u) != 0u, z);
        let b = bd_base(u.b.y, (u.b.w & 2u) != 0u, z);
        if (u.a.w == 2u) {
            bl_a(ra, a.x + (k0 + tid / BM) * a.y + row0 + tid % BM, 4u * a.y);
        } else {
            bl_a(ra, a.x + (row0 + tid / BK) * a.y + k0 + tid % BK, 16u * a.y);
        }
        if (u.a.w == 1u) {
            bl_b(rb, b.x + (col0 + tid / BK) * b.y + k0 + tid % BK, 16u * b.y);
        } else {
            bl_b(rb, b.x + (k0 + tid / BM) * b.y + col0 + tid % BM, 4u * b.y);
        }
        return;
    }
    for (var r = 0u; r < 4u; r = r + 1u) {
        let e = tid + r * 256u;
        var ii = e / BK;
        var ka = e % BK;
        if (u.a.w == 2u) { ii = e % BM; ka = e / BM; }
        (*ra)[r] = bm_a(z, row0 + ii, k0 + ka);
        var jj = e % BM;
        var kb = e / BM;
        if (u.a.w == 1u) { jj = e / BK; kb = e % BK; }
        (*rb)[r] = bm_b(z, k0 + kb, col0 + jj);
    }
}
@compute @workgroup_size(16, 16)
fn bmm_direct(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let tid = l.y * 16u + l.x;
    let z = w.z;
    let row0 = w.y * BM;
    let col0 = w.x * BM;
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    let tiles = (u.a.y + BK - 1u) / BK;
    let inside = row0 + BM <= u.a.x && col0 + BM <= u.a.z;
    // Shared-memory slot of element r of this thread: s0 + r * step.
    var sa0 = (tid % BK) * BM + tid / BK;
    var sa_step = 16u;
    if (u.a.w == 2u) { sa0 = (tid / BM) * BM + tid % BM; sa_step = 4u * BM; }
    var sb0 = (tid / BM) * BM + tid % BM;
    var sb_step = 4u * BM;
    if (u.a.w == 1u) { sb0 = (tid % BK) * BM + tid / BK; sb_step = 16u; }
    var ra: array<f32, 4>;
    var rb: array<f32, 4>;
    if (tiles > 0u) { bd_load(&ra, &rb, tid, z, row0, col0, 0u, inside); }
    for (var t = 0u; t < tiles; t = t + 1u) {
        for (var r = 0u; r < 4u; r = r + 1u) {
            sa[sa0 + r * sa_step] = ra[r];
            sb[sb0 + r * sb_step] = rb[r];
        }
        workgroupBarrier();
        if (t + 1u < tiles) { bd_load(&ra, &rb, tid, z, row0, col0, (t + 1u) * BK, inside); }
        for (var kk = 0u; kk < BK; kk = kk + 1u) {
            let bo = kk * BM + l.x;
            let bv = vec4<f32>(sb[bo], sb[bo + 16u], sb[bo + 32u], sb[bo + 48u]);
            let ao = kk * BM + l.y;
            acc0 = acc0 + sa[ao] * bv;
            acc1 = acc1 + sa[ao + 16u] * bv;
            acc2 = acc2 + sa[ao + 32u] * bv;
            acc3 = acc3 + sa[ao + 48u] * bv;
        }
        workgroupBarrier();
    }
    let i = row0 + l.y;
    let j = col0 + l.x;
    for (var c = 0u; c < 4u; c = c + 1u) {
        bm_store(z, i, j + 16u * c, acc0[c]);
        bm_store(z, i + 16u, j + 16u * c, acc1[c]);
        bm_store(z, i + 32u, j + 16u * c, acc2[c]);
        bm_store(z, i + 48u, j + 16u * c, acc3[c]);
    }
}
"#;

#[derive(Clone, Copy, Debug)]
enum Kernel {
    Matmul,
    MatmulBig,
    MatmulBigPf,
    MatmulBigDirect,
    BmmDirect,
    MatmulReduce,
    Embed,
    LnFwd,
    LnBwdX,
    LnBwdParams,
    Colsum,
    AttnFwd,
    AttnBwdQ,
    Bmm,
    Gelu,
    Elementwise,
    Xent,
    EmbTok,
    EmbPos,
    SumsqPart,
    SumsqFinal,
    Adam,
}

const KERNELS: [(Kernel, &str); 22] = [
    (Kernel::Matmul, "matmul"),
    (Kernel::MatmulBig, "matmul_big"),
    (Kernel::MatmulBigPf, "matmul_big_pf"),
    (Kernel::MatmulBigDirect, "matmul_big_direct"),
    (Kernel::BmmDirect, "bmm_direct"),
    (Kernel::MatmulReduce, "matmul_reduce"),
    (Kernel::Embed, "embed"),
    (Kernel::LnFwd, "ln_fwd"),
    (Kernel::LnBwdX, "ln_bwd_x"),
    (Kernel::LnBwdParams, "ln_bwd_params"),
    (Kernel::Colsum, "colsum"),
    (Kernel::AttnFwd, "attn_fwd"),
    (Kernel::AttnBwdQ, "attn_bwd_q"),
    (Kernel::Bmm, "bmm"),
    (Kernel::Gelu, "gelu"),
    (Kernel::Elementwise, "elementwise"),
    (Kernel::Xent, "xent"),
    (Kernel::EmbTok, "emb_tok"),
    (Kernel::EmbPos, "emb_pos"),
    (Kernel::SumsqPart, "sumsq_part"),
    (Kernel::SumsqFinal, "sumsq_final"),
    (Kernel::Adam, "adam"),
];

struct Op {
    kernel: Kernel,
    uniform: [u32; 16],
    /// Workgroups in x, y and z.
    groups: (u32, u32, u32),
}

/// Offsets of one block's parameters (and, shifted by the parameter count,
/// of its gradients) in the shared buffer.
#[derive(Clone, Copy)]
struct BlockOffsets {
    ln1_g: u32,
    ln1_b: u32,
    wq: u32,
    wk: u32,
    wv: u32,
    wo: u32,
    ln2_g: u32,
    ln2_b: u32,
    w1: u32,
    b1: u32,
    w2: u32,
    b2: u32,
}

#[derive(Clone, Copy)]
struct LayerActs {
    x_in: u32,
    xhat1: u32,
    inv1: u32,
    h1: u32,
    q: u32,
    k: u32,
    v: u32,
    probs: u32,
    att: u32,
    r1: u32,
    xhat2: u32,
    inv2: u32,
    h2: u32,
    ff_pre: u32,
    ff_act: u32,
}

/// Estimated work of one dispatch, in FLOP-equivalents, to cut a step into
/// submissions ([`SUBMIT_FLOP`]). Products count `2·rows·inner·cols` (times
/// batch·heads for `bmm`); the per-row attention kernels, about ten times
/// slower per FLOP on an RTX 3060, count ten times; the rest is cheap.
fn op_cost(op: &Op) -> f64 {
    let [a, b, c, ..] = op.uniform;
    match op.kernel {
        Kernel::Matmul | Kernel::MatmulBig | Kernel::MatmulBigPf | Kernel::MatmulBigDirect => 2.0 * a as f64 * b as f64 * c as f64,
        Kernel::Bmm | Kernel::BmmDirect => 2.0 * a as f64 * b as f64 * c as f64 * op.groups.2 as f64,
        Kernel::AttnFwd | Kernel::AttnBwdQ => {
            // uniform a = [batch, t, heads, head_dim]
            let [batch, t, heads, hd] = [a, b, c, op.uniform[3]].map(|x| x as f64);
            20.0 * batch * heads * t * t * hd
        }
        _ => 0.0,
    }
}

/// Work per submission (FLOP-equivalents of [`op_cost`]): about a tenth of
/// a second on an RTX 3060. Windows resets a GPU whose submission runs for
/// more than about two seconds (TDR); a whole step of a 369 M model does.
/// `AURALIS_GPU_SUBMIT_GFLOP` overrides it.
pub const SUBMIT_FLOP: f64 = 250e9;

/// Where to cut `ops` into submissions of at most `budget` work (each with
/// at least one dispatch): the start of every submission after the first.
fn submit_cuts(ops: &[Op], budget: f64) -> Vec<usize> {
    let mut cuts = Vec::new();
    let mut acc = 0.0;
    for (i, op) in ops.iter().enumerate() {
        let c = op_cost(op);
        if acc > 0.0 && acc + c > budget {
            cuts.push(i);
            acc = 0.0;
        }
        acc += c;
    }
    cuts
}

fn submit_budget() -> f64 {
    std::env::var("AURALIS_GPU_SUBMIT_GFLOP")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&g| g > 0.0)
        .map_or(SUBMIT_FLOP, |g| g * 1e9)
}

/// Storage buffers the step's tensors can spread over (bindings 0..4).
pub const GPU_MAX_BUFFERS: usize = 7;
/// Elements one buffer can address: the low 29 bits of an offset.
const BUF_SHIFT: u32 = 29;
const BUF_ELEMS: u64 = 1 << BUF_SHIFT;

/// Bump allocator over f32 slots of up to [`GPU_MAX_BUFFERS`] buffers of
/// `cap` elements each. A tensor never straddles buffers; its offset carries
/// the buffer in the top bits (see `ld`/`st` in the shader).
struct Arena {
    cap: u64,
    used: Vec<u64>,
}

impl Arena {
    fn new(cap: u64) -> Self {
        Self { cap: cap.min(BUF_ELEMS), used: vec![0] }
    }

    fn take(&mut self, n: usize) -> Result<u32, GpuError> {
        let n = n as u64;
        if n > self.cap {
            return Err(GpuError::Device(format!(
                "un tensor de {} MiB no cabe en un buffer de {} MiB",
                (n * 4) >> 20,
                (self.cap * 4) >> 20
            )));
        }
        let last = self.used.len() - 1;
        if self.used[last] + n > self.cap {
            if self.used.len() == GPU_MAX_BUFFERS {
                return Err(GpuError::Device(format!(
                    "el paso no cabe en {GPU_MAX_BUFFERS} buffers de {} MiB",
                    (self.cap * 4) >> 20
                )));
            }
            self.used.push(0);
        }
        let b = self.used.len() - 1;
        let at = self.used[b];
        self.used[b] += n;
        Ok(((b as u32) << BUF_SHIFT) | at as u32)
    }

    /// Starts a new buffer and returns the offset of its first element.
    fn fresh(&mut self) -> Result<u32, GpuError> {
        if self.used.len() == GPU_MAX_BUFFERS {
            return Err(GpuError::Device(format!(
                "el paso no cabe en {GPU_MAX_BUFFERS} buffers de {} MiB",
                (self.cap * 4) >> 20
            )));
        }
        self.used.push(0);
        Ok(((self.used.len() - 1) as u32) << BUF_SHIFT)
    }

    fn total_bytes(&self) -> u64 {
        self.used.iter().sum::<u64>() * 4
    }
}

/// Storage buffer of an offset (its top bits) and the byte offset inside it.
fn host_at(off: u32) -> (usize, u64) {
    ((off >> BUF_SHIFT) as usize, (off & (BUF_ELEMS as u32 - 1)) as u64 * 4)
}

/// Overrides for [`GpuTrainer::with_options`].
#[derive(Clone, Copy, Debug)]
pub struct GpuTrainerOptions {
    /// Elements per storage buffer, below the device limit.
    pub buffer_cap: Option<u64>,
    /// Products with at least this many 128×128 output tiles use the
    /// 128×128 kernel (1 sends every product there).
    pub matmul_big_min_tiles: u32,
    /// The 128×128 products use `matmul_big_pf` (next tile read while the
    /// current one is multiplied; same bits as `matmul_big`). Off by default
    /// until measured on hardware: `AURALIS_GPU_PREFETCH=1` turns it on.
    pub matmul_prefetch: bool,
    /// The 128×128 products use `matmul_big_direct`: `matmul_pf`'s reads with
    /// the buffer and layout picked once per tile instead of once per
    /// element (no `ld` switch in the loads). Same bits as `matmul_big`.
    /// Takes precedence over `matmul_prefetch`. On by default: 22 % less
    /// per C3 step on an RTX 3060 (1 Jan 2027). `AURALIS_GPU_MATMUL=big`
    /// or `=pf` go back to `matmul_big` or `matmul_big_pf`.
    pub matmul_direct: bool,
    /// The attention products use `bmm_direct` (reads straight from the
    /// buffer, as `matmul_big_direct`; same bits as `bmm`). `None`: `bmm`,
    /// and [`GpuTrainer::autotune_bmm`] can switch after timing both.
    /// `AURALIS_GPU_BMM=direct|plain` fixes it.
    pub bmm_direct: Option<bool>,
    /// Recompute each layer's activations in the backward pass instead of
    /// keeping them: only each layer's input stays, and one set of buffers
    /// serves every layer. The same kernels run on the same inputs, so the
    /// gradients are bit for bit the same, for about a third more work.
    /// `None`: when the activations of all layers would pass
    /// [`RECOMPUTE_AUTO_BYTES`]. `AURALIS_GPU_RECOMPUTE=0|1` forces it.
    pub recompute: Option<bool>,
    /// Work per submission ([`SUBMIT_FLOP`] by default).
    pub submit_flop: Option<f64>,
}

/// Above this many bytes of per-layer activations, [`GpuTrainerOptions`]
/// recomputes them. A 220 M model at context 1 024 (6 GB in all) trains on a
/// 12 GB RTX 3060; 8.3 GB does not.
pub const RECOMPUTE_AUTO_BYTES: u64 = 2 << 30;

impl Default for GpuTrainerOptions {
    fn default() -> Self {
        Self {
            buffer_cap: None,
            matmul_big_min_tiles: MATMUL_BIG_TILES,
            matmul_prefetch: std::env::var("AURALIS_GPU_PREFETCH").as_deref() == Ok("1")
                || std::env::var("AURALIS_GPU_MATMUL").as_deref() == Ok("pf"),
            bmm_direct: match std::env::var("AURALIS_GPU_BMM").as_deref() {
                Ok("direct") => Some(true),
                Ok("plain") => Some(false),
                _ => None,
            },
            matmul_direct: !matches!(std::env::var("AURALIS_GPU_MATMUL").as_deref(), Ok("big") | Ok("pf"))
                && std::env::var("AURALIS_GPU_PREFETCH").as_deref() != Ok("1"),
            recompute: match std::env::var("AURALIS_GPU_RECOMPUTE").as_deref() {
                Ok("1") => Some(true),
                Ok("0") => Some(false),
                _ => None,
            },
            submit_flop: None,
        }
    }
}

/// Training step of the reference model on the GPU.
pub struct GpuTrainer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Buffer 0 starts with the parameters; gradients, Adam's moments, norm
    /// and losses follow (or, for large models, the gradients and moments
    /// have buffers of their own), then the activations.
    mem: wgpu::Buffer,
    mems: Vec<wgpu::Buffer>,
    /// Offset of the gradients (`gp`: the gradient of slot s is at s + gp).
    grads: u32,
    recompute: bool,
    /// Indices of `ops` where a new submission starts ([`submit_cuts`]).
    cuts: Vec<usize>,
    buffers: usize,
    total_bytes: u64,
    ints: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind_groups: Vec<wgpu::BindGroup>,
    pipelines: Vec<wgpu::ComputePipeline>,
    ops: Vec<Op>,
    params: usize,
    vocab: usize,
    batch: usize,
    t: usize,
    loss_off: u32,
    /// Gradient scale of each row of the loss (see the `xent` kernel).
    row_scale: u32,
    /// `ops[..forward_ops]` is the forward pass up to the per-row losses.
    forward_ops: usize,
    opt_ops: Vec<Op>,
    opt_bind_groups: Vec<wgpu::BindGroup>,
    adam_uniform: wgpu::Buffer,
    small_readback: wgpu::Buffer,
    adam_m: u32,
    adam_v: u32,
    norm2: u32,
}

fn uni(a: [u32; 4], b: [u32; 4], c: [u32; 4], d: [u32; 4]) -> [u32; 16] {
    let mut out = [0u32; 16];
    out[..4].copy_from_slice(&a);
    out[4..8].copy_from_slice(&b);
    out[8..12].copy_from_slice(&c);
    out[12..].copy_from_slice(&d);
    out
}

fn groups_1d(n: usize) -> (u32, u32) {
    let wgs = (n as u32).div_ceil(WG).max(1);
    // `flat()` in the shader maps (x, y) back to one index with x * 64 lanes.
    if wgs <= 65_535 {
        (wgs, 1)
    } else {
        (65_535, wgs.div_ceil(65_535))
    }
}

impl GpuTrainer {
    /// Checks that `gpt` is the supported configuration, lays out the buffer
    /// for `batch` sequences of `t` tokens and uploads the parameters.
    pub fn new(ctx: &GpuContext, gpt: &Gpt, batch: usize, t: usize) -> Result<Self, GpuError> {
        Self::with_buffer_cap(ctx, gpt, batch, t, None)
    }

    /// As [`Self::new`], with each storage buffer limited to `buffer_cap`
    /// f32 elements (never above the device's limit), so that tests can
    /// spread a small model over several buffers.
    pub fn with_buffer_cap(
        ctx: &GpuContext,
        gpt: &Gpt,
        batch: usize,
        t: usize,
        buffer_cap: Option<u64>,
    ) -> Result<Self, GpuError> {
        Self::with_options(ctx, gpt, batch, t, GpuTrainerOptions { buffer_cap, ..Default::default() })
    }

    /// Whether the GPU step supports `gpt` (normalization, positions,
    /// attention), without allocating anything on the device. A model of
    /// hundreds of millions of parameters takes most of a 12 GB card: probing
    /// it with a whole trainer and then building the real one held both.
    pub fn supports(gpt: &Gpt) -> Result<(), GpuError> {
        let unsupported = |what: &str| GpuError::Device(format!("modelo no soportado en GPU: {what}"));
        if gpt.normalization() != NormalizationKind::LayerNorm {
            return Err(unsupported("solo LayerNorm"));
        }
        if gpt.position_kind() != PositionKind::LearnedAbsolute {
            return Err(unsupported("solo posiciones aprendidas absolutas"));
        }
        if gpt.n_kv_head() != gpt.cfg.n_head || gpt.attention_window() != 0 {
            return Err(unsupported("solo atención densa multi-cabeza"));
        }
        Ok(())
    }

    /// As [`Self::new`] with layout and kernel-choice overrides (tests).
    pub fn with_options(
        ctx: &GpuContext,
        gpt: &Gpt,
        batch: usize,
        t: usize,
        options: GpuTrainerOptions,
    ) -> Result<Self, GpuError> {
        let buffer_cap = options.buffer_cap;
        let big_tiles = options.matmul_big_min_tiles;
        let prefetch = options.matmul_prefetch;
        let direct = options.matmul_direct;
        let bmm_kernel = if options.bmm_direct == Some(true) { Kernel::BmmDirect } else { Kernel::Bmm };
        let cfg = gpt.cfg;
        let unsupported = |what: &str| GpuError::Device(format!("modelo no soportado en GPU: {what}"));
        Self::supports(gpt)?;
        if batch == 0 || t == 0 || t > cfg.block {
            return Err(GpuError::Shape);
        }
        let (d, ff, vocab, heads) = (cfg.n_embd, cfg.n_ff, cfg.vocab, cfg.n_head);
        let hd = d / heads;
        let rows = batch * t;

        let limits = ctx.device().limits();
        let device_cap = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size) / 4;
        let cap = buffer_cap.map_or(device_cap, |c| c.min(device_cap));

        // Parameters, in collect_params order.
        let mut a = Arena::new(cap);
        let tok_emb = a.take(vocab * d)?;
        let pos_emb = a.take(cfg.block * d)?;
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            blocks.push(BlockOffsets {
                ln1_g: a.take(d)?,
                ln1_b: a.take(d)?,
                wq: a.take(d * d)?,
                wk: a.take(d * d)?,
                wv: a.take(d * d)?,
                wo: a.take(d * d)?,
                ln2_g: a.take(d)?,
                ln2_b: a.take(d)?,
                w1: a.take(d * ff)?,
                b1: a.take(ff)?,
                w2: a.take(ff * d)?,
                b2: a.take(d)?,
            });
        }
        let ln_f_g = a.take(d)?;
        let ln_f_b = a.take(d)?;
        // Tied embeddings: no w_out; the output projection reads tok_emb.
        let tied = gpt.tied_embeddings();
        let w_out = if tied { NONE } else { a.take(d * vocab)? };
        let b_out = a.take(vocab)?;
        if a.used.len() != 1 {
            return Err(GpuError::Device(format!(
                "los parámetros ({} MiB) no caben en un buffer de {} MiB",
                (a.total_bytes()) >> 20,
                (a.cap * 4) >> 20
            )));
        }
        let params = a.used[0] as usize;
        let host_params = gpt.collect_params();
        if host_params.len() != params {
            return Err(unsupported("la disposición de parámetros no coincide"));
        }
        // The gradient of slot s is at s + gp. If parameters, gradients and
        // Adam's moments fit in buffer 0 they go there one after the other;
        // if not (large models), the gradients and each moment take a buffer
        // of their own, from its first element, so that s + gp still holds.
        let state = 4 * params as u64 + NORM_PARTS as u64 + 1 + rows as u64;
        let (gp, adam_m, adam_v) = if state <= a.cap {
            let gp = a.take(params)?;
            (gp, a.take(params)?, a.take(params)?)
        } else {
            let gp = a.fresh()?;
            a.take(params)?;
            let m = a.fresh()?;
            a.take(params)?;
            let v = a.fresh()?;
            a.take(params)?;
            (gp, m, v)
        };
        // The gradient norm and the losses, read by the host.
        let norm_parts = a.take(NORM_PARTS as usize)?;
        let norm2 = a.take(1)?;
        let loss_off = a.take(rows)?;
        let row_scale = a.take(rows)?;

        // Activations. With recomputation, each layer keeps only its input
        // and one set of buffers serves every layer's other activations.
        let per_layer = (rows * (11 * d + 2 + 2 * ff) + batch * heads * t * t) as u64 * 4;
        let recompute = options.recompute.unwrap_or(per_layer * cfg.n_layer as u64 > RECOMPUTE_AUTO_BYTES);
        let x0 = a.take(rows * d)?;
        let take_acts = |a: &mut Arena, x_in: u32| -> Result<LayerActs, GpuError> {
            Ok(LayerActs {
                x_in,
                xhat1: a.take(rows * d)?,
                inv1: a.take(rows)?,
                h1: a.take(rows * d)?,
                q: a.take(rows * d)?,
                k: a.take(rows * d)?,
                v: a.take(rows * d)?,
                probs: a.take(batch * heads * t * t)?,
                att: a.take(rows * d)?,
                r1: a.take(rows * d)?,
                xhat2: a.take(rows * d)?,
                inv2: a.take(rows)?,
                h2: a.take(rows * d)?,
                ff_pre: a.take(rows * ff)?,
                ff_act: a.take(rows * ff)?,
            })
        };
        let shared = if recompute { Some(take_acts(&mut a, NONE)?) } else { None };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut x_in = x0;
        for _ in 0..cfg.n_layer {
            let l = match shared {
                Some(s) => LayerActs { x_in, ..s },
                None => take_acts(&mut a, x_in)?,
            };
            x_in = a.take(rows * d)?; // this layer's output, next layer's input
            layers.push(l);
        }
        let x_last = x_in;
        let xhat_f = a.take(rows * d)?;
        let inv_f = a.take(rows)?;
        let h_f = a.take(rows * d)?;
        let logits = a.take(rows * vocab)?;
        let dx = a.take(rows * d)?;
        let res = a.take(rows * d)?;
        let tmp = a.take(rows * d)?;
        let dff = a.take(rows * ff)?;
        let dq = a.take(rows * d)?;
        let dk = a.take(rows * d)?;
        let dv = a.take(rows * d)?;
        let ds = a.take(batch * heads * t * t)?;
        let scratch_len = SPLIT_K_SCRATCH.min((a.cap / 4) as u32);
        let scratch = a.take(scratch_len as usize)?;

        // Ints: x[rows], y[rows], csr[vocab + 1], rows list[rows].
        let x_i = 0u32;
        let y_i = rows as u32;
        let csr_i = 2 * rows as u32;
        let list_i = csr_i + vocab as u32 + 1;
        let ints_len = list_i as usize + rows;

        let (r, d32, ff32, v32) = (rows as u32, d as u32, ff as u32, vocab as u32);
        let scale_att = (1.0 / (hd as f32).sqrt()).to_bits();
        let mut ops: Vec<Op> = Vec::new();
        let mm = |ops: &mut Vec<Op>,
                  rows: u32,
                  inner: u32,
                  cols: u32,
                  form: u32,
                  (a_off, b_off, o_off): (u32, u32, u32),
                  bias: u32,
                  add: u32,
                  acc: bool| {
            // Large outputs: 128×128 tiles; otherwise 64×64 (and split-K).
            let big = cols.div_ceil(128) * rows.div_ceil(128) >= big_tiles;
            let big_kernel = if direct {
                Kernel::MatmulBigDirect
            } else if prefetch {
                Kernel::MatmulBigPf
            } else {
                Kernel::MatmulBig
            };
            let (kernel, side) = if big { (big_kernel, 128) } else { (Kernel::Matmul, 64) };
            let tiles = (cols.div_ceil(side), rows.div_ceil(side));
            let (chunks, chunk) = split_k(tiles.0 * tiles.1 * (side / 64) * (side / 64), inner, rows * cols, scratch_len);
            let a = [rows, inner, cols, form];
            let b = [a_off, b_off, o_off, bias];
            if chunks == 1 {
                ops.push(Op {
                    kernel,
                    uniform: uni(a, b, [add, acc as u32, 0, NONE], [0; 4]),
                    groups: (tiles.0, tiles.1, 1),
                });
            } else {
                let c = [add, acc as u32, chunk, scratch];
                ops.push(Op { kernel, uniform: uni(a, b, c, [0; 4]), groups: (tiles.0, tiles.1, chunks) });
                let (x, y) = groups_1d((rows * cols) as usize);
                ops.push(Op { kernel: Kernel::MatmulReduce, uniform: uni(a, b, c, [chunks, 0, 0, 0]), groups: (x, y, 1) });
            }
        };
        let one = |ops: &mut Vec<Op>, kernel: Kernel, n: usize, u: [u32; 16]| {
            let groups = match kernel {
                // One 16×16 workgroup per 16 columns (column reductions).
                Kernel::Colsum | Kernel::LnBwdParams => ((n as u32).div_ceil(16).max(1), 1, 1),
                // One 64-lane workgroup per attention row (`attn_row`).
                Kernel::AttnFwd | Kernel::AttnBwdQ | Kernel::LnFwd | Kernel::LnBwdX => {
                    let rows = n as u32;
                    if rows <= 65_535 {
                        (rows.max(1), 1, 1)
                    } else {
                        (65_535, rows.div_ceil(65_535), 1)
                    }
                }
                _ => {
                    let (x, y) = groups_1d(n);
                    (x, y, 1)
                }
            };
            ops.push(Op { kernel, uniform: u, groups });
        };
        let (ab, abt, atb) = (0u32, 1u32, 2u32);
        // Attention products per (batch, head): form, (A, B, out), square
        // operands (bits 0/1/2), rows, inner, cols, scale.
        let bh = (batch * heads) as u32;
        let (t32, h32, hd32) = (t as u32, heads as u32, hd as u32);
        let bmm = |ops: &mut Vec<Op>, form: u32, (a_off, b_off, o_off): (u32, u32, u32), modes: u32, (rows, inner, cols): (u32, u32, u32), scale: u32| {
            ops.push(Op {
                kernel: bmm_kernel,
                uniform: uni([rows, inner, cols, form], [a_off, b_off, o_off, modes], [t32, h32, hd32, 0], [scale, 0, 0, 0]),
                groups: (cols.div_ceil(64), rows.div_ceil(64), bh),
            });
        };
        let one_f = 1.0f32.to_bits();

        // ---------------- forward ----------------
        one(&mut ops, Kernel::Embed, rows * d, uni([r, t as u32, d32, x_i], [tok_emb, pos_emb, x0, 0], [0; 4], [0; 4]));
        // One layer's forward; without `out`, everything but its output (what
        // recomputation needs before the layer's backward).
        let forward_layer = |ops: &mut Vec<Op>, l: &LayerActs, b: &BlockOffsets, out: Option<u32>| {
            one(ops, Kernel::LnFwd, rows, uni([r, d32, 0, 0], [l.x_in, b.ln1_g, b.ln1_b, l.h1], [l.xhat1, l.inv1, 0, 0], [0; 4]));
            mm(ops, r, d32, d32, ab, (l.h1, b.wq, l.q), NONE, NONE, false);
            mm(ops, r, d32, d32, ab, (l.h1, b.wk, l.k), NONE, NONE, false);
            mm(ops, r, d32, d32, ab, (l.h1, b.wv, l.v), NONE, NONE, false);
            let au = [batch as u32, t as u32, heads as u32, hd as u32];
            // S = Q·Kᵀ · scale (all t×t; the softmax masks j > i).
            bmm(ops, abt, (l.q, l.k, l.probs), 0b100, (t32, hd32, t32), scale_att);
            one(ops, Kernel::AttnFwd, batch * heads * t, uni(au, [l.q, l.k, l.v, l.att], [l.probs, 0, 0, 0], [scale_att, 0, 0, 0]));
            // att = P·V
            bmm(ops, ab, (l.probs, l.v, l.att), 0b001, (t32, t32, hd32), one_f);
            mm(ops, r, d32, d32, ab, (l.att, b.wo, l.r1), NONE, l.x_in, false);
            one(ops, Kernel::LnFwd, rows, uni([r, d32, 0, 0], [l.r1, b.ln2_g, b.ln2_b, l.h2], [l.xhat2, l.inv2, 0, 0], [0; 4]));
            mm(ops, r, d32, ff32, ab, (l.h2, b.w1, l.ff_pre), b.b1, NONE, false);
            one(ops, Kernel::Gelu, rows * ff, uni([r * ff32, 0, 0, 0], [l.ff_pre, l.ff_act, 0, 0], [0; 4], [0; 4]));
            if let Some(out) = out {
                mm(ops, r, ff32, d32, ab, (l.ff_act, b.w2, out), b.b2, l.r1, false);
            }
        };
        for (li, (l, b)) in layers.iter().zip(&blocks).enumerate() {
            let out = if li + 1 < cfg.n_layer { layers[li + 1].x_in } else { x_last };
            forward_layer(&mut ops, l, b, Some(out));
        }
        one(&mut ops, Kernel::LnFwd, rows, uni([r, d32, 0, 0], [x_last, ln_f_g, ln_f_b, h_f], [xhat_f, inv_f, 0, 0], [0; 4]));
        // Tied output: every product with tok_emb carries gpt.output_scale().
        let out_scale = gpt.output_scale();
        let scale_from = |ops: &mut Vec<Op>, from: usize| {
            if out_scale != 1.0 {
                for op in &mut ops[from..] {
                    op.uniform[13] = out_scale.to_bits();
                }
            }
        };
        if tied {
            // logits = s · h · tok_embᵀ
            let from = ops.len();
            mm(&mut ops, r, d32, v32, abt, (h_f, tok_emb, logits), b_out, NONE, false);
            scale_from(&mut ops, from);
        } else {
            mm(&mut ops, r, d32, v32, ab, (h_f, w_out, logits), b_out, NONE, false);
        }
        one(&mut ops, Kernel::Xent, rows, uni([r, v32, y_i, row_scale], [logits, loss_off, 0, 0], [0; 4], [0; 4]));
        let forward_ops = ops.len();

        // ---------------- backward ----------------
        let dlogits = logits;
        if tied {
            // d tok_emb += s · dlogitsᵀ · h (emb_tok adds the input side later).
            let from = ops.len();
            mm(&mut ops, v32, r, d32, atb, (dlogits, h_f, tok_emb + gp), NONE, NONE, true);
            scale_from(&mut ops, from);
        } else {
            mm(&mut ops, d32, r, v32, atb, (h_f, dlogits, w_out + gp), NONE, NONE, true);
        }
        one(&mut ops, Kernel::Colsum, vocab, uni([r, v32, 0, 0], [dlogits, b_out + gp, 0, 0], [0; 4], [0; 4]));
        if tied {
            let from = ops.len();
            mm(&mut ops, r, v32, d32, ab, (dlogits, tok_emb, tmp), NONE, NONE, false);
            scale_from(&mut ops, from);
        } else {
            mm(&mut ops, r, v32, d32, abt, (dlogits, w_out, tmp), NONE, NONE, false);
        }
        one(&mut ops, Kernel::LnBwdX, rows, uni([r, d32, 0, 0], [tmp, xhat_f, inv_f, ln_f_g], [dx, 0, 0, 0], [0; 4]));
        one(&mut ops, Kernel::LnBwdParams, d, uni([r, d32, 0, 0], [tmp, xhat_f, ln_f_g + gp, ln_f_b + gp], [0; 4], [0; 4]));

        for li in (0..cfg.n_layer).rev() {
            let l = &layers[li];
            let b = &blocks[li];
            if recompute {
                forward_layer(&mut ops, l, b, None);
            }
            // FF: dx is the gradient of the layer output.
            mm(&mut ops, ff32, r, d32, atb, (l.ff_act, dx, b.w2 + gp), NONE, NONE, true);
            one(&mut ops, Kernel::Colsum, d, uni([r, d32, 0, 0], [dx, b.b2 + gp, 0, 0], [0; 4], [0; 4]));
            mm(&mut ops, r, d32, ff32, abt, (dx, b.w2, dff), NONE, NONE, false);
            one(&mut ops, Kernel::Elementwise, rows * ff, uni([r * ff32, 1, 0, 0], [dff, l.ff_pre, dff, 0], [0; 4], [0; 4]));
            mm(&mut ops, d32, r, ff32, atb, (l.h2, dff, b.w1 + gp), NONE, NONE, true);
            one(&mut ops, Kernel::Colsum, ff, uni([r, ff32, 0, 0], [dff, b.b1 + gp, 0, 0], [0; 4], [0; 4]));
            mm(&mut ops, r, ff32, d32, abt, (dff, b.w1, tmp), NONE, NONE, false);
            // LN2, then res = dx + dLN2 (gradient of r1).
            one(&mut ops, Kernel::LnBwdX, rows, uni([r, d32, 0, 0], [tmp, l.xhat2, l.inv2, b.ln2_g], [res, 0, 0, 0], [0; 4]));
            one(&mut ops, Kernel::LnBwdParams, d, uni([r, d32, 0, 0], [tmp, l.xhat2, b.ln2_g + gp, b.ln2_b + gp], [0; 4], [0; 4]));
            one(&mut ops, Kernel::Elementwise, rows * d, uni([r * d32, 0, 0, 0], [dx, res, res, 0], [0; 4], [0; 4]));
            // Output projection of attention.
            mm(&mut ops, d32, r, d32, atb, (l.att, res, b.wo + gp), NONE, NONE, true);
            mm(&mut ops, r, d32, d32, abt, (res, b.wo, tmp), NONE, NONE, false);
            // Attention.
            let au = [batch as u32, t as u32, heads as u32, hd as u32];
            // dP = dOut·Vᵀ
            bmm(&mut ops, abt, (tmp, l.v, ds), 0b100, (t32, hd32, t32), one_f);
            one(&mut ops, Kernel::AttnBwdQ, batch * heads * t, uni(au, [l.q, l.k, l.v, tmp], [l.probs, ds, dq, 0], [scale_att, 0, 0, 0]));
            // dQ = dS·K, dK = dSᵀ·Q, dV = Pᵀ·dOut
            bmm(&mut ops, ab, (ds, l.k, dq), 0b001, (t32, t32, hd32), one_f);
            bmm(&mut ops, atb, (ds, l.q, dk), 0b001, (t32, t32, hd32), one_f);
            bmm(&mut ops, atb, (l.probs, tmp, dv), 0b001, (t32, t32, hd32), one_f);
            mm(&mut ops, d32, r, d32, atb, (l.h1, dq, b.wq + gp), NONE, NONE, true);
            mm(&mut ops, d32, r, d32, atb, (l.h1, dk, b.wk + gp), NONE, NONE, true);
            mm(&mut ops, d32, r, d32, atb, (l.h1, dv, b.wv + gp), NONE, NONE, true);
            mm(&mut ops, r, d32, d32, abt, (dq, b.wq, tmp), NONE, NONE, false);
            mm(&mut ops, r, d32, d32, abt, (dk, b.wk, tmp), NONE, NONE, true);
            mm(&mut ops, r, d32, d32, abt, (dv, b.wv, tmp), NONE, NONE, true);
            // LN1, then dx = res + dLN1 (gradient of the layer input).
            one(&mut ops, Kernel::LnBwdX, rows, uni([r, d32, 0, 0], [tmp, l.xhat1, l.inv1, b.ln1_g], [dx, 0, 0, 0], [0; 4]));
            one(&mut ops, Kernel::LnBwdParams, d, uni([r, d32, 0, 0], [tmp, l.xhat1, b.ln1_g + gp, b.ln1_b + gp], [0; 4], [0; 4]));
            one(&mut ops, Kernel::Elementwise, rows * d, uni([r * d32, 0, 0, 0], [res, dx, dx, 0], [0; 4], [0; 4]));
        }
        one(&mut ops, Kernel::EmbTok, vocab * d, uni([v32, d32, csr_i, list_i], [dx, tok_emb + gp, 0, 0], [0; 4], [0; 4]));
        one(&mut ops, Kernel::EmbPos, t * d, uni([batch as u32, t as u32, d32, 0], [dx, pos_emb + gp, 0, 0], [0; 4], [0; 4]));

        // ---------------- device objects ----------------
        let device = ctx.device().clone();
        let queue = ctx.queue().clone();
        // One buffer per arena buffer in use; the unused bindings get a
        // one-element placeholder.
        // Out-of-memory is an error here, not a panic of wgpu's default handler.
        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let mems: Vec<wgpu::Buffer> = (0..GPU_MAX_BUFFERS)
            .map(|b| {
                let elems = a.used.get(b).copied().unwrap_or(0).max(1);
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("auralis-train"),
                    size: elems * 4,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let buffers = a.used.len();
        let total_bytes = a.total_bytes();
        if let Some(e) = pollster::block_on(oom.pop()) {
            return Err(GpuError::Device(format!(
                "sin memoria en la GPU para {} MiB en {buffers} buffers: {e}",
                total_bytes >> 20
            )));
        }
        let mem = mems[0].clone();
        queue.write_buffer(&mem, 0, bytemuck::cast_slice(&host_params));
        let ints = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("auralis-ints"),
            size: (ints_len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("auralis-readback"),
            size: ((params + rows) * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("train"),
            source: wgpu::ShaderSource::Wgsl(format!("{TRAIN_WGSL}{}", matmul_direct_wgsl()).into()),
        });
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("train"),
            entries: &[
                entry(0, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(1, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(2, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(4, wgpu::BufferBindingType::Storage { read_only: true }),
                entry(5, wgpu::BufferBindingType::Uniform),
                entry(6, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(7, wgpu::BufferBindingType::Storage { read_only: false }),
                entry(8, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("train"),
            bind_group_layouts: &[Some(&layout)],
            ..Default::default()
        });
        let pipelines = KERNELS
            .iter()
            .map(|(_, name)| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let bind = |op: &Op| {
            let ub = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("op"),
                size: 64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&ub, 0, bytemuck::cast_slice(&op.uniform));
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("op"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: mems[0].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: mems[1].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: mems[2].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: mems[3].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: ints.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: ub.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: mems[4].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: mems[5].as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: mems[6].as_entire_binding() },
                ],
            });
            (ub, bg)
        };
        let bind_groups = ops.iter().map(|op| bind(op).1).collect();

        // Optimizer dispatches of a resident step: gradient norm, then
        // clipping + Adam. Adam's uniform changes every step (LR, bias
        // corrections), so its buffer is kept.
        let p32 = params as u32;
        let chunk = p32.div_ceil(NORM_PARTS);
        let (ax, ay) = groups_1d(params);
        let opt_ops = vec![
            Op { kernel: Kernel::SumsqPart, uniform: uni([p32, gp, norm_parts, chunk], [0; 4], [0; 4], [0; 4]), groups: (NORM_PARTS, 1, 1) },
            Op { kernel: Kernel::SumsqFinal, uniform: uni([NORM_PARTS, norm_parts, norm2, 0], [0; 4], [0; 4], [0; 4]), groups: (1, 1, 1) },
            Op { kernel: Kernel::Adam, uniform: uni([p32, adam_m, adam_v, norm2], [gp, 0, 0, 0], [0; 4], [0; 4]), groups: (ax, ay, 1) },
        ];
        let mut opt_bind_groups = Vec::new();
        let mut adam_uniform = None;
        for op in &opt_ops {
            let (ub, bg) = bind(op);
            if matches!(op.kernel, Kernel::Adam) {
                adam_uniform = Some(ub);
            }
            opt_bind_groups.push(bg);
        }
        let adam_uniform = adam_uniform.expect("adam op recorded");
        let small_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("auralis-loss-readback"),
            size: ((rows + 1) * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            mem,
            mems,
            grads: gp,
            recompute,
            cuts: submit_cuts(&ops, options.submit_flop.unwrap_or_else(submit_budget)),
            buffers,
            total_bytes,
            ints,
            readback,
            bind_groups,
            pipelines,
            ops,
            params,
            vocab,
            batch,
            t,
            loss_off,
            row_scale,
            forward_ops,
            opt_ops,
            opt_bind_groups,
            adam_uniform,
            small_readback,
            adam_m,
            adam_v,
            norm2,
        })
    }

    /// Whether the backward pass recomputes each layer's activations.
    pub fn recomputes(&self) -> bool {
        self.recompute
    }

    /// The buffer holding `off` and its byte offset there.
    fn at(&self, off: u32) -> (&wgpu::Buffer, u64) {
        let (b, byte) = host_at(off);
        (&self.mems[b], byte)
    }

    /// Storage buffers the step uses (1..=[`GPU_MAX_BUFFERS`]) and their
    /// total size in bytes.
    pub fn memory(&self) -> (usize, u64) {
        (self.buffers, self.total_bytes)
    }

    /// Number of dispatches in one step.
    pub fn dispatches(&self) -> usize {
        self.ops.len()
    }

    /// Replaces the parameters on the GPU (in [`Gpt::collect_params`] order).
    pub fn upload_params(&self, params: &[f32]) -> Result<(), GpuError> {
        if params.len() != self.params {
            return Err(GpuError::Shape);
        }
        self.queue.write_buffer(&self.mem, 0, bytemuck::cast_slice(params));
        Ok(())
    }

    fn upload_batch(&self, inputs: &[Vec<usize>], targets: &[Vec<usize>]) -> Result<(), GpuError> {
        self.upload_batch_weighted(inputs, targets, None)
    }

    /// Row scales of the loss: the plain mean (`1/rows`, the same bits as
    /// before weights existed), or each sequence's weighted mean, averaged
    /// over the batch.
    fn row_scales(&self, weights: Option<&[Vec<f32>]>) -> Result<Vec<f32>, GpuError> {
        let rows = self.batch * self.t;
        let Some(w) = weights else { return Ok(vec![1.0 / rows as f32; rows]) };
        if w.len() != self.batch || w.iter().any(|s| s.len() != self.t || s.iter().any(|x| !x.is_finite() || *x < 0.0)) {
            return Err(GpuError::Shape);
        }
        let mut out = Vec::with_capacity(rows);
        for s in w {
            let total: f32 = s.iter().sum();
            if total <= 0.0 {
                return Err(GpuError::Shape);
            }
            let k = 1.0 / (total * self.batch as f32);
            out.extend(s.iter().map(|x| x * k));
        }
        Ok(out)
    }

    fn upload_batch_weighted(
        &self,
        inputs: &[Vec<usize>],
        targets: &[Vec<usize>],
        weights: Option<&[Vec<f32>]>,
    ) -> Result<(), GpuError> {
        let scales = self.row_scales(weights)?;
        let (sb, so) = self.at(self.row_scale);
        self.queue.write_buffer(sb, so, bytemuck::cast_slice(&scales));
        if inputs.len() != self.batch
            || targets.len() != self.batch
            || inputs.iter().chain(targets).any(|s| s.len() != self.t)
            || inputs.iter().chain(targets).flatten().any(|&tok| tok >= self.vocab)
        {
            return Err(GpuError::Shape);
        }
        let rows = self.batch * self.t;
        let mut ints: Vec<u32> = Vec::with_capacity(3 * rows + self.vocab + 1);
        ints.extend(inputs.iter().flatten().map(|&x| x as u32));
        ints.extend(targets.iter().flatten().map(|&y| y as u32));
        // Rows of each input token, ascending, as CSR: a fixed summation
        // order for the token-embedding gradient.
        let mut counts = vec![0u32; self.vocab + 1];
        for &x in &ints[..rows] {
            counts[x as usize + 1] += 1;
        }
        for v in 0..self.vocab {
            counts[v + 1] += counts[v];
        }
        let mut fill = counts.clone();
        let mut list = vec![0u32; rows];
        for (row, &x) in ints[..rows].iter().enumerate() {
            list[fill[x as usize] as usize] = row as u32;
            fill[x as usize] += 1;
        }
        ints.extend(&counts);
        ints.extend(&list);
        self.queue.write_buffer(&self.ints, 0, bytemuck::cast_slice(&ints));
        Ok(())
    }

    /// Submits `self.ops[range]` cut at [`Self::cuts`]: `pre` runs on the
    /// first encoder before its dispatches and `post` on the last one after
    /// them. The queue keeps the order, so the result is that of one
    /// submission; only no submission runs long enough for a GPU reset.
    fn submit_ops(
        &self,
        range: std::ops::Range<usize>,
        pre: impl FnOnce(&mut wgpu::CommandEncoder),
        post: impl FnOnce(&mut wgpu::CommandEncoder),
    ) {
        let mut bounds = vec![range.start];
        bounds.extend(self.cuts.iter().copied().filter(|&c| c > range.start && c < range.end));
        bounds.push(range.end);
        let (mut pre, mut post) = (Some(pre), Some(post));
        for (k, w) in bounds.windows(2).enumerate() {
            let mut enc = self.device.create_command_encoder(&Default::default());
            if let Some(f) = pre.take() {
                f(&mut enc);
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for (op, bg) in self.ops[w[0]..w[1]].iter().zip(&self.bind_groups[w[0]..w[1]]) {
                    pass.set_pipeline(&self.pipelines[op.kernel as usize]);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(op.groups.0, op.groups.1, op.groups.2);
                }
            }
            if k + 2 == bounds.len() {
                if let Some(f) = post.take() {
                    f(&mut enc);
                }
            }
            self.queue.submit([enc.finish()]);
        }
    }

    /// The whole step (forward and backward, gradients from zero), then `post`.
    fn submit_step(&self, post: impl FnOnce(&mut wgpu::CommandEncoder)) {
        let (gb, go) = self.at(self.grads);
        // Gradients are accumulated with +=, so they start at zero.
        self.submit_ops(0..self.ops.len(), |enc| enc.clear_buffer(gb, go, Some((self.params * 4) as u64)), post);
    }

    /// Submissions a whole step is cut into.
    pub fn submissions(&self) -> usize {
        self.cuts.len() + 1
    }

    /// Mean minibatch loss and mean parameter gradient, as
    /// [`crate::batch::backward_batch_into`] defines them, computed on the GPU.
    pub fn loss_and_grads(
        &self,
        inputs: &[Vec<usize>],
        targets: &[Vec<usize>],
    ) -> Result<(f32, Vec<f32>), GpuError> {
        self.loss_and_grads_weighted(inputs, targets, None)
    }

    /// Like [`Self::loss_and_grads`], with a weight per target: each
    /// sequence's loss is `Σ w·CE / Σ w` (supervised fine-tuning trains only
    /// on the assistant's tokens). `None` is the plain mean, bit for bit.
    pub fn loss_and_grads_weighted(
        &self,
        inputs: &[Vec<usize>],
        targets: &[Vec<usize>],
        weights: Option<&[Vec<f32>]>,
    ) -> Result<(f32, Vec<f32>), GpuError> {
        self.upload_batch_weighted(inputs, targets, weights)?;
        let rows = self.batch * self.t;
        let (gb, go) = self.at(self.grads);
        let (lb, lo) = self.at(self.loss_off);
        self.submit_step(|enc| {
            enc.copy_buffer_to_buffer(gb, go, &self.readback, 0, (self.params * 4) as u64);
            enc.copy_buffer_to_buffer(lb, lo, &self.readback, (self.params * 4) as u64, (rows * 4) as u64);
        });
        let data = read_back(&self.device, &self.readback)?;
        let grads = data[..self.params].to_vec();
        // Per-sequence means, then the batch mean: the CPU definition.
        let loss = self.batch_loss(&data[self.params..self.params + rows], weights);
        Ok((loss, grads))
    }

    /// The minibatch loss from the per-row cross-entropies: each sequence's
    /// (weighted) mean, averaged over the batch.
    fn batch_loss(&self, ce: &[f32], weights: Option<&[Vec<f32>]>) -> f32 {
        let mut loss = 0.0f32;
        for s in 0..self.batch {
            let row = &ce[s * self.t..(s + 1) * self.t];
            loss += match weights {
                None => row.iter().sum::<f32>() / self.t as f32,
                Some(w) => {
                    let w = &w[s];
                    row.iter().zip(w).map(|(c, x)| c * x).sum::<f32>() / w.iter().sum::<f32>()
                }
            };
        }
        loss / self.batch as f32
    }

    /// Batch size and sequence length the trainer was laid out for.
    pub fn shape(&self) -> (usize, usize) {
        (self.batch, self.t)
    }

    /// Forward pass only: the mean next-token loss of each of the `batch`
    /// sequences, with the parameters currently on the GPU. Neither the
    /// parameters, the gradients nor the optimizer state change.
    pub fn sequence_losses(&self, inputs: &[Vec<usize>], targets: &[Vec<usize>]) -> Result<Vec<f32>, GpuError> {
        self.upload_batch(inputs, targets)?;
        let rows = self.batch * self.t;
        let (lb, lo) = self.at(self.loss_off);
        self.submit_ops(0..self.forward_ops, |_| {}, |enc| {
            enc.copy_buffer_to_buffer(lb, lo, &self.small_readback, 0, (rows * 4) as u64);
        });
        let data = read_back(&self.device, &self.small_readback)?;
        Ok((0..self.batch)
            .map(|s| data[s * self.t..(s + 1) * self.t].iter().sum::<f32>() / self.t as f32)
            .collect())
    }

    /// Forward pass only: the cross-entropy of every target (`batch × t`
    /// rows, sequence after sequence), with the parameters on the GPU.
    pub fn row_losses(&self, inputs: &[Vec<usize>], targets: &[Vec<usize>]) -> Result<Vec<f32>, GpuError> {
        self.upload_batch(inputs, targets)?;
        let rows = self.batch * self.t;
        let (lb, lo) = self.at(self.loss_off);
        self.submit_ops(0..self.forward_ops, |_| {}, |enc| {
            enc.copy_buffer_to_buffer(lb, lo, &self.small_readback, 0, (rows * 4) as u64);
        });
        let data = read_back(&self.device, &self.small_readback)?;
        Ok(data[..rows].to_vec())
    }

    /// Runs `steps` training steps' worth of forward+backward without reading
    /// anything back, one submission per step, and returns the wall time of
    /// each step: the GPU-side cost of the step, for benches.
    ///
    /// One step per submission keeps every submission short. Windows resets a
    /// GPU whose submission runs longer than about two seconds (TDR), which
    /// wgpu reports as a lost device; batching all steps into one submission
    /// hit it on an RTX 3060.
    pub fn time_steps(&self, inputs: &[Vec<usize>], targets: &[Vec<usize>], steps: u32) -> Result<Vec<f64>, GpuError> {
        self.upload_batch(inputs, targets)?;
        let mut times = Vec::with_capacity(steps as usize);
        for _ in 0..steps {
            let start = std::time::Instant::now();
            self.submit_step(|_| {});
            crate::gpu_wgpu::wait_gpu(&self.device)?;
            times.push(start.elapsed().as_secs_f64());
        }
        Ok(times)
    }
}

/// Parameters and Adam moments `(params, m, v)` of resident training.
pub type ResidentState = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Hyperparameters of one resident Adam step, computed on the host exactly as
/// [`crate::optim::Adam::update`] does.
#[derive(Clone, Copy, Debug)]
pub struct GpuAdamStep {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    /// `1 − β1ᵗ` for this step's `t`.
    pub bias1: f32,
    /// `1 − β2ᵗ`.
    pub bias2: f32,
    /// Global L2 clipping threshold.
    pub clip: f32,
    /// The first `prefix_len` parameters use `learning_rate × prefix_lr_scale`
    /// ([`crate::optim::Adam::set_prefix_lr_scale`]).
    pub prefix_len: u32,
    pub prefix_lr_scale: f32,
}

impl GpuTrainer {
    /// Uploads Adam's moments for resident training.
    pub fn upload_optimizer(&self, m: &[f32], v: &[f32]) -> Result<(), GpuError> {
        if m.len() != self.params || v.len() != self.params {
            return Err(GpuError::Shape);
        }
        self.queue.write_buffer(self.at(self.adam_m).0, self.at(self.adam_m).1, bytemuck::cast_slice(m));
        self.queue.write_buffer(self.at(self.adam_v).0, self.at(self.adam_v).1, bytemuck::cast_slice(v));
        Ok(())
    }

    /// One training step with parameters and Adam state resident on the GPU:
    /// forward, backward, global gradient norm, clipping and Adam in one
    /// submission. Only the batch goes up and only the per-token losses and
    /// the squared norm come back. Returns the mean minibatch loss (as
    /// [`Self::loss_and_grads`]) and the gradient norm before clipping.
    ///
    /// Tolerant (ADR 0002): the norm is an f32 sum in a fixed order (the CPU
    /// sums in f64), so a step whose norm is within rounding of the threshold
    /// can clip on one device and not on the other.
    pub fn train_step_resident(
        &self,
        inputs: &[Vec<usize>],
        targets: &[Vec<usize>],
        step: GpuAdamStep,
    ) -> Result<(f32, f32), GpuError> {
        self.train_step_resident_weighted(inputs, targets, None, step)
    }

    /// [`Self::train_step_resident`] with a weight per target (as
    /// [`Self::loss_and_grads_weighted`]).
    pub fn train_step_resident_weighted(
        &self,
        inputs: &[Vec<usize>],
        targets: &[Vec<usize>],
        weights: Option<&[Vec<f32>]>,
        step: GpuAdamStep,
    ) -> Result<(f32, f32), GpuError> {
        self.upload_batch_weighted(inputs, targets, weights)?;
        let mut u = self.opt_ops[2].uniform;
        u[8..12].copy_from_slice(&[step.learning_rate, step.beta1, step.beta2, step.eps].map(f32::to_bits));
        u[12..15].copy_from_slice(&[step.bias1, step.bias2, step.clip].map(f32::to_bits));
        u[5] = step.prefix_len;
        u[6] = step.prefix_lr_scale.to_bits();
        self.queue.write_buffer(&self.adam_uniform, 0, bytemuck::cast_slice(&u));
        let rows = self.batch * self.t;
        let (lb, lo) = self.at(self.loss_off);
        let (nb, no) = self.at(self.norm2);
        self.submit_step(|enc| {
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for (op, bg) in self.opt_ops.iter().zip(&self.opt_bind_groups) {
                    pass.set_pipeline(&self.pipelines[op.kernel as usize]);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(op.groups.0, op.groups.1, op.groups.2);
                }
            }
            enc.copy_buffer_to_buffer(lb, lo, &self.small_readback, 0, (rows * 4) as u64);
            enc.copy_buffer_to_buffer(nb, no, &self.small_readback, (rows * 4) as u64, 4);
        });
        let data = read_back(&self.device, &self.small_readback)?;
        Ok((self.batch_loss(&data[..rows], weights), data[rows].sqrt()))
    }

    /// Parameters only, from the GPU.
    pub fn download_params(&self) -> Result<Vec<f32>, GpuError> {
        let mut out = vec![0.0f32; self.params];
        self.download_params_into(&mut out)?;
        Ok(out)
    }

    /// The parameters, written into `out` (as long as the model) without a
    /// host copy in between: the only extra memory is the mapped staging
    /// buffer, released before returning.
    pub fn download_params_into(&self, out: &mut [f32]) -> Result<(), GpuError> {
        self.download_range_into(&self.mem, 0, out)
    }

    /// Parameters and Adam moments `(params, m, v)` from the GPU.
    pub fn download_state(&self) -> Result<ResidentState, GpuError> {
        let p = self.params;
        let (mut a, mut b, mut c) = (vec![0.0f32; p], vec![0.0f32; p], vec![0.0f32; p]);
        self.download_state_into(&mut a, &mut b, &mut c)?;
        Ok((a, b, c))
    }

    /// Parameters and Adam moments, each written straight into its slice,
    /// one at a time: a 220 M model needs one staging buffer of 0.9 GB at a
    /// time instead of 2.6 GB mapped plus 5.3 GB of copies (the C3 small run
    /// ran out of host memory there at the end of a segment).
    pub fn download_state_into(&self, params: &mut [f32], m: &mut [f32], v: &mut [f32]) -> Result<(), GpuError> {
        self.download_range_into(&self.mem, 0, params)?;
        let (buf, off) = self.at(self.adam_m);
        self.download_range_into(buf, off, m)?;
        let (buf, off) = self.at(self.adam_v);
        self.download_range_into(buf, off, v)
    }

    fn download_range_into(&self, src: &wgpu::Buffer, offset: u64, out: &mut [f32]) -> Result<(), GpuError> {
        if out.len() != self.params {
            return Err(GpuError::Readback(format!("readback de {} floats en un destino de {}", self.params, out.len())));
        }
        let n = self.params as u64 * 4;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("auralis-state-readback"),
            size: n,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, offset, &buf, 0, n);
        self.queue.submit([enc.finish()]);
        read_back_into(&self.device, &buf, out)?;
        buf.destroy();
        Ok(())
    }
}

/// One kernel's share of a step: name, seconds, dispatches and FLOPs (matmuls).
pub type KernelTime = (&'static str, f64, usize, f64);

impl GpuTrainer {
    /// GPU time of each kernel in one step, for finding where a step goes.
    ///
    /// Each recorded dispatch is replayed `reps` times in its own submission
    /// (best of three), so a kernel's share is the sum over its dispatches of
    /// the time per replay. Replaying accumulating dispatches overwrites the
    /// step's buffers: the trainer's parameters and activations are garbage
    /// afterwards, so only benches call this. Returns `(kernel, seconds,
    /// dispatches)` sorted by time, plus the matmul FLOPs of one step.
    /// Times the attention products with `bmm` and with `bmm_direct` (the
    /// same bits) on this trainer's shapes, and keeps the faster one: best of
    /// three runs of every product, each kernel in turn. Reads whatever the
    /// activation buffers hold and writes only the products' outputs, which
    /// the next step overwrites, so it can run before any step. Returns the
    /// seconds of one pass with each, and whether `bmm_direct` was kept.
    pub fn autotune_bmm(&mut self) -> Result<(f64, f64, bool), GpuError> {
        if !self.ops.iter().any(|o| matches!(o.kernel, Kernel::Bmm | Kernel::BmmDirect)) {
            return Ok((0.0, 0.0, false));
        }
        let time = |this: &Self, kernel: Kernel| -> Result<f64, GpuError> {
            let mut total = 0.0;
            for (op, bg) in this.ops.iter().zip(&this.bind_groups) {
                if !matches!(op.kernel, Kernel::Bmm | Kernel::BmmDirect) {
                    continue;
                }
                let mut best = f64::INFINITY;
                for _ in 0..3 {
                    let start = std::time::Instant::now();
                    let mut enc = this.device.create_command_encoder(&Default::default());
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&this.pipelines[kernel as usize]);
                        pass.set_bind_group(0, bg, &[]);
                        pass.dispatch_workgroups(op.groups.0, op.groups.1, op.groups.2);
                    }
                    this.queue.submit([enc.finish()]);
                    crate::gpu_wgpu::wait_gpu(&this.device)?;
                    best = best.min(start.elapsed().as_secs_f64());
                }
                total += best;
            }
            Ok(total)
        };
        let (mut plain, mut direct) = (f64::INFINITY, f64::INFINITY);
        for _ in 0..2 {
            plain = plain.min(time(self, Kernel::Bmm)?);
            direct = direct.min(time(self, Kernel::BmmDirect)?);
        }
        let keep = direct < plain * 0.98;
        let kernel = if keep { Kernel::BmmDirect } else { Kernel::Bmm };
        for op in self.ops.iter_mut().filter(|o| matches!(o.kernel, Kernel::Bmm | Kernel::BmmDirect)) {
            op.kernel = kernel;
        }
        Ok((plain, direct, keep))
    }

    pub fn profile_kernels(
        &self,
        inputs: &[Vec<usize>],
        targets: &[Vec<usize>],
        reps: u32,
    ) -> Result<(Vec<KernelTime>, f64), GpuError> {
        self.upload_batch(inputs, targets)?;
        let reps = reps.max(1);
        let mut per: Vec<KernelTime> = Vec::new();
        let mut flops = 0.0f64;
        for (op, bg) in self.ops.iter().zip(&self.bind_groups) {
            let mut op_flops = 0.0;
            if matches!(op.kernel, Kernel::Matmul | Kernel::MatmulBig | Kernel::MatmulBigPf | Kernel::MatmulBigDirect) {
                let [rows, inner, cols, ..] = op.uniform;
                op_flops = 2.0 * rows as f64 * inner as f64 * cols as f64;
                flops += op_flops;
            }
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let start = std::time::Instant::now();
                let mut enc = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.pipelines[op.kernel as usize]);
                    pass.set_bind_group(0, bg, &[]);
                    for _ in 0..reps {
                        pass.dispatch_workgroups(op.groups.0, op.groups.1, op.groups.2);
                    }
                }
                self.queue.submit([enc.finish()]);
                crate::gpu_wgpu::wait_gpu(&self.device)?;
                best = best.min(start.elapsed().as_secs_f64() / reps as f64);
            }
            let name = KERNELS[op.kernel as usize].1;
            match per.iter_mut().find(|e| e.0 == name) {
                Some(e) => {
                    e.1 += best;
                    e.2 += 1;
                    e.3 += op_flops;
                }
                None => per.push((name, best, 1, op_flops)),
            }
        }
        per.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok((per, flops))
    }
}

/// Like [`read_back`], copying the mapped bytes straight into `out`.
fn read_back_into(device: &wgpu::Device, buf: &wgpu::Buffer, out: &mut [f32]) -> Result<(), GpuError> {
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    crate::gpu_wgpu::wait_gpu(device)?;
    rx.recv()
        .map_err(|e| GpuError::Readback(e.to_string()))?
        .map_err(|e| GpuError::Readback(e.to_string()))?;
    {
        let view = slice.get_mapped_range().map_err(|e| GpuError::Readback(e.to_string()))?;
        bytemuck::cast_slice_mut::<f32, u8>(out).copy_from_slice(&view);
    }
    buf.unmap();
    Ok(())
}

fn read_back(device: &wgpu::Device, buf: &wgpu::Buffer) -> Result<Vec<f32>, GpuError> {
    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    crate::gpu_wgpu::wait_gpu(device)?;
    rx.recv()
        .map_err(|e| GpuError::Readback(e.to_string()))?
        .map_err(|e| GpuError::Readback(e.to_string()))?;
    let out = {
        let view = slice.get_mapped_range().map_err(|e| GpuError::Readback(e.to_string()))?;
        bytemuck::cast_slice::<u8, f32>(&view).to_vec()
    };
    buf.unmap();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{split_k, SPLIT_K_SCRATCH as S};

    #[test]
    fn split_k_only_for_small_outputs_with_long_k() {
        // Big outputs or short k: no split.
        assert_eq!(split_k(512, 2048, 2048 * 1024, S), (1, 0));
        assert_eq!(split_k(16, 256, 256 * 256, S), (1, 0));
        // C1 at batch 16: dW for a d×d weight (16 tiles, k = 2048).
        assert_eq!(split_k(16, 2048, 256 * 256, S), (8, 256));
        // dW1 (64 tiles, k = 2048) and the ff down product (128 tiles, k = 1024).
        assert_eq!(split_k(64, 2048, 256 * 1024, S), (4, 512));
        assert_eq!(split_k(128, 1024, 2048 * 256, S), (2, 512));
        // Chunks are multiples of 16 and cover k exactly once.
        let (chunks, chunk) = split_k(1, 560, 40 * 40, S);
        assert_eq!((chunks, chunk), (2, 288));
        assert!(chunk * (chunks - 1) < 560 && chunk * chunks >= 560);
    }
}
