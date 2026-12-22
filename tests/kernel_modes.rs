//! Tolerant kernels and the `AURALIS_KERNELS` mode (ADR 0002).
//!
//! The kernel mode is process-wide, so these tests live in their own test
//! binary and take `MODE_LOCK` around every change of mode.

use auralis::kernels::{
    kernel_mode, matmul_reference_into, matmul_tiled_into, set_kernel_mode, tanh_fast,
    KernelMode, FMA_AVAILABLE, FMA_MATMUL_REL_BOUND, TANH_FAST_MAX_ABS_ERROR,
};
use auralis::model::{Config, Gpt};
use auralis::optim::Adam;
use auralis::training::{train_step_reuse, TrainConfig, TrainWorkspace};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::sync::Mutex;

static MODE_LOCK: Mutex<()> = Mutex::new(());

/// Declared tolerance of a training loss curve in `Fast` mode against
/// `Exact` mode, per step, relative to the exact loss (ADR 0002).
const LOSS_CURVE_REL_TOLERANCE: f32 = 1e-4;

fn with_mode<R>(mode: KernelMode, f: impl FnOnce() -> R) -> R {
    let _guard = MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    set_kernel_mode(mode);
    let out = f();
    set_kernel_mode(KernelMode::Exact);
    out
}

#[test]
fn kernel_mode_parsing_is_fail_closed() {
    assert_eq!(KernelMode::parse(None), Ok(KernelMode::Exact));
    assert_eq!(KernelMode::parse(Some("")), Ok(KernelMode::Exact));
    assert_eq!(KernelMode::parse(Some("exact")), Ok(KernelMode::Exact));
    assert_eq!(KernelMode::parse(Some("reference")), Ok(KernelMode::Exact));
    assert_eq!(KernelMode::parse(Some("fast")), Ok(KernelMode::Fast));
    assert!(KernelMode::parse(Some("FAST")).is_err());
    assert!(KernelMode::parse(Some("tolerant")).is_err());
    assert_eq!(KernelMode::Exact.id(), "exact");
    assert_eq!(KernelMode::Fast.id(), "fast");
}

#[test]
fn default_mode_is_exact() {
    let _guard = MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(kernel_mode(), KernelMode::Exact);
}

#[test]
fn fast_tanh_stays_within_its_declared_error() {
    let mut worst = 0.0f64;
    let mut bits = 0u32;
    // Every 61st positive f32 up to the clamp and beyond, mirrored.
    while f32::from_bits(bits) <= 20.0 {
        let x = f32::from_bits(bits);
        for v in [x, -x] {
            let err = (tanh_fast(v) as f64 - (v as f64).tanh()).abs();
            worst = worst.max(err);
            assert!(
                err <= TANH_FAST_MAX_ABS_ERROR as f64,
                "tanh_fast({v}) error {err:e}"
            );
        }
        bits += 61;
    }
    assert!(worst > 0.0);
    assert_eq!(tanh_fast(0.0).to_bits(), 0.0f32.to_bits());
    assert_eq!(tanh_fast(100.0), 1.0);
    assert_eq!(tanh_fast(-100.0), -1.0);
    assert_eq!(tanh_fast(f32::INFINITY), 1.0);
}

fn data(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn fast_matmul_stays_within_its_declared_bound_and_is_deterministic() {
    let shapes = [(1, 1, 1), (7, 9, 17), (12, 64, 48), (128, 256, 96), (13, 300, 33)];
    for (n, &(rows, inner, cols)) in shapes.iter().enumerate() {
        let a = data(rows * inner, n as u64 + 3);
        let b = data(inner * cols, n as u64 + 101);
        let mut exact = vec![0.0; rows * cols];
        matmul_reference_into(&a, rows, inner, &b, cols, &mut exact);
        let (fast, again) = with_mode(KernelMode::Fast, || {
            let mut fast = vec![f32::NAN; rows * cols];
            let mut again = vec![f32::NAN; rows * cols];
            matmul_tiled_into(&a, rows, inner, &b, cols, &mut fast);
            matmul_tiled_into(&a, rows, inner, &b, cols, &mut again);
            (fast, again)
        });
        let same_bits = fast.iter().zip(&again).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same_bits, "fast matmul not deterministic {rows}x{inner}x{cols}");
        for i in 0..rows {
            for j in 0..cols {
                let cell = i * cols + j;
                if !FMA_AVAILABLE {
                    assert_eq!(fast[cell].to_bits(), exact[cell].to_bits());
                    continue;
                }
                let magnitude: f32 = (0..inner).map(|k| (a[i * inner + k] * b[k * cols + j]).abs()).sum();
                let bound = inner as f32 * FMA_MATMUL_REL_BOUND * magnitude;
                let diff = (fast[cell] - exact[cell]).abs();
                assert!(
                    diff <= bound,
                    "{rows}x{inner}x{cols} cell ({i},{j}): |{} - {}| = {diff:e} > {bound:e}",
                    fast[cell],
                    exact[cell]
                );
            }
        }
    }
}

fn loss_curve(mode: KernelMode, steps: u64) -> Vec<f32> {
    with_mode(mode, || {
        let cfg = Config {
            vocab: 24,
            n_embd: 32,
            n_head: 4,
            n_layer: 2,
            block: 16,
            n_ff: 128,
        };
        let mut rng = StdRng::seed_from_u64(0x5EED);
        let mut gpt = Gpt::new(cfg, &mut rng);
        let tokens: Vec<usize> = (0..2048).map(|i| (i * 7 + i / 5) % cfg.vocab).collect();
        let n_params = gpt.collect_params().len();
        let mut adam = Adam::new(n_params, 3e-3);
        let mut grads = vec![0.0; n_params];
        let mut workspace = TrainWorkspace::new(&gpt);
        let train = TrainConfig {
            seed: 17,
            batch_size: 4,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 1.0,
        };
        (0..steps)
            .map(|step| {
                train_step_reuse(&mut gpt, &mut adam, &tokens, train, step, &mut grads, &mut workspace)
                    .expect("train step")
                    .loss
            })
            .collect()
    })
}

#[test]
fn fast_loss_curve_tracks_exact_within_declared_tolerance() {
    let steps = 60;
    let exact = loss_curve(KernelMode::Exact, steps);
    let fast = loss_curve(KernelMode::Fast, steps);
    let fast_again = loss_curve(KernelMode::Fast, steps);
    assert!(exact.last().unwrap() < &(exact[0] * 0.8), "model must learn: {exact:?}");
    for (step, ((&e, &f), &g)) in exact.iter().zip(&fast).zip(&fast_again).enumerate() {
        assert_eq!(f.to_bits(), g.to_bits(), "fast mode not deterministic at step {step}");
        let rel = (f - e).abs() / e.abs().max(1.0);
        assert!(
            rel <= LOSS_CURVE_REL_TOLERANCE,
            "step {step}: exact={e} fast={f} rel={rel:e}"
        );
    }
}
