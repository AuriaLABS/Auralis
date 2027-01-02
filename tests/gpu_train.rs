//! GPU training step against the exact CPU minibatch gradient, within the
//! declared tolerances (ADR 0002). Runs only with `--features gpu`; without
//! an adapter it is skipped unless `AURALIS_GPU_REQUIRED=1`.
#![cfg(feature = "gpu")]

use auralis::batch::{backward_batch_into, SequenceBatch};
use auralis::gpu_train::{GpuTrainer, GpuTrainerOptions, GPU_TRAIN_GRAD_TOL, GPU_TRAIN_LOSS_REL_TOL};
use auralis::gpu_wgpu::GpuContext;
use auralis::model::{Config, Gpt, NormalizationKind};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn context() -> Option<GpuContext> {
    std::env::set_var("AURALIS_GPU_ALLOW_SOFTWARE", "1");
    match GpuContext::new() {
        Ok(c) => Some(c),
        Err(e) => {
            if std::env::var("AURALIS_GPU_REQUIRED").as_deref() == Ok("1") {
                panic!("AURALIS_GPU_REQUIRED=1 y no hay GPU: {e}");
            }
            eprintln!("skip: {e}");
            None
        }
    }
}

fn batch(cfg: Config, n: usize, t: usize, seed: u64) -> SequenceBatch {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..n {
        // Repeated tokens exercise the summed token-embedding gradient.
        let seq: Vec<usize> = (0..=t).map(|_| rng.gen_range(0..cfg.vocab.min(7))).collect();
        inputs.push(seq[..t].to_vec());
        targets.push(seq[1..].to_vec());
    }
    SequenceBatch { inputs, targets }
}

fn compare(cfg: Config, n: usize, t: usize) {
    compare_with_cap(cfg, n, t, None);
}

fn compare_with_cap(cfg: Config, n: usize, t: usize, cap: Option<u64>) -> Option<usize> {
    compare_with(cfg, n, t, GpuTrainerOptions { buffer_cap: cap, ..Default::default() })
}

fn compare_with(cfg: Config, n: usize, t: usize, options: GpuTrainerOptions) -> Option<usize> {
    compare_model(Gpt::new(cfg, &mut StdRng::seed_from_u64(42)), n, t, options)
}

fn compare_model(gpt: Gpt, n: usize, t: usize, options: GpuTrainerOptions) -> Option<usize> {
    let cfg = gpt.cfg;
    let Some(ctx) = context() else { return None };
    let b = batch(cfg, n, t, 7);
    let mut cpu_grads = vec![0.0f32; gpt.collect_params().len()];
    let cpu_loss = backward_batch_into(&gpt, &b, &mut cpu_grads).unwrap();

    let trainer = GpuTrainer::with_options(&ctx, &gpt, n, t, options).unwrap();
    let (gpu_loss, gpu_grads) = trainer.loss_and_grads(&b.inputs, &b.targets).unwrap();

    let rel = ((gpu_loss - cpu_loss) / cpu_loss).abs();
    assert!(rel <= GPU_TRAIN_LOSS_REL_TOL, "pérdida cpu={cpu_loss} gpu={gpu_loss} rel={rel}");

    let max_abs = cpu_grads.iter().fold(0.0f32, |m, g| m.max(g.abs()));
    assert!(max_abs > 0.0);
    let mut worst = 0.0f32;
    for (i, (&g, &c)) in gpu_grads.iter().zip(&cpu_grads).enumerate() {
        assert!(g.is_finite(), "gradiente {i} no finito");
        let bound = GPU_TRAIN_GRAD_TOL * (c.abs() + max_abs);
        let d = (g - c).abs();
        assert!(d <= bound, "gradiente {i}: cpu={c} gpu={g} |Δ|={d} > {bound}");
        worst = worst.max(d / bound);
    }
    eprintln!(
        "{cfg:?} batch={n} t={t}: pérdida cpu={cpu_loss} gpu={gpu_loss}, peor gradiente = {worst:.3} del límite, {} dispatches",
        trainer.dispatches()
    );

    // Deterministic: the same batch twice gives the same bits.
    let (again_loss, again) = trainer.loss_and_grads(&b.inputs, &b.targets).unwrap();
    assert_eq!(again_loss.to_bits(), gpu_loss.to_bits());
    assert!(again.iter().zip(&gpu_grads).all(|(a, b)| a.to_bits() == b.to_bits()));
    Some(trainer.memory().0)
}

#[test]
fn gpu_step_matches_cpu_with_tied_embeddings() {
    // The output projection reads tok_emb; its gradient adds to tok_emb's.
    // Both matmul kernels: the defaults and everything through 128×128.
    let cfg = Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 2, block: 24, n_ff: 72 };
    let mut gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    gpt.set_tied_embeddings(true);
    compare_model(gpt.clone(), 4, 24, GpuTrainerOptions::default());
    compare_model(gpt, 4, 24, GpuTrainerOptions { matmul_big_min_tiles: 1, ..Default::default() });
}

#[test]
fn gpu_step_matches_cpu_with_scaled_tied_output() {
    // w_out = tok_embᵀ / √d: the three tied products carry the scale, also
    // through split-K (560 rows) and the 128×128 kernel.
    let cfg = Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 2, block: 72, n_ff: 72 };
    let mut gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    gpt.set_tied_embeddings(true);
    gpt.set_output_scale(1.0 / 40f32.sqrt()).unwrap();
    compare_model(gpt.clone(), 8, 70, GpuTrainerOptions::default());
    compare_model(gpt, 8, 70, GpuTrainerOptions { matmul_big_min_tiles: 1, ..Default::default() });
}

#[test]
fn gpu_step_matches_cpu_with_128_tiles() {
    // Every product through the 128×128 kernel, with widths that divide
    // neither 128 nor its 16-wide k block, and split-K on the long ones.
    let cfg = Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 2, block: 72, n_ff: 72 };
    compare_with(cfg, 8, 70, GpuTrainerOptions { matmul_big_min_tiles: 1, ..Default::default() });
}

#[test]
fn gpu_step_matches_cpu_over_several_buffers() {
    // Small buffers force the activations over three or four storage
    // buffers; the step must not change (same tolerance as one buffer).
    let cfg = Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 3, block: 24, n_ff: 72 };
    let Some(ctx) = context() else { return };
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    // The split-K scratch shrinks with the cap, so look for a cap that
    // spreads the step over at least three buffers.
    let (_, mut bytes) = GpuTrainer::new(&ctx, &gpt, 4, 24).unwrap().memory();
    let mut cap = 0;
    for _ in 0..8 {
        cap = (bytes / 4) / 3 + 1;
        match GpuTrainer::with_buffer_cap(&ctx, &gpt, 4, 24, Some(cap)) {
            Ok(t) if t.memory().0 >= 3 => break,
            Ok(t) => bytes = t.memory().1,
            Err(e) => panic!("cap {cap}: {e}"),
        }
    }
    let buffers = compare_with_cap(cfg, 4, 24, Some(cap)).unwrap();
    assert!(buffers >= 3, "con buffers de {cap} elementos se usaron {buffers}");
    // Too small even for the parameters alone: refused.
    assert!(GpuTrainer::with_buffer_cap(&ctx, &gpt, 4, 24, Some(1024)).is_err());
}

#[test]
fn gpu_step_matches_cpu_tiny() {
    compare(Config::tiny(23), 3, 9);
}

#[test]
fn gpu_step_matches_cpu_full_context_odd_shapes() {
    // Widths that do not divide the 16-wide tile, several heads and layers.
    let cfg = Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 3, block: 24, n_ff: 72 };
    compare(cfg, 4, 24);
}

#[test]
fn gpu_step_matches_cpu_split_k() {
    // 560 rows: the weight-gradient products (k = rows) split k into two
    // chunks, the last one shorter and not a multiple of the 16-wide block.
    let cfg = Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 2, block: 72, n_ff: 72 };
    compare(cfg, 8, 70);
}

#[test]
fn gpu_step_refuses_unsupported_models() {
    let Some(ctx) = context() else { return };
    let cfg = Config::tiny(11);
    let rms = Gpt::new_with_normalization(cfg, NormalizationKind::RmsNorm, &mut StdRng::seed_from_u64(1));
    assert!(GpuTrainer::new(&ctx, &rms, 2, 8).is_err());
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(1));
    assert!(GpuTrainer::new(&ctx, &gpt, 2, cfg.block + 1).is_err());
    let trainer = GpuTrainer::new(&ctx, &gpt, 2, 8).unwrap();
    let short = vec![vec![0usize; 7]; 2];
    assert!(trainer.loss_and_grads(&short, &short).is_err());
}

/// The C1 reference shape (6×256, 8 heads, context 128, ff 1024, vocab of
/// `c1-es`). Slow on a software adapter, so not in the default run:
/// `cargo test --release --features gpu --test gpu_train -- --ignored`.
#[test]
#[ignore]
fn gpu_step_matches_cpu_c1_reference_shape() {
    let cfg = Config { vocab: 1293, n_embd: 256, n_head: 8, n_layer: 6, block: 128, n_ff: 1024 };
    // Batch 4: 512 rows, enough for split-K in the weight gradients.
    compare(cfg, 4, 128);
}

/// Holdout evaluation on the GPU: same windows and accumulation as the CPU
/// evaluator, per-window losses within the step's loss tolerance. The
/// parameters and the gradients are untouched by it.
#[test]
fn gpu_evaluation_matches_cpu() {
    use auralis::eval::{evaluate_tokens, evaluate_tokens_batched};
    let Some(ctx) = context() else { return };
    let cfg = Config { vocab: 37, n_embd: 32, n_head: 4, n_layer: 2, block: 16, n_ff: 64 };
    for tied in [false, true] {
        let mut gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(5));
        gpt.set_tied_embeddings(tied);
        let trainer = GpuTrainer::new(&ctx, &gpt, 3, cfg.block).unwrap();
        let mut rng = StdRng::seed_from_u64(9);
        // 200 tokens: 12 full windows and a short last one (CPU).
        let tokens: Vec<usize> = (0..200).map(|_| rng.gen_range(0..cfg.vocab)).collect();
        for windows in [None, Some(4)] {
            let cpu = evaluate_tokens(&gpt, &tokens, windows, 1).unwrap();
            let gpu = evaluate_tokens_batched(&gpt, &tokens, windows, 3, |x, y| {
                trainer.sequence_losses(x, y).map_err(|e| e.to_string())
            })
            .unwrap();
            assert_eq!((gpu.windows, gpu.total_windows, gpu.predicted_tokens), (cpu.windows, cpu.total_windows, cpu.predicted_tokens));
            let rel = (gpu.mean_loss - cpu.mean_loss).abs() / cpu.mean_loss;
            assert!(rel <= GPU_TRAIN_LOSS_REL_TOL, "tied={tied} {windows:?}: {} vs {}", gpu.mean_loss, cpu.mean_loss);
        }
        // Evaluating did not touch the parameters on the GPU.
        let params = trainer.download_params().unwrap();
        assert_eq!(params, gpt.collect_params());
    }
}

/// Loss and gradients of one step with `matmul_big` and with a variant of it
/// (`pf`: `matmul_big_pf`, `direct`: `matmul_big_direct`).
fn variant_pair(gpt: &Gpt, n: usize, t: usize, variant: &str, cap: Option<u64>) -> Option<((f32, Vec<f32>), (f32, Vec<f32>))> {
    let ctx = context()?;
    let b = batch(gpt.cfg, n, t, 11);
    let run = |variant: &str| {
        let options = GpuTrainerOptions {
            matmul_big_min_tiles: 1,
            matmul_prefetch: variant == "pf",
            matmul_direct: variant == "direct",
            bmm_direct: Some(variant == "bmm"),
            buffer_cap: cap,
            ..Default::default()
        };
        let trainer = GpuTrainer::with_options(&ctx, gpt, n, t, options).unwrap();
        trainer.loss_and_grads(&b.inputs, &b.targets).unwrap()
    };
    Some((run("big"), run(variant)))
}

fn same_bits_as_matmul_big(variant: &str) {
    // Every product through the 128×128 kernels. Widths of 128 and 384 give
    // tiles wholly inside A and B (the unchecked loads) next to partial ones
    // (rows = 2 × 150, vocab 300), in the three layouts and through split-K.
    for (cfg, n, t) in [
        (Config { vocab: 300, n_embd: 128, n_head: 4, n_layer: 1, block: 150, n_ff: 384 }, 2, 150),
        (Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 2, block: 72, n_ff: 72 }, 8, 70),
        (Config { vocab: 256, n_embd: 256, n_head: 4, n_layer: 1, block: 128, n_ff: 512 }, 2, 128),
    ] {
        let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(5));
        // Also with the tensors spread over several storage buffers, so the
        // operands of the products are not all in buffer 0.
        let params = gpt.collect_params().len() as u64;
        for cap in [None, Some((params * 3).max(262_144))] {
            let Some(((l0, g0), (l1, g1))) = variant_pair(&gpt, n, t, variant, cap) else { return };
            assert_eq!(l0.to_bits(), l1.to_bits(), "{variant} {cap:?}: pérdida {l0} vs {l1}");
            let differ = g0.iter().zip(&g1).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(differ, 0, "{differ} de {} gradientes cambian con {variant} {cap:?}", g0.len());
        }
    }
    // And the variant against the CPU, within the tolerances.
    let cfg = Config { vocab: 300, n_embd: 128, n_head: 4, n_layer: 1, block: 150, n_ff: 384 };
    let options = GpuTrainerOptions {
        matmul_big_min_tiles: 1,
        matmul_prefetch: variant == "pf",
        matmul_direct: variant == "direct",
        bmm_direct: Some(variant == "bmm"),
        ..Default::default()
    };
    compare_with(cfg, 2, 150, options);
}

#[test]
fn prefetching_matmul_gives_the_same_bits() {
    same_bits_as_matmul_big("pf");
}

#[test]
fn direct_matmul_gives_the_same_bits() {
    same_bits_as_matmul_big("direct");
}

#[test]
fn direct_attention_products_give_the_same_bits() {
    same_bits_as_matmul_big("bmm");
}

#[test]
fn autotuning_the_attention_products_keeps_the_bits() {
    let Some(ctx) = context() else { return };
    let cfg = Config { vocab: 300, n_embd: 128, n_head: 4, n_layer: 1, block: 150, n_ff: 384 };
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(5));
    let b = batch(cfg, 2, 150, 11);
    let options = || GpuTrainerOptions { bmm_direct: None, ..Default::default() };
    let reference = GpuTrainer::with_options(&ctx, &gpt, 2, 150, options()).unwrap();
    let (l0, g0) = reference.loss_and_grads(&b.inputs, &b.targets).unwrap();
    drop(reference);
    let mut tuned = GpuTrainer::with_options(&ctx, &gpt, 2, 150, options()).unwrap();
    let (plain, direct, _) = tuned.autotune_bmm().unwrap();
    assert!(plain > 0.0 && direct > 0.0);
    let (l1, g1) = tuned.loss_and_grads(&b.inputs, &b.targets).unwrap();
    assert_eq!(l0.to_bits(), l1.to_bits());
    assert!(g0.iter().zip(&g1).all(|(a, b)| a.to_bits() == b.to_bits()));
}

/// Large models: when parameters, gradients and Adam's moments do not fit in
/// one buffer, the gradients and each moment get a buffer of their own. The
/// same kernels run in the same order, so the gradients, a few resident
/// Adam steps and the downloaded state are bit for bit those of the
/// one-buffer layout.
#[test]
fn split_state_layout_gives_the_same_bits() {
    use auralis::gpu_train::GpuAdamStep;
    let cfg = Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 2, block: 24, n_ff: 72 };
    let Some(ctx) = context() else { return };
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    let params = gpt.collect_params().len() as u64;
    let one = GpuTrainer::new(&ctx, &gpt, 4, 24).unwrap();
    // Room for the parameters and some activations, not for 4 × params.
    let split = GpuTrainer::with_buffer_cap(&ctx, &gpt, 4, 24, Some(params * 3)).unwrap();
    assert_eq!(one.memory().0, 1);
    assert!(split.memory().0 >= 4, "{} buffers", split.memory().0);

    let b = batch(cfg, 4, 24, 7);
    let (l1, g1) = one.loss_and_grads(&b.inputs, &b.targets).unwrap();
    let (l2, g2) = split.loss_and_grads(&b.inputs, &b.targets).unwrap();
    assert_eq!(l1.to_bits(), l2.to_bits());
    assert!(g1.iter().zip(&g2).all(|(x, y)| x.to_bits() == y.to_bits()), "gradientes");

    for t in 1..=3i32 {
        let step = GpuAdamStep {
            learning_rate: 3e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            bias1: 1.0 - 0.9f32.powi(t),
            bias2: 1.0 - 0.999f32.powi(t),
            clip: 0.5,
            prefix_len: 0,
            prefix_lr_scale: 1.0,
        };
        let b = batch(cfg, 4, 24, 100 + t as u64);
        let a = one.train_step_resident(&b.inputs, &b.targets, step).unwrap();
        let c = split.train_step_resident(&b.inputs, &b.targets, step).unwrap();
        assert_eq!((a.0.to_bits(), a.1.to_bits()), (c.0.to_bits(), c.1.to_bits()), "paso {t}");
    }
    let (p1, m1, v1) = one.download_state().unwrap();
    let (p2, m2, v2) = split.download_state().unwrap();
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    assert!(same(&p1, &p2) && same(&m1, &m2) && same(&v1, &v2), "estado tras Adam");
}

/// Recomputing each layer's activations in the backward pass runs the same
/// kernels on the same inputs: gradients, losses, resident Adam steps and the
/// state are bit for bit those of keeping them, with less memory.
#[test]
fn recomputed_activations_give_the_same_bits() {
    use auralis::gpu_train::GpuAdamStep;
    let cfg = Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 3, block: 24, n_ff: 72 };
    let Some(ctx) = context() else { return };
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    let keep = GpuTrainer::with_options(&ctx, &gpt, 4, 24, GpuTrainerOptions { recompute: Some(false), ..Default::default() }).unwrap();
    let again = GpuTrainer::with_options(&ctx, &gpt, 4, 24, GpuTrainerOptions { recompute: Some(true), ..Default::default() }).unwrap();
    assert!(!keep.recomputes() && again.recomputes());
    assert!(again.memory().1 < keep.memory().1, "{} >= {}", again.memory().1, keep.memory().1);

    let b = batch(cfg, 4, 24, 7);
    let (l1, g1) = keep.loss_and_grads(&b.inputs, &b.targets).unwrap();
    let (l2, g2) = again.loss_and_grads(&b.inputs, &b.targets).unwrap();
    assert_eq!(l1.to_bits(), l2.to_bits());
    assert!(g1.iter().zip(&g2).all(|(x, y)| x.to_bits() == y.to_bits()), "gradientes");
    let s1 = keep.sequence_losses(&b.inputs, &b.targets).unwrap();
    let s2 = again.sequence_losses(&b.inputs, &b.targets).unwrap();
    assert!(s1.iter().zip(&s2).all(|(x, y)| x.to_bits() == y.to_bits()), "pérdidas por secuencia");

    for t in 1..=3i32 {
        let step = GpuAdamStep {
            learning_rate: 3e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            bias1: 1.0 - 0.9f32.powi(t),
            bias2: 1.0 - 0.999f32.powi(t),
            clip: 0.5,
            prefix_len: 0,
            prefix_lr_scale: 1.0,
        };
        let b = batch(cfg, 4, 24, 200 + t as u64);
        let x = keep.train_step_resident(&b.inputs, &b.targets, step).unwrap();
        let y = again.train_step_resident(&b.inputs, &b.targets, step).unwrap();
        assert_eq!((x.0.to_bits(), x.1.to_bits()), (y.0.to_bits(), y.1.to_bits()), "paso {t}");
    }
    let (p1, m1, v1) = keep.download_state().unwrap();
    let (p2, m2, v2) = again.download_state().unwrap();
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    assert!(same(&p1, &p2) && same(&m1, &m2) && same(&v1, &v2), "estado tras Adam");
    // Recomputation and the split optimizer state together.
    let params = gpt.collect_params().len() as u64;
    let both = GpuTrainer::with_options(&ctx, &gpt, 4, 24, GpuTrainerOptions { recompute: Some(true), buffer_cap: Some(params * 3), ..Default::default() }).unwrap();
    let (l3, g3) = both.loss_and_grads(&b.inputs, &b.targets).unwrap();
    assert_eq!(l1.to_bits(), l3.to_bits());
    assert!(g1.iter().zip(&g3).all(|(x, y)| x.to_bits() == y.to_bits()), "gradientes con el estado repartido");
}

/// A step cut into many submissions (to stay under Windows' two-second GPU
/// reset) runs the same dispatches in the same order: the same bits.
#[test]
fn split_submissions_give_the_same_bits() {
    use auralis::gpu_train::GpuAdamStep;
    let cfg = Config { vocab: 37, n_embd: 40, n_head: 5, n_layer: 2, block: 24, n_ff: 72 };
    let Some(ctx) = context() else { return };
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    let whole = GpuTrainer::with_options(&ctx, &gpt, 4, 24, GpuTrainerOptions { submit_flop: Some(f64::INFINITY), ..Default::default() }).unwrap();
    let cut = GpuTrainer::with_options(&ctx, &gpt, 4, 24, GpuTrainerOptions { submit_flop: Some(1.0), ..Default::default() }).unwrap();
    assert_eq!(whole.submissions(), 1);
    assert!(cut.submissions() > 20, "{}", cut.submissions());
    let b = batch(cfg, 4, 24, 7);
    let (l1, g1) = whole.loss_and_grads(&b.inputs, &b.targets).unwrap();
    let (l2, g2) = cut.loss_and_grads(&b.inputs, &b.targets).unwrap();
    assert_eq!(l1.to_bits(), l2.to_bits());
    assert!(g1.iter().zip(&g2).all(|(x, y)| x.to_bits() == y.to_bits()));
    let s1 = whole.sequence_losses(&b.inputs, &b.targets).unwrap();
    let s2 = cut.sequence_losses(&b.inputs, &b.targets).unwrap();
    assert!(s1.iter().zip(&s2).all(|(x, y)| x.to_bits() == y.to_bits()));
    for t in 1..=2i32 {
        let step = GpuAdamStep { learning_rate: 3e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8,
            bias1: 1.0 - 0.9f32.powi(t), bias2: 1.0 - 0.999f32.powi(t), clip: 0.5, prefix_len: 0, prefix_lr_scale: 1.0 };
        let x = whole.train_step_resident(&b.inputs, &b.targets, step).unwrap();
        let y = cut.train_step_resident(&b.inputs, &b.targets, step).unwrap();
        assert_eq!((x.0.to_bits(), x.1.to_bits()), (y.0.to_bits(), y.1.to_bits()));
    }
    let (p1, m1, v1) = whole.download_state().unwrap();
    let (p2, m2, v2) = cut.download_state().unwrap();
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    assert!(same(&p1, &p2) && same(&m1, &m2) && same(&v1, &v2));
}
