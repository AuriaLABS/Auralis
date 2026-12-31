//! Fine-tuning on the GPU against the CPU (ADR 0002 tolerances): weighted
//! losses, packed rows and resident steps. Without an adapter it is skipped
//! unless `AURALIS_GPU_REQUIRED=1`.
#![cfg(feature = "gpu")]

use auralis::gpu_train::{GpuTrainer, GPU_TRAIN_GRAD_TOL, GPU_TRAIN_LOSS_REL_TOL};
use auralis::gpu_wgpu::GpuContext;
use auralis::model::{Config, Gpt};
use auralis::optim::Adam;
use auralis::sft::{self, Sample, SftConfig, SftGpu, SftWorkspace};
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
            eprintln!("sin GPU, se omite: {e}");
            None
        }
    }
}

/// Conversations of random lengths with a prefix and an assistant reply.
fn samples(vocab: usize, n: usize, seed: u64) -> Vec<Sample> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            let (p, r) = (rng.gen_range(2..9), rng.gen_range(1..7));
            let tokens: Vec<usize> = (0..p + r).map(|_| rng.gen_range(0..vocab)).collect();
            let weights = (0..p + r).map(|i| if i >= p { 1.0 } else { 0.0 }).collect();
            Sample { tokens, weights }
        })
        .collect()
}

const CFG: Config = Config {
    vocab: 29,
    n_embd: 32,
    n_head: 4,
    n_layer: 2,
    block: 24,
    n_ff: 64,
};

#[test]
fn weighted_gpu_loss_and_grads_match_the_cpu() {
    let Some(ctx) = context() else { return };
    let gpt = Gpt::new(CFG, &mut StdRng::seed_from_u64(4));
    let data = samples(CFG.vocab, 40, 1);
    let cfg = SftConfig {
        seed: 9,
        batch_size: 3,
        grad_clip_norm: 1.0,
        pack: true,
    };
    let rows = sft::batch_rows(&data, cfg, 5, CFG.block).unwrap();
    assert!(rows.inputs.iter().all(|r| r.len() == CFG.block));
    assert!(rows.weights.iter().any(|w| w.contains(&0.0)) && rows.assistant_tokens() > 0);
    let mut ws = SftWorkspace::new(&gpt, 2);
    let cpu_loss = sft::loss_and_grads(&gpt, &rows, &mut ws);
    let cpu = sft::last_grads(&ws).to_vec();
    let trainer = GpuTrainer::new(&ctx, &gpt, 3, CFG.block).unwrap();
    let (gpu_loss, gpu) = trainer
        .loss_and_grads_weighted(&rows.inputs, &rows.targets, Some(&rows.weights))
        .unwrap();
    let rel = ((gpu_loss - cpu_loss) / cpu_loss).abs();
    assert!(
        rel <= GPU_TRAIN_LOSS_REL_TOL,
        "pérdida cpu={cpu_loss} gpu={gpu_loss}"
    );
    let max_abs = cpu.iter().fold(0.0f32, |m, g| m.max(g.abs()));
    for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
        let bound = GPU_TRAIN_GRAD_TOL * (c.abs() + max_abs);
        assert!((g - c).abs() <= bound, "gradiente {i}: cpu={c} gpu={g}");
    }
    // All weights 1: the plain loss of the trainer, bit for bit.
    let ones: Vec<Vec<f32>> = rows.weights.iter().map(|w| vec![1.0; w.len()]).collect();
    let (a, ga) = trainer.loss_and_grads(&rows.inputs, &rows.targets).unwrap();
    let (b, gb) = trainer
        .loss_and_grads_weighted(&rows.inputs, &rows.targets, Some(&ones))
        .unwrap();
    assert_eq!(a.to_bits(), b.to_bits());
    assert!(ga.iter().zip(&gb).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
fn padding_with_zero_weight_changes_nothing() {
    let Some(ctx) = context() else { return };
    let gpt = Gpt::new(CFG, &mut StdRng::seed_from_u64(4));
    let s = &samples(CFG.vocab, 1, 3)[0];
    let (x, y, w) = sft::window(s, CFG.block).unwrap();
    let mut ws = SftWorkspace::new(&gpt, 1);
    let rows = sft::Rows {
        inputs: vec![x.to_vec()],
        targets: vec![y.to_vec()],
        weights: vec![w.to_vec()],
    };
    let cpu_loss = sft::loss_and_grads(&gpt, &rows, &mut ws);
    let (px, py, pw) = sft::pad_row(x, y, w, CFG.block);
    let trainer = GpuTrainer::new(&ctx, &gpt, 1, CFG.block).unwrap();
    let (gpu_loss, _) = trainer
        .loss_and_grads_weighted(&[px], &[py], Some(&[pw]))
        .unwrap();
    assert!(
        ((gpu_loss - cpu_loss) / cpu_loss).abs() <= GPU_TRAIN_LOSS_REL_TOL,
        "{cpu_loss} vs {gpu_loss}"
    );
}

#[test]
fn resident_gpu_fine_tuning_follows_the_cpu() {
    if context().is_none() {
        return;
    }
    let base = Gpt::new(CFG, &mut StdRng::seed_from_u64(4));
    let data = samples(CFG.vocab, 30, 2);
    let cfg = SftConfig {
        seed: 1,
        batch_size: 4,
        grad_clip_norm: 1.0,
        pack: true,
    };
    let n = base.collect_params().len();

    let mut cpu = base.clone();
    let mut adam_c = Adam::new(n, 3e-3);
    let mut ws = SftWorkspace::new(&cpu, 2);
    let mut adam_g = Adam::new(n, 3e-3);
    let mut gpu_model = base.clone();
    let (g, _) = SftGpu::new(&gpu_model, &adam_g, 4).unwrap();
    let before = sft::eval_loss(&base, &data);
    let gpu_before = g.eval_loss(&data).unwrap();
    assert!(
        ((gpu_before - before) / before).abs() <= 1e-3,
        "{before} vs {gpu_before}"
    );
    for _ in 0..30 {
        sft::step(&mut cpu, &mut adam_c, &data, cfg, &mut ws).unwrap();
        g.step(&mut adam_g, &data, cfg).unwrap();
    }
    g.sync(&mut gpu_model, &mut adam_g).unwrap();
    let (lc, lg) = (
        sft::eval_loss(&cpu, &data),
        sft::eval_loss(&gpu_model, &data),
    );
    assert!(lc < before && lg < before, "{before} -> cpu {lc}, gpu {lg}");
    assert!(((lg - lc) / lc).abs() < 0.02, "cpu {lc} gpu {lg}");
}
