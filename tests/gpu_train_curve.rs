//! ADR 0002, point 3, for the GPU path: the same run on CPU (exact) and on the
//! GPU (tolerant) gives loss curves within a declared relative tolerance per
//! step. Same windows, clipping, scheduler-free Adam and seed on both.
#![cfg(feature = "gpu")]

use auralis::model::{Config, Gpt};
use auralis::optim::Adam;
use auralis::training::{train_step_reuse, TrainConfig, TrainWorkspace};
use rand::rngs::StdRng;
use rand::SeedableRng;

/// Declared per-step relative tolerance of the GPU loss curve.
const CURVE_REL_TOL: f32 = 1e-3;

#[test]
fn gpu_loss_curve_matches_cpu_within_tolerance() {
    std::env::set_var("AURALIS_GPU_ALLOW_SOFTWARE", "1");
    let cfg = Config { vocab: 29, n_embd: 32, n_head: 4, n_layer: 2, block: 16, n_ff: 64 };
    let tokens: Vec<usize> = (0..600).map(|i| (i * 7 + i / 5) % 29).collect();
    let train = TrainConfig { seed: 5, batch_size: 4, gradient_accumulation_steps: 2, grad_clip_norm: 1.0 };

    let mut cpu = Gpt::new(cfg, &mut StdRng::seed_from_u64(3));
    let mut gpu = cpu.clone();
    let mut ws_gpu = TrainWorkspace::new(&gpu);
    if let Err(e) = ws_gpu.use_gpu(&gpu) {
        if std::env::var("AURALIS_GPU_REQUIRED").as_deref() == Ok("1") {
            panic!("AURALIS_GPU_REQUIRED=1 y no hay GPU: {e}");
        }
        eprintln!("skip: {e}");
        return;
    }
    assert!(ws_gpu.on_gpu());
    let mut ws_cpu = TrainWorkspace::new(&cpu);
    let n = cpu.collect_params().len();
    let (mut adam_cpu, mut adam_gpu) = (Adam::new(n, 3e-3), Adam::new(n, 3e-3));
    let (mut g_cpu, mut g_gpu) = (vec![0.0; n], vec![0.0; n]);

    let mut first = None;
    let mut last = (0.0, 0.0);
    let mut worst = 0.0f32;
    for step in 0..60 {
        let a = train_step_reuse(&mut cpu, &mut adam_cpu, &tokens, train, step, &mut g_cpu, &mut ws_cpu).unwrap();
        let b = train_step_reuse(&mut gpu, &mut adam_gpu, &tokens, train, step, &mut g_gpu, &mut ws_gpu).unwrap();
        let rel = ((b.loss - a.loss) / a.loss).abs();
        assert!(rel <= CURVE_REL_TOL, "paso {step}: cpu={} gpu={} rel={rel}", a.loss, b.loss);
        worst = worst.max(rel);
        first.get_or_insert(a.loss);
        last = (a.loss, b.loss);
    }
    eprintln!(
        "60 pasos: pérdida {:.4} -> cpu {:.4} / gpu {:.4}, peor diferencia relativa {worst:.2e}",
        first.unwrap(),
        last.0,
        last.1
    );
    assert!(last.0 < first.unwrap(), "el modelo tiene que aprender en la prueba");
}
