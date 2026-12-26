//! ADR 0002, point 3, for the GPU path: the same run on CPU (exact) and on the
//! GPU (tolerant) gives loss curves within a declared relative tolerance per
//! step. Same windows, clipping, scheduler-free Adam and seed on both.
#![cfg(feature = "gpu")]

use auralis::model::{Config, Gpt};
use auralis::optim::{Adam, Optimizer};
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

/// Resident GPU training (parameters, gradient norm, clipping and Adam on the
/// GPU) against the CPU: the same loss curve within [`CURVE_REL_TOL`], the
/// same clipping decisions, and after syncing, parameters and Adam moments
/// close to the CPU ones. Syncing midway and going on resident changes
/// nothing.
#[test]
fn gpu_resident_training_matches_cpu_within_tolerance() {
    use auralis::training::train_step_gpu_resident;
    std::env::set_var("AURALIS_GPU_ALLOW_SOFTWARE", "1");
    let cfg = Config { vocab: 29, n_embd: 32, n_head: 4, n_layer: 2, block: 16, n_ff: 64 };
    let tokens: Vec<usize> = (0..600).map(|i| (i * 7 + i / 5) % 29).collect();
    // A low threshold so that most early steps clip.
    let train = TrainConfig { seed: 5, batch_size: 4, gradient_accumulation_steps: 1, grad_clip_norm: 0.5 };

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
    let mut ws_cpu = TrainWorkspace::new(&cpu);
    let n = cpu.collect_params().len();
    let (mut adam_cpu, mut adam_gpu) = (Adam::new(n, 3e-3), Adam::new(n, 3e-3));
    let mut g_cpu = vec![0.0; n];

    let mut clipped = 0;
    let mut first = None;
    let mut last = 0.0;
    for step in 0..60u64 {
        let a = train_step_reuse(&mut cpu, &mut adam_cpu, &tokens, train, step, &mut g_cpu, &mut ws_cpu).unwrap();
        let b = train_step_gpu_resident(&gpu, &mut adam_gpu, &tokens, train, step, &mut ws_gpu).unwrap();
        let rel = ((b.loss - a.loss) / a.loss).abs();
        assert!(rel <= CURVE_REL_TOL, "paso {step}: cpu={} gpu={} rel={rel}", a.loss, b.loss);
        let norm_rel = ((b.grad_norm_before_clip - a.grad_norm_before_clip) / a.grad_norm_before_clip).abs();
        assert!(norm_rel <= CURVE_REL_TOL, "paso {step}: norma cpu={} gpu={}", a.grad_norm_before_clip, b.grad_norm_before_clip);
        assert_eq!(a.clip_applied, b.clip_applied, "paso {step}: decisión de clipping");
        clipped += a.clip_applied as usize;
        assert_eq!(adam_gpu.global_step(), adam_cpu.global_step());
        if step == 19 {
            ws_gpu.sync_gpu_resident_params(&mut gpu).unwrap();
        }
        if step == 29 {
            ws_gpu.sync_gpu_resident(&mut gpu, &mut adam_gpu).unwrap();
        }
        first.get_or_insert(a.loss);
        last = a.loss;
    }
    assert!(clipped > 0, "la prueba tiene que recortar algún paso");
    assert!(last < first.unwrap(), "el modelo tiene que aprender en la prueba");

    ws_gpu.sync_gpu_resident(&mut gpu, &mut adam_gpu).unwrap();
    let close = |name: &str, a: &[f32], b: &[f32]| {
        let scale = a.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(worst <= 1e-3 * scale, "{name}: peor diferencia {worst} con escala {scale}");
    };
    close("parámetros", &cpu.collect_params(), &gpu.collect_params());
    let (_, _, m_cpu, v_cpu) = adam_cpu.export();
    let (_, _, m_gpu, v_gpu) = adam_gpu.export();
    close("adam m", m_cpu, m_gpu);
    close("adam v", v_cpu, v_gpu);

    // The non-resident path refuses to run on stale host state... until synced.
    let mut g = vec![0.0; n];
    let b = train_step_reuse(&mut gpu, &mut adam_gpu, &tokens, TrainConfig { gradient_accumulation_steps: 1, ..train }, 60, &mut g, &mut ws_gpu);
    assert!(b.is_err());
}

/// Resident GPU training against the CPU with a large untied vocabulary
/// (the output projection and its gradient through the 128×128 matmul).
#[test]
#[ignore = "lento: vocabulario de 8 000; AURALIS_GPU_REQUIRED=1 cargo test --features gpu -- --ignored"]
fn gpu_resident_training_matches_cpu_large_vocab() {
    use auralis::training::train_step_gpu_resident;
    std::env::set_var("AURALIS_GPU_ALLOW_SOFTWARE", "1");
    let vocab = 8269;
    let cfg = Config { vocab, n_embd: 64, n_head: 4, n_layer: 2, block: 64, n_ff: 128 };
    // A stream with structure: a Zipf-like token mixed with a repeating pattern.
    let tokens: Vec<usize> = (0..200_000usize)
        .map(|i| if i % 3 == 0 { (i / 3) % 97 } else { ((i * 2_654_435_761) % 1_000_003) % (1 + (i % vocab)) })
        .collect();
    let train = TrainConfig { seed: 5, batch_size: 16, gradient_accumulation_steps: 1, grad_clip_norm: 1.0 };
    let mut cpu = Gpt::new(cfg, &mut StdRng::seed_from_u64(3));
    let gpu = cpu.clone();
    let mut ws_gpu = TrainWorkspace::new(&gpu);
    if let Err(e) = ws_gpu.use_gpu(&gpu) {
        if std::env::var("AURALIS_GPU_REQUIRED").as_deref() == Ok("1") {
            panic!("AURALIS_GPU_REQUIRED=1 y no hay GPU: {e}");
        }
        eprintln!("skip: {e}");
        return;
    }
    let mut ws_cpu = TrainWorkspace::new(&cpu);
    let n = cpu.collect_params().len();
    let (mut adam_cpu, mut adam_gpu) = (Adam::new(n, 1e-3), Adam::new(n, 1e-3));
    let mut g_cpu = vec![0.0; n];
    for step in 0..40u64 {
        let a = train_step_reuse(&mut cpu, &mut adam_cpu, &tokens, train, step, &mut g_cpu, &mut ws_cpu).unwrap();
        let b = train_step_gpu_resident(&gpu, &mut adam_gpu, &tokens, train, step, &mut ws_gpu).unwrap();
        eprintln!("paso {step}: cpu={:.5} gpu={:.5} norma cpu={:.4} gpu={:.4}", a.loss, b.loss, a.grad_norm_before_clip, b.grad_norm_before_clip);
        let rel = ((b.loss - a.loss) / a.loss).abs();
        assert!(rel <= CURVE_REL_TOL, "paso {step}: cpu={} gpu={} rel={rel}", a.loss, b.loss);
    }
}

/// Resident training with a tied, scaled output and a smaller learning rate
/// for the token embedding matches the CPU, which applies both the same way.
#[test]
fn gpu_resident_training_matches_cpu_scaled_tied_and_embedding_lr() {
    use auralis::training::train_step_gpu_resident;
    std::env::set_var("AURALIS_GPU_ALLOW_SOFTWARE", "1");
    let cfg = Config { vocab: 29, n_embd: 32, n_head: 4, n_layer: 2, block: 16, n_ff: 64 };
    let tokens: Vec<usize> = (0..600).map(|i| (i * 7 + i / 5) % 29).collect();
    let train = TrainConfig { seed: 5, batch_size: 4, gradient_accumulation_steps: 1, grad_clip_norm: 1.0 };
    let mut cpu = Gpt::new(cfg, &mut StdRng::seed_from_u64(3));
    cpu.set_tied_embeddings(true);
    cpu.set_output_scale(1.0 / 32f32.sqrt()).unwrap();
    let mut gpu = cpu.clone();
    let mut ws_gpu = TrainWorkspace::new(&gpu);
    if let Err(e) = ws_gpu.use_gpu(&gpu) {
        if std::env::var("AURALIS_GPU_REQUIRED").as_deref() == Ok("1") {
            panic!("AURALIS_GPU_REQUIRED=1 y no hay GPU: {e}");
        }
        eprintln!("skip: {e}");
        return;
    }
    let mut ws_cpu = TrainWorkspace::new(&cpu);
    let n = cpu.collect_params().len();
    let (mut adam_cpu, mut adam_gpu) = (Adam::new(n, 3e-3), Adam::new(n, 3e-3));
    adam_cpu.set_prefix_lr_scale(29 * 32, 0.1).unwrap();
    adam_gpu.set_prefix_lr_scale(29 * 32, 0.1).unwrap();
    let mut g_cpu = vec![0.0; n];
    for step in 0..40u64 {
        let a = train_step_reuse(&mut cpu, &mut adam_cpu, &tokens, train, step, &mut g_cpu, &mut ws_cpu).unwrap();
        let b = train_step_gpu_resident(&gpu, &mut adam_gpu, &tokens, train, step, &mut ws_gpu).unwrap();
        let rel = ((b.loss - a.loss) / a.loss).abs();
        assert!(rel <= CURVE_REL_TOL, "paso {step}: cpu={} gpu={} rel={rel}", a.loss, b.loss);
    }
    ws_gpu.sync_gpu_resident(&mut gpu, &mut adam_gpu).unwrap();
    let (pc, pg) = (cpu.collect_params(), gpu.collect_params());
    let scale = pc.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let worst = pc.iter().zip(&pg).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(worst <= 1e-3 * scale, "peor diferencia {worst} con escala {scale}");
}
