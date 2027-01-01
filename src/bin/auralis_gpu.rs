//! `auralis-gpu info | bench` — checks the GPU backend (#68) on this machine.
//!
//! Build: `cargo build --release --features gpu --bin auralis-gpu`.

use auralis::gpu_wgpu::{matmul_cpu_reference, GpuContext, MatmulForm, GPU_MATMUL_REL_BOUND};
use std::process::ExitCode;
use auralis::batch::backward_batch_into;
use auralis::batch::SequenceBatch;
use auralis::gpu_train::{GpuTrainer, GPU_TRAIN_GRAD_TOL, GPU_TRAIN_LOSS_REL_TOL};
use auralis::model::{Config, Gpt};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::time::Instant;

fn main() -> ExitCode {
    let cmd = std::env::args().nth(1).unwrap_or_else(|| "info".into());
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("auralis-gpu | {e}");
            return ExitCode::from(3);
        }
    };
    let i = ctx.info();
    println!(
        "gpu | name={:?} backend={} type={} driver={:?} max_storage_buffer={} MiB",
        i.name,
        i.backend,
        i.device_type,
        i.driver,
        i.max_storage_buffer_bytes >> 20
    );
    println!("gpu | {}", i.extras);
    match cmd.as_str() {
        "info" => ExitCode::SUCCESS,
        "bench" => bench(&ctx),
        "train-bench" => train_bench(&ctx),
        "c2-bench" => c2_bench(&ctx),
        "matmul-ab" => matmul_ab(&ctx),
        "check-train" => check_train(),
        other => {
            eprintln!("uso: auralis-gpu info | bench | train-bench [batch] | c2-bench [batch...] | matmul-ab [batch] | check-train VOCAB [tied] [pasos]  (recibido {other:?})");
            ExitCode::from(2)
        }
    }
}

fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

fn bench(ctx: &GpuContext) -> ExitCode {
    // Shapes of one C1 training step: batch 16 × context 128 = 2048 rows.
    let shapes = [
        ("qkv/proj d->d", MatmulForm::AB, 2048, 256, 256),
        ("ff up d->4d", MatmulForm::AB, 2048, 256, 1024),
        ("ff down 4d->d", MatmulForm::AB, 2048, 1024, 256),
        ("logits d->vocab", MatmulForm::ABt, 2048, 256, 1293),
        ("grad W ff", MatmulForm::AtB, 256, 2048, 1024),
    ];
    let mut ok = true;
    for (name, form, r, k, c) in shapes {
        let a_len = if form == MatmulForm::AtB { k * r } else { r * k };
        let a = data(a_len, 7);
        let b = data(k * c, 11);
        let got = match ctx.matmul(form, &a, &b, r, k, c) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("auralis-gpu | {name}: {e}");
                return ExitCode::from(3);
            }
        };
        let (exact, mag) = matmul_cpu_reference(form, &a, &b, r, k, c);
        let within = (0..r * c)
            .all(|x| (got[x] - exact[x]).abs() <= k as f32 * GPU_MATMUL_REL_BOUND * mag[x]);
        ok &= within;
        let iters = 50;
        let _ = ctx.matmul_repeated(form, &a, &b, r, k, c, 5); // warm-up
        let t = Instant::now();
        let _ = ctx.matmul_repeated(form, &a, &b, r, k, c, iters);
        let secs = t.elapsed().as_secs_f64();
        let gflops = 2.0 * (r * k * c) as f64 * iters as f64 / secs / 1e9;
        println!(
            "bench | {name:16} {r}x{k}x{c} {gflops:8.1} GFLOP/s  within_bound={within}"
        );
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        eprintln!("auralis-gpu | algún resultado se sale del límite declarado");
        ExitCode::from(4)
    }
}

/// Forward + backward of the C1 reference model on the GPU: checks one step
/// against the CPU (batch 1 there, to keep it short) and measures tokens/s at
/// the training batch (16 by default, as `train_c1.sh`).
fn train_bench(ctx: &GpuContext) -> ExitCode {
    let batch: usize = std::env::args().nth(2).and_then(|b| b.parse().ok()).unwrap_or(16);
    let cfg = Config { vocab: 1293, n_embd: 256, n_head: 8, n_layer: 6, block: 128, n_ff: 1024 };
    let t = cfg.block;
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    let mut rng = StdRng::seed_from_u64(7);
    let mut seqs = |n: usize| {
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        for _ in 0..n {
            let s: Vec<usize> = (0..=t).map(|_| rng.gen_range(0..cfg.vocab)).collect();
            inputs.push(s[..t].to_vec());
            targets.push(s[1..].to_vec());
        }
        SequenceBatch { inputs, targets }
    };

    let check = seqs(1);
    let mut cpu = vec![0.0f32; gpt.collect_params().len()];
    let cpu_loss = backward_batch_into(&gpt, &check, &mut cpu).expect("cpu step");
    let one = match GpuTrainer::new(ctx, &gpt, 1, t) {
        Ok(tr) => tr,
        Err(e) => {
            eprintln!("auralis-gpu | {e}");
            return ExitCode::from(3);
        }
    };
    let (gpu_loss, gpu) = match one.loss_and_grads(&check.inputs, &check.targets) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("auralis-gpu | {e}");
            return ExitCode::from(3);
        }
    };
    let max_abs = cpu.iter().fold(0.0f32, |m, g| m.max(g.abs()));
    let grads_ok = gpu
        .iter()
        .zip(&cpu)
        .all(|(g, c)| (g - c).abs() <= GPU_TRAIN_GRAD_TOL * (c.abs() + max_abs));
    let loss_ok = ((gpu_loss - cpu_loss) / cpu_loss).abs() <= GPU_TRAIN_LOSS_REL_TOL;
    println!("train | check vs cpu: loss cpu={cpu_loss} gpu={gpu_loss} loss_ok={loss_ok} grads_ok={grads_ok}");
    drop(one);

    // Small batches first: if one step is too long for the OS watchdog, the
    // smaller ones still report.
    let mut sizes: Vec<usize> = [1, 4].into_iter().filter(|&b| b < batch).collect();
    sizes.push(batch);
    for b in sizes {
        let trainer = match GpuTrainer::new(ctx, &gpt, b, t) {
            Ok(tr) => tr,
            Err(e) => {
                eprintln!("auralis-gpu | batch={b}: {e}");
                return ExitCode::from(3);
            }
        };
        let data = seqs(b);
        if let Err(e) = trainer.time_steps(&data.inputs, &data.targets, 2) {
            eprintln!("auralis-gpu | warm-up batch={b}: {e}");
            return ExitCode::from(3);
        }
        match trainer.time_steps(&data.inputs, &data.targets, 10) {
            Ok(mut times) => {
                times.sort_by(f64::total_cmp);
                let median = times[times.len() / 2];
                println!(
                    "train | C1 6x256 ctx128 batch={b}: mediana {:.1} ms/paso (min {:.1}, max {:.1}), {:.0} tok/s (forward+backward, sin Adam)",
                    median * 1000.0,
                    times[0] * 1000.0,
                    times[times.len() - 1] * 1000.0,
                    (b * t) as f64 / median
                );
            }
            Err(e) => {
                eprintln!("auralis-gpu | batch={b}: {e}");
                return ExitCode::from(3);
            }
        }
        if b == batch {
            // Last: replaying single kernels leaves the trainer's buffers garbage.
            match trainer.profile_kernels(&data.inputs, &data.targets, 5) {
                Ok((per, flops)) => {
                    let total: f64 = per.iter().map(|e| e.1).sum();
                    for (name, secs, n, f) in &per {
                        let extra = if *f > 0.0 {
                            format!(", {:.0} GFLOP/s", f / secs / 1e9)
                        } else {
                            String::new()
                        };
                        println!(
                            "profile | batch={b} {name:<14} {:>7.2} ms {:>5.1} %  ({n} dispatches{extra})",
                            secs * 1000.0,
                            100.0 * secs / total
                        );
                    }
                    let mm: f64 = per.iter().filter(|e| e.3 > 0.0).map(|e| e.1).sum();
                    println!(
                        "profile | batch={b} suma {:.1} ms; matmul {:.1} GFLOP por paso, {:.0} GFLOP/s en conjunto",
                        total * 1000.0,
                        flops / 1e9,
                        flops / mm / 1e9
                    );
                }
                Err(e) => eprintln!("auralis-gpu | profile batch={b}: {e}"),
            }
        }
    }
    if let Err(e) = full_step_bench(&gpt, batch) {
        eprintln!("auralis-gpu | paso completo: {e}");
        return ExitCode::from(3);
    }
    if loss_ok && grads_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(4)
    }
}

/// A whole training step as `train` runs it with `AURALIS_DEVICE=gpu`:
/// parameter upload, GPU forward+backward, gradient read-back, clipping,
/// Adam on the CPU and write-back. Medians of 10 steps after 3 of warm-up.
fn full_step_bench(gpt: &Gpt, batch: usize) -> Result<(), String> {
    use auralis::optim::Adam;
    use auralis::training::{train_step_reuse_timed, TrainConfig, TrainWorkspace};

    let mut gpt = gpt.clone();
    let mut ws = TrainWorkspace::with_threads(&gpt, 1);
    ws.use_gpu(&gpt)?;
    let n = gpt.collect_params().len();
    let mut adam = Adam::new(n, 3e-4);
    let mut grads = vec![0.0f32; n];
    let cfg = TrainConfig { seed: 659_918, batch_size: batch, gradient_accumulation_steps: 1, grad_clip_norm: 1.0 };
    let vocab = gpt.cfg.vocab;
    let tokens: Vec<usize> = (0..200_000).map(|i| (i * 37 + i / 7 + 11) % vocab).collect();
    let mut rows = Vec::new();
    for step in 0..13u64 {
        let (_, t) = train_step_reuse_timed(&mut gpt, &mut adam, &tokens, cfg, step, &mut grads, &mut ws)?;
        if step >= 3 {
            rows.push(t);
        }
    }
    let med = |f: &dyn Fn(&auralis::metrics::EngineStepTiming) -> u64| {
        let mut v: Vec<u64> = rows.iter().map(f).collect();
        v.sort_unstable();
        v[v.len() / 2] as f64 / 1e6
    };
    let total = med(&|t| t.total_ns);
    println!(
        "step | C1 batch={batch} paso completo (subida, GPU, bajada, clipping, Adam en CPU): mediana {total:.1} ms, {:.0} tok/s",
        (batch * gpt.cfg.block) as f64 / (total / 1000.0)
    );
    println!(
        "step | batch={batch} backward+transferencias {:.1} ms, clipping {:.1} ms, Adam {:.1} ms, write-back {:.1} ms",
        med(&|t| t.backward_accum_ns),
        med(&|t| t.grad_process_ns),
        med(&|t| t.optimizer_ns),
        med(&|t| t.writeback_ns)
    );

    // Resident: parameters, clipping and Adam on the GPU.
    use auralis::training::train_step_gpu_resident;
    let mut times = Vec::new();
    for step in 13..26u64 {
        let start = Instant::now();
        train_step_gpu_resident(&gpt, &mut adam, &tokens, cfg, step, &mut ws)?;
        if step >= 16 {
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    times.sort_by(f64::total_cmp);
    let resident = times[times.len() / 2];
    println!(
        "step | C1 batch={batch} paso residente (pesos, clipping y Adam en GPU): mediana {resident:.1} ms, {:.0} tok/s",
        (batch * gpt.cfg.block) as f64 / (resident / 1000.0)
    );
    let start = Instant::now();
    ws.sync_gpu_resident_params(&mut gpt)?;
    println!("step | batch={batch} bajar solo los pesos: {:.1} ms", start.elapsed().as_secs_f64() * 1000.0);
    let start = Instant::now();
    ws.sync_gpu_resident(&mut gpt, &mut adam)?;
    println!("step | batch={batch} sincronizar GPU -> CPU: {:.1} ms", start.elapsed().as_secs_f64() * 1000.0);
    Ok(())
}

/// A C2-sized model (vocabulary 32 000, 12 × 384, 6 heads, context 512,
/// ff 1 536: 46 M parameters): memory of a step and resident training speed
/// for each batch given (default 4 8 16). Random tokens; timing only.
fn c2_bench(ctx: &GpuContext) -> ExitCode {
    use auralis::optim::Adam;
    use auralis::training::{train_step_gpu_resident, TrainConfig, TrainWorkspace};
    // AURALIS_C2_SHAPE=vocab,n_embd,n_head,n_layer,block,n_ff measures another
    // shape, e.g. the C2 run: 6292,512,8,12,512,2048.
    let mut cfg = Config { vocab: 32_000, n_embd: 384, n_head: 6, n_layer: 12, block: 512, n_ff: 1536 };
    if let Ok(shape) = std::env::var("AURALIS_C2_SHAPE") {
        let v: Vec<usize> = shape.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if v.len() != 6 {
            eprintln!("AURALIS_C2_SHAPE: se esperaban 6 números");
            return ExitCode::from(2);
        }
        cfg = Config { vocab: v[0], n_embd: v[1], n_head: v[2], n_layer: v[3], block: v[4], n_ff: v[5] };
    }
    let mut batches: Vec<usize> = std::env::args().skip(2).filter_map(|b| b.parse().ok()).collect();
    if batches.is_empty() {
        batches = vec![4, 8, 16];
    }
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    let n = gpt.collect_params().len();
    println!(
        "c2 | modelo {}x{} ctx{} vocab{}: {:.1} M parámetros",
        cfg.n_layer, cfg.n_embd, cfg.block, cfg.vocab, n as f64 / 1e6
    );
    let tokens: Vec<usize> = (0..400_000).map(|i| (i * 7919 + i / 13) % cfg.vocab).collect();
    for batch in batches {
        match GpuTrainer::new(ctx, &gpt, batch, cfg.block) {
            Ok(t) => {
                let (buffers, bytes) = t.memory();
                let mode = if t.recomputes() { ", recomputando activaciones" } else { "" };
                println!("c2 | batch={batch}: {} MiB en {buffers} buffers{mode}, {} envíos por paso", bytes >> 20, t.submissions());
                drop(t);
                // Let wgpu free those buffers before the training ones exist.
                let _ = ctx.device().poll(wgpu::PollType::wait_indefinitely());
            }
            Err(e) => {
                println!("c2 | batch={batch}: no cabe: {e}");
                continue;
            }
        }
        let mut ws = TrainWorkspace::with_threads(&gpt, 1);
        if let Err(e) = ws.use_gpu(&gpt) {
            eprintln!("auralis-gpu | {e}");
            return ExitCode::from(3);
        }
        let mut adam = Adam::new(n, 3e-4);
        let train = TrainConfig { seed: 1, batch_size: batch, gradient_accumulation_steps: 1, grad_clip_norm: 1.0 };
        let mut times = Vec::new();
        let steps = 24u64;
        for step in 0..steps {
            let start = Instant::now();
            match train_step_gpu_resident(&gpt, &mut adam, &tokens, train, step, &mut ws) {
                Ok(m) if step == steps - 1 => println!("c2 | batch={batch}: pérdida {:.3} tras {steps} pasos", m.loss),
                Ok(_) => {}
                Err(e) => {
                    println!("c2 | batch={batch}: paso {step} falló: {e}");
                    break;
                }
            }
            if step >= 2 {
                times.push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        if times.len() == (steps - 2) as usize {
            times.sort_by(f64::total_cmp);
            let med = times[times.len() / 2];
            println!(
                "c2 | batch={batch}: paso residente mediana {med:.0} ms, {:.0} tok/s",
                (batch * cfg.block) as f64 / (med / 1000.0)
            );
        }
        drop(ws);
        let _ = ctx.device().poll(wgpu::PollType::wait_indefinitely());
    }
    // Where a C2 step goes, at the smallest batch asked for.
    let batch = std::env::args().skip(2).filter_map(|b| b.parse().ok()).min().unwrap_or(4usize);
    let trainer = match GpuTrainer::new(ctx, &gpt, batch, cfg.block) {
        Ok(t) => t,
        Err(e) => {
            println!("c2 | perfil batch={batch}: {e}");
            return ExitCode::SUCCESS;
        }
    };
    let s: Vec<usize> = tokens[..(cfg.block + 1) * batch].to_vec();
    let inputs: Vec<Vec<usize>> = (0..batch).map(|b| s[b * (cfg.block + 1)..b * (cfg.block + 1) + cfg.block].to_vec()).collect();
    let targets: Vec<Vec<usize>> = (0..batch).map(|b| s[b * (cfg.block + 1) + 1..(b + 1) * (cfg.block + 1)].to_vec()).collect();
    match trainer.profile_kernels(&inputs, &targets, 2) {
        Ok((per, flops)) => {
            let total: f64 = per.iter().map(|e| e.1).sum();
            for (name, secs, n, f) in per.iter().take(8) {
                let extra = if *f > 0.0 { format!(", {:.0} GFLOP/s", f / secs / 1e9) } else { String::new() };
                println!("c2 | perfil batch={batch} {name:<14} {:>7.1} ms {:>5.1} %  ({n} dispatches{extra})", secs * 1000.0, 100.0 * secs / total);
            }
            println!("c2 | perfil batch={batch} suma {:.0} ms; matmul {:.0} GFLOP por paso", total * 1000.0, flops / 1e9);
        }
        Err(e) => println!("c2 | perfil batch={batch}: {e}"),
    }
    drop(trainer);
    let _ = ctx.device().poll(wgpu::PollType::wait_indefinitely());
    // AURALIS_C2_QUICK=1: stop after the profile. The threshold sweep and the
    // prefetch A/B are for the C2 kernels, and the A/B holds two trainers at
    // once, which a large model (C3) does not fit.
    if std::env::var("AURALIS_C2_QUICK").as_deref() == Ok("1") {
        return ExitCode::SUCCESS;
    }
    // Which products go to the 128×128 kernel: matmul time per step for
    // several thresholds (in 128×128 output tiles).
    use auralis::gpu_train::GpuTrainerOptions;
    for min_tiles in [96u32, 32, 8, 1] {
        let options = GpuTrainerOptions { matmul_big_min_tiles: min_tiles, ..Default::default() };
        let trainer = match GpuTrainer::with_options(ctx, &gpt, batch, cfg.block, options) {
            Ok(t) => t,
            Err(e) => {
                println!("c2 | umbral {min_tiles}: {e}");
                continue;
            }
        };
        match trainer.profile_kernels(&inputs, &targets, 2) {
            Ok((per, flops)) => {
                let mm: f64 = per.iter().filter(|e| e.0.starts_with("matmul")).map(|e| e.1).sum();
                let total: f64 = per.iter().map(|e| e.1).sum();
                println!(
                    "c2 | umbral matmul_big >= {min_tiles:>2} tiles: matmul {:.0} ms ({:.0} GFLOP/s), paso {:.0} ms",
                    mm * 1000.0,
                    flops / mm / 1e9,
                    total * 1000.0
                );
            }
            Err(e) => println!("c2 | umbral {min_tiles}: {e}"),
        }
        drop(trainer);
        let _ = ctx.device().poll(wgpu::PollType::wait_indefinitely());
    }
    prefetch_ab(ctx, &gpt, batch, &inputs, &targets);
    ExitCode::SUCCESS
}

/// `matmul_big` against `matmul_big_pf` (next tile read while the current one
/// is multiplied) with the default threshold: the same bits, and the time of
/// the 128×128 products and of the step, alternating three rounds so that
/// clocks and heat weigh the same on both.
fn prefetch_ab(ctx: &GpuContext, gpt: &Gpt, batch: usize, inputs: &[Vec<usize>], targets: &[Vec<usize>]) {
    use auralis::gpu_train::GpuTrainerOptions;
    let mut trainers = Vec::new();
    for prefetch in [false, true] {
        let options = GpuTrainerOptions { matmul_prefetch: prefetch, ..Default::default() };
        match GpuTrainer::with_options(ctx, gpt, batch, gpt.cfg.block, options) {
            Ok(t) => trainers.push(t),
            Err(e) => {
                println!("c2 | prefetch: {e}");
                return;
            }
        }
    }
    let grads: Vec<_> = trainers.iter().map(|t| t.loss_and_grads(inputs, targets)).collect();
    match (&grads[0], &grads[1]) {
        (Ok((l0, g0)), Ok((l1, g1))) => {
            let same = l0.to_bits() == l1.to_bits() && g0.iter().zip(g1).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("c2 | prefetch: mismos bits que matmul_big = {same}");
        }
        (Err(e), _) | (_, Err(e)) => {
            println!("c2 | prefetch: {e}");
            return;
        }
    }
    let mut best = [[f64::INFINITY; 2]; 2]; // [kernel][big products, step]
    for _round in 0..3 {
        for (k, trainer) in trainers.iter().enumerate() {
            match trainer.profile_kernels(inputs, targets, 2) {
                Ok((per, _)) => {
                    let big: f64 = per.iter().filter(|e| e.0.starts_with("matmul_big")).map(|e| e.1).sum();
                    let total: f64 = per.iter().map(|e| e.1).sum();
                    best[k][0] = best[k][0].min(big);
                    best[k][1] = best[k][1].min(total);
                }
                Err(e) => {
                    println!("c2 | prefetch: {e}");
                    return;
                }
            }
        }
    }
    for (k, name) in ["matmul_big   ", "matmul_big_pf"].iter().enumerate() {
        println!(
            "c2 | prefetch {name}: productos de 128×128 {:.1} ms, paso {:.1} ms",
            best[k][0] * 1000.0,
            best[k][1] * 1000.0
        );
    }
    println!(
        "c2 | prefetch: paso {:+.1} % (negativo = más rápido); si lo es, AURALIS_GPU_PREFETCH=1",
        100.0 * (best[1][1] / best[0][1] - 1.0)
    );
}

/// The model of the C2 vocabulary A/B (6 × 384, 6 heads, context 256, ff
/// 1 536, batch 16) with a given vocabulary, tied or not: the same steps
/// from the same weights on the CPU and with resident GPU training, comparing
/// loss and gradient norm per step and the weights at the end.
fn check_train() -> ExitCode {
    use auralis::optim::Adam;
    use auralis::training::{train_step_gpu_resident, train_step_reuse, TrainConfig, TrainWorkspace};
    let args: Vec<String> = std::env::args().skip(2).collect();
    let vocab: usize = args.first().and_then(|v| v.parse().ok()).unwrap_or(8269);
    let tied = args.iter().any(|a| a == "tied");
    let steps: u64 = args.iter().skip(1).filter_map(|a| a.parse().ok()).next().unwrap_or(6);
    let cfg = Config { vocab, n_embd: 384, n_head: 6, n_layer: 6, block: 256, n_ff: 1536 };
    let mut cpu = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    cpu.set_tied_embeddings(tied);
    let gpu = cpu.clone();
    let n = cpu.collect_params().len();
    println!("check | vocab={vocab} tied={tied} params={n} pasos={steps}");
    // Zipf-like tokens with local repetition, so the loss can move.
    let tokens: Vec<usize> = (0..300_000usize)
        .map(|i| {
            let r = (i.wrapping_mul(2_654_435_761) >> 7) % 1_000_003;
            let z = (vocab as f64).powf(r as f64 / 1_000_003.0) as usize - 1;
            if i % 4 == 0 { (i / 4) % 50 } else { z.min(vocab - 1) }
        })
        .collect();
    let train = TrainConfig { seed: 659_918, batch_size: 16, gradient_accumulation_steps: 1, grad_clip_norm: 1.0 };
    let mut ws_cpu = TrainWorkspace::new(&cpu);
    let mut ws_gpu = TrainWorkspace::with_threads(&gpu, 1);
    if let Err(e) = ws_gpu.use_gpu(&gpu) {
        eprintln!("auralis-gpu | {e}");
        return ExitCode::from(3);
    }
    let (mut adam_cpu, mut adam_gpu) = (Adam::new(n, 1e-3), Adam::new(n, 1e-3));
    let mut grads = vec![0.0; n];
    let mut gpu = gpu;
    let mut worst = 0.0f32;
    for step in 0..steps {
        let a = match train_step_reuse(&mut cpu, &mut adam_cpu, &tokens, train, step, &mut grads, &mut ws_cpu) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("auralis-gpu | cpu: {e}");
                return ExitCode::from(3);
            }
        };
        let b = match train_step_gpu_resident(&gpu, &mut adam_gpu, &tokens, train, step, &mut ws_gpu) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("auralis-gpu | gpu: {e}");
                return ExitCode::from(3);
            }
        };
        let rel = ((b.loss - a.loss) / a.loss).abs();
        worst = worst.max(rel);
        println!(
            "check | paso {step}: pérdida cpu={:.5} gpu={:.5} (rel {rel:.1e}) norma cpu={:.4} gpu={:.4}",
            a.loss, b.loss, a.grad_norm_before_clip, b.grad_norm_before_clip
        );
    }
    if let Err(e) = ws_gpu.sync_gpu_resident(&mut gpu, &mut adam_gpu) {
        eprintln!("auralis-gpu | {e}");
        return ExitCode::from(3);
    }
    let (pc, pg) = (cpu.collect_params(), gpu.collect_params());
    let scale = pc.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let diff = pc.iter().zip(&pg).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    let ok = worst <= 1e-3 && diff <= 1e-3 * scale;
    println!("check | peor pérdida relativa {worst:.1e}; peor peso {diff:.2e} (escala {scale:.3}); coincide={ok}");
    if ok { ExitCode::SUCCESS } else { ExitCode::from(1) }
}

/// `matmul-ab [batch]`: `matmul_big`, `matmul_big_pf` and `matmul_big_direct`
/// on one step of the model in `AURALIS_C2_SHAPE` (C3 by default:
/// 32000,1024,16,24,1024,4096, batch 8). One trainer at a time, so a model
/// that fills the GPU fits: the same bits as `matmul_big`, then the time of
/// the 128×128 products and of the step, best of three alternating rounds.
fn matmul_ab(ctx: &GpuContext) -> ExitCode {
    use auralis::gpu_train::GpuTrainerOptions;
    let mut cfg = Config { vocab: 32_000, n_embd: 1024, n_head: 16, n_layer: 24, block: 1024, n_ff: 4096 };
    if let Ok(shape) = std::env::var("AURALIS_C2_SHAPE") {
        let v: Vec<usize> = shape.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        if v.len() != 6 {
            eprintln!("AURALIS_C2_SHAPE: se esperaban 6 números");
            return ExitCode::from(2);
        }
        cfg = Config { vocab: v[0], n_embd: v[1], n_head: v[2], n_layer: v[3], block: v[4], n_ff: v[5] };
    }
    let batch: usize = std::env::args().nth(2).and_then(|b| b.parse().ok()).unwrap_or(8);
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(42));
    let params = gpt.collect_params().len();
    println!(
        "ab | modelo {}x{} ctx{} vocab{} ({:.1} M parámetros), batch {batch}",
        cfg.n_layer, cfg.n_embd, cfg.block, cfg.vocab, params as f64 / 1e6
    );
    let tokens: Vec<usize> = (0..(cfg.block + 1) * batch).map(|i| (i * 7919 + i / 13) % cfg.vocab).collect();
    let inputs: Vec<Vec<usize>> = (0..batch).map(|b| tokens[b * (cfg.block + 1)..b * (cfg.block + 1) + cfg.block].to_vec()).collect();
    let targets: Vec<Vec<usize>> = (0..batch).map(|b| tokens[b * (cfg.block + 1) + 1..(b + 1) * (cfg.block + 1)].to_vec()).collect();
    let names = ["matmul_big", "matmul_big_pf", "matmul_big_direct"];
    let trainer = |k: usize| {
        let options = GpuTrainerOptions { matmul_prefetch: k == 1, matmul_direct: k == 2, ..Default::default() };
        let t = GpuTrainer::with_options(ctx, &gpt, batch, cfg.block, options);
        if let Err(e) = &t {
            println!("ab | {}: {e}", names[k]);
        }
        t.ok()
    };
    let release = || {
        let _ = ctx.device().poll(wgpu::PollType::wait_indefinitely());
    };
    // Bits: every variant against matmul_big, one trainer alive at a time.
    let mut reference: Option<(f32, Vec<f32>)> = None;
    for k in 0..names.len() {
        let Some(t) = trainer(k) else { return ExitCode::from(3) };
        match t.loss_and_grads(&inputs, &targets) {
            Ok((loss, grads)) => match &reference {
                None => {
                    println!("ab | {}: pérdida {loss:.4}", names[k]);
                    reference = Some((loss, grads));
                }
                Some((l0, g0)) => {
                    let same = loss.to_bits() == l0.to_bits() && grads.iter().zip(g0).all(|(a, b)| a.to_bits() == b.to_bits());
                    println!("ab | {}: mismos bits que matmul_big = {same}", names[k]);
                }
            },
            Err(e) => {
                println!("ab | {}: {e}", names[k]);
                return ExitCode::from(3);
            }
        }
        drop(t);
        release();
    }
    drop(reference);
    // Time: best of three alternating rounds.
    let mut best = vec![[f64::INFINITY; 2]; names.len()];
    for round in 0..3 {
        for k in 0..names.len() {
            let Some(t) = trainer(k) else { return ExitCode::from(3) };
            match t.profile_kernels(&inputs, &targets, 2) {
                Ok((per, _)) => {
                    let big: f64 = per.iter().filter(|e| e.0.starts_with("matmul_big")).map(|e| e.1).sum();
                    let total: f64 = per.iter().map(|e| e.1).sum();
                    best[k][0] = best[k][0].min(big);
                    best[k][1] = best[k][1].min(total);
                    if round == 0 && k == 0 {
                        for (name, secs, n, f) in per.iter().take(8) {
                            let extra = if *f > 0.0 { format!(", {:.0} GFLOP/s", f / secs / 1e9) } else { String::new() };
                            println!(
                                "ab | perfil {name:<18} {:>8.1} ms {:>5.1} %  ({n} dispatches{extra})",
                                secs * 1000.0,
                                100.0 * secs / total
                            );
                        }
                    }
                }
                Err(e) => {
                    println!("ab | {}: {e}", names[k]);
                    return ExitCode::from(3);
                }
            }
            drop(t);
            release();
        }
    }
    for (k, name) in names.iter().enumerate() {
        println!(
            "ab | {name:<18} productos de 128×128 {:>8.1} ms, paso {:>8.1} ms ({:.0} tok/s, {:+.1} %)",
            best[k][0] * 1000.0,
            best[k][1] * 1000.0,
            (batch * cfg.block) as f64 / best[k][1],
            100.0 * (best[k][1] / best[0][1] - 1.0)
        );
    }
    ExitCode::SUCCESS
}
