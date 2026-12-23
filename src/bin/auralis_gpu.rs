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
    match cmd.as_str() {
        "info" => ExitCode::SUCCESS,
        "bench" => bench(&ctx),
        "train-bench" => train_bench(&ctx),
        other => {
            eprintln!("uso: auralis-gpu info | bench | train-bench [batch]  (recibido {other:?})");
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

    let trainer = match GpuTrainer::new(ctx, &gpt, batch, t) {
        Ok(tr) => tr,
        Err(e) => {
            eprintln!("auralis-gpu | batch={batch}: {e}");
            return ExitCode::from(3);
        }
    };
    let b = seqs(batch);
    let _ = trainer.time_steps(&b.inputs, &b.targets, 2); // warm-up
    let steps = 20;
    match trainer.time_steps(&b.inputs, &b.targets, steps) {
        Ok(secs) => {
            let tokens = (steps as usize * batch * t) as f64;
            println!(
                "train | C1 6x256 ctx128 batch={batch}: {:.1} ms/paso, {:.0} tok/s (forward+backward, sin Adam)",
                secs * 1000.0 / steps as f64,
                tokens / secs
            );
        }
        Err(e) => {
            eprintln!("auralis-gpu | {e}");
            return ExitCode::from(3);
        }
    }
    if loss_ok && grads_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(4)
    }
}
