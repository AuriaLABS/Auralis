//! `auralis-gpu info | bench` — checks the GPU backend (#68) on this machine.
//!
//! Build: `cargo build --release --features gpu --bin auralis-gpu`.

use auralis::gpu_wgpu::{matmul_cpu_reference, GpuContext, MatmulForm, GPU_MATMUL_REL_BOUND};
use std::process::ExitCode;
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
        other => {
            eprintln!("uso: auralis-gpu info | bench  (recibido {other:?})");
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
