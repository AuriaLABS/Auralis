//! GPU matmul against the exact CPU reference, within the declared bound
//! (ADR 0002). Runs only with `--features gpu`. Without any adapter the test
//! is skipped with a message; set `AURALIS_GPU_REQUIRED=1` to turn that into a
//! failure (CI with lavapipe does).
#![cfg(feature = "gpu")]

use auralis::gpu_wgpu::{matmul_cpu_reference, GpuContext, MatmulForm, GPU_MATMUL_REL_BOUND};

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

fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

fn check(ctx: &GpuContext, form: MatmulForm, rows: usize, inner: usize, cols: usize) {
    let a = data(rows * inner, (rows * 31 + inner) as u32);
    let b = data(inner * cols, (cols * 17 + inner) as u32);
    let got = ctx.matmul(form, &a, &b, rows, inner, cols).unwrap();
    let (exact, mag) = matmul_cpu_reference(form, &a, &b, rows, inner, cols);
    let mut worst = 0.0f32;
    for c in 0..rows * cols {
        let bound = inner as f32 * GPU_MATMUL_REL_BOUND * mag[c];
        let d = (got[c] - exact[c]).abs();
        assert!(
            d <= bound,
            "{form:?} {rows}x{inner}x{cols} celda {c}: |{} - {}| = {d} > {bound}",
            got[c],
            exact[c]
        );
        if bound > 0.0 {
            worst = worst.max(d / bound);
        }
    }
    eprintln!("{form:?} {rows}x{inner}x{cols}: peor error = {worst:.3} del límite");
}

#[test]
fn gpu_matmul_within_declared_bound_all_forms_and_shapes() {
    let Some(ctx) = context() else { return };
    eprintln!("gpu: {:?}", ctx.info());
    // Shapes of the C1 reference model (batch 16 × context 128 = 2048 rows,
    // d=256, ff=1024, vocab 1293) plus odd edges that do not divide the tile.
    let shapes = [
        (1, 1, 1),
        (3, 5, 7),
        (17, 33, 15),
        (128, 256, 256),
        (2048, 256, 1024),
        (2048, 1024, 256),
        (2048, 256, 1293),
    ];
    for form in [MatmulForm::AB, MatmulForm::ABt, MatmulForm::AtB] {
        for &(r, i, c) in &shapes {
            check(&ctx, form, r, i, c);
        }
    }
}

#[test]
fn gpu_matmul_is_deterministic() {
    let Some(ctx) = context() else { return };
    let (r, i, c) = (300, 257, 129);
    let a = data(r * i, 1);
    let b = data(i * c, 2);
    let first = ctx.matmul(MatmulForm::AB, &a, &b, r, i, c).unwrap();
    for _ in 0..3 {
        let again = ctx.matmul(MatmulForm::AB, &a, &b, r, i, c).unwrap();
        assert!(first.iter().zip(&again).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
}

#[test]
fn gpu_matmul_rejects_bad_shapes() {
    let Some(ctx) = context() else { return };
    assert!(ctx.matmul(MatmulForm::AB, &[1.0; 6], &[1.0; 6], 2, 3, 3).is_err());
    assert!(ctx.matmul(MatmulForm::AB, &[], &[], 0, 0, 0).is_err());
}
