//! #103 → #69: data-parallel gradients over the mock collectives.
//!
//! Each rank owns a contiguous slice of one deterministic minibatch, computes
//! its gradient with the reference `backward_batch_into`, and the ranks
//! all-reduce (sum, rank order) and rescale. The single-device gradient of the
//! whole minibatch is the reference.

use auralis::batch::{backward_batch_into, deterministic_batch, SequenceBatch};
use auralis::collectives::{run_mock, Fault, ReduceOp};
use auralis::model::{Config, Gpt};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(20);

fn setup() -> (Gpt, SequenceBatch) {
    let cfg = Config { vocab: 11, n_embd: 16, n_head: 2, n_layer: 2, block: 8, n_ff: 32 };
    let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(103));
    let tokens: Vec<usize> = (0..200).map(|i| (i * 7 + i / 5) % 11).collect();
    let batch = deterministic_batch(&tokens, 8, 4, 69, 3).unwrap();
    (gpt, batch)
}

fn slice(batch: &SequenceBatch, rank: usize, world: usize) -> SequenceBatch {
    let n = batch.inputs.len();
    let (a, b) = (rank * n / world, (rank + 1) * n / world);
    SequenceBatch { inputs: batch.inputs[a..b].to_vec(), targets: batch.targets[a..b].to_vec() }
}

/// Returns (loss, gradient) as seen by every rank.
fn data_parallel(gpt: &Gpt, batch: &SequenceBatch, world: usize, faults: &[Fault]) -> Vec<(f32, Vec<f32>)> {
    let n = gpt.collect_params().len();
    let examples = batch.inputs.len() as f32;
    run_mock(world, TIMEOUT, faults, |comm| {
        let local = slice(batch, comm.rank(), comm.world());
        let share = local.inputs.len() as f32;
        let mut grads = vec![0.0f32; n];
        let loss = backward_batch_into(gpt, &local, &mut grads).unwrap();
        // backward_batch_into returns means over the local slice: turn them
        // back into sums before the reduction.
        if share != 1.0 {
            for g in &mut grads {
                *g *= share;
            }
        }
        let mut loss_buf = [loss * share];
        comm.all_reduce(&mut grads, ReduceOp::Sum).unwrap();
        comm.all_reduce(&mut loss_buf, ReduceOp::Sum).unwrap();
        let inv = 1.0 / examples;
        for g in &mut grads {
            *g *= inv;
        }
        (loss_buf[0] * inv, grads)
    })
    .unwrap()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn one_example_per_rank_is_bitwise_identical_to_single_device() {
    let (gpt, batch) = setup();
    let mut reference = vec![0.0f32; gpt.collect_params().len()];
    let reference_loss = backward_batch_into(&gpt, &batch, &mut reference).unwrap();

    let ranks = data_parallel(&gpt, &batch, 4, &[]);
    for (rank, (loss, grads)) in ranks.iter().enumerate() {
        assert_eq!(loss.to_bits(), reference_loss.to_bits(), "loss rank {rank}");
        assert_eq!(bits(grads), bits(&reference), "grads rank {rank}");
    }
}

#[test]
fn two_examples_per_rank_is_within_tolerance_and_reproducible() {
    let (gpt, batch) = setup();
    let mut reference = vec![0.0f32; gpt.collect_params().len()];
    let reference_loss = backward_batch_into(&gpt, &batch, &mut reference).unwrap();

    let calm = data_parallel(&gpt, &batch, 2, &[]);
    // Rank 1 arrives late on both reductions in the second run.
    let jitter = [Fault::Delay { rank: 1, seq: 0, millis: 25 }, Fault::Delay { rank: 1, seq: 1, millis: 25 }];
    let late = data_parallel(&gpt, &batch, 2, &jitter);

    for (rank, ((loss, grads), (late_loss, late_grads))) in calm.iter().zip(&late).enumerate() {
        assert_eq!(bits(grads), bits(late_grads), "arrival order changed rank {rank}");
        assert_eq!(loss.to_bits(), late_loss.to_bits());
        assert_eq!(bits(grads), bits(&calm[0].1), "ranks disagree");
        // Partial sums change the f32 association: a few ulps of difference.
        // Declared tolerance (docs/collectives.md): 1e-5 relative, 1e-9 floor.
        assert!((loss - reference_loss).abs() <= 1e-5 * reference_loss.abs());
        let mut worst = 0.0f32;
        for (i, (g, r)) in grads.iter().zip(&reference).enumerate() {
            let err = (g - r).abs();
            assert!(err <= 1e-5 * r.abs() + 1e-9, "param {i}: {g} vs {r}");
            worst = worst.max(err / r.abs().max(1e-9));
        }
        assert!(worst > 0.0, "partitioned sums should differ somewhere; else this test proves nothing");
    }
}
