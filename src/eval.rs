//! Deterministic forward-only evaluation over a token stream.
//!
//! Validation and test compute next-token cross-entropy through `Gpt::loss`.
//! No parameter-gradient buffer is allocated and backward propagation is never
//! executed. Window aggregation remains token-weighted and deterministic.

use crate::metrics::LossAccumulator;
use crate::model::Gpt;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvalMetrics {
    pub mean_loss: f32,
    pub perplexity: f32,
    pub predicted_tokens: u64,
    /// Windows evaluated.
    pub windows: usize,
    /// Windows a full evaluation of the stream has; equal to `windows`
    /// unless the evaluation was bounded.
    pub total_windows: usize,
    /// Standard error of the mean of the per-window losses (unweighted), an
    /// estimate of the sampling error of a bounded evaluation. `0.0` with
    /// fewer than two windows.
    pub window_loss_stderr: f32,
}

pub fn evaluate_tokens_reference(gpt: &Gpt, tokens: &[usize]) -> Result<EvalMetrics, &'static str> {
    evaluate_tokens(gpt, tokens, None, 1)
}

/// Window start positions of a full evaluation: consecutive windows of up to
/// `block` predictions, each starting where the previous one's inputs end.
fn window_starts(tokens: usize, block: usize) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos + 1 < tokens {
        starts.push(pos);
        pos = (pos + block + 1).min(tokens) - 1;
    }
    starts
}

/// Indices of the windows a bounded evaluation keeps: all of them when
/// `max_windows` is `None` or not smaller than `total`, otherwise
/// `floor(j * total / max_windows)` for `j = 0..max_windows`, evenly spread
/// and in order. Deterministic and independent of the model.
pub fn selected_windows(total: usize, max_windows: Option<usize>) -> Vec<usize> {
    match max_windows {
        Some(k) if k < total => (0..k).map(|j| j * total / k).collect(),
        _ => (0..total).collect(),
    }
}

/// Forward-only next-token evaluation over `tokens`.
///
/// With `max_windows = None` it covers every next-token pair exactly once,
/// as [`evaluate_tokens_reference`]. With `Some(k)` it evaluates the subset
/// of those same windows chosen by [`selected_windows`]. Window losses can be
/// computed on up to `threads` threads; they are always accumulated in window
/// order, so the result does not depend on the thread count.
pub fn evaluate_tokens(
    gpt: &Gpt,
    tokens: &[usize],
    max_windows: Option<usize>,
    threads: usize,
) -> Result<EvalMetrics, &'static str> {
    if tokens.len() < 2 {
        return Err("evaluation split needs at least two tokens");
    }
    if tokens.iter().any(|&t| t >= gpt.cfg.vocab) {
        return Err("evaluation token is outside model vocabulary");
    }
    if max_windows == Some(0) {
        return Err("bounded evaluation needs at least one window");
    }
    let block = gpt.cfg.block;
    let starts = window_starts(tokens.len(), block);
    let chosen = selected_windows(starts.len(), max_windows);
    let span = |w: usize| {
        let pos = starts[w];
        let end = (pos + block + 1).min(tokens.len());
        (&tokens[pos..end - 1], &tokens[pos + 1..end])
    };

    let threads = threads.clamp(1, chosen.len().max(1));
    let losses = cpu_window_losses(gpt, &chosen, &span, threads);
    summarize(&losses, &chosen, &span, starts.len())
}

fn cpu_window_losses<'a>(
    gpt: &Gpt,
    chosen: &[usize],
    span: &(dyn Fn(usize) -> (&'a [usize], &'a [usize]) + Sync),
    threads: usize,
) -> Vec<f32> {
    let mut losses = vec![0.0f32; chosen.len()];
    if threads == 1 {
        for (loss, &w) in losses.iter_mut().zip(chosen) {
            let (x, y) = span(w);
            *loss = gpt.loss(x, y);
        }
    } else {
        let per = chosen.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for (out, idx) in losses.chunks_mut(per).zip(chosen.chunks(per)) {
                let span = &span;
                scope.spawn(move || {
                    for (loss, &w) in out.iter_mut().zip(idx) {
                        let (x, y) = span(w);
                        *loss = gpt.loss(x, y);
                    }
                });
            }
        });
    }
    losses
}

/// Window losses in window order to the metrics [`evaluate_tokens`] reports.
fn summarize<'a>(
    losses: &[f32],
    chosen: &[usize],
    span: &dyn Fn(usize) -> (&'a [usize], &'a [usize]),
    total_windows: usize,
) -> Result<EvalMetrics, &'static str> {
    let mut acc = LossAccumulator::default();
    for (&loss, &w) in losses.iter().zip(chosen) {
        acc.add(loss, span(w).0.len())?;
    }
    let mean_loss = acc.mean_loss().ok_or("evaluation produced no predictions")?;
    let perplexity = acc.perplexity().ok_or("evaluation produced no predictions")?;
    let window_loss_stderr = if losses.len() < 2 {
        0.0
    } else {
        let n = losses.len() as f64;
        let mean = losses.iter().map(|&l| l as f64).sum::<f64>() / n;
        let var = losses.iter().map(|&l| (l as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (var / n).sqrt() as f32
    };
    Ok(EvalMetrics {
        mean_loss,
        perplexity,
        predicted_tokens: acc.tokens(),
        windows: chosen.len(),
        total_windows,
        window_loss_stderr,
    })
}

/// As [`evaluate_tokens`], with the full-length windows (`block`
/// predictions) computed `batch` at a time by `batch_losses`, which gets the
/// inputs and targets of `batch` sequences and returns their mean losses. The
/// last partial batch is padded with copies of its first window, whose
/// losses are dropped. Shorter windows (only the last one can be) use the CPU
/// model. Same windows, same order and same accumulation: only the per-window
/// losses come from elsewhere, so the result matches within the tolerance of
/// `batch_losses` (for the GPU, ADR 0002).
pub fn evaluate_tokens_batched(
    gpt: &Gpt,
    tokens: &[usize],
    max_windows: Option<usize>,
    batch: usize,
    mut batch_losses: impl FnMut(&[Vec<usize>], &[Vec<usize>]) -> Result<Vec<f32>, String>,
) -> Result<EvalMetrics, String> {
    if tokens.len() < 2 {
        return Err("evaluation split needs at least two tokens".into());
    }
    if tokens.iter().any(|&t| t >= gpt.cfg.vocab) {
        return Err("evaluation token is outside model vocabulary".into());
    }
    if max_windows == Some(0) || batch == 0 {
        return Err("bounded evaluation needs at least one window".into());
    }
    let block = gpt.cfg.block;
    let starts = window_starts(tokens.len(), block);
    let chosen = selected_windows(starts.len(), max_windows);
    let span = |w: usize| {
        let pos = starts[w];
        let end = (pos + block + 1).min(tokens.len());
        (&tokens[pos..end - 1], &tokens[pos + 1..end])
    };
    let mut losses = vec![0.0f32; chosen.len()];
    let full: Vec<usize> = (0..chosen.len()).filter(|&i| span(chosen[i]).0.len() == block).collect();
    for group in full.chunks(batch) {
        let mut inputs = Vec::with_capacity(batch);
        let mut targets = Vec::with_capacity(batch);
        for k in 0..batch {
            let (x, y) = span(chosen[group[k.min(group.len() - 1)]]);
            let (x, y) = if k < group.len() { (x, y) } else { span(chosen[group[0]]) };
            inputs.push(x.to_vec());
            targets.push(y.to_vec());
        }
        let got = batch_losses(&inputs, &targets)?;
        if got.len() != batch {
            return Err("batched evaluation returned the wrong number of losses".into());
        }
        for (&i, &loss) in group.iter().zip(&got) {
            losses[i] = loss;
        }
    }
    for (i, loss) in losses.iter_mut().enumerate() {
        let (x, y) = span(chosen[i]);
        if x.len() != block {
            *loss = gpt.loss(x, y);
        }
    }
    if losses.iter().any(|l| !l.is_finite()) {
        return Err("evaluation produced a non-finite loss".into());
    }
    summarize(&losses, &chosen, &span, starts.len()).map_err(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Config;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    #[test]
    fn batched_evaluation_matches_the_cpu_one() {
        let cfg = Config { vocab: 9, n_embd: 8, n_head: 2, n_layer: 1, block: 6, n_ff: 16 };
        let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(3));
        let tokens: Vec<usize> = (0..83).map(|i| (i * 7 + i / 3) % 9).collect();
        for windows in [None, Some(1), Some(5), Some(100)] {
            let cpu = evaluate_tokens(&gpt, &tokens, windows, 1).unwrap();
            for batch in [1, 3, 4] {
                let mut calls = 0;
                let got = evaluate_tokens_batched(&gpt, &tokens, windows, batch, |xs, ys| {
                    calls += 1;
                    assert_eq!((xs.len(), ys.len()), (batch, batch));
                    Ok(xs.iter().zip(ys).map(|(x, y)| gpt.loss(x, y)).collect())
                })
                .unwrap();
                assert!(calls > 0);
                assert_eq!(got.mean_loss.to_bits(), cpu.mean_loss.to_bits(), "{windows:?} {batch}");
                assert_eq!((got.windows, got.total_windows, got.predicted_tokens), (cpu.windows, cpu.total_windows, cpu.predicted_tokens));
                assert_eq!(got.window_loss_stderr.to_bits(), cpu.window_loss_stderr.to_bits());
            }
        }
        assert!(evaluate_tokens_batched(&gpt, &tokens, None, 2, |_, _| Ok(vec![0.0])).is_err());
    }

    #[test]
    fn evaluator_covers_every_next_token_pair_exactly_once() {
        let cfg = Config {
            vocab: 5,
            n_embd: 8,
            n_head: 2,
            n_layer: 1,
            block: 4,
            n_ff: 16,
        };
        let mut rng = StdRng::seed_from_u64(13);
        let gpt = Gpt::new(cfg, &mut rng);
        let tokens = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0];
        let m = evaluate_tokens_reference(&gpt, &tokens).unwrap();
        assert_eq!(m.predicted_tokens, (tokens.len() - 1) as u64);
        assert_eq!(m.windows, 3);
        assert!(m.mean_loss.is_finite() && m.mean_loss > 0.0);
        assert!(m.perplexity.is_finite() && m.perplexity >= 1.0);
    }

    #[test]
    fn evaluator_is_deterministic_and_does_not_mutate_model() {
        let cfg = Config {
            vocab: 3,
            n_embd: 8,
            n_head: 2,
            n_layer: 1,
            block: 3,
            n_ff: 16,
        };
        let mut rng = StdRng::seed_from_u64(21);
        let gpt = Gpt::new(cfg, &mut rng);
        let tokens = [0, 1, 2, 0, 1, 2, 0];
        let before = gpt.collect_params();
        let a = evaluate_tokens_reference(&gpt, &tokens).unwrap();
        let b = evaluate_tokens_reference(&gpt, &tokens).unwrap();
        assert_eq!(a, b);
        assert_eq!(before, gpt.collect_params());
    }

    fn eval_model() -> (Gpt, Vec<usize>) {
        let cfg = Config {
            vocab: 7,
            n_embd: 8,
            n_head: 2,
            n_layer: 1,
            block: 5,
            n_ff: 16,
        };
        let mut rng = StdRng::seed_from_u64(5);
        let tokens: Vec<usize> = (0..203).map(|i| (i * 3 + i / 7) % 7).collect();
        (Gpt::new(cfg, &mut rng), tokens)
    }

    #[test]
    fn full_evaluation_is_identical_for_every_thread_count() {
        let (gpt, tokens) = eval_model();
        let reference = evaluate_tokens_reference(&gpt, &tokens).unwrap();
        assert_eq!(reference.windows, reference.total_windows);
        assert_eq!(reference.predicted_tokens, (tokens.len() - 1) as u64);
        for threads in [2, 3, 8, 64] {
            let m = evaluate_tokens(&gpt, &tokens, None, threads).unwrap();
            assert_eq!(m.mean_loss.to_bits(), reference.mean_loss.to_bits());
            assert_eq!(m, reference);
        }
        // A bound at or above the window count is a full evaluation.
        let all = evaluate_tokens(&gpt, &tokens, Some(reference.total_windows), 2).unwrap();
        assert_eq!(all, reference);
    }

    #[test]
    fn bounded_evaluation_uses_evenly_spread_windows_of_the_full_one() {
        assert_eq!(selected_windows(10, None), (0..10).collect::<Vec<_>>());
        assert_eq!(selected_windows(10, Some(20)), (0..10).collect::<Vec<_>>());
        assert_eq!(selected_windows(10, Some(4)), vec![0, 2, 5, 7]);
        assert_eq!(selected_windows(10, Some(1)), vec![0]);
        let picked = selected_windows(1_000, Some(37));
        assert_eq!(picked.len(), 37);
        assert!(picked.windows(2).all(|w| w[0] < w[1]));

        let (gpt, tokens) = eval_model();
        let full = evaluate_tokens_reference(&gpt, &tokens).unwrap();
        let bounded = evaluate_tokens(&gpt, &tokens, Some(7), 1).unwrap();
        assert_eq!(bounded.windows, 7);
        assert_eq!(bounded.total_windows, full.total_windows);
        assert_eq!(bounded.predicted_tokens, 7 * gpt.cfg.block as u64);
        assert!(bounded.window_loss_stderr > 0.0);
        for threads in [2, 5] {
            assert_eq!(evaluate_tokens(&gpt, &tokens, Some(7), threads).unwrap(), bounded);
        }
        // The same windows evaluated one by one give the same mean.
        let starts: Vec<usize> = selected_windows(full.total_windows, Some(7))
            .into_iter()
            .map(|w| w * gpt.cfg.block)
            .collect();
        let mut acc = LossAccumulator::default();
        for pos in starts {
            let x = &tokens[pos..pos + gpt.cfg.block];
            let y = &tokens[pos + 1..pos + gpt.cfg.block + 1];
            acc.add(gpt.loss(x, y), x.len()).unwrap();
        }
        assert_eq!(acc.mean_loss().unwrap().to_bits(), bounded.mean_loss.to_bits());
        assert!(evaluate_tokens(&gpt, &tokens, Some(0), 1).is_err());
    }
}
