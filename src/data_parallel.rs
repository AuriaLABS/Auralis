//! #69 data parallel sobre los collectives de #103.
//!
//! Contrato (`docs/data-parallel.md`, `DATA_PARALLEL_SCHEMA_VERSION = 1`):
//!
//! - Batch efectivo = `batch_size × gradient_accumulation_steps`, el mismo
//!   que en single-device. Cada rank se queda con un bloque contiguo de
//!   `accum / world` microbatches del paso (los mismos streams que
//!   `train_step`), así que el conjunto de ejemplos no depende de `world`.
//! - Los ranks suman sus gradientes y pérdidas con `all_reduce(Sum)`, que
//!   reduce en orden de rank. Con un microbatch por rank (`accum == world`)
//!   esa suma es exactamente la de `train_step`: resultado **idéntico bit a
//!   bit** al single-device. Con varios por rank cambia la asociación de los
//!   `f32` y se aplica la tolerancia declarada.
//! - Antes de cada paso todos los ranks acuerdan `global_step` y la
//!   configuración; después comprueban que sus parámetros son idénticos.
//! - Si falla una reducción no hay paso de optimizador: el modelo y el
//!   optimizador de ese rank quedan como estaban.
//! - El tiempo de comunicación se mide aparte del cómputo.

use crate::collectives::{CollectiveError, Communicator, ReduceOp, Transport};
use crate::model::Gpt;
use crate::optim::Optimizer;
use crate::training::{finish_step_with_params, StepMetrics, TrainConfig, TrainWorkspace};
use std::fmt;
use std::time::Instant;

pub const DATA_PARALLEL_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
pub enum DataParallelError {
    /// `gradient_accumulation_steps` no es múltiplo del número de ranks.
    Partition { accum: usize, world: usize },
    /// Los ranks no están en el mismo paso o con la misma configuración.
    Disagreement { what: &'static str, values: Vec<u64> },
    /// Los parámetros de los ranks ya no son idénticos.
    ReplicaDivergence { step: u64, fingerprints: Vec<u64> },
    Collective(CollectiveError),
    Training(&'static str),
}

impl fmt::Display for DataParallelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Partition { accum, world } => write!(
                f,
                "gradient_accumulation_steps={accum} is not a multiple of world={world}"
            ),
            Self::Disagreement { what, values } => {
                write!(f, "ranks disagree on {what}: {values:?}")
            }
            Self::ReplicaDivergence { step, fingerprints } => write!(
                f,
                "replicas diverged after step {step}: {fingerprints:x?}"
            ),
            Self::Collective(e) => write!(f, "collective: {e}"),
            Self::Training(e) => write!(f, "training: {e}"),
        }
    }
}

impl std::error::Error for DataParallelError {}

impl From<CollectiveError> for DataParallelError {
    fn from(e: CollectiveError) -> Self {
        Self::Collective(e)
    }
}

impl From<&'static str> for DataParallelError {
    fn from(e: &'static str) -> Self {
        Self::Training(e)
    }
}

/// Métricas de un paso data parallel en un rank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DataParallelStep {
    pub metrics: StepMetrics,
    pub rank: usize,
    pub world: usize,
    pub local_microbatches: usize,
    /// Forward + backward de los microbatches propios.
    pub compute_nanos: u64,
    /// Tiempo dentro de collectives en este paso (acuerdo, reducción y
    /// comprobación de réplicas).
    pub comm_nanos: u64,
    /// Bytes enviados + recibidos por este rank en este paso.
    pub comm_bytes: u64,
}

/// Microbatches `[start, end)` del paso que corresponden a `rank`.
pub fn rank_microbatches(accum: usize, rank: usize, world: usize) -> Result<(usize, usize), DataParallelError> {
    if world == 0 || accum == 0 || !accum.is_multiple_of(world) {
        return Err(DataParallelError::Partition { accum, world });
    }
    let share = accum / world;
    Ok((rank * share, (rank + 1) * share))
}

/// FNV-1a de 64 bits sobre los bits de los parámetros.
pub fn params_fingerprint(params: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in params {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Un `u64` como cuatro trozos de 16 bits en `f32` (exactos hasta 2^24).
pub(crate) fn limbs(v: u64) -> [f32; 4] {
    [0, 16, 32, 48].map(|s| ((v >> s) & 0xffff) as f32)
}

pub(crate) fn from_limbs(l: &[f32]) -> u64 {
    l.iter().enumerate().fold(0u64, |acc, (i, &x)| acc | ((x as u64) << (16 * i)))
}

/// `all_gather` de un `u64` por rank, en orden de rank.
pub fn gather_u64<T: Transport>(comm: &mut Communicator<T>, value: u64) -> Result<Vec<u64>, DataParallelError> {
    let all = comm.all_gather(&limbs(value))?;
    Ok(all.chunks(4).map(from_limbs).collect())
}

pub(crate) fn agree<T: Transport>(
    comm: &mut Communicator<T>,
    what: &'static str,
    value: u64,
) -> Result<(), DataParallelError> {
    let values = gather_u64(comm, value)?;
    if values.iter().any(|&v| v != values[0]) {
        return Err(DataParallelError::Disagreement { what, values });
    }
    Ok(())
}

pub(crate) fn config_fingerprint(cfg: TrainConfig, params: usize, world: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in [
        cfg.seed,
        cfg.batch_size as u64,
        cfg.gradient_accumulation_steps as u64,
        cfg.grad_clip_norm.to_bits() as u64,
        params as u64,
        world as u64,
    ] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Suma en `grads` los gradientes de los microbatches `[first, last)` del
/// paso, en orden. Devuelve la suma de pérdidas y el tiempo de cómputo.
pub(crate) fn local_gradients(
    gpt: &Gpt,
    train_tokens: &[usize],
    cfg: TrainConfig,
    global_step: u64,
    (first, last): (usize, usize),
    grads: &mut [f32],
    workspace: &mut TrainWorkspace,
) -> Result<(f32, u64), DataParallelError> {
    let compute = Instant::now();
    grads.fill(0.0);
    let mut loss_sum = 0.0f32;
    for micro in first..last {
        let stream_offset = (micro as u64)
            .checked_mul(cfg.batch_size as u64)
            .ok_or("batch stream overflow")?;
        loss_sum += workspace.backward_micro(gpt, train_tokens, cfg, global_step, stream_offset)?;
        for (dst, src) in grads.iter_mut().zip(workspace.micro_grads()) {
            *dst += *src;
        }
    }
    Ok((loss_sum, compute.elapsed().as_nanos().min(u64::MAX as u128) as u64))
}

/// Comprueba que todos los ranks tienen exactamente los mismos parámetros.
pub fn verify_replicas<T: Transport>(
    comm: &mut Communicator<T>,
    gpt: &Gpt,
    step: u64,
) -> Result<(), DataParallelError> {
    let fingerprints = gather_u64(comm, params_fingerprint(&gpt.collect_params()))?;
    if fingerprints.iter().any(|&f| f != fingerprints[0]) {
        return Err(DataParallelError::ReplicaDivergence { step, fingerprints });
    }
    Ok(())
}

/// Un paso de optimizador data parallel. Todos los ranks deben llamarlo con
/// la misma configuración, el mismo `global_step` y réplicas idénticas.
#[allow(clippy::too_many_arguments)]
pub fn train_step_data_parallel<T: Transport>(
    comm: &mut Communicator<T>,
    gpt: &mut Gpt,
    optimizer: &mut dyn Optimizer,
    train_tokens: &[usize],
    cfg: TrainConfig,
    global_step: u64,
    grads: &mut [f32],
    workspace: &mut TrainWorkspace,
) -> Result<DataParallelStep, DataParallelError> {
    cfg.validate()?;
    let effective_batch_size = cfg.effective_batch_size()?;
    if !workspace.matches(gpt, grads.len()) {
        return Err(DataParallelError::Training("training workspace has wrong size or model config"));
    }
    let (rank, world) = (comm.rank(), comm.world());
    let (first, last) = rank_microbatches(cfg.gradient_accumulation_steps, rank, world)?;
    let before = comm.stats();
    let comm_start = before.op_nanos;

    agree(comm, "global_step", global_step)?;
    agree(comm, "train config", config_fingerprint(cfg, grads.len(), world))?;

    let (loss_sum, compute_nanos) =
        local_gradients(gpt, train_tokens, cfg, global_step, (first, last), grads, workspace)?;

    // Sin paso de optimizador si falla cualquiera de las dos reducciones.
    comm.all_reduce(grads, ReduceOp::Sum)?;
    let mut loss = [loss_sum];
    comm.all_reduce(&mut loss, ReduceOp::Sum)?;

    let metrics = finish_step_with_params(
        gpt,
        optimizer,
        cfg,
        global_step,
        effective_batch_size,
        grads,
        loss[0],
        workspace.params_mut(),
    )?;
    verify_replicas(comm, gpt, global_step)?;

    let after = comm.stats();
    Ok(DataParallelStep {
        metrics,
        rank,
        world,
        local_microbatches: last - first,
        compute_nanos,
        comm_nanos: after.op_nanos - comm_start,
        comm_bytes: (after.bytes_sent + after.bytes_received) - (before.bytes_sent + before.bytes_received),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collectives::{run_mock, Fault};
    use crate::model::Config;
    use crate::optim::Adam;
    use crate::training::train_step;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::time::Duration;

    const T: Duration = Duration::from_secs(20);

    fn model() -> Gpt {
        let cfg = Config { vocab: 9, n_embd: 16, n_head: 2, n_layer: 2, block: 8, n_ff: 32 };
        Gpt::new(cfg, &mut StdRng::seed_from_u64(69))
    }

    fn tokens() -> Vec<usize> {
        (0..240).map(|i| (i * 5 + i / 7) % 9).collect()
    }

    fn cfg(batch: usize, accum: usize) -> TrainConfig {
        TrainConfig { seed: 690, batch_size: batch, gradient_accumulation_steps: accum, grad_clip_norm: 1.0 }
    }

    /// Parámetros y pérdidas tras `steps` pasos en single-device.
    fn single(cfg: TrainConfig, steps: u64) -> (Vec<f32>, Vec<f32>) {
        let mut gpt = model();
        let n = gpt.collect_params().len();
        let mut adam = Adam::new(n, 3e-3);
        let mut grads = vec![0.0; n];
        let toks = tokens();
        let losses = (0..steps)
            .map(|s| train_step(&mut gpt, &mut adam, &toks, cfg, s, &mut grads).unwrap().loss)
            .collect();
        (gpt.collect_params(), losses)
    }

    /// Parámetros y pérdidas de cada rank tras `steps` pasos data parallel.
    fn parallel(world: usize, cfg: TrainConfig, steps: u64, faults: &[Fault]) -> Vec<Result<(Vec<f32>, Vec<f32>), DataParallelError>> {
        let toks = tokens();
        run_mock(world, T, faults, |comm| {
            let mut gpt = model();
            let n = gpt.collect_params().len();
            let mut adam = Adam::new(n, 3e-3);
            let mut grads = vec![0.0; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            let mut losses = Vec::new();
            for s in 0..steps {
                let step = train_step_data_parallel(comm, &mut gpt, &mut adam, &toks, cfg, s, &mut grads, &mut ws)?;
                assert_eq!(step.local_microbatches, cfg.gradient_accumulation_steps / world);
                assert!(step.comm_bytes > 0 || world == 1);
                losses.push(step.metrics.loss);
            }
            Ok((gpt.collect_params(), losses))
        })
        .unwrap()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn one_microbatch_per_rank_is_bitwise_identical_to_single_device() {
        for world in [1, 2, 4] {
            let c = cfg(3, world);
            let (want_params, want_losses) = single(c, 4);
            for (rank, r) in parallel(world, c, 4, &[]).into_iter().enumerate() {
                let (params, losses) = r.unwrap();
                assert_eq!(bits(&losses), bits(&want_losses), "world={world} rank={rank}");
                assert_eq!(bits(&params), bits(&want_params), "world={world} rank={rank}");
            }
        }
    }

    #[test]
    fn several_microbatches_per_rank_stay_within_tolerance_and_reproduce() {
        let c = cfg(2, 4);
        let (want, _) = single(c, 3);
        let calm = parallel(2, c, 3, &[]);
        let jitter: Vec<Fault> = (0..30).map(|seq| Fault::Delay { rank: 1, seq, millis: 2 }).collect();
        let late = parallel(2, c, 3, &jitter);
        let reference = calm[0].as_ref().unwrap().0.clone();
        let mut worst = 0.0f32;
        for (a, b) in calm.iter().zip(&late) {
            let (pa, pb) = (&a.as_ref().unwrap().0, &b.as_ref().unwrap().0);
            assert_eq!(bits(pa), bits(&reference), "replicas identical");
            assert_eq!(bits(pa), bits(pb), "arrival order does not matter");
        }
        for (g, w) in reference.iter().zip(&want) {
            let err = (g - w).abs();
            assert!(err <= 1e-4 * w.abs() + 1e-6, "{g} vs {w}");
            worst = worst.max(err);
        }
        assert!(worst > 0.0, "partial sums should differ somewhere; else this proves nothing");
    }

    #[test]
    fn partition_must_divide_accumulation() {
        assert_eq!(rank_microbatches(4, 1, 2).unwrap(), (2, 4));
        assert_eq!(rank_microbatches(3, 0, 2), Err(DataParallelError::Partition { accum: 3, world: 2 }));
        for r in parallel(2, cfg(2, 3), 1, &[]) {
            assert_eq!(r.unwrap_err(), DataParallelError::Partition { accum: 3, world: 2 });
        }
    }

    #[test]
    fn ranks_on_different_steps_are_rejected_before_any_update() {
        let toks = tokens();
        let out = run_mock(2, T, &[], |comm| {
            let mut gpt = model();
            let before = gpt.collect_params();
            let n = before.len();
            let mut adam = Adam::new(n, 3e-3);
            let mut grads = vec![0.0; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            let step = if comm.rank() == 0 { 5 } else { 6 };
            let r = train_step_data_parallel(comm, &mut gpt, &mut adam, &toks, cfg(2, 2), step, &mut grads, &mut ws);
            (r.err(), gpt.collect_params() == before)
        })
        .unwrap();
        for (err, unchanged) in out {
            assert_eq!(err, Some(DataParallelError::Disagreement { what: "global_step", values: vec![5, 6] }));
            assert!(unchanged);
        }
    }

    #[test]
    fn failed_reduction_leaves_model_and_optimizer_untouched() {
        // seq 0, 1: acuerdo; seq 2: all_reduce de gradientes.
        let toks = tokens();
        let out = run_mock(2, T, &[Fault::Fail { rank: 1, seq: 2 }], |comm| {
            let mut gpt = model();
            let before = gpt.collect_params();
            let n = before.len();
            let mut adam = Adam::new(n, 3e-3);
            let mut grads = vec![0.0; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            let r = train_step_data_parallel(comm, &mut gpt, &mut adam, &toks, cfg(2, 2), 0, &mut grads, &mut ws);
            let (_, t, _, _) = adam.export();
            (r.is_err(), gpt.collect_params() == before, t)
        })
        .unwrap();
        for (failed, unchanged, adam_t) in out {
            assert!(failed && unchanged);
            assert_eq!(adam_t, 0, "no optimizer step");
        }
    }

    #[test]
    fn diverged_replicas_are_detected() {
        let toks = tokens();
        let out = run_mock(2, T, &[], |comm| {
            let mut gpt = model();
            if comm.rank() == 1 {
                let mut p = gpt.collect_params();
                p[0] += 1.0;
                gpt.write_params(&p);
            }
            let n = gpt.collect_params().len();
            let mut adam = Adam::new(n, 3e-3);
            let mut grads = vec![0.0; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            train_step_data_parallel(comm, &mut gpt, &mut adam, &toks, cfg(2, 2), 0, &mut grads, &mut ws).err()
        })
        .unwrap();
        for e in out {
            assert!(matches!(e, Some(DataParallelError::ReplicaDivergence { step: 0, .. })), "{e:?}");
        }
    }

    #[test]
    fn limbs_round_trip_exactly() {
        for v in [0, 1, 65_535, 65_536, u64::MAX, 0x0123_4567_89ab_cdef] {
            assert_eq!(from_limbs(&limbs(v)), v);
        }
    }
}
