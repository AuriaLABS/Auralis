//! #70 sharding del estado del optimizador (estilo ZeRO-1) sobre #69/#103.
//!
//! Contrato (`docs/sharding.md`, `SHARDING_SCHEMA_VERSION = 1`):
//!
//! - `ShardLayout` reparte los `total` parámetros en `world` trozos
//!   contiguos de `chunk = ceil(total / world)`; el último puede ser más
//!   corto o vacío. Cada índice tiene exactamente un owner.
//! - Cada rank guarda solo el estado de Adam (`m`, `v`) de su trozo. Los
//!   parámetros y el gradiente local siguen completos en cada rank.
//! - Paso: gradiente local → `reduce_scatter(Sum)` (cada rank recibe la
//!   suma, en orden de rank, de su trozo) → norma global encadenada rank a
//!   rank en el mismo orden que la ruta serie → clipping → Adam sobre el
//!   trozo → `all_gather` de parámetros.
//! - Resultado **idéntico bit a bit** al data parallel no-sharded de #69
//!   (y, con un microbatch por rank, al single-device): reduce_scatter suma
//!   cada elemento igual que all_reduce, Adam es elemento a elemento y la
//!   norma se pliega en el mismo orden.
//! - `gather_adam_state` reconstruye el estado completo; `ShardedAdamState`
//!   guarda `world`/`rank`/`total` y falla si no coinciden al cargar.

use crate::collectives::{Communicator, ReduceOp, Transport};
use crate::data_parallel::{
    agree, config_fingerprint, from_limbs, limbs, local_gradients, rank_microbatches, verify_replicas,
    DataParallelError,
};
use crate::model::Gpt;
use crate::optim::{Adam, AdamState, Optimizer};
use crate::training::{StepMetrics, TrainConfig, TrainWorkspace};

pub const SHARDING_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardLayout {
    pub total: usize,
    pub world: usize,
    pub chunk: usize,
}

impl ShardLayout {
    pub fn new(total: usize, world: usize) -> Result<Self, DataParallelError> {
        if total == 0 || world == 0 {
            return Err(DataParallelError::Training("shard layout needs parameters and ranks"));
        }
        Ok(Self { total, world, chunk: total.div_ceil(world) })
    }

    /// Índices `[start, end)` que posee `rank`. Puede estar vacío.
    pub fn range(&self, rank: usize) -> (usize, usize) {
        let start = (rank * self.chunk).min(self.total);
        let end = ((rank + 1) * self.chunk).min(self.total);
        (start, end)
    }

    pub fn owned(&self, rank: usize) -> usize {
        let (a, b) = self.range(rank);
        b - a
    }

    /// Longitud con relleno que exige `reduce_scatter`/`all_gather`.
    pub fn padded(&self) -> usize {
        self.chunk * self.world
    }

    /// Owner de un índice.
    pub fn owner(&self, index: usize) -> Option<usize> {
        (index < self.total).then_some(index / self.chunk)
    }
}

/// Estado de Adam de un rank, con lo necesario para rechazar una carga con
/// otro reparto.
#[derive(Clone, Debug, PartialEq)]
pub struct ShardedAdamState {
    pub schema: u32,
    pub world: usize,
    pub rank: usize,
    pub total: usize,
    pub state: AdamState,
}

impl ShardedAdamState {
    /// Trozo de `rank` de un estado completo (p. ej. de un checkpoint
    /// no-sharded). Es la única migración soportada entre `world`s.
    pub fn from_full(full: &AdamState, layout: ShardLayout, rank: usize) -> Result<Self, DataParallelError> {
        if full.m.len() != layout.total || full.v.len() != layout.total || rank >= layout.world {
            return Err(DataParallelError::Training("full Adam state does not match the shard layout"));
        }
        let (a, b) = layout.range(rank);
        let mut state = full.clone();
        state.m = full.m[a..b].to_vec();
        state.v = full.v[a..b].to_vec();
        Ok(Self { schema: SHARDING_SCHEMA_VERSION, world: layout.world, rank, total: layout.total, state })
    }

    /// Adam del trozo, si el reparto guardado es el actual.
    pub fn into_adam(self, layout: ShardLayout, rank: usize) -> Result<Adam, DataParallelError> {
        if self.schema != SHARDING_SCHEMA_VERSION {
            return Err(DataParallelError::Training("unknown sharding schema"));
        }
        if self.world != layout.world || self.rank != rank || self.total != layout.total {
            return Err(DataParallelError::Disagreement {
                what: "shard layout (world, rank, total)",
                values: vec![
                    self.world as u64,
                    self.rank as u64,
                    self.total as u64,
                    layout.world as u64,
                    rank as u64,
                    layout.total as u64,
                ],
            });
        }
        if self.state.m.len() != layout.owned(rank) {
            return Err(DataParallelError::Training("shard state length does not match the layout"));
        }
        Adam::try_from_state(self.state).map_err(|_| DataParallelError::Training("invalid shard Adam state"))
    }
}

/// Adam para el trozo de `rank`.
pub fn shard_adam(layout: ShardLayout, rank: usize, learning_rate: f32) -> Adam {
    Adam::new(layout.owned(rank), learning_rate)
}

fn pad(values: &[f32], len: usize) -> Vec<f32> {
    let mut out = values.to_vec();
    out.resize(len, 0.0);
    out
}

/// `sqrt(sum x²)` en `f64` plegado rank a rank en orden, igual que
/// `training::global_l2_norm` sobre el vector completo: cada rank continúa
/// la suma del anterior, que viaja como `u64` exacto en cuatro trozos.
pub fn chained_l2_norm<T: Transport>(comm: &mut Communicator<T>, shard: &[f32]) -> Result<f32, DataParallelError> {
    let mut carry: f64 = std::iter::empty::<f64>().sum();
    for root in 0..comm.world() {
        let mut buf = [0.0f32; 4];
        if comm.rank() == root {
            let acc = shard.iter().fold(carry, |a, x| a + (*x as f64) * (*x as f64));
            buf = limbs(acc.to_bits());
        }
        comm.broadcast(&mut buf, root)?;
        carry = f64::from_bits(from_limbs(&buf));
    }
    Ok(carry.sqrt() as f32)
}

/// Reconstruye el estado completo de Adam a partir de los trozos.
pub fn gather_adam_state<T: Transport>(
    comm: &mut Communicator<T>,
    layout: ShardLayout,
    shard: &Adam,
) -> Result<AdamState, DataParallelError> {
    let state = shard.state();
    let m = comm.all_gather(&pad(&state.m, layout.chunk))?;
    let v = comm.all_gather(&pad(&state.v, layout.chunk))?;
    agree(comm, "adam global_step", state.global_step)?;
    Ok(AdamState { m: m[..layout.total].to_vec(), v: v[..layout.total].to_vec(), ..state })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShardedStep {
    pub metrics: StepMetrics,
    pub rank: usize,
    pub world: usize,
    pub owned_params: usize,
    /// Bytes de `m` + `v` en este rank (frente a `8 × total` sin sharding).
    pub optimizer_state_bytes: usize,
    pub compute_nanos: u64,
    pub comm_nanos: u64,
    pub comm_bytes: u64,
}

/// Un paso data parallel con el estado de Adam repartido.
#[allow(clippy::too_many_arguments)]
pub fn train_step_sharded<T: Transport>(
    comm: &mut Communicator<T>,
    layout: ShardLayout,
    gpt: &mut Gpt,
    optimizer: &mut Adam,
    train_tokens: &[usize],
    cfg: TrainConfig,
    global_step: u64,
    grads: &mut [f32],
    workspace: &mut TrainWorkspace,
) -> Result<ShardedStep, DataParallelError> {
    cfg.validate()?;
    let effective_batch_size = cfg.effective_batch_size()?;
    let (rank, world) = (comm.rank(), comm.world());
    if !workspace.matches(gpt, grads.len()) || layout.total != grads.len() || layout.world != world {
        return Err(DataParallelError::Training("shard layout or workspace does not match the model"));
    }
    let (a, b) = layout.range(rank);
    if optimizer.parameter_count() != b - a {
        return Err(DataParallelError::Training("shard optimizer does not match the owned range"));
    }
    let micro = rank_microbatches(cfg.gradient_accumulation_steps, rank, world)?;
    let before = comm.stats();

    agree(comm, "global_step", global_step)?;
    agree(comm, "train config", config_fingerprint(cfg, grads.len(), world))?;
    let (loss_sum, compute_nanos) = local_gradients(gpt, train_tokens, cfg, global_step, micro, grads, workspace)?;

    // Sin paso de optimizador si falla cualquier collective antes de Adam.
    let mut shard = comm.reduce_scatter(&pad(grads, layout.padded()), ReduceOp::Sum)?;
    shard.truncate(b - a);
    let mut loss = [loss_sum];
    comm.all_reduce(&mut loss, ReduceOp::Sum)?;

    // Igual que training::prepare_grads, sobre el trozo.
    let inv_accum = 1.0 / cfg.gradient_accumulation_steps as f32;
    for g in shard.iter_mut() {
        *g *= inv_accum;
    }
    let loss = loss[0] * inv_accum;
    let norm_before = chained_l2_norm(comm, &shard)?;
    if !loss.is_finite() || !norm_before.is_finite() {
        return Err(DataParallelError::Training("non-finite training state"));
    }
    let scale = if norm_before > cfg.grad_clip_norm { cfg.grad_clip_norm / norm_before } else { 1.0 };
    let clip_applied = scale < 1.0;
    if clip_applied {
        for g in shard.iter_mut() {
            *g *= scale;
        }
    }
    let norm_after = if clip_applied { chained_l2_norm(comm, &shard)? } else { norm_before };
    if !norm_after.is_finite() {
        return Err(DataParallelError::Training("non-finite clipped gradients"));
    }

    let mut owned = workspace.params_mut()[a..b].to_vec();
    optimizer.update(&mut owned, &shard)?;
    let local_finite = owned.iter().all(|x| x.is_finite());
    let gathered = comm.all_gather(&pad(&owned, layout.chunk))?;
    if !local_finite || gathered.iter().any(|x| !x.is_finite()) {
        return Err(DataParallelError::Training("optimizer produced non-finite parameters"));
    }
    let params = workspace.params_mut();
    params.copy_from_slice(&gathered[..layout.total]);
    gpt.write_params(params);
    verify_replicas(comm, gpt, global_step)?;

    let after = comm.stats();
    let tokens = effective_batch_size.checked_mul(gpt.cfg.block).ok_or("processed token count overflow")?;
    Ok(ShardedStep {
        metrics: StepMetrics {
            global_step,
            loss,
            grad_norm_before_clip: norm_before,
            grad_norm_after_clip: norm_after,
            grad_scale: scale,
            clip_applied,
            tokens,
            microbatches: cfg.gradient_accumulation_steps,
            effective_batch_size,
        },
        rank,
        world,
        owned_params: b - a,
        optimizer_state_bytes: optimizer.state_vector_bytes(),
        compute_nanos,
        comm_nanos: after.op_nanos - before.op_nanos,
        comm_bytes: (after.bytes_sent + after.bytes_received) - (before.bytes_sent + before.bytes_received),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collectives::{run_mock, Fault};
    use crate::data_parallel::train_step_data_parallel;
    use crate::model::Config;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::time::Duration;

    const T: Duration = Duration::from_secs(20);

    fn model() -> Gpt {
        let cfg = Config { vocab: 9, n_embd: 16, n_head: 2, n_layer: 2, block: 8, n_ff: 32 };
        Gpt::new(cfg, &mut StdRng::seed_from_u64(70))
    }

    fn tokens() -> Vec<usize> {
        (0..240).map(|i| (i * 5 + i / 7) % 9).collect()
    }

    fn cfg(batch: usize, accum: usize, clip: f32) -> TrainConfig {
        TrainConfig { seed: 700, batch_size: batch, gradient_accumulation_steps: accum, grad_clip_norm: clip }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    type RunOut = (Vec<f32>, Vec<StepMetrics>, AdamState);

    fn run_dp(world: usize, c: TrainConfig, steps: u64) -> Vec<RunOut> {
        let toks = tokens();
        run_mock(world, T, &[], |comm| {
            let mut gpt = model();
            let n = gpt.collect_params().len();
            let mut adam = Adam::new(n, 3e-3);
            let mut grads = vec![0.0; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            let metrics = (0..steps)
                .map(|s| train_step_data_parallel(comm, &mut gpt, &mut adam, &toks, c, s, &mut grads, &mut ws).unwrap().metrics)
                .collect();
            (gpt.collect_params(), metrics, adam.state())
        })
        .unwrap()
    }

    fn run_sharded(world: usize, c: TrainConfig, steps: u64, faults: &[Fault]) -> Vec<Result<RunOut, DataParallelError>> {
        let toks = tokens();
        run_mock(world, T, faults, |comm| {
            let mut gpt = model();
            let n = gpt.collect_params().len();
            let layout = ShardLayout::new(n, world).unwrap();
            let mut adam = shard_adam(layout, comm.rank(), 3e-3);
            let mut grads = vec![0.0; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            let mut metrics = Vec::new();
            for s in 0..steps {
                let step = train_step_sharded(comm, layout, &mut gpt, &mut adam, &toks, c, s, &mut grads, &mut ws)?;
                assert_eq!(step.optimizer_state_bytes, 8 * layout.owned(comm.rank()));
                metrics.push(step.metrics);
            }
            let full = gather_adam_state(comm, layout, &adam)?;
            Ok((gpt.collect_params(), metrics, full))
        })
        .unwrap()
    }

    #[test]
    fn layout_gives_every_index_exactly_one_owner() {
        for total in [1, 2, 7, 64, 1001] {
            for world in 1..=6 {
                let l = ShardLayout::new(total, world).unwrap();
                let mut owners = vec![0usize; total];
                for rank in 0..world {
                    let (a, b) = l.range(rank);
                    assert!(a <= b && b <= total);
                    for (i, o) in owners.iter_mut().enumerate().take(b).skip(a) {
                        *o += 1;
                        assert_eq!(l.owner(i), Some(rank));
                    }
                }
                assert!(owners.iter().all(|&c| c == 1), "total={total} world={world}");
                assert!(l.padded() >= total && l.padded() - total < world);
                assert_eq!((0..world).map(|r| l.owned(r)).sum::<usize>(), total);
            }
        }
        assert!(ShardLayout::new(0, 2).is_err());
        assert!(ShardLayout::new(3, 0).is_err());
    }

    #[test]
    fn sharded_is_bitwise_identical_to_unsharded_data_parallel() {
        // Con y sin clipping, 1 y 2 microbatches por rank, world que no
        // divide al número de parámetros.
        for &(world, accum, clip) in &[(2, 2, 1.0), (2, 4, 0.05), (3, 3, 0.05), (4, 4, 1e6)] {
            let c = cfg(2, accum, clip);
            let reference = run_dp(world, c, 4);
            let sharded = run_sharded(world, c, 4, &[]);
            let clipped = reference[0].1.iter().any(|m| m.clip_applied);
            if clip < 0.1 {
                assert!(clipped, "clipping path exercised");
            }
            if clip > 1e5 {
                assert!(!clipped, "no-clipping path exercised");
            }
            for (rank, got) in sharded.into_iter().enumerate() {
                let (params, metrics, full) = got.unwrap();
                let (want_params, want_metrics, want_state) = &reference[rank];
                let tag = format!("world={world} accum={accum} clip={clip} rank={rank}");
                assert_eq!(bits(&params), bits(want_params), "{tag}");
                assert_eq!(&metrics, want_metrics, "{tag}");
                assert_eq!(bits(&full.m), bits(&want_state.m), "{tag} m");
                assert_eq!(bits(&full.v), bits(&want_state.v), "{tag} v");
                assert_eq!(full.global_step, want_state.global_step);
            }
        }
    }

    #[test]
    fn shard_state_round_trips_and_rejects_another_layout() {
        let full = AdamState {
            version: crate::optim::OPTIMIZER_STATE_SCHEMA_VERSION,
            config: crate::optim::AdamConfig::default(),
            learning_rate: 1e-3,
            global_step: 7,
            m: (0..10).map(|i| i as f32 * 0.5).collect(),
            v: (0..10).map(|i| i as f32 * 0.25).collect(),
        };
        let two = ShardLayout::new(10, 3).unwrap();
        let mut rebuilt_m = Vec::new();
        for rank in 0..3 {
            let shard = ShardedAdamState::from_full(&full, two, rank).unwrap();
            assert_eq!(shard.state.m.len(), two.owned(rank));
            let adam = shard.clone().into_adam(two, rank).unwrap();
            rebuilt_m.extend_from_slice(adam.export().2);
            let other = ShardLayout::new(10, 2).unwrap();
            assert!(matches!(shard.clone().into_adam(other, rank.min(1)), Err(DataParallelError::Disagreement { .. })));
            if rank > 0 {
                assert!(shard.into_adam(two, 0).is_err(), "wrong rank");
            }
        }
        assert_eq!(rebuilt_m, full.m);
    }

    #[test]
    fn failed_reduce_scatter_leaves_everything_untouched() {
        // seq 0, 1: acuerdo; seq 2: reduce_scatter.
        let toks = tokens();
        let out = run_mock(2, T, &[Fault::Fail { rank: 0, seq: 2 }], |comm| {
            let mut gpt = model();
            let before = gpt.collect_params();
            let n = before.len();
            let layout = ShardLayout::new(n, 2).unwrap();
            let mut adam = shard_adam(layout, comm.rank(), 3e-3);
            let mut grads = vec![0.0; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            let r = train_step_sharded(comm, layout, &mut gpt, &mut adam, &toks, cfg(2, 2, 1.0), 0, &mut grads, &mut ws);
            (r.is_err(), gpt.collect_params() == before, adam.global_step())
        })
        .unwrap();
        for (failed, unchanged, t) in out {
            assert!(failed && unchanged);
            assert_eq!(t, 0);
        }
    }

    #[test]
    fn mismatched_shard_optimizer_is_rejected() {
        let toks = tokens();
        let out = run_mock(2, T, &[], |comm| {
            let mut gpt = model();
            let n = gpt.collect_params().len();
            let layout = ShardLayout::new(n, 2).unwrap();
            let mut adam = Adam::new(n, 3e-3); // estado completo, no el trozo
            let mut grads = vec![0.0; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            train_step_sharded(comm, layout, &mut gpt, &mut adam, &toks, cfg(2, 2, 1.0), 0, &mut grads, &mut ws).err()
        })
        .unwrap();
        assert!(out.iter().all(|e| matches!(e, Some(DataParallelError::Training(_)))));
    }

    #[test]
    fn chained_norm_matches_the_serial_norm_bitwise() {
        let values: Vec<f32> = (0..1001).map(|i| ((i * 37 % 101) as f32 - 50.0) * 1.37e-3).collect();
        let want = crate::training::global_l2_norm(&values);
        for world in 1..=5 {
            let l = ShardLayout::new(values.len(), world).unwrap();
            let got = run_mock(world, T, &[], |comm| {
                let (a, b) = l.range(comm.rank());
                chained_l2_norm(comm, &values[a..b]).unwrap()
            })
            .unwrap();
            assert!(got.iter().all(|g| g.to_bits() == want.to_bits()), "world={world}");
        }
    }
}
