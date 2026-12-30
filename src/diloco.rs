//! D2: entrenamiento con poca comunicación, estilo DiLoCo (Douillard et al.,
//! 2023), sobre los collectives (`docs/diloco.md`).
//!
//! Cada rank entrena por su cuenta `inner_steps` pasos con su optimizador
//! interno (Adam, en CPU o residente en GPU) y su propio flujo de datos. Al
//! final de cada ronda:
//!
//! 1. Cada rank aporta su avance `Δᵣ = global − localᵣ` y se hace la media
//!    con `all_reduce(Sum)` en orden de rank, dividida por el número de ranks.
//! 2. El optimizador externo (SGD con momento de Nesterov) aplica la media a
//!    los parámetros globales: `m = μ·m + Δ` y `global −= lr·(Δ + μ·m)`.
//! 3. Todos los ranks parten de los mismos parámetros globales en la ronda
//!    siguiente ([`crate::training::TrainWorkspace::replace_params`], que
//!    también los sube a la GPU residente); sus Adam internos siguen siendo
//!    locales.
//!
//! La comunicación es un `all_reduce` de los parámetros por ronda, en vez de
//! uno de los gradientes por paso: con 500 pasos por ronda, unas 500 veces
//! menos. Como la reducción va en orden de rank y el paso externo es el mismo
//! cálculo en todos, los parámetros globales salen idénticos bit a bit en
//! todos los ranks; se comprueba con su huella después de cada ronda.
//!
//! Con un solo rank, `lr = 1` y `μ = 0`, una ronda deja exactamente los
//! parámetros locales (`global − (global − local)` redondeado en f32 puede
//! diferir en un ulp, así que el paso externo copia `local` en ese caso).

use crate::collectives::{Communicator, ReduceOp, Transport};
use crate::data_parallel::{gather_u64, params_fingerprint, DataParallelError};
use crate::experiment::Token;
use crate::model::Gpt;
use crate::optim::{Adam, Optimizer};
use crate::training::{train_step_reuse, TrainConfig, TrainWorkspace};

pub const DILOCO_SCHEMA_VERSION: u32 = 1;

/// Optimizador externo y longitud de las rondas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DilocoConfig {
    /// Pasos internos por ronda (H en el artículo; 500 en sus experimentos).
    pub inner_steps: u64,
    /// Tasa del optimizador externo (0,7 en el artículo).
    pub outer_lr: f32,
    /// Momento de Nesterov (0,9 en el artículo).
    pub outer_momentum: f32,
}

impl Default for DilocoConfig {
    fn default() -> Self {
        Self {
            inner_steps: 500,
            outer_lr: 0.7,
            outer_momentum: 0.9,
        }
    }
}

impl DilocoConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.inner_steps == 0 {
            return Err("diloco: inner_steps tiene que ser positivo".into());
        }
        if !(self.outer_lr.is_finite() && self.outer_lr > 0.0) {
            return Err("diloco: outer_lr tiene que ser positivo".into());
        }
        if !(self.outer_momentum.is_finite() && (0.0..1.0).contains(&self.outer_momentum)) {
            return Err("diloco: outer_momentum tiene que estar en [0, 1)".into());
        }
        Ok(())
    }

    /// Huella de la configuración, para que todos los ranks la acuerden.
    pub fn fingerprint(&self) -> u64 {
        let mut h = DILOCO_SCHEMA_VERSION as u64;
        for v in [
            self.inner_steps,
            self.outer_lr.to_bits() as u64,
            self.outer_momentum.to_bits() as u64,
        ] {
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ v;
        }
        h
    }
}

/// Estado del optimizador externo: los parámetros globales y su momento.
#[derive(Clone, Debug, PartialEq)]
pub struct Outer {
    pub global: Vec<f32>,
    pub momentum: Vec<f32>,
    /// Rondas completadas.
    pub rounds: u64,
}

/// Lo que mide una ronda.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundStats {
    pub round: u64,
    /// Norma L2 de la media de los avances (`Δ`).
    pub delta_norm: f32,
    pub comm_nanos: u64,
    pub comm_bytes: u64,
    pub params_fingerprint: u64,
}

impl Outer {
    pub fn new(params: Vec<f32>) -> Self {
        let n = params.len();
        Self {
            global: params,
            momentum: vec![0.0; n],
            rounds: 0,
        }
    }

    /// Cierra una ronda: `local` son los parámetros de este rank tras sus
    /// pasos internos. Deja en `self.global` los parámetros globales nuevos,
    /// idénticos en todos los ranks (o un error, sin cambiar nada).
    pub fn sync<T: Transport>(
        &mut self,
        comm: &mut Communicator<T>,
        local: &[f32],
        cfg: &DilocoConfig,
    ) -> Result<RoundStats, DataParallelError> {
        if local.len() != self.global.len() {
            return Err(DataParallelError::Training(
                "diloco: parámetros locales de otra longitud",
            ));
        }
        if local.iter().any(|x| !x.is_finite()) {
            return Err(DataParallelError::Training(
                "diloco: parámetros locales no finitos",
            ));
        }
        let before = comm.stats();
        // Rounds and configuration must agree before anything is mixed.
        let rounds = gather_u64(comm, self.rounds)?;
        if rounds.iter().any(|&r| r != self.rounds) {
            return Err(DataParallelError::Disagreement {
                what: "diloco round",
                values: rounds,
            });
        }
        let configs = gather_u64(comm, cfg.fingerprint())?;
        if configs.iter().any(|&c| c != configs[0]) {
            return Err(DataParallelError::Disagreement {
                what: "diloco config",
                values: configs,
            });
        }
        let world = comm.world() as f32;
        let mut delta: Vec<f32> = self.global.iter().zip(local).map(|(g, l)| g - l).collect();
        comm.all_reduce(&mut delta, ReduceOp::Sum)?;
        let inv = 1.0 / world;
        for d in &mut delta {
            *d *= inv;
        }
        let exact_copy = comm.world() == 1 && cfg.outer_lr == 1.0 && cfg.outer_momentum == 0.0;
        let mut sq = 0.0f64;
        for i in 0..self.global.len() {
            let d = delta[i];
            sq += (d as f64) * (d as f64);
            let m = cfg.outer_momentum * self.momentum[i] + d;
            self.momentum[i] = m;
            self.global[i] -= cfg.outer_lr * (d + cfg.outer_momentum * m);
        }
        if exact_copy {
            self.global.copy_from_slice(local);
        }
        if self.global.iter().any(|x| !x.is_finite()) {
            return Err(DataParallelError::Training(
                "diloco: el paso externo dio parámetros no finitos",
            ));
        }
        let fp = params_fingerprint(&self.global);
        let all = gather_u64(comm, fp)?;
        if all.iter().any(|&f| f != fp) {
            return Err(DataParallelError::ReplicaDivergence {
                step: self.rounds,
                fingerprints: all,
            });
        }
        self.rounds += 1;
        let after = comm.stats();
        Ok(RoundStats {
            round: self.rounds - 1,
            delta_norm: sq.sqrt() as f32,
            comm_nanos: after.op_nanos - before.op_nanos,
            comm_bytes: (after.bytes_sent + after.bytes_received)
                - (before.bytes_sent + before.bytes_received),
            params_fingerprint: fp,
        })
    }
}

/// Semilla del flujo de datos de un rank: cada uno ve ventanas distintas.
pub fn rank_seed(seed: u64, rank: usize) -> u64 {
    if rank == 0 {
        seed
    } else {
        seed ^ (rank as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
}

/// Cómo da un rank sus pasos internos.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inner {
    /// CPU (o backward en GPU con Adam en la CPU): [`train_step_reuse`].
    Host,
    /// Parámetros y Adam residentes en la GPU (necesita `--features gpu`).
    Resident,
}

/// Una ronda completada, para el registro del llamador.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoundReport {
    pub stats: RoundStats,
    /// Pasos internos de esta ronda (el último puede ser más corto).
    pub inner_steps: u64,
    /// Pérdida media de los pasos internos de este rank.
    pub mean_loss: f32,
    /// Pasos internos dados hasta ahora por este rank.
    pub steps_done: u64,
    pub compute_nanos: u64,
}

/// Entrena `total_steps` pasos internos por rank en rondas de
/// `dcfg.inner_steps`, con el paso externo de DiLoCo al final de cada una.
/// Cada rank lee sus propias ventanas (`rank_seed`); el contador de pasos
/// de Adam sigue entre rondas y sus momentos se quedan locales. Antes de
/// empezar todos los ranks comprueban que parten de los mismos parámetros.
/// Al volver, `gpt` y `ws` tienen los parámetros globales finales.
#[allow(clippy::too_many_arguments)]
pub fn train<T: Transport, K: Token>(
    comm: &mut Communicator<T>,
    gpt: &mut Gpt,
    adam: &mut Adam,
    ws: &mut TrainWorkspace,
    tokens: &[K],
    base: TrainConfig,
    dcfg: &DilocoConfig,
    total_steps: u64,
    inner: Inner,
    mut on_round: impl FnMut(&RoundReport),
) -> Result<Outer, String> {
    dcfg.validate()?;
    let n = gpt.collect_params().len();
    let start = gpt.collect_params();
    let fp = params_fingerprint(&start);
    let all = gather_u64(comm, fp).map_err(|e| e.to_string())?;
    if all.iter().any(|&f| f != fp) {
        return Err(format!(
            "diloco: los ranks no parten de los mismos parámetros: {all:016x?}"
        ));
    }
    let cfg = TrainConfig {
        seed: rank_seed(base.seed, comm.rank()),
        ..base
    };
    let mut outer = Outer::new(start);
    let mut grads = vec![0.0f32; if inner == Inner::Host { n } else { 0 }];
    let mut done = 0u64;
    while done < total_steps {
        let h = dcfg.inner_steps.min(total_steps - done);
        let t = std::time::Instant::now();
        let mut loss = 0.0f64;
        for _ in 0..h {
            let step = adam.global_step();
            let m = match inner {
                Inner::Host => train_step_reuse(gpt, adam, tokens, cfg, step, &mut grads, ws),
                Inner::Resident => resident_step(gpt, adam, tokens, cfg, step, ws),
            }
            .map_err(|e| format!("diloco: paso interno {step}: {e}"))?;
            loss += m.loss as f64;
        }
        if inner == Inner::Resident {
            resident_params(ws, gpt)?;
        }
        let compute_nanos = t.elapsed().as_nanos() as u64;
        let local = ws.params().to_vec();
        let stats = outer.sync(comm, &local, dcfg).map_err(|e| e.to_string())?;
        ws.replace_params(gpt, &outer.global)
            .map_err(|e| format!("diloco: {e}"))?;
        done += h;
        on_round(&RoundReport {
            stats,
            inner_steps: h,
            mean_loss: (loss / h as f64) as f32,
            steps_done: done,
            compute_nanos,
        });
    }
    Ok(outer)
}

#[cfg(feature = "gpu")]
fn resident_step<K: Token>(
    gpt: &mut Gpt,
    adam: &mut Adam,
    tokens: &[K],
    cfg: TrainConfig,
    step: u64,
    ws: &mut TrainWorkspace,
) -> Result<crate::training::StepMetrics, &'static str> {
    crate::training::train_step_gpu_resident(gpt, adam, tokens, cfg, step, ws)
}

#[cfg(not(feature = "gpu"))]
fn resident_step<K: Token>(
    _: &mut Gpt,
    _: &mut Adam,
    _: &[K],
    _: TrainConfig,
    _: u64,
    _: &mut TrainWorkspace,
) -> Result<crate::training::StepMetrics, &'static str> {
    Err("resident gpu training needs --features gpu")
}

#[cfg(feature = "gpu")]
fn resident_params(ws: &mut TrainWorkspace, gpt: &mut Gpt) -> Result<(), String> {
    ws.sync_gpu_resident_params(gpt)
        .map_err(|e| format!("diloco: {e}"))
}

#[cfg(not(feature = "gpu"))]
fn resident_params(_: &mut TrainWorkspace, _: &mut Gpt) -> Result<(), String> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collectives::run_mock;
    use crate::model::{Config, Gpt};
    use crate::optim::Adam;
    use crate::training::{train_step_reuse, TrainConfig, TrainWorkspace};
    use rand::{rngs::StdRng, SeedableRng};
    use std::time::Duration;

    const T: Duration = Duration::from_secs(20);

    #[test]
    fn one_rank_with_plain_outer_step_keeps_the_local_parameters() {
        let cfg = DilocoConfig {
            inner_steps: 1,
            outer_lr: 1.0,
            outer_momentum: 0.0,
        };
        let r = run_mock(1, T, &[], |comm| {
            let mut outer = Outer::new(vec![1.0, -2.0, 0.3]);
            outer.sync(comm, &[0.9, -2.5, 0.31], &cfg).unwrap();
            outer.global
        })
        .unwrap();
        assert_eq!(r[0], vec![0.9, -2.5, 0.31]);
    }

    #[test]
    fn the_outer_step_is_nesterov_on_the_mean_delta_and_identical_everywhere() {
        let cfg = DilocoConfig {
            inner_steps: 1,
            outer_lr: 0.7,
            outer_momentum: 0.9,
        };
        let start = vec![1.0f32, 2.0, -1.0, 0.5];
        let locals: Vec<Vec<f32>> = vec![
            vec![0.9, 2.1, -1.2, 0.5],
            vec![0.8, 1.9, -0.9, 0.4],
            vec![1.1, 2.0, -1.0, 0.7],
        ];
        let second: Vec<Vec<f32>> = vec![
            vec![0.5, 1.5, -1.0, 0.0],
            vec![0.6, 1.7, -0.8, 0.1],
            vec![0.7, 1.6, -1.1, 0.2],
        ];
        let got = run_mock(3, T, &[], |comm| {
            let r = comm.rank();
            let mut outer = Outer::new(start.clone());
            outer.sync(comm, &locals[r], &cfg).unwrap();
            let first = outer.global.clone();
            outer.sync(comm, &second[r], &cfg).unwrap();
            (first, outer.global, outer.rounds)
        })
        .unwrap();
        // Reference: the same f32 operations, by hand.
        let mut global = start.clone();
        let mut m = vec![0.0f32; 4];
        for round in [&locals, &second] {
            let mut delta = vec![0.0f32; 4];
            for local in round.iter() {
                for i in 0..4 {
                    delta[i] += global[i] - local[i];
                }
            }
            for i in 0..4 {
                let d = delta[i] * (1.0 / 3.0);
                m[i] = 0.9 * m[i] + d;
                global[i] -= 0.7 * (d + 0.9 * m[i]);
            }
        }
        for (first, g, rounds) in &got {
            assert_eq!(*rounds, 2);
            assert_eq!(first, &got[0].0);
            assert!(
                g.iter()
                    .zip(&global)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{g:?} vs {global:?}"
            );
        }
    }

    #[test]
    fn ranks_in_different_rounds_or_configs_are_refused_without_changes() {
        let cfg = DilocoConfig {
            inner_steps: 3,
            outer_lr: 0.7,
            outer_momentum: 0.9,
        };
        let r = run_mock(2, T, &[], |comm| {
            let mut outer = Outer::new(vec![1.0, 2.0]);
            if comm.rank() == 1 {
                outer.rounds = 5;
            }
            let e = outer.sync(comm, &[0.0, 0.0], &cfg).unwrap_err();
            (e, outer.global)
        })
        .unwrap();
        for (e, g) in r {
            assert!(
                matches!(
                    e,
                    DataParallelError::Disagreement {
                        what: "diloco round",
                        ..
                    }
                ),
                "{e}"
            );
            assert_eq!(g, vec![1.0, 2.0]);
        }
        let r = run_mock(2, T, &[], |comm| {
            let mut c = cfg;
            if comm.rank() == 1 {
                c.inner_steps = 4;
            }
            Outer::new(vec![1.0]).sync(comm, &[0.5], &c).unwrap_err()
        })
        .unwrap();
        assert!(r.iter().all(|e| matches!(
            e,
            DataParallelError::Disagreement {
                what: "diloco config",
                ..
            }
        )));
    }

    /// A toy model trained by two ranks with DiLoCo: the loss goes down, the
    /// replicas stay identical and each round communicates a few parameter
    /// vectors, not one per inner step.
    #[test]
    fn diloco_trains_a_small_model_with_identical_replicas() {
        let model = Gpt::new(
            Config {
                vocab: 9,
                n_embd: 16,
                n_head: 2,
                n_layer: 2,
                block: 8,
                n_ff: 32,
            },
            &mut StdRng::seed_from_u64(3),
        );
        let tokens: Vec<usize> = (0..600).map(|i| (i * 5 + i / 7) % 9).collect();
        let dcfg = DilocoConfig {
            inner_steps: 10,
            outer_lr: 0.7,
            outer_momentum: 0.9,
        };
        let n = model.collect_params().len();
        let res = run_mock(2, T, &[], |comm| {
            let rank = comm.rank();
            let train = TrainConfig {
                seed: rank_seed(11, rank),
                batch_size: 4,
                gradient_accumulation_steps: 1,
                grad_clip_norm: 1.0,
            };
            let mut gpt = model.clone();
            let mut adam = Adam::new(n, 3e-3);
            let mut grads = vec![0.0f32; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            let mut outer = Outer::new(gpt.collect_params());
            let mut losses = Vec::new();
            let mut bytes = 0;
            for round in 0..6u64 {
                let mut last = 0.0;
                for s in 0..dcfg.inner_steps {
                    last = train_step_reuse(
                        &mut gpt,
                        &mut adam,
                        &tokens,
                        train,
                        round * dcfg.inner_steps + s,
                        &mut grads,
                        &mut ws,
                    )
                    .unwrap()
                    .loss;
                }
                losses.push(last);
                let stats = outer.sync(comm, &gpt.collect_params(), &dcfg).unwrap();
                bytes = stats.comm_bytes;
                ws.replace_params(&mut gpt, &outer.global).unwrap();
                // The next inner step starts from the global parameters.
                assert!(ws
                    .params()
                    .iter()
                    .zip(&outer.global)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(gpt
                    .collect_params()
                    .iter()
                    .zip(&outer.global)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            (outer.global, losses, bytes)
        })
        .unwrap();
        assert!(
            res[0]
                .0
                .iter()
                .zip(&res[1].0)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "réplicas idénticas"
        );
        assert!(
            res[0].1.last().unwrap() < &res[0].1[0],
            "la pérdida baja: {:?}",
            res[0].1
        );
        // About two parameter vectors each way per round, plus small agreements.
        assert!(
            res[0].2 < (8 * n as u64 + 4096) * 2,
            "bytes por ronda: {}",
            res[0].2
        );
    }
    /// The driver gives the same parameters as the hand-written loop above
    /// would, and both ranks end identical.
    #[test]
    fn the_driver_trains_with_identical_replicas_and_reports_each_round() {
        let model = Gpt::new(
            Config {
                vocab: 9,
                n_embd: 16,
                n_head: 2,
                n_layer: 2,
                block: 8,
                n_ff: 32,
            },
            &mut StdRng::seed_from_u64(3),
        );
        let tokens: Vec<usize> = (0..600).map(|i| (i * 5 + i / 7) % 9).collect();
        let dcfg = DilocoConfig {
            inner_steps: 10,
            outer_lr: 0.7,
            outer_momentum: 0.9,
        };
        let n = model.collect_params().len();
        let base = TrainConfig {
            seed: 11,
            batch_size: 4,
            gradient_accumulation_steps: 1,
            grad_clip_norm: 1.0,
        };
        let res = run_mock(2, T, &[], |comm| {
            let mut gpt = model.clone();
            let mut adam = Adam::new(n, 3e-3);
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            let mut reports = Vec::new();
            let outer = train(
                comm,
                &mut gpt,
                &mut adam,
                &mut ws,
                &tokens,
                base,
                &dcfg,
                55,
                Inner::Host,
                |r| reports.push(*r),
            )
            .unwrap();
            assert!(gpt
                .collect_params()
                .iter()
                .zip(&outer.global)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            (outer.global, reports)
        })
        .unwrap();
        assert!(res[0]
            .0
            .iter()
            .zip(&res[1].0)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let r = &res[0].1;
        assert_eq!(r.len(), 6);
        assert_eq!(r.last().unwrap().inner_steps, 5);
        assert_eq!(r.last().unwrap().steps_done, 55);
        assert!(r.last().unwrap().mean_loss < r[0].mean_loss, "{r:?}");
    }

    #[test]
    fn the_driver_refuses_ranks_that_start_from_different_parameters() {
        let model = Gpt::new(
            Config {
                vocab: 9,
                n_embd: 8,
                n_head: 2,
                n_layer: 1,
                block: 8,
                n_ff: 16,
            },
            &mut StdRng::seed_from_u64(3),
        );
        let tokens: Vec<usize> = (0..200).map(|i| i % 9).collect();
        let n = model.collect_params().len();
        let res = run_mock(2, T, &[], |comm| {
            let mut gpt = model.clone();
            if comm.rank() == 1 {
                let mut p = gpt.collect_params();
                p[0] += 1.0;
                gpt.write_params(&p);
            }
            let mut adam = Adam::new(n, 3e-3);
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            train(
                comm,
                &mut gpt,
                &mut adam,
                &mut ws,
                &tokens,
                TrainConfig::default(),
                &DilocoConfig::default(),
                3,
                Inner::Host,
                |_| {},
            )
            .unwrap_err()
        })
        .unwrap();
        assert!(
            res.iter().all(|e| e.contains("mismos parámetros")),
            "{res:?}"
        );
    }
}
