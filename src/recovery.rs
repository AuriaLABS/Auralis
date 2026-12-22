//! #72 recuperación ante fallo de rank sobre #69/#70/#71.
//!
//! Contrato (`docs/recovery.md`, `RECOVERY_SCHEMA_VERSION = 1`):
//!
//! - El entrenamiento corre por intentos. Cada intento parte del último
//!   checkpoint **completo y verificado** bajo `root` (o de los pesos
//!   iniciales si no hay ninguno) y guarda uno cada `checkpoint_every` pasos
//!   en `root/step-NNNNNNNN`.
//! - Si cualquier rank falla, el intento entero se descarta: el estado en
//!   memoria de todos los ranks se tira y nunca se publica nada parcial.
//!   Cada fallo queda como `Incident` (intento, rank, paso, tipo, causa).
//! - Fallos recuperables (rank caído, timeout, desconexión, fallo inyectado,
//!   rank que no pudo escribir su shard): rollback al último checkpoint
//!   completo y nuevo intento, hasta `max_attempts`.
//! - Fallos no recuperables (desacuerdo de configuración o de paso, réplicas
//!   divergentes, valores no finitos, mismatch de collectives, checkpoint
//!   corrupto al cargar): se aborta sin reintentar, porque repetir daría lo
//!   mismo.
//! - Checkpoints incompletos o corruptos se saltan al buscar el último
//!   válido, y quedan registrados.
//!
//! Con el mismo plan, un entrenamiento recuperado termina **bit a bit igual**
//! que uno sin fallos: cada paso es determinista dado parámetros, Adam y
//! `next_step`, que es lo que guarda el checkpoint.

use crate::collectives::{run_mock, CollectiveError};
use crate::data_parallel::DataParallelError;
use crate::dist_checkpoint::{load_rank, save, verify, CheckpointMeta, DistCheckpointError};
use crate::model::Gpt;
use crate::optim::AdamState;
use crate::sharding::{gather_adam_state, shard_adam, train_step_sharded, ShardLayout};
use crate::tokenizer::AnyTok;
use crate::training::{TrainConfig, TrainWorkspace};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const RECOVERY_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecoveryPlan {
    pub world: usize,
    pub total_steps: u64,
    pub checkpoint_every: u64,
    pub max_attempts: usize,
    pub timeout: Duration,
    pub learning_rate: f32,
}

/// Dónde muere un rank en una inyección de fallo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KillPoint {
    /// Antes de empezar el paso `step`.
    BeforeStep,
    /// Al guardar el checkpoint que sigue al paso `step`, antes de escribir
    /// su shard.
    DuringSave,
}

/// El rank `rank` deja de participar en el intento `attempt` (desde 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Kill {
    pub attempt: usize,
    pub rank: usize,
    pub step: u64,
    pub point: KillPoint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IncidentKind {
    Killed,
    Collective,
    Checkpoint,
    Training,
}

impl IncidentKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Killed => "killed",
            Self::Collective => "collective",
            Self::Checkpoint => "checkpoint",
            Self::Training => "training",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Incident {
    pub attempt: usize,
    pub rank: usize,
    /// Paso en curso cuando falló, si había empezado alguno.
    pub step: Option<u64>,
    pub kind: IncidentKind,
    pub cause: String,
    pub recoverable: bool,
}

impl Incident {
    pub fn line(&self) -> String {
        format!(
            "incident | attempt={} rank={} step={} kind={} recoverable={} cause={}",
            self.attempt,
            self.rank,
            self.step.map(|s| s.to_string()).unwrap_or_else(|| "-".into()),
            self.kind.as_str(),
            self.recoverable,
            self.cause.replace('\n', " "),
        )
    }
}

/// Fallo de un rank en un intento.
#[derive(Clone, Debug, PartialEq)]
struct RankFailure {
    step: Option<u64>,
    kind: IncidentKind,
    cause: String,
    recoverable: bool,
}

fn collective_recoverable(e: &CollectiveError) -> bool {
    matches!(
        e,
        CollectiveError::Timeout { .. }
            | CollectiveError::Disconnected { .. }
            | CollectiveError::Remote { .. }
            | CollectiveError::Injected { .. }
            | CollectiveError::Poisoned
    )
}

fn from_dp(step: Option<u64>, e: DataParallelError) -> RankFailure {
    let cause = e.to_string();
    match e {
        DataParallelError::Collective(c) => {
            RankFailure { step, kind: IncidentKind::Collective, recoverable: collective_recoverable(&c), cause }
        }
        _ => RankFailure { step, kind: IncidentKind::Training, recoverable: false, cause },
    }
}

fn from_ckpt(step: Option<u64>, e: DistCheckpointError) -> RankFailure {
    let cause = e.to_string();
    match e {
        DistCheckpointError::Collective(dp) => from_dp(step, dp),
        DistCheckpointError::RankFailed { .. } | DistCheckpointError::Io(_) => {
            RankFailure { step, kind: IncidentKind::Checkpoint, recoverable: true, cause }
        }
        _ => RankFailure { step, kind: IncidentKind::Checkpoint, recoverable: false, cause },
    }
}

#[derive(Debug, PartialEq)]
pub enum RecoveryError {
    InvalidPlan(&'static str),
    /// Un fallo no recuperable: no se reintenta.
    Aborted { incidents: Vec<Incident> },
    /// Se agotaron los intentos.
    Exhausted { attempts: usize, incidents: Vec<Incident> },
}

impl fmt::Display for RecoveryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPlan(e) => write!(f, "invalid recovery plan: {e}"),
            Self::Aborted { incidents } => write!(f, "aborted after a non-recoverable failure ({} incidents)", incidents.len()),
            Self::Exhausted { attempts, incidents } => {
                write!(f, "gave up after {attempts} attempts ({} incidents)", incidents.len())
            }
        }
    }
}

impl std::error::Error for RecoveryError {}

#[derive(Clone, Debug, PartialEq)]
pub struct RecoveryReport {
    pub attempts: usize,
    /// `next_step` del checkpoint del que partió cada intento (`None` = pesos
    /// iniciales).
    pub resumed_from: Vec<Option<u64>>,
    pub incidents: Vec<Incident>,
    /// Directorios descartados al buscar el último checkpoint válido.
    pub skipped_checkpoints: Vec<Skipped>,
    pub final_params: Vec<f32>,
    pub final_optimizer: AdamState,
}

/// Checkpoint descartado y por qué.
pub type Skipped = (PathBuf, String);

pub fn checkpoint_dir(root: &Path, next_step: u64) -> PathBuf {
    root.join(format!("step-{next_step:08}"))
}

/// Último checkpoint completo y verificado bajo `root`. Los que no pasan
/// `verify` (incompletos o corruptos) se devuelven en la lista de saltados.
pub fn latest_complete(root: &Path) -> (Option<(PathBuf, u64)>, Vec<Skipped>) {
    let mut candidates: Vec<(u64, PathBuf)> = fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let step = name.strip_prefix("step-")?.parse::<u64>().ok()?;
            e.path().is_dir().then_some((step, e.path()))
        })
        .collect();
    candidates.sort_by_key(|c| std::cmp::Reverse(c.0));
    let mut skipped = Vec::new();
    for (step, dir) in candidates {
        match verify(&dir) {
            Ok(v) if v.manifest.next_step == step => return (Some((dir, step)), skipped),
            Ok(_) => skipped.push((dir, "directory name does not match next_step".into())),
            Err(e) => skipped.push((dir, e.to_string())),
        }
    }
    (None, skipped)
}

/// Entrena `plan.total_steps` pasos con estado de Adam repartido,
/// recuperándose de los fallos de `kills` (y de cualquier otro fallo
/// recuperable) desde el último checkpoint completo.
#[allow(clippy::too_many_arguments)]
pub fn train_with_recovery(
    root: &Path,
    plan: RecoveryPlan,
    kills: &[Kill],
    initial: &Gpt,
    tok: &AnyTok,
    tokens: &[usize],
    cfg: TrainConfig,
    meta: &CheckpointMeta,
) -> Result<RecoveryReport, RecoveryError> {
    if plan.world == 0 || plan.total_steps == 0 || plan.checkpoint_every == 0 || plan.max_attempts == 0 {
        return Err(RecoveryError::InvalidPlan("world, steps, checkpoint_every and max_attempts must be positive"));
    }
    if plan.timeout.is_zero() {
        return Err(RecoveryError::InvalidPlan("timeout must be positive"));
    }
    let total = initial.collect_params().len();
    let layout = ShardLayout::new(total, plan.world).map_err(|_| RecoveryError::InvalidPlan("empty model"))?;
    fs::create_dir_all(root).map_err(|_| RecoveryError::InvalidPlan("cannot create checkpoint root"))?;

    let mut incidents = Vec::new();
    let mut resumed_from = Vec::new();
    let mut skipped_checkpoints = Vec::new();

    for attempt in 1..=plan.max_attempts {
        let (latest, skipped) = latest_complete(root);
        for s in skipped {
            if !skipped_checkpoints.contains(&s) {
                skipped_checkpoints.push(s);
            }
        }
        let start = latest.as_ref().map(|(_, step)| *step);
        resumed_from.push(start);
        let from_dir = latest.map(|(dir, _)| dir);

        let outcome = run_mock(plan.world, plan.timeout, &[], |comm| -> Result<(Vec<f32>, AdamState), RankFailure> {
            let rank = comm.rank();
            let (mut gpt, mut adam, first) = match &from_dir {
                Some(dir) => {
                    let r = load_rank(dir, plan.world, rank).map_err(|e| from_ckpt(None, e))?;
                    (r.model, r.optimizer, r.next_step)
                }
                None => (initial.clone(), shard_adam(layout, rank, plan.learning_rate), 0),
            };
            let killed = |step: u64, point: KillPoint| {
                kills.iter().any(|k| k.attempt == attempt && k.rank == rank && k.step == step && k.point == point)
            };
            let mut grads = vec![0.0f32; total];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            for step in first..plan.total_steps {
                if killed(step, KillPoint::BeforeStep) {
                    return Err(RankFailure {
                        step: Some(step),
                        kind: IncidentKind::Killed,
                        cause: "injected kill before the step".into(),
                        recoverable: true,
                    });
                }
                train_step_sharded(comm, layout, &mut gpt, &mut adam, tokens, cfg, step, &mut grads, &mut ws)
                    .map_err(|e| from_dp(Some(step), e))?;
                let next = step + 1;
                if next % plan.checkpoint_every == 0 || next == plan.total_steps {
                    if killed(step, KillPoint::DuringSave) {
                        return Err(RankFailure {
                            step: Some(step),
                            kind: IncidentKind::Killed,
                            cause: "injected kill while saving the checkpoint".into(),
                            recoverable: true,
                        });
                    }
                    let dir = checkpoint_dir(root, next);
                    if !dir.join(crate::dist_checkpoint::MANIFEST_FILE).exists() {
                        save(comm, &dir, layout, &gpt, tok, &adam, next, meta).map_err(|e| from_ckpt(Some(step), e))?;
                    }
                }
            }
            let full = gather_adam_state(comm, layout, &adam).map_err(|e| from_dp(None, e))?;
            Ok((gpt.collect_params(), full))
        })
        .map_err(|_| RecoveryError::InvalidPlan("invalid world for the mock transport"))?;

        let failures: Vec<(usize, RankFailure)> =
            outcome.iter().enumerate().filter_map(|(r, o)| o.as_ref().err().map(|f| (r, f.clone()))).collect();
        if failures.is_empty() {
            let (final_params, final_optimizer) = outcome.into_iter().next().and_then(Result::ok).ok_or(
                RecoveryError::InvalidPlan("rank 0 returned no state"),
            )?;
            return Ok(RecoveryReport {
                attempts: attempt,
                resumed_from,
                incidents,
                skipped_checkpoints,
                final_params,
                final_optimizer,
            });
        }
        let abort = failures.iter().any(|(_, f)| !f.recoverable);
        incidents.extend(failures.into_iter().map(|(rank, f)| Incident {
            attempt,
            rank,
            step: f.step,
            kind: f.kind,
            cause: f.cause,
            recoverable: f.recoverable,
        }));
        if abort {
            return Err(RecoveryError::Aborted { incidents });
        }
    }
    Err(RecoveryError::Exhausted { attempts: plan.max_attempts, incidents })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist_checkpoint::{shard_file, MANIFEST_FILE, MODEL_FILE};
    use crate::model::Config;
    use crate::tokenizer::CharTokenizer;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    fn tok() -> AnyTok {
        AnyTok::Char(CharTokenizer::fit("abcdefghi"))
    }

    fn model() -> Gpt {
        let cfg = Config { vocab: tok().vocab_size(), n_embd: 16, n_head: 2, n_layer: 1, block: 8, n_ff: 32 };
        Gpt::new(cfg, &mut StdRng::seed_from_u64(72))
    }

    fn tokens() -> Vec<usize> {
        (0..200).map(|i| (i * 5 + i / 7) % 9).collect()
    }

    fn cfg(world: usize) -> TrainConfig {
        TrainConfig { seed: 720, batch_size: 2, gradient_accumulation_steps: world, grad_clip_norm: 0.5 }
    }

    fn plan(world: usize, attempts: usize) -> RecoveryPlan {
        RecoveryPlan {
            world,
            total_steps: 6,
            checkpoint_every: 2,
            max_attempts: attempts,
            timeout: Duration::from_millis(1500),
            learning_rate: 3e-3,
        }
    }

    fn root(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("auralis-recovery-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn run(name: &str, world: usize, attempts: usize, kills: &[Kill]) -> (PathBuf, Result<RecoveryReport, RecoveryError>) {
        let r = root(name);
        let out = train_with_recovery(&r, plan(world, attempts), kills, &model(), &tok(), &tokens(), cfg(world), &CheckpointMeta::default());
        (r, out)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Ejecución sin fallos. `tag` da a cada test su propio directorio:
    /// los tests corren en paralelo.
    fn reference(world: usize, tag: &str) -> RecoveryReport {
        let (dir, r) = run(&format!("reference-{world}-{tag}"), world, 1, &[]);
        let _ = fs::remove_dir_all(dir);
        r.unwrap()
    }

    fn assert_same_end(got: &RecoveryReport, want: &RecoveryReport) {
        assert_eq!(bits(&got.final_params), bits(&want.final_params), "parameters");
        assert_eq!(bits(&got.final_optimizer.m), bits(&want.final_optimizer.m), "adam m");
        assert_eq!(bits(&got.final_optimizer.v), bits(&want.final_optimizer.v), "adam v");
        assert_eq!(got.final_optimizer.global_step, want.final_optimizer.global_step);
    }

    #[test]
    fn killed_rank_rolls_back_to_the_last_complete_checkpoint_and_ends_bitwise_equal() {
        let want = reference(3, "kill");
        assert_eq!(want.attempts, 1);
        assert!(want.incidents.is_empty());
        // El rank 2 muere antes del paso 3: el último checkpoint completo es
        // el de next_step = 2.
        let kill = Kill { attempt: 1, rank: 2, step: 3, point: KillPoint::BeforeStep };
        let (dir, got) = run("kill-before-step", 3, 3, &[kill]);
        let got = got.unwrap();
        assert_eq!(got.attempts, 2);
        assert_eq!(got.resumed_from, vec![None, Some(2)]);
        assert!(got.incidents.iter().all(|i| i.attempt == 1 && i.recoverable));
        let killed: Vec<_> = got.incidents.iter().filter(|i| i.kind == IncidentKind::Killed).collect();
        assert_eq!(killed.len(), 1);
        assert_eq!((killed[0].rank, killed[0].step), (2, Some(3)));
        assert!(got.incidents.iter().any(|i| i.kind == IncidentKind::Collective), "the others saw it as a collective failure");
        assert!(got.incidents[0].line().starts_with("incident | attempt=1 "));
        assert_same_end(&got, &want);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn kill_during_save_leaves_an_incomplete_checkpoint_that_is_skipped() {
        let want = reference(2, "save");
        // El rank 1 muere al guardar el checkpoint de next_step = 4.
        let kill = Kill { attempt: 1, rank: 1, step: 3, point: KillPoint::DuringSave };
        let (dir, got) = run("kill-during-save", 2, 3, &[kill]);
        let got = got.unwrap();
        assert_eq!(got.resumed_from, vec![None, Some(2)], "step-4 was not complete, so recovery starts from step-2");
        assert_same_end(&got, &want);
        // El intento 2 completó el checkpoint de step-4 en el mismo directorio.
        assert!(verify(&checkpoint_dir(&dir, 4)).is_ok());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn corrupt_latest_checkpoint_is_skipped_and_logged() {
        let want = reference(2, "corrupt");
        let (dir, first) = run("corrupt-latest", 2, 1, &[Kill { attempt: 1, rank: 0, step: 5, point: KillPoint::BeforeStep }]);
        assert!(matches!(first, Err(RecoveryError::Exhausted { attempts: 1, .. })));
        // step-4 está completo; lo corrompemos.
        let shard = checkpoint_dir(&dir, 4).join(shard_file(1, 2));
        let mut b = fs::read(&shard).unwrap();
        let n = b.len() / 2;
        b[n] ^= 1;
        fs::write(&shard, b).unwrap();
        let got = train_with_recovery(&dir, plan(2, 2), &[], &model(), &tok(), &tokens(), cfg(2), &CheckpointMeta::default()).unwrap();
        assert_eq!(got.resumed_from, vec![Some(2)]);
        assert!(got.skipped_checkpoints.iter().any(|(p, why)| p.ends_with("step-00000004") && why.contains("checksum")));
        assert_same_end(&got, &want);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn retries_are_bounded() {
        let kills: Vec<Kill> = (1..=2).map(|attempt| Kill { attempt, rank: 1, step: 1, point: KillPoint::BeforeStep }).collect();
        let (dir, got) = run("exhausted", 2, 2, &kills);
        match got {
            Err(RecoveryError::Exhausted { attempts, incidents }) => {
                assert_eq!(attempts, 2);
                assert!(incidents.iter().any(|i| i.attempt == 2));
            }
            other => panic!("{other:?}"),
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn non_recoverable_failure_aborts_without_retrying() {
        // accum no múltiplo de world: es determinista, reintentar no sirve.
        let r = root("abort");
        let bad = TrainConfig { gradient_accumulation_steps: 3, ..cfg(2) };
        let got = train_with_recovery(&r, plan(2, 5), &[], &model(), &tok(), &tokens(), bad, &CheckpointMeta::default());
        match got {
            Err(RecoveryError::Aborted { incidents }) => {
                assert!(incidents.iter().all(|i| i.attempt == 1 && !i.recoverable && i.kind == IncidentKind::Training));
            }
            other => panic!("{other:?}"),
        }
        let _ = fs::remove_dir_all(r);
    }

    #[test]
    fn no_failure_test_leaves_a_valid_looking_inconsistent_checkpoint() {
        let kills = [
            Kill { attempt: 1, rank: 0, step: 1, point: KillPoint::DuringSave },
            Kill { attempt: 2, rank: 1, step: 3, point: KillPoint::DuringSave },
            Kill { attempt: 3, rank: 1, step: 4, point: KillPoint::BeforeStep },
        ];
        let (dir, got) = run("many-faults", 2, 5, &kills);
        let got = got.unwrap();
        assert_eq!(got.attempts, 4);
        assert_eq!(got.resumed_from, vec![None, None, Some(2), Some(4)]);
        assert_same_end(&got, &reference(2, "many"));
        // Todo directorio con MANIFEST verifica; los demás no tienen MANIFEST.
        for entry in fs::read_dir(&dir).unwrap().flatten() {
            let p = entry.path();
            if p.join(MANIFEST_FILE).exists() {
                let v = verify(&p).unwrap();
                assert!(p.ends_with(format!("step-{:08}", v.manifest.next_step)));
                assert!(p.join(MODEL_FILE).exists());
            } else {
                assert!(verify(&p).is_err());
            }
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn invalid_plans_are_rejected() {
        let r = root("invalid");
        for p in [
            RecoveryPlan { world: 0, ..plan(2, 1) },
            RecoveryPlan { total_steps: 0, ..plan(2, 1) },
            RecoveryPlan { checkpoint_every: 0, ..plan(2, 1) },
            RecoveryPlan { max_attempts: 0, ..plan(2, 1) },
            RecoveryPlan { timeout: Duration::ZERO, ..plan(2, 1) },
        ] {
            let got = train_with_recovery(&r, p, &[], &model(), &tok(), &tokens(), cfg(2), &CheckpointMeta::default());
            assert!(matches!(got, Err(RecoveryError::InvalidPlan(_))));
        }
        let _ = fs::remove_dir_all(r);
    }
}
