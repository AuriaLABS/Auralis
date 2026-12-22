//! #71 checkpoint distribuido sobre el sharding de #70.
//!
//! Contrato (`docs/dist-checkpoint.md`, `DIST_CHECKPOINT_SCHEMA_VERSION = 1`).
//! Un checkpoint es un directorio:
//!
//! ```text
//! model.bin                 AURLIS02 (config + tokenizer + parámetros), rank 0
//! shard-R-of-W.txt          estado de Adam del rank R (texto canónico)
//! MANIFEST                  se escribe el último; su presencia = completo
//! ```
//!
//! - Commit en dos fases: cada rank escribe su shard (tmp + fsync + rename);
//!   todos comunican si lo lograron; solo si todos lo hicieron, el rank 0
//!   relee y verifica cada fichero, escribe `MANIFEST.tmp` y lo renombra a
//!   `MANIFEST`. Un directorio sin `MANIFEST` nunca es reanudable.
//! - El manifest registra world, reparto, `next_step`, checksum FNV-1a de
//!   cada fichero, fingerprint de parámetros y de configuración, tokenizer,
//!   arquitectura, dataset y commit.
//! - La carga verifica el manifest, todos los checksums, que cada shard
//!   tiene el rank, rango y `global_step` de Adam esperados y que los rangos
//!   cubren todos los parámetros, **antes** de construir ningún estado.
//! - Otro `world` falla explícitamente. La migración soportada es
//!   `consolidate` (→ checkpoint AURLIS03 no distribuido) y, al revés,
//!   `ShardedAdamState::from_full`.

use crate::checkpoint;
use crate::collectives::{Communicator, Transport};
use crate::data_parallel::{gather_u64, params_fingerprint, DataParallelError};
use crate::experiment::fingerprint_bytes;
use crate::model::Gpt;
use crate::optim::{Adam, AdamState, Optimizer};
use crate::sharding::{ShardLayout, ShardedAdamState, SHARDING_SCHEMA_VERSION};
use crate::tokenizer::AnyTok;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const DIST_CHECKPOINT_SCHEMA_VERSION: u32 = 1;
pub const MANIFEST_FILE: &str = "MANIFEST";
pub const MODEL_FILE: &str = "model.bin";

#[derive(Debug, PartialEq)]
pub enum DistCheckpointError {
    /// No hay `MANIFEST`: el checkpoint no se terminó de publicar.
    Incomplete(PathBuf),
    /// Ya hay un checkpoint completo en el directorio.
    AlreadyComplete(PathBuf),
    WorldMismatch { manifest: usize, requested: usize },
    MissingFile(String),
    Corrupt { file: String, detail: String },
    Io(String),
    /// Otro rank no pudo escribir su parte.
    RankFailed { ranks: Vec<usize> },
    Collective(DataParallelError),
}

impl fmt::Display for DistCheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incomplete(dir) => write!(f, "{}: no {MANIFEST_FILE}, checkpoint is incomplete", dir.display()),
            Self::AlreadyComplete(dir) => write!(f, "{}: already holds a complete checkpoint", dir.display()),
            Self::WorldMismatch { manifest, requested } => write!(
                f,
                "checkpoint has world={manifest}, requested world={requested}; consolidate it to migrate"
            ),
            Self::MissingFile(name) => write!(f, "missing file {name}"),
            Self::Corrupt { file, detail } => write!(f, "{file}: {detail}"),
            Self::Io(e) => write!(f, "io: {e}"),
            Self::RankFailed { ranks } => write!(f, "ranks {ranks:?} failed to write their shard"),
            Self::Collective(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DistCheckpointError {}

impl From<DataParallelError> for DistCheckpointError {
    fn from(e: DataParallelError) -> Self {
        Self::Collective(e)
    }
}

fn corrupt(file: &str, detail: impl Into<String>) -> DistCheckpointError {
    DistCheckpointError::Corrupt { file: file.to_string(), detail: detail.into() }
}

fn io(e: std::io::Error) -> DistCheckpointError {
    DistCheckpointError::Io(e.to_string())
}

pub fn shard_file(rank: usize, world: usize) -> String {
    format!("shard-{rank}-of-{world}.txt")
}

/// Metadatos de trazabilidad que el manifest registra tal cual.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CheckpointMeta {
    pub architecture: String,
    pub dataset_fingerprint: String,
    pub commit: String,
    pub train_config_fingerprint: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardEntry {
    pub rank: usize,
    pub file: String,
    pub start: usize,
    pub end: usize,
    pub checksum: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistManifest {
    pub schema: u32,
    pub world: usize,
    pub total_params: usize,
    pub chunk: usize,
    pub next_step: u64,
    pub model_checksum: u64,
    pub params_fingerprint: u64,
    pub tokenizer: String,
    pub meta: CheckpointMeta,
    pub shards: Vec<ShardEntry>,
}

fn clean(value: &str) -> String {
    let v: String = value.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    if v.trim().is_empty() { "-".into() } else { v.trim().to_string() }
}

impl DistManifest {
    pub fn encode(&self) -> String {
        let mut out = format!(
            "auralis_dist_checkpoint={}\nstate=complete\nworld={}\ntotal_params={}\nchunk={}\nnext_step={}\nmodel={} {:016x}\nparams_fingerprint={:016x}\ntokenizer={}\narchitecture={}\ndataset={}\ncommit={}\ntrain_config={}\n",
            self.schema,
            self.world,
            self.total_params,
            self.chunk,
            self.next_step,
            MODEL_FILE,
            self.model_checksum,
            self.params_fingerprint,
            clean(&self.tokenizer),
            clean(&self.meta.architecture),
            clean(&self.meta.dataset_fingerprint),
            clean(&self.meta.commit),
            clean(&self.meta.train_config_fingerprint),
        );
        for s in &self.shards {
            out.push_str(&format!("shard={} {} {} {} {:016x}\n", s.rank, s.file, s.start, s.end, s.checksum));
        }
        out
    }

    pub fn decode(text: &str) -> Result<Self, DistCheckpointError> {
        let bad = |d: &str| corrupt(MANIFEST_FILE, d.to_string());
        let mut fields = std::collections::BTreeMap::new();
        let mut shards = Vec::new();
        for line in text.lines() {
            let (k, v) = line.split_once('=').ok_or_else(|| bad("line without '='"))?;
            if k == "shard" {
                let p: Vec<&str> = v.split(' ').collect();
                if p.len() != 5 {
                    return Err(bad("malformed shard line"));
                }
                shards.push(ShardEntry {
                    rank: p[0].parse().map_err(|_| bad("shard rank"))?,
                    file: p[1].to_string(),
                    start: p[2].parse().map_err(|_| bad("shard start"))?,
                    end: p[3].parse().map_err(|_| bad("shard end"))?,
                    checksum: u64::from_str_radix(p[4], 16).map_err(|_| bad("shard checksum"))?,
                });
            } else if fields.insert(k.to_string(), v.to_string()).is_some() {
                return Err(bad(&format!("duplicate field {k}")));
            }
        }
        let get = |k: &str| fields.get(k).cloned().ok_or_else(|| bad(&format!("missing field {k}")));
        let num = |k: &str| -> Result<u64, DistCheckpointError> { get(k)?.parse().map_err(|_| bad(&format!("invalid {k}"))) };
        let hex = |v: &str, k: &str| u64::from_str_radix(v, 16).map_err(|_| bad(&format!("invalid {k}")));
        let schema = num("auralis_dist_checkpoint")? as u32;
        if schema != DIST_CHECKPOINT_SCHEMA_VERSION {
            return Err(bad(&format!("unsupported schema {schema}")));
        }
        if get("state")? != "complete" {
            return Err(bad("state is not complete"));
        }
        let model = get("model")?;
        let (model_file, model_sum) = model.split_once(' ').ok_or_else(|| bad("malformed model line"))?;
        if model_file != MODEL_FILE {
            return Err(bad("unexpected model file"));
        }
        let m = Self {
            schema,
            world: num("world")? as usize,
            total_params: num("total_params")? as usize,
            chunk: num("chunk")? as usize,
            next_step: num("next_step")?,
            model_checksum: hex(model_sum, "model checksum")?,
            params_fingerprint: hex(&get("params_fingerprint")?, "params_fingerprint")?,
            tokenizer: get("tokenizer")?,
            meta: CheckpointMeta {
                architecture: get("architecture")?,
                dataset_fingerprint: get("dataset")?,
                commit: get("commit")?,
                train_config_fingerprint: get("train_config")?,
            },
            shards,
        };
        m.validate()?;
        Ok(m)
    }

    /// Reparto coherente: un shard por rank, en orden, que cubre todos los
    /// parámetros sin huecos ni solapes.
    pub fn validate(&self) -> Result<(), DistCheckpointError> {
        let layout = ShardLayout::new(self.total_params, self.world).map_err(|_| corrupt(MANIFEST_FILE, "empty layout"))?;
        if layout.chunk != self.chunk || self.shards.len() != self.world {
            return Err(corrupt(MANIFEST_FILE, "shard layout does not match world/total_params"));
        }
        for (rank, s) in self.shards.iter().enumerate() {
            if s.rank != rank || (s.start, s.end) != layout.range(rank) || s.file != shard_file(rank, self.world) {
                return Err(corrupt(MANIFEST_FILE, format!("shard {rank} has an unexpected rank, range or file")));
            }
        }
        Ok(())
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)
}

fn encode_shard(world: usize, rank: usize, layout: ShardLayout, next_step: u64, state: &AdamState) -> Result<String, String> {
    let (a, b) = layout.range(rank);
    Ok(format!(
        "auralis_dist_shard={}\nshard_world={world}\nshard_rank={rank}\nshard_total={}\nshard_range={a},{b}\nnext_step={next_step}\n{}",
        SHARDING_SCHEMA_VERSION,
        layout.total,
        state.encode()?
    ))
}

/// Shard leído y verificado contra el manifest.
fn read_shard(dir: &Path, m: &DistManifest, entry: &ShardEntry) -> Result<ShardedAdamState, DistCheckpointError> {
    let path = dir.join(&entry.file);
    let bytes = fs::read(&path).map_err(|_| DistCheckpointError::MissingFile(entry.file.clone()))?;
    if fingerprint_bytes(&bytes) != entry.checksum {
        return Err(corrupt(&entry.file, "checksum mismatch"));
    }
    let text = String::from_utf8(bytes).map_err(|_| corrupt(&entry.file, "not UTF-8"))?;
    let field = |k: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(k).and_then(|v| v.strip_prefix('=')))
            .ok_or_else(|| corrupt(&entry.file, format!("missing {k}")))
    };
    let expect = [
        ("auralis_dist_shard", SHARDING_SCHEMA_VERSION.to_string()),
        ("shard_world", m.world.to_string()),
        ("shard_rank", entry.rank.to_string()),
        ("shard_total", m.total_params.to_string()),
        ("shard_range", format!("{},{}", entry.start, entry.end)),
        ("next_step", m.next_step.to_string()),
    ];
    for (k, want) in expect {
        if field(k)? != want {
            return Err(corrupt(&entry.file, format!("{k} does not match the manifest")));
        }
    }
    let state = AdamState::decode(&text).map_err(|e| corrupt(&entry.file, e))?;
    if state.m.len() != entry.end - entry.start {
        return Err(corrupt(&entry.file, "Adam state length does not match the range"));
    }
    Ok(ShardedAdamState { schema: SHARDING_SCHEMA_VERSION, world: m.world, rank: entry.rank, total: m.total_params, state })
}

/// Todo lo que contiene un checkpoint completo, ya verificado.
pub struct VerifiedCheckpoint {
    pub manifest: DistManifest,
    pub model: Gpt,
    pub tokenizer: AnyTok,
    pub shards: Vec<ShardedAdamState>,
}

/// Lee y verifica el checkpoint entero: manifest, checksums, cabeceras,
/// cobertura y coherencia de `global_step` entre shards. No modifica nada.
pub fn verify(dir: &Path) -> Result<VerifiedCheckpoint, DistCheckpointError> {
    let manifest_path = dir.join(MANIFEST_FILE);
    if !manifest_path.is_file() {
        return Err(DistCheckpointError::Incomplete(dir.to_path_buf()));
    }
    let text = fs::read_to_string(&manifest_path).map_err(io)?;
    let manifest = DistManifest::decode(&text)?;

    let model_bytes = fs::read(dir.join(MODEL_FILE)).map_err(|_| DistCheckpointError::MissingFile(MODEL_FILE.into()))?;
    if fingerprint_bytes(&model_bytes) != manifest.model_checksum {
        return Err(corrupt(MODEL_FILE, "checksum mismatch"));
    }
    let shards = manifest
        .shards
        .iter()
        .map(|e| read_shard(dir, &manifest, e))
        .collect::<Result<Vec<_>, _>>()?;
    let step = shards[0].state.global_step;
    if shards.iter().any(|s| s.state.global_step != step || s.state.config != shards[0].state.config) {
        return Err(corrupt(MANIFEST_FILE, "shards disagree on Adam global_step or config"));
    }

    let (model, tokenizer) = checkpoint::load(dir.join(MODEL_FILE)).map_err(|e| corrupt(MODEL_FILE, e.to_string()))?;
    let params = model.collect_params();
    if params.len() != manifest.total_params || params_fingerprint(&params) != manifest.params_fingerprint {
        return Err(corrupt(MODEL_FILE, "parameters do not match the manifest"));
    }
    if tokenizer_label(&tokenizer) != manifest.tokenizer {
        return Err(corrupt(MODEL_FILE, "tokenizer does not match the manifest"));
    }
    Ok(VerifiedCheckpoint { manifest, model, tokenizer, shards })
}

fn tokenizer_label(tok: &AnyTok) -> String {
    format!("{}:{}", tok.kind(), tok.vocab_size())
}

/// Estado para reanudar en `rank` de `world`.
pub struct Resume {
    pub model: Gpt,
    pub tokenizer: AnyTok,
    pub optimizer: Adam,
    pub next_step: u64,
    pub manifest: DistManifest,
}

pub fn load_rank(dir: &Path, world: usize, rank: usize) -> Result<Resume, DistCheckpointError> {
    let v = verify(dir)?;
    if v.manifest.world != world {
        return Err(DistCheckpointError::WorldMismatch { manifest: v.manifest.world, requested: world });
    }
    let layout = ShardLayout::new(v.manifest.total_params, world)?;
    let shard = v.shards.into_iter().nth(rank).ok_or(DistCheckpointError::WorldMismatch { manifest: world, requested: rank + 1 })?;
    let optimizer = shard.into_adam(layout, rank)?;
    Ok(Resume { model: v.model, tokenizer: v.tokenizer, optimizer, next_step: v.manifest.next_step, manifest: v.manifest })
}

/// Junta los shards en un único estado de Adam: es la migración a un
/// checkpoint no distribuido (`checkpoint::save_full`).
pub fn consolidate(dir: &Path) -> Result<(Gpt, AnyTok, Adam, DistManifest), DistCheckpointError> {
    let v = verify(dir)?;
    let mut full = v.shards[0].state.clone();
    full.m = v.shards.iter().flat_map(|s| s.state.m.iter().copied()).collect();
    full.v = v.shards.iter().flat_map(|s| s.state.v.iter().copied()).collect();
    let adam = Adam::try_from_state(full).map_err(|e| corrupt(MANIFEST_FILE, e))?;
    Ok((v.model, v.tokenizer, adam, v.manifest))
}

/// Guarda un checkpoint distribuido. Todos los ranks lo llaman a la vez con
/// el mismo directorio (sistema de ficheros compartido). Devuelve el
/// manifest en todos los ranks solo si quedó publicado.
#[allow(clippy::too_many_arguments)]
pub fn save<T: Transport>(
    comm: &mut Communicator<T>,
    dir: &Path,
    layout: ShardLayout,
    gpt: &Gpt,
    tok: &AnyTok,
    optimizer: &Adam,
    next_step: u64,
    meta: &CheckpointMeta,
) -> Result<DistManifest, DistCheckpointError> {
    let (rank, world) = (comm.rank(), comm.world());
    if layout.world != world || layout.total != gpt.collect_params().len() || optimizer.parameter_count() != layout.owned(rank) {
        return Err(DistCheckpointError::Corrupt { file: "-".into(), detail: "layout does not match model, world or shard".into() });
    }
    if dir.join(MANIFEST_FILE).exists() {
        return Err(DistCheckpointError::AlreadyComplete(dir.to_path_buf()));
    }
    crate::data_parallel::agree(comm, "checkpoint next_step", next_step)?;

    // Fase 1: cada rank publica su shard (y el rank 0 el modelo).
    let written = (|| -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let shard = encode_shard(world, rank, layout, next_step, &optimizer.state())?;
        write_atomic(&dir.join(shard_file(rank, world)), shard.as_bytes()).map_err(|e| e.to_string())?;
        if rank == 0 {
            let tmp = dir.join("model.bin.tmp");
            checkpoint::save(&tmp, gpt, tok).map_err(|e| e.to_string())?;
            fs::File::open(&tmp).and_then(|f| f.sync_all()).map_err(|e| e.to_string())?;
            fs::rename(&tmp, dir.join(MODEL_FILE)).map_err(|e| e.to_string())?;
        }
        Ok(())
    })();
    if let Err(e) = &written {
        eprintln!("dist_checkpoint: rank {rank} could not write: {e}");
    }
    let status = gather_u64(comm, u64::from(written.is_err()))?;
    let failed: Vec<usize> = status.iter().enumerate().filter(|(_, &s)| s != 0).map(|(r, _)| r).collect();
    if !failed.is_empty() {
        return Err(DistCheckpointError::RankFailed { ranks: failed });
    }

    // Fase 2: el rank 0 verifica lo escrito y publica el manifest.
    let manifest = DistManifest {
        schema: DIST_CHECKPOINT_SCHEMA_VERSION,
        world,
        total_params: layout.total,
        chunk: layout.chunk,
        next_step,
        model_checksum: 0,
        params_fingerprint: params_fingerprint(&gpt.collect_params()),
        tokenizer: tokenizer_label(tok),
        meta: meta.clone(),
        shards: Vec::new(),
    };
    let committed = if rank == 0 {
        (|| -> Result<DistManifest, DistCheckpointError> {
            let mut m = manifest.clone();
            m.model_checksum = fingerprint_bytes(&fs::read(dir.join(MODEL_FILE)).map_err(io)?);
            for r in 0..world {
                let file = shard_file(r, world);
                let bytes = fs::read(dir.join(&file)).map_err(|_| DistCheckpointError::MissingFile(file.clone()))?;
                let (start, end) = layout.range(r);
                m.shards.push(ShardEntry { rank: r, file, start, end, checksum: fingerprint_bytes(&bytes) });
            }
            m.validate()?;
            // Relee cada shard contra el manifest antes de publicarlo.
            for e in &m.shards {
                read_shard(dir, &m, e)?;
            }
            write_atomic(&dir.join(MANIFEST_FILE), m.encode().as_bytes()).map_err(io)?;
            Ok(m)
        })()
    } else {
        Ok(manifest)
    };
    let status = gather_u64(comm, u64::from(committed.is_err()))?;
    if status[0] != 0 {
        return Err(committed.err().unwrap_or(DistCheckpointError::RankFailed { ranks: vec![0] }));
    }
    if rank == 0 {
        return committed;
    }
    // Los demás devuelven el manifest publicado, leído del disco.
    let text = fs::read_to_string(dir.join(MANIFEST_FILE)).map_err(io)?;
    DistManifest::decode(&text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collectives::run_mock;
    use crate::model::Config;
    use crate::sharding::{gather_adam_state, shard_adam, train_step_sharded};
    use crate::tokenizer::CharTokenizer;
    use crate::training::{TrainConfig, TrainWorkspace};
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::time::Duration;

    const T: Duration = Duration::from_secs(30);

    fn tok() -> AnyTok {
        AnyTok::Char(CharTokenizer::fit("abcdefghi"))
    }

    fn model() -> Gpt {
        let cfg = Config { vocab: tok().vocab_size(), n_embd: 16, n_head: 2, n_layer: 2, block: 8, n_ff: 32 };
        Gpt::new(cfg, &mut StdRng::seed_from_u64(71))
    }

    fn tokens() -> Vec<usize> {
        (0..240).map(|i| (i * 5 + i / 7) % 9).collect()
    }

    fn cfg(world: usize) -> TrainConfig {
        TrainConfig { seed: 710, batch_size: 2, gradient_accumulation_steps: world, grad_clip_norm: 0.5 }
    }

    fn meta() -> CheckpointMeta {
        CheckpointMeta {
            architecture: "tiny 2x16".into(),
            dataset_fingerprint: "abc123".into(),
            commit: "deadbeef".into(),
            train_config_fingerprint: "710/2/2".into(),
        }
    }

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("auralis-dckpt-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Entrena `steps` pasos sharded desde `start` (modelo nuevo o reanudado)
    /// y, si `save_to`, guarda al final.
    fn train(
        world: usize,
        from: Option<&Path>,
        steps: u64,
        save_to: Option<&Path>,
    ) -> Vec<Result<(Vec<f32>, AdamState, u64), DistCheckpointError>> {
        let toks = tokens();
        run_mock(world, T, &[], |comm| {
            let (mut gpt, tok, mut adam, start) = match from {
                Some(dir) => {
                    let r = load_rank(dir, world, comm.rank())?;
                    (r.model, r.tokenizer, r.optimizer, r.next_step)
                }
                None => {
                    let gpt = model();
                    let layout = ShardLayout::new(gpt.collect_params().len(), world)?;
                    (gpt, tok(), shard_adam(layout, comm.rank(), 3e-3), 0)
                }
            };
            let n = gpt.collect_params().len();
            let layout = ShardLayout::new(n, world)?;
            let mut grads = vec![0.0; n];
            let mut ws = TrainWorkspace::with_threads(&gpt, 1);
            for s in start..start + steps {
                train_step_sharded(comm, layout, &mut gpt, &mut adam, &toks, cfg(world), s, &mut grads, &mut ws)?;
            }
            if let Some(dir) = save_to {
                save(comm, dir, layout, &gpt, &tok, &adam, start + steps, &meta())?;
            }
            let full = gather_adam_state(comm, layout, &adam)?;
            Ok((gpt.collect_params(), full, start + steps))
        })
        .unwrap()
    }

    #[test]
    fn resume_from_a_distributed_checkpoint_is_bitwise_identical() {
        let dir = tmpdir("resume");
        let straight = train(2, None, 4, None);
        let first = train(2, None, 2, Some(&dir));
        assert!(first.iter().all(|r| r.is_ok()));
        let resumed = train(2, Some(&dir), 2, None);
        for (a, b) in straight.iter().zip(&resumed) {
            let (pa, sa, na) = a.as_ref().unwrap();
            let (pb, sb, nb) = b.as_ref().unwrap();
            assert_eq!(na, nb);
            assert_eq!(bits(pa), bits(pb), "parameters");
            assert_eq!(bits(&sa.m), bits(&sb.m), "adam m");
            assert_eq!(bits(&sa.v), bits(&sb.v), "adam v");
            assert_eq!(sa.global_step, sb.global_step);
        }
        let m = verify(&dir).unwrap().manifest;
        assert_eq!((m.world, m.next_step, m.meta.clone()), (2, 2, meta()));
        assert_eq!(m.shards.len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn consolidation_matches_gathered_state_and_round_trips_through_aurlis03() {
        let dir = tmpdir("consolidate");
        let out = train(3, None, 2, Some(&dir));
        let (params, full, _) = out[0].as_ref().unwrap();
        let (gpt, tk, adam, m) = consolidate(&dir).unwrap();
        assert_eq!(m.world, 3);
        assert_eq!(bits(&gpt.collect_params()), bits(params));
        assert_eq!(bits(adam.export().2), bits(&full.m));
        assert_eq!(bits(adam.export().3), bits(&full.v));
        // Migración: AURLIS03 no distribuido y vuelta a shards de otro world.
        let flat = dir.join("flat.bin");
        checkpoint::save_full(&flat, &gpt, &tk, Some(&adam)).unwrap();
        let (_, _, back) = checkpoint::load_full(&flat).unwrap();
        let back = back.unwrap().state();
        let two = ShardLayout::new(back.m.len(), 2).unwrap();
        let s1 = ShardedAdamState::from_full(&back, two, 1).unwrap();
        assert_eq!(bits(&s1.state.m), bits(&full.m[two.range(1).0..]));
        let _ = fs::remove_dir_all(&dir);
    }

    fn saved(name: &str) -> PathBuf {
        let dir = tmpdir(name);
        assert!(train(2, None, 1, Some(&dir)).iter().all(|r| r.is_ok()));
        dir
    }

    fn flip_byte(path: &Path, at: usize) {
        let mut b = fs::read(path).unwrap();
        let i = at.min(b.len() - 1);
        b[i] ^= 0x01;
        fs::write(path, b).unwrap();
    }

    #[test]
    fn missing_or_corrupt_files_fail_closed() {
        let dir = saved("missing-shard");
        fs::remove_file(dir.join(shard_file(1, 2))).unwrap();
        assert_eq!(verify(&dir).err(), Some(DistCheckpointError::MissingFile(shard_file(1, 2))));

        let dir = saved("corrupt-shard");
        flip_byte(&dir.join(shard_file(0, 2)), 400);
        assert!(matches!(verify(&dir), Err(DistCheckpointError::Corrupt { ref file, .. }) if file == &shard_file(0, 2)));

        let dir = saved("corrupt-model");
        flip_byte(&dir.join(MODEL_FILE), 200);
        assert!(matches!(verify(&dir), Err(DistCheckpointError::Corrupt { ref file, .. }) if file == MODEL_FILE));

        let dir = saved("corrupt-manifest");
        let text = fs::read_to_string(dir.join(MANIFEST_FILE)).unwrap();
        fs::write(dir.join(MANIFEST_FILE), text.replace("next_step=1", "next_step=7")).unwrap();
        assert!(matches!(verify(&dir), Err(DistCheckpointError::Corrupt { .. })), "shards disagree with manifest step");

        let dir = saved("no-manifest");
        fs::remove_file(dir.join(MANIFEST_FILE)).unwrap();
        assert_eq!(verify(&dir).err(), Some(DistCheckpointError::Incomplete(dir.clone())));
        for name in ["missing-shard", "corrupt-shard", "corrupt-model", "corrupt-manifest", "no-manifest"] {
            let _ = fs::remove_dir_all(tmpdir(name));
        }
    }

    #[test]
    fn another_world_is_refused_and_a_complete_checkpoint_is_not_overwritten() {
        let dir = saved("world");
        assert_eq!(load_rank(&dir, 3, 0).err(), Some(DistCheckpointError::WorldMismatch { manifest: 2, requested: 2 + 1 }));
        let again = train(2, None, 1, Some(&dir));
        for r in again {
            assert_eq!(r.err(), Some(DistCheckpointError::AlreadyComplete(dir.clone())));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_rank_that_cannot_write_leaves_no_manifest() {
        let dir = tmpdir("rank-fails");
        // Un directorio con el nombre del shard del rank 1 hace fallar su rename.
        fs::create_dir_all(dir.join(shard_file(1, 2))).unwrap();
        for r in train(2, None, 1, Some(&dir)) {
            assert_eq!(r.err(), Some(DistCheckpointError::RankFailed { ranks: vec![1] }));
        }
        assert!(!dir.join(MANIFEST_FILE).exists());
        assert!(matches!(verify(&dir), Err(DistCheckpointError::Incomplete(_))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_round_trips_and_rejects_bad_layouts() {
        let dir = saved("manifest");
        let m = verify(&dir).unwrap().manifest;
        assert_eq!(DistManifest::decode(&m.encode()).unwrap(), m);
        let mut wrong = m.clone();
        wrong.shards[1].start += 1;
        assert!(DistManifest::decode(&wrong.encode()).is_err());
        let mut short = m.clone();
        short.shards.pop();
        assert!(DistManifest::decode(&short.encode()).is_err());
        assert!(DistManifest::decode(&m.encode().replace("state=complete", "state=incomplete")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
