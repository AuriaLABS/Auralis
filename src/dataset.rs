//! #123 dataset manifest v2 para corpus de texto.
//!
//! Contrato (`docs/dataset.md`, `DATASET_SCHEMA_VERSION = 2`).
//!
//! El "v1" implícito es lo que había antes: un fichero de texto cuyo
//! `fingerprint_bytes` queda en el manifest de experimento v4. El v2 lo hace
//! explícito y auditable:
//!
//! - **ID estable** `nombre@huella-de-contenido`: el mismo texto da el mismo ID.
//! - Procedencia (`source`, `license`) y **linaje** de transformaciones,
//!   registrado en orden (declarativo: el manifest no las ejecuta).
//! - Entradas con ruta relativa confinada, tamaño y checksum; el texto es su
//!   concatenación en el orden del manifest.
//! - **Splits explícitos**: contiguos por caracteres, ratios guardados como
//!   bits de `f32`, y la huella de cada split.
//! - Referencia al preprocesado (tokenizer y merges, ajustado solo en train).
//! - Huella de contenido (= `dataset_fingerprint` del manifest v4) y huella
//!   de metadatos del propio manifest.
//! - Serialización determinista; `decode` rechaza campos desconocidos,
//!   duplicados o ausentes.
//!
//! Cualquier diferencia entre el manifest y los ficheros (falta una entrada,
//! cambia un byte, cambia un split) falla antes de devolver texto.
//! Huellas: FNV-1a de 64 bits (`experiment::fingerprint_bytes`), como en el
//! resto del repo: detectan cambios accidentales, no manipulación.

use crate::experiment::{fingerprint_bytes, split_points, split_text, SplitConfig, TextSplit};
use crate::sec_path::confine;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

pub const DATASET_SCHEMA_VERSION: u32 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DatasetError {
    Schema(String),
    InvalidPath(String),
    MissingEntry(String),
    CorruptEntry { path: String, detail: String },
    FingerprintMismatch { what: String, expected: u64, actual: u64 },
    Invalid(String),
}

impl fmt::Display for DatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schema(e) => write!(f, "dataset manifest: {e}"),
            Self::InvalidPath(p) => write!(f, "dataset entry path not allowed: {p}"),
            Self::MissingEntry(p) => write!(f, "dataset entry missing: {p}"),
            Self::CorruptEntry { path, detail } => write!(f, "dataset entry {path}: {detail}"),
            Self::FingerprintMismatch { what, expected, actual } => {
                write!(f, "{what} fingerprint mismatch: manifest={expected:016x} actual={actual:016x}")
            }
            Self::Invalid(e) => write!(f, "dataset: {e}"),
        }
    }
}

impl std::error::Error for DatasetError {}

fn schema(e: impl Into<String>) -> DatasetError {
    DatasetError::Schema(e.into())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub path: String,
    pub bytes: u64,
    pub fingerprint: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transform {
    pub name: String,
    pub detail: String,
}

/// Preprocesado que el entrenamiento aplica sobre el split de train.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Preprocess {
    pub bpe_merges: usize,
    /// BPE over bytes ([`crate::byte_bpe`], `preprocess=bytebpe …`) instead
    /// of the BPE over characters (`preprocess=bpe …`).
    pub byte_level: bool,
    /// `Some(n)`: the BPE is fitted on the first `n` characters of train
    /// (`fit_on=train_prefix:n`), so a large corpus does not need memory for
    /// the whole split. `None`: on all of train (`fit_on=train`).
    pub fit_chars: Option<usize>,
}

/// `bpe merges=N fit_on=train` or `… fit_on=train_prefix:N` (`bytebpe` in
/// place of `bpe` for the BPE over bytes), canonical
/// (decimal without sign or leading zeros), as [`DatasetManifest::encode`]
/// writes it.
fn parse_preprocess(line: &str) -> Option<Preprocess> {
    let canonical = |text: &str| -> Option<usize> {
        let n: usize = text.parse().ok()?;
        (n.to_string() == text).then_some(n)
    };
    let (byte_level, rest) = match line.strip_prefix("bytebpe ") {
        Some(rest) => (true, rest),
        None => (false, line.strip_prefix("bpe ")?),
    };
    let (merges, on) = rest.strip_prefix("merges=")?.split_once(" fit_on=")?;
    let fit_chars = match on {
        "train" => None,
        _ => Some(canonical(on.strip_prefix("train_prefix:")?).filter(|&n| n > 0)?),
    };
    Some(Preprocess { bpe_merges: canonical(merges)?, byte_level, fit_chars })
}

impl Preprocess {
    pub fn new(bpe_merges: usize) -> Self {
        Self { bpe_merges, byte_level: false, fit_chars: None }
    }

    /// `bpe` or `bytebpe`, as in the manifest.
    pub fn kind(&self) -> &'static str {
        if self.byte_level {
            "bytebpe"
        } else {
            "bpe"
        }
    }

    fn fit_on(&self) -> String {
        match self.fit_chars {
            None => "train".into(),
            Some(n) => format!("train_prefix:{n}"),
        }
    }

    /// The text the tokenizer is fitted on.
    pub fn fit_text<'a>(&self, train: &'a str) -> &'a str {
        match self.fit_chars {
            None => train,
            Some(n) => match train.char_indices().nth(n) {
                Some((at, _)) => &train[..at],
                None => train,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitFingerprints {
    pub train: u64,
    pub validation: u64,
    pub test: u64,
}

impl SplitFingerprints {
    pub fn of(split: &TextSplit) -> Self {
        Self {
            train: fingerprint_bytes(split.train.as_bytes()),
            validation: fingerprint_bytes(split.validation.as_bytes()),
            test: fingerprint_bytes(split.test.as_bytes()),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatasetManifest {
    pub name: String,
    pub source: String,
    pub license: String,
    pub transforms: Vec<Transform>,
    pub entries: Vec<Entry>,
    pub split: SplitConfig,
    pub preprocess: Preprocess,
    pub content_fingerprint: u64,
    pub split_fingerprints: SplitFingerprints,
    pub content_chars: usize,
}

/// Texto y splits de un dataset verificado contra su manifest.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedDataset {
    pub manifest: DatasetManifest,
    pub text: String,
    pub split: TextSplit,
}

fn one_line(field: &str, value: &str) -> Result<String, DatasetError> {
    let v = value.trim();
    if v.is_empty() || v.chars().any(|c| c.is_control()) {
        return Err(DatasetError::Invalid(format!("{field} must be a non-empty single line")));
    }
    Ok(v.to_string())
}

fn valid_name(name: &str) -> Result<String, DatasetError> {
    if name.is_empty()
        || name.len() > 64
        || !name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
    {
        return Err(DatasetError::Invalid(format!("name {name:?} must be 1-64 chars of a-z0-9_-")));
    }
    Ok(name.to_string())
}

fn entry_path(root: &Path, rel: &str) -> Result<PathBuf, DatasetError> {
    if rel.is_empty() || rel.contains(char::is_whitespace) || Path::new(rel).is_absolute() || rel.contains('\\') {
        return Err(DatasetError::InvalidPath(rel.to_string()));
    }
    confine(root, Path::new(rel)).map_err(|_| DatasetError::InvalidPath(rel.to_string()))
}

/// One entry, checked against the manifest: size, fingerprint and UTF-8.
fn read_entry(root: &Path, e: &Entry) -> Result<String, DatasetError> {
    let path = entry_path(root, &e.path)?;
    let bytes = fs::read(&path).map_err(|_| DatasetError::MissingEntry(e.path.clone()))?;
    if bytes.len() as u64 != e.bytes {
        return Err(DatasetError::CorruptEntry {
            path: e.path.clone(),
            detail: format!("size {} differs from manifest {}", bytes.len(), e.bytes),
        });
    }
    let actual = fingerprint_bytes(&bytes);
    if actual != e.fingerprint {
        return Err(DatasetError::FingerprintMismatch { what: format!("entry {}", e.path), expected: e.fingerprint, actual });
    }
    String::from_utf8(bytes).map_err(|_| DatasetError::CorruptEntry { path: e.path.clone(), detail: "not UTF-8".into() })
}

fn read_entries(root: &Path, entries: &[Entry]) -> Result<String, DatasetError> {
    let mut text = String::new();
    for e in entries {
        text.push_str(&read_entry(root, e)?);
    }
    Ok(text)
}

/// FNV-1a fed piece by piece: the same value as [`fingerprint_bytes`] of the
/// concatenation.
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf29ce484222325)
    }
    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
}

/// Which split each character belongs to: 0 train, 1 validation, 2 test.
pub const TRAIN: usize = 0;
pub const VALIDATION: usize = 1;
pub const TEST: usize = 2;

/// What one pass over the entries measures, without keeping the text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamSummary {
    pub content_fingerprint: u64,
    pub content_chars: usize,
    pub split_fingerprints: SplitFingerprints,
    /// Bytes and characters of train, validation and test.
    pub split_bytes: [usize; 3],
    pub split_chars: [usize; 3],
}

/// Reads the entries one file at a time (#124) and calls `visit` with each
/// piece of text and its split, in order: the pieces concatenate to the
/// dataset text, and the split boundaries are those of [`split_text`] on
/// it (`bounds` = its two cut points, in characters). Memory is one file.
fn stream_entries(
    root: &Path,
    entries: &[Entry],
    bounds: (usize, usize),
    mut visit: impl FnMut(usize, &str) -> Result<(), DatasetError>,
) -> Result<StreamSummary, DatasetError> {
    let mut content = Fnv::new();
    let mut parts = [Fnv::new(); 3];
    let (mut split_bytes, mut split_chars) = ([0usize; 3], [0usize; 3]);
    let mut pos = 0usize;
    for e in entries {
        let text = read_entry(root, e)?;
        content.update(text.as_bytes());
        let n = text.chars().count();
        let (mut at_char, mut at_byte) = (0usize, 0usize);
        while at_char < n {
            let global = pos + at_char;
            let part = if global < bounds.0 { TRAIN } else if global < bounds.1 { VALIDATION } else { TEST };
            let end = match part {
                TRAIN => bounds.0,
                VALIDATION => bounds.1,
                _ => usize::MAX,
            };
            let take = (n - at_char).min(end - global);
            let end_byte = if at_char + take == n {
                text.len()
            } else {
                at_byte + text[at_byte..].char_indices().nth(take).map_or(text.len() - at_byte, |(b, _)| b)
            };
            let piece = &text[at_byte..end_byte];
            parts[part].update(piece.as_bytes());
            split_bytes[part] += piece.len();
            split_chars[part] += take;
            visit(part, piece)?;
            at_char += take;
            at_byte = end_byte;
        }
        pos += n;
    }
    Ok(StreamSummary {
        content_fingerprint: content.0,
        content_chars: pos,
        split_fingerprints: SplitFingerprints { train: parts[0].0, validation: parts[1].0, test: parts[2].0 },
        split_bytes,
        split_chars,
    })
}

/// A dataset verified without loading its text: the entries are read again,
/// one file at a time, whenever the text is needed (#124). Use it for corpora
/// that do not fit in memory twice; [`open`] keeps the text for small ones.
#[derive(Clone, Debug)]
pub struct StreamedDataset {
    pub manifest: DatasetManifest,
    pub summary: StreamSummary,
    root: PathBuf,
}

impl StreamedDataset {
    fn bounds(&self) -> Result<(usize, usize), DatasetError> {
        split_points(self.manifest.content_chars, self.manifest.split).map_err(|e| DatasetError::Invalid(e.to_string()))
    }

    /// Calls `visit` with every piece of the text and its split, in order,
    /// and checks that the files still match what was verified.
    pub fn for_each_piece(&self, visit: impl FnMut(usize, &str) -> Result<(), DatasetError>) -> Result<(), DatasetError> {
        let got = stream_entries(&self.root, &self.manifest.entries, self.bounds()?, visit)?;
        if got != self.summary {
            return Err(DatasetError::Invalid("the dataset files changed while being read".into()));
        }
        Ok(())
    }

    /// The first `max_chars` characters of train (all of train with `None`):
    /// what the tokenizer is fitted on.
    pub fn train_prefix(&self, max_chars: Option<usize>) -> Result<String, DatasetError> {
        let limit = max_chars.unwrap_or(usize::MAX).min(self.summary.split_chars[TRAIN]);
        let (mut out, mut chars) = (String::new(), 0usize);
        let bounds = self.bounds()?;
        for e in &self.manifest.entries {
            if chars >= limit {
                break;
            }
            let text = read_entry(&self.root, e)?;
            let n = text.chars().count();
            let take = n.min(limit - chars).min(bounds.0.saturating_sub(chars));
            let end = if take == n { text.len() } else { text.char_indices().nth(take).map_or(text.len(), |(b, _)| b) };
            out.push_str(&text[..end]);
            chars += take;
        }
        Ok(out)
    }
}

impl DatasetManifest {
    /// Construye el manifest leyendo las entradas bajo `root`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        name: &str,
        source: &str,
        license: &str,
        root: &Path,
        paths: &[&str],
        transforms: Vec<Transform>,
        split: SplitConfig,
        preprocess: Preprocess,
    ) -> Result<Self, DatasetError> {
        if paths.is_empty() {
            return Err(DatasetError::Invalid("a dataset needs at least one entry".into()));
        }
        // Two passes, one file at a time (#124): sizes, fingerprints and
        // characters first, then the splits, whose cut points need the total.
        let mut seen = std::collections::BTreeSet::new();
        let mut entries = Vec::new();
        let mut chars = 0usize;
        for p in paths {
            if !seen.insert(*p) {
                return Err(DatasetError::Invalid(format!("entry {p} listed twice")));
            }
            let bytes = fs::read(entry_path(root, p)?).map_err(|_| DatasetError::MissingEntry(p.to_string()))?;
            let entry = Entry { path: p.to_string(), bytes: bytes.len() as u64, fingerprint: fingerprint_bytes(&bytes) };
            let text = String::from_utf8(bytes)
                .map_err(|_| DatasetError::CorruptEntry { path: p.to_string(), detail: "not UTF-8".into() })?;
            chars += text.chars().count();
            entries.push(entry);
        }
        for t in &transforms {
            valid_name(&t.name)?;
            one_line("transform detail", &t.detail)?;
        }
        let bounds = split_points(chars, split).map_err(|e| DatasetError::Invalid(e.to_string()))?;
        let summary = stream_entries(root, &entries, bounds, |_, _| Ok(()))?;
        if summary.split_chars.contains(&0) {
            return Err(DatasetError::Invalid("every split must be non-empty".into()));
        }
        let m = Self {
            name: valid_name(name)?,
            source: one_line("source", source)?,
            license: one_line("license", license)?,
            transforms,
            entries,
            split,
            preprocess,
            content_fingerprint: summary.content_fingerprint,
            split_fingerprints: summary.split_fingerprints,
            content_chars: summary.content_chars,
        };
        Ok(m)
    }

    /// `nombre@huella-de-contenido`.
    pub fn id(&self) -> String {
        format!("{}@{:016x}", self.name, self.content_fingerprint)
    }

    fn body(&self) -> String {
        let mut out = format!(
            "auralis_dataset={DATASET_SCHEMA_VERSION}\nid={}\nname={}\nsource={}\nlicense={}\n",
            self.id(),
            self.name,
            self.source,
            self.license
        );
        for (i, t) in self.transforms.iter().enumerate() {
            out.push_str(&format!("transform={} {} {}\n", i + 1, t.name, t.detail));
        }
        for e in &self.entries {
            out.push_str(&format!("entry={} {} {:016x}\n", e.path, e.bytes, e.fingerprint));
        }
        out.push_str(&format!(
            "concat=bytes\nsplit=contiguous_chars train_bits={:08x} validation_bits={:08x}\nsplit_fingerprints=train:{:016x} validation:{:016x} test:{:016x}\npreprocess={} merges={} fit_on={}\ncontent_chars={}\ncontent_fingerprint={:016x}\n",
            self.split.train.to_bits(),
            self.split.validation.to_bits(),
            self.split_fingerprints.train,
            self.split_fingerprints.validation,
            self.split_fingerprints.test,
            self.preprocess.kind(),
            self.preprocess.bpe_merges,
            self.preprocess.fit_on(),
            self.content_chars,
            self.content_fingerprint,
        ));
        out
    }

    /// Huella del manifest (todo menos la propia línea de huella).
    pub fn metadata_fingerprint(&self) -> u64 {
        fingerprint_bytes(self.body().as_bytes())
    }

    pub fn encode(&self) -> String {
        format!("{}metadata_fingerprint={:016x}\n", self.body(), self.metadata_fingerprint())
    }

    pub fn decode(text: &str) -> Result<Self, DatasetError> {
        const SINGLE: [&str; 12] = [
            "auralis_dataset",
            "id",
            "name",
            "source",
            "license",
            "concat",
            "split",
            "split_fingerprints",
            "preprocess",
            "content_chars",
            "content_fingerprint",
            "metadata_fingerprint",
        ];
        let mut fields = std::collections::BTreeMap::new();
        let mut transforms = Vec::new();
        let mut entries = Vec::new();
        for line in text.lines() {
            let (k, v) = line.split_once('=').ok_or_else(|| schema(format!("line without '=': {line:?}")))?;
            match k {
                "transform" => {
                    let mut p = v.splitn(3, ' ');
                    let (n, name, detail) = (p.next(), p.next(), p.next());
                    let n: usize = n.and_then(|n| n.parse().ok()).ok_or_else(|| schema("transform order"))?;
                    if n != transforms.len() + 1 {
                        return Err(schema("transforms out of order"));
                    }
                    transforms.push(Transform {
                        name: name.ok_or_else(|| schema("transform name"))?.to_string(),
                        detail: detail.ok_or_else(|| schema("transform detail"))?.to_string(),
                    });
                }
                "entry" => {
                    let p: Vec<&str> = v.split(' ').collect();
                    if p.len() != 3 {
                        return Err(schema("malformed entry"));
                    }
                    entries.push(Entry {
                        path: p[0].to_string(),
                        bytes: p[1].parse().map_err(|_| schema("entry size"))?,
                        fingerprint: u64::from_str_radix(p[2], 16).map_err(|_| schema("entry fingerprint"))?,
                    });
                }
                k if SINGLE.contains(&k) => {
                    if fields.insert(k.to_string(), v.to_string()).is_some() {
                        return Err(schema(format!("duplicate field {k}")));
                    }
                }
                other => return Err(schema(format!("unknown field {other}"))),
            }
        }
        let get = |k: &str| fields.get(k).cloned().ok_or_else(|| schema(format!("missing field {k}")));
        let hex = |s: &str, what: &str| u64::from_str_radix(s, 16).map_err(|_| schema(format!("invalid {what}")));
        let version: u32 = get("auralis_dataset")?.parse().map_err(|_| schema("invalid version"))?;
        if version != DATASET_SCHEMA_VERSION {
            return Err(schema(format!(
                "schema {version} is unsupported (expected {DATASET_SCHEMA_VERSION}); migrate explicitly"
            )));
        }
        if get("concat")? != "bytes" {
            return Err(schema("unsupported concat"));
        }
        let split_line = get("split")?;
        let split = (|| {
            let rest = split_line.strip_prefix("contiguous_chars train_bits=")?;
            let (t, v) = rest.split_once(" validation_bits=")?;
            Some(SplitConfig {
                train: f32::from_bits(u32::from_str_radix(t, 16).ok()?),
                validation: f32::from_bits(u32::from_str_radix(v, 16).ok()?),
            })
        })()
        .ok_or_else(|| schema("invalid split"))?;
        let sf = get("split_fingerprints")?;
        let parts: Vec<&str> = sf.split(' ').collect();
        let pick = |i: usize, label: &str| -> Result<u64, DatasetError> {
            let v = parts.get(i).and_then(|p| p.strip_prefix(label)).ok_or_else(|| schema("invalid split_fingerprints"))?;
            hex(v, "split fingerprint")
        };
        let split_fingerprints =
            SplitFingerprints { train: pick(0, "train:")?, validation: pick(1, "validation:")?, test: pick(2, "test:")? };
        if parts.len() != 3 {
            return Err(schema("invalid split_fingerprints"));
        }
        let pre = get("preprocess")?;
        let preprocess = parse_preprocess(&pre).ok_or_else(|| schema("invalid preprocess"))?;

        let m = Self {
            name: valid_name(&get("name")?)?,
            source: one_line("source", &get("source")?)?,
            license: one_line("license", &get("license")?)?,
            transforms,
            entries,
            split,
            preprocess,
            content_fingerprint: hex(&get("content_fingerprint")?, "content_fingerprint")?,
            split_fingerprints,
            content_chars: get("content_chars")?.parse().map_err(|_| schema("invalid content_chars"))?,
        };
        if m.entries.is_empty() {
            return Err(schema("no entries"));
        }
        if get("id")? != m.id() {
            return Err(schema("id does not match name and content fingerprint"));
        }
        let stored = hex(&get("metadata_fingerprint")?, "metadata_fingerprint")?;
        if stored != m.metadata_fingerprint() {
            return Err(DatasetError::FingerprintMismatch {
                what: "manifest metadata".into(),
                expected: stored,
                actual: m.metadata_fingerprint(),
            });
        }
        if m.encode() != text {
            return Err(schema("not in canonical form"));
        }
        Ok(m)
    }

    /// Comprueba entradas, contenido y splits leyendo un fichero cada vez,
    /// sin guardar el texto (#124).
    pub fn verify_streamed(&self, root: &Path) -> Result<StreamedDataset, DatasetError> {
        let bounds = split_points(self.content_chars, self.split).map_err(|e| DatasetError::Invalid(e.to_string()))?;
        let got = stream_entries(root, &self.entries, bounds, |_, _| Ok(()))?;
        if got.content_fingerprint != self.content_fingerprint {
            return Err(DatasetError::FingerprintMismatch {
                what: "content".into(),
                expected: self.content_fingerprint,
                actual: got.content_fingerprint,
            });
        }
        if got.content_chars != self.content_chars {
            return Err(DatasetError::Invalid("content length differs from manifest".into()));
        }
        for (what, expected, actual) in [
            ("train split", self.split_fingerprints.train, got.split_fingerprints.train),
            ("validation split", self.split_fingerprints.validation, got.split_fingerprints.validation),
            ("test split", self.split_fingerprints.test, got.split_fingerprints.test),
        ] {
            if expected != actual {
                return Err(DatasetError::FingerprintMismatch { what: what.into(), expected, actual });
            }
        }
        Ok(StreamedDataset { manifest: self.clone(), summary: got, root: root.to_path_buf() })
    }

    /// Lee las entradas bajo `root` y comprueba entradas, contenido y splits.
    pub fn load(&self, root: &Path) -> Result<VerifiedDataset, DatasetError> {
        let text = read_entries(root, &self.entries)?;
        let actual = fingerprint_bytes(text.as_bytes());
        if actual != self.content_fingerprint {
            return Err(DatasetError::FingerprintMismatch { what: "content".into(), expected: self.content_fingerprint, actual });
        }
        if text.chars().count() != self.content_chars {
            return Err(DatasetError::Invalid("content length differs from manifest".into()));
        }
        let split = split_text(&text, self.split).map_err(|e| DatasetError::Invalid(e.to_string()))?;
        let got = SplitFingerprints::of(&split);
        for (what, expected, actual) in [
            ("train split", self.split_fingerprints.train, got.train),
            ("validation split", self.split_fingerprints.validation, got.validation),
            ("test split", self.split_fingerprints.test, got.test),
        ] {
            if expected != actual {
                return Err(DatasetError::FingerprintMismatch { what: what.into(), expected, actual });
            }
        }
        Ok(VerifiedDataset { manifest: self.clone(), text, split })
    }
}

/// Lee un manifest de disco y verifica el dataset; las entradas se buscan
/// junto al manifest.
pub fn open(manifest_path: &Path) -> Result<VerifiedDataset, DatasetError> {
    let text = fs::read_to_string(manifest_path).map_err(|_| DatasetError::MissingEntry(manifest_path.display().to_string()))?;
    let m = DatasetManifest::decode(&text)?;
    let root = manifest_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    m.load(root)
}

/// As [`open`], without loading the text: see [`StreamedDataset`].
pub fn open_streamed(manifest_path: &Path) -> Result<StreamedDataset, DatasetError> {
    let text = fs::read_to_string(manifest_path).map_err(|_| DatasetError::MissingEntry(manifest_path.display().to_string()))?;
    let m = DatasetManifest::decode(&text)?;
    let root = manifest_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    m.verify_streamed(root)
}

/// Migración desde la identidad v1: un solo fichero cuyo `fingerprint_bytes`
/// quedó como `dataset_fingerprint` en un manifest de experimento v4. Falla si
/// el fichero ya no es el que se usó.
#[allow(clippy::too_many_arguments)]
pub fn migrate_v1(
    name: &str,
    source: &str,
    license: &str,
    root: &Path,
    path: &str,
    v1_dataset_fingerprint: u64,
    split: SplitConfig,
    preprocess: Preprocess,
) -> Result<DatasetManifest, DatasetError> {
    let transforms = vec![Transform { name: "migrated-from-v1".into(), detail: format!("dataset_fingerprint={v1_dataset_fingerprint:016x}") }];
    let m = DatasetManifest::build(name, source, license, root, &[path], transforms, split, preprocess)?;
    if m.content_fingerprint != v1_dataset_fingerprint {
        return Err(DatasetError::FingerprintMismatch {
            what: "v1 dataset".into(),
            expected: v1_dataset_fingerprint,
            actual: m.content_fingerprint,
        });
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("auralis-dataset-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(d.join("raw")).unwrap();
        fs::write(d.join("raw/a.txt"), "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, ").unwrap();
        fs::write(d.join("raw/b.txt"), "no ha mucho tiempo que vivía un hidalgo de los de lanza en astillero.\n").unwrap();
        d
    }

    fn build(d: &Path) -> DatasetManifest {
        DatasetManifest::build(
            "quijote-mini",
            "Project Gutenberg #2000",
            "public domain",
            d,
            &["raw/a.txt", "raw/b.txt"],
            vec![
                Transform { name: "iso-8859-1-to-utf-8".into(), detail: "iconv".into() },
                Transform { name: "unwrap-paragraphs".into(), detail: "one paragraph per line".into() },
            ],
            SplitConfig { train: 0.8, validation: 0.1 },
            Preprocess::new(64),
        )
        .unwrap()
    }

    #[test]
    fn streamed_matches_loaded_text_and_splits() {
        let d = dir("streamed");
        // Several files, and split points that fall inside files.
        let paths: Vec<String> = (0..5).map(|i| format!("raw/p{i}.txt")).collect();
        for (i, p) in paths.iter().enumerate() {
            fs::write(d.join(p), format!("Línea {i}: ñandú, «comillas» y 🤖 en la parte {i}.\n").repeat(7 + i)).unwrap();
        }
        let refs: Vec<&str> = paths.iter().map(String::as_str).collect();
        let m = DatasetManifest::build(
            "streamed",
            "test",
            "test",
            &d,
            &refs,
            vec![],
            SplitConfig { train: 0.7, validation: 0.17 },
            Preprocess::new(8),
        )
        .unwrap();
        let loaded = m.load(&d).unwrap();
        let streamed = m.verify_streamed(&d).unwrap();
        let mut parts = [String::new(), String::new(), String::new()];
        streamed
            .for_each_piece(|part, piece| {
                parts[part].push_str(piece);
                Ok(())
            })
            .unwrap();
        assert_eq!(parts[TRAIN], loaded.split.train);
        assert_eq!(parts[VALIDATION], loaded.split.validation);
        assert_eq!(parts[TEST], loaded.split.test);
        assert_eq!(streamed.summary.split_fingerprints, SplitFingerprints::of(&loaded.split));
        assert_eq!(streamed.summary.split_bytes, [loaded.split.train.len(), loaded.split.validation.len(), loaded.split.test.len()]);
        assert_eq!(streamed.train_prefix(Some(11)).unwrap(), loaded.split.train.chars().take(11).collect::<String>());
        assert_eq!(streamed.train_prefix(None).unwrap(), loaded.split.train);

        // A changed byte fails, streamed as loaded.
        let mut bytes = fs::read(d.join(&paths[3])).unwrap();
        bytes[0] ^= 1;
        fs::write(d.join(&paths[3]), &bytes).unwrap();
        assert!(m.verify_streamed(&d).is_err());
        assert!(streamed.for_each_piece(|_, _| Ok(())).is_err());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn round_trip_is_canonical_and_id_is_stable() {
        let d = dir("roundtrip");
        let m = build(&d);
        let text = m.encode();
        assert_eq!(DatasetManifest::decode(&text).unwrap(), m);
        assert_eq!(build(&d).encode(), text, "deterministic serialization");
        assert!(m.id().starts_with("quijote-mini@"));
        let v = m.load(&d).unwrap();
        assert_eq!(v.text.len() as u64, m.entries.iter().map(|e| e.bytes).sum::<u64>());
        assert_eq!(format!("{}{}{}", v.split.train, v.split.validation, v.split.test), v.text);
        // Mismo contenido, mismo ID; el ID no depende de la procedencia.
        let other = DatasetManifest { source: "otra copia".into(), ..m.clone() };
        assert_eq!(other.id(), m.id());
        assert_ne!(other.metadata_fingerprint(), m.metadata_fingerprint());
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn bpe_fit_prefix_round_trips_canonically() {
        let d = dir("fitprefix");
        let m = DatasetManifest { preprocess: Preprocess { bpe_merges: 64, byte_level: false, fit_chars: Some(5) }, ..build(&d) };
        let text = m.encode();
        assert!(text.contains("\npreprocess=bpe merges=64 fit_on=train_prefix:5\n"));
        assert_eq!(DatasetManifest::decode(&text).unwrap(), m);
        // Default manifests keep the old line, so their IDs do not change.
        assert!(build(&d).encode().contains("\npreprocess=bpe merges=64 fit_on=train\n"));
        for bad in ["bpe merges=64 fit_on=train_prefix:0", "bpe merges=64 fit_on=train_prefix:05",
                    "bpe merges=64 fit_on=train_prefix:", "bpe merges=064 fit_on=train",
                    "bpe merges=64 fit_on=test", "bpe merges=64 fit_on=train_prefix:+5",
                    "bytebpe merges=064 fit_on=train", "bytes merges=64 fit_on=train", " bpe merges=64 fit_on=train"] {
            assert_eq!(parse_preprocess(bad), None, "{bad}");
        }
        // BPE over bytes: its own line, and a different metadata fingerprint.
        let b = DatasetManifest { preprocess: Preprocess { bpe_merges: 32000, byte_level: true, fit_chars: Some(5) }, ..build(&d) };
        assert!(b.encode().contains("\npreprocess=bytebpe merges=32000 fit_on=train_prefix:5\n"));
        assert_eq!(DatasetManifest::decode(&b.encode()).unwrap(), b);
        assert_ne!(b.metadata_fingerprint(), m.metadata_fingerprint());
        let p = Preprocess { bpe_merges: 1, byte_level: false, fit_chars: Some(3) };
        assert_eq!(p.fit_text("añbcd"), "añb");
        assert_eq!(p.fit_text("ab"), "ab");
        assert_eq!(Preprocess::new(1).fit_text("añbcd"), "añbcd");
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn missing_or_changed_entries_fail_before_returning_text() {
        let d = dir("corrupt");
        let m = build(&d);
        fs::write(d.join("raw/b.txt"), "no ha mucho tiempo que vivía un hidalgo de los de lanza en astiller0.\n").unwrap();
        assert!(matches!(m.load(&d), Err(DatasetError::FingerprintMismatch { ref what, .. }) if what == "entry raw/b.txt"));
        fs::write(d.join("raw/b.txt"), "corto").unwrap();
        assert!(matches!(m.load(&d), Err(DatasetError::CorruptEntry { .. })));
        fs::remove_file(d.join("raw/b.txt")).unwrap();
        assert_eq!(m.load(&d).err(), Some(DatasetError::MissingEntry("raw/b.txt".into())));
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn edited_manifest_is_rejected() {
        let d = dir("edited");
        let text = build(&d).encode();
        // Cambiar un ratio de split sin recalcular huellas.
        let bad = text.replace("train_bits=3f4ccccd", "train_bits=3f4ccccc");
        assert_ne!(bad, text);
        assert!(matches!(DatasetManifest::decode(&bad), Err(DatasetError::FingerprintMismatch { .. })));
        assert!(DatasetManifest::decode(&text.replace("license=public domain", "license=CC0")).is_err());
        assert!(DatasetManifest::decode(&format!("{text}extra=1\n")).is_err(), "unknown field");
        assert!(DatasetManifest::decode(&text.replace("auralis_dataset=2", "auralis_dataset=1")).is_err(), "old schema");
        let dup = text.replacen("name=quijote-mini\n", "name=quijote-mini\nname=quijote-mini\n", 1);
        assert!(DatasetManifest::decode(&dup).is_err(), "duplicate field");
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn a_consistent_but_wrong_split_is_detected_on_load() {
        let d = dir("split");
        let m = build(&d);
        // Manifest coherente consigo mismo pero con otra huella de split.
        let mut wrong = m.clone();
        wrong.split_fingerprints.test ^= 1;
        let wrong = DatasetManifest::decode(&wrong.encode()).unwrap();
        assert!(matches!(wrong.load(&d), Err(DatasetError::FingerprintMismatch { ref what, .. }) if what == "test split"));
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn paths_are_confined_and_validated() {
        let d = dir("paths");
        let split = SplitConfig { train: 0.8, validation: 0.1 };
        let p = Preprocess::new(8);
        for bad in ["../x.txt", "/etc/passwd", "raw/../../x", "raw/a b.txt", ""] {
            let r = DatasetManifest::build("x", "s", "l", &d, &[bad], vec![], split, p);
            assert!(matches!(r, Err(DatasetError::InvalidPath(_) | DatasetError::MissingEntry(_))), "{bad}: {r:?}");
        }
        assert!(DatasetManifest::build("x", "s", "l", &d, &["raw/a.txt", "raw/a.txt"], vec![], split, p).is_err());
        assert!(DatasetManifest::build("X Y", "s", "l", &d, &["raw/a.txt"], vec![], split, p).is_err());
        assert!(DatasetManifest::build("x", "two\nlines", "l", &d, &["raw/a.txt"], vec![], split, p).is_err());
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn v1_migration_requires_the_same_bytes() {
        let d = dir("migrate");
        let bytes = fs::read(d.join("raw/a.txt")).unwrap();
        let v1 = fingerprint_bytes(&bytes);
        let split = SplitConfig { train: 0.8, validation: 0.1 };
        let p = Preprocess::new(64);
        let m = migrate_v1("legacy", "manifest v4", "unknown", &d, "raw/a.txt", v1, split, p).unwrap();
        assert_eq!(m.content_fingerprint, v1, "v2 content fingerprint equals the v4 dataset_fingerprint");
        assert_eq!(m.transforms[0].name, "migrated-from-v1");
        let wrong = migrate_v1("legacy", "manifest v4", "unknown", &d, "raw/a.txt", v1 ^ 1, split, p);
        assert!(matches!(wrong, Err(DatasetError::FingerprintMismatch { .. })));
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn open_reads_entries_next_to_the_manifest() {
        let d = dir("open");
        let m = build(&d);
        let path = d.join("quijote-mini.dataset");
        fs::write(&path, m.encode()).unwrap();
        let v = open(&path).unwrap();
        assert_eq!(v.manifest, m);
        let _ = fs::remove_dir_all(d);
    }
}
