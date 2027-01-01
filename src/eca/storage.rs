use super::{episodes::MAX_BYTES, Binding, Error, Ledger, Result, SelfState};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)] // bounded inline state, no extra allocation when disabled
pub enum Experiment {
    Disabled,
    Enabled { state: SelfState, ledger: Ledger },
}
impl Experiment {
    pub fn state(&self) -> Option<SelfState> {
        match self {
            Self::Disabled => None,
            Self::Enabled { state, .. } => Some(*state),
        }
    }
    pub fn ledger(&self) -> Option<&Ledger> {
        match self {
            Self::Disabled => None,
            Self::Enabled { ledger, .. } => Some(ledger),
        }
    }
    pub fn ledger_mut(&mut self) -> Option<&mut Ledger> {
        match self {
            Self::Disabled => None,
            Self::Enabled { ledger, .. } => Some(ledger),
        }
    }
}
/// Explicit opt-in; disabled returns before path access. Missing snapshot is allowed
/// only if the caller uses None to create a fresh ledger. An expected missing file fails.
pub fn open(enabled: bool, state: SelfState, snapshot: Option<&Path>) -> Result<Experiment> {
    if !enabled {
        return Ok(Experiment::Disabled);
    }
    let ledger = match snapshot {
        None => Ledger::new(state.binding()),
        Some(path) => {
            // Trusted directory; reject existing non-regular entries before opening.
            // This check is not a defense against concurrent path replacement.
            if !fs::symlink_metadata(path).map_err(|_| Error::Io)?.is_file() {
                return Err(Error::InvalidPath);
            }
            let file = File::open(path).map_err(|_| Error::Io)?;
            if !file.metadata().map_err(|_| Error::Io)?.is_file() {
                return Err(Error::InvalidPath);
            }
            let mut bytes = Vec::new();
            file.take(MAX_BYTES as u64 + 1)
                .read_to_end(&mut bytes)
                .map_err(|_| Error::Io)?;
            Ledger::decode(state.binding(), &bytes)?
        }
    };
    Ok(Experiment::Enabled { state, ledger })
}

/// Local, trusted directory, single writer. Atomic replacement on Linux; sync file
/// then directory. A post-rename sync failure is an uncertain commit: reload before retry.
/// NOT suitable for untrusted paths, remote FS, malicious writers or multiuser auth.
pub fn save_atomic(experiment: &Experiment, binding: Binding, path: &Path) -> Result<()> {
    let (state, ledger) = match experiment {
        Experiment::Disabled => return Err(Error::Disabled),
        Experiment::Enabled { state, ledger } => (state, ledger),
    };
    if state.binding() != binding {
        return Err(Error::BindingMismatch);
    }
    let bytes = ledger.encode(binding)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or(Error::InvalidPath)?;
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let temp = parent.join(format!(
        ".{name}.eca-{}-{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp).map_err(|_| Error::Io)?;
    let result = (|| {
        file.write_all(&bytes).map_err(|_| Error::Io)?;
        file.sync_all().map_err(|_| Error::Io)?;
        drop(file);
        fs::rename(&temp, path).map_err(|_| Error::Io)?;
        #[cfg(unix)]
        File::open(parent)
            .and_then(|d| d.sync_all())
            .map_err(|_| Error::CommitUncertain)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}
