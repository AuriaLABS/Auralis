//! Append-only synthetic lessons. Each file describes exactly one round.
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Update<'a> = (&'a str, Option<&'a str>, &'a str);
const MAX_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub answer: String,
    pub round: usize,
    pub corrected: bool,
}

pub struct Ledger {
    dir: PathBuf,
    next: usize,
    entries: BTreeMap<String, Entry>,
}

impl Ledger {
    pub fn create(path: &Path) -> Result<Self> {
        fs::create_dir(path)?;
        Ok(Self { dir: path.into(), next: 0, entries: BTreeMap::new() })
    }

    pub fn active(&self) -> impl Iterator<Item = &Entry> {
        self.entries.values()
    }

    // Validate the entire round against a private copy. Reuse this check
    // on reload, including the previous answer required for corrections.
    fn stage(&self, updates: &[Update<'_>]) -> Result<(BTreeMap<String, Entry>, String)> {
        if updates.is_empty() {
            return Err("empty round".into());
        }
        let mut entries = self.entries.clone();
        let mut body = String::new();
        for &(name, previous, answer) in updates {
            let old = entries.get(name);
            if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphabetic())
                || answer.len() != 1 || !answer.as_bytes()[0].is_ascii_uppercase()
                || old.is_some_and(|e| e.round == self.next)
                || old.map(|e| e.answer.as_str()) != previous || previous == Some(answer)
            {
                return Err("invalid, duplicate or stale lesson".into());
            }
            body.push_str(&format!("{name}\t{}\t{answer}\n", previous.unwrap_or("-")));
            entries.insert(name.into(), Entry {
                name: name.into(), answer: answer.into(), round: self.next, corrected: previous.is_some(),
            });
        }
        // FNV-1a detects accidental corruption, including valid-looking edits.
        let checksum = body.bytes().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        let raw = format!("C5v1\t{}\t{checksum:016x}\n{body}", self.next);
        if raw.len() > MAX_BYTES {
            return Err("round too large".into());
        }
        Ok((entries, raw))
    }

    pub fn record(&mut self, round: usize, updates: &[Update<'_>]) -> Result<()> {
        if round != self.next {
            return Err("expected consecutive rounds starting at zero".into());
        }
        let (entries, raw) = self.stage(updates)?;
        let mut file = OpenOptions::new().write(true).create_new(true)
            .open(self.dir.join(format!("{round}.tsv")))?;
        file.write_all(raw.as_bytes())?;
        file.sync_all()?;
        self.entries = entries;
        self.next += 1;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut ledger = Self { dir: path.into(), next: 0, entries: BTreeMap::new() };
        let mut count = 0;
        for item in fs::read_dir(path)? {
            if !item?.file_type()?.is_file() {
                return Err("expected only regular round files".into());
            }
            count += 1;
        }
        for round in 0..count {
            let mut raw = String::new();
            File::open(path.join(format!("{round}.tsv")))?
                .take(MAX_BYTES as u64 + 1).read_to_string(&mut raw)?;
            let mut updates = Vec::new();
            for line in raw.lines().skip(1) {
                let (name, rest) = line.split_once('\t').ok_or("missing name")?;
                let (prev, answer) = rest.split_once('\t').ok_or("missing prior answer")?;
                updates.push((name, (prev != "-").then_some(prev), answer));
            }
            let (entries, canonical) = ledger.stage(&updates)?;
            if canonical != raw {
                return Err("corrupt or incomplete round".into());
            }
            ledger.entries = entries;
            ledger.next += 1;
        }
        Ok(ledger)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh(label: &str) -> Ledger {
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("c5-{label}-{}-{time}", std::process::id()));
        Ledger::create(&dir).unwrap()
    }

    #[test]
    fn reload_keeps_only_current_answers_and_preserves_history() {
        let mut l = fresh("correction");
        l.record(0, &[("Naro", None, "G"), ("Luma", None, "R")]).unwrap();
        let first = fs::read(l.dir.join("0.tsv")).unwrap();
        let mut stale = Ledger::load(&l.dir).unwrap();
        l.record(1, &[("Luma", Some("R"), "Y")]).unwrap();
        assert!(stale.record(1, &[("Luma", Some("R"), "X")]).is_err());
        let saved = Ledger::load(&l.dir).unwrap();
        let rows: Vec<_> = saved.active().map(|e| (e.name.as_str(), e.answer.as_str(), e.round)).collect();
        assert_eq!(rows, [("Luma", "Y", 1), ("Naro", "G", 0)]);
        assert_eq!(saved.active().filter(|e| e.corrected).count(), 1);
        assert!(saved.active().find(|e| e.name == "Luma").unwrap().corrected);
        assert_eq!(fs::read(l.dir.join("0.tsv")).unwrap(), first);
        fs::remove_dir_all(l.dir).unwrap();
    }

    #[test]
    fn rejects_bad_batches_and_corrupt_files() {
        let mut l = fresh("invalid");
        assert!(Ledger::create(&l.dir).is_err());
        assert!(l.record(0, &[]).is_err());
        assert!(l.record(1, &[("Luma", None, "R")]).is_err());
        l.record(0, &[("Luma", None, "R")]).unwrap();
        for bad in [
            ("Luma", None, "P"), ("Luma", Some("T"), "P"), ("Luma", Some("R"), "R"),
            ("Siro", Some("K"), "Y"), ("Naro", None, "R"), ("A1", None, "K"),
            ("Siro", None, "xx"), ("Siro", None, ""),
        ] {
            assert!(l.record(1, &[("Naro", None, "G"), bad]).is_err());
        }
        assert_eq!(l.active().count(), 1);
        assert!(!l.dir.join("1.tsv").exists());
        let file = l.dir.join("0.tsv");
        let raw = fs::read_to_string(&file).unwrap();
        fs::write(&file, raw.replace("Luma", "Lumo")).unwrap();
        assert!(Ledger::load(&l.dir).is_err());
        fs::write(&file, raw.trim_end()).unwrap();
        assert!(Ledger::load(&l.dir).is_err());
        fs::remove_dir_all(l.dir).unwrap();
    }
}
