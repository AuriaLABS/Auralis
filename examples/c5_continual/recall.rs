//! Read-only, exact-key queries over a checked snapshot of the active lessons.
use super::ledger::Ledger;
use auralis::memory::{
    ExternalMemory, InMemoryExternalMemory, MemoryClass, MemoryQuery, MemoryWrite,
};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const NAMESPACE: &str = "c5/seals";

pub struct Recall(InMemoryExternalMemory);

#[derive(Debug, PartialEq, Eq)]
pub struct Hit {
    pub answer: String,
    /// Round in which this version of the fact was introduced.
    pub round: usize,
    /// Local to this snapshot. Cite the snapshot round alongside the ID.
    pub id: u64,
}

fn snapshot(ledger: &Ledger, round: usize) -> Result<String> {
    // Every nonempty round updates at least one entry. Round numbers and
    // ASCII codes must be exactly representable in the backend's f32 values.
    if ledger.active().map(|e| e.round).max() != Some(round) || round > (1 << 24) {
        return Err("recall round does not match the latest lessons".into());
    }
    let mut index = InMemoryExternalMemory::new(ledger.active().count())?;
    for entry in ledger.active() {
        let value = vec![f32::from(entry.answer.as_bytes()[0]), entry.round as f32];
        index.write(MemoryWrite::new(
            NAMESPACE, entry.name.as_str(), value, MemoryClass::Persistent,
        ))?;
    }
    Ok(index.encode()?)
}

impl Recall {
    pub fn save(dir: &Path, round: usize, ledger: &Ledger) -> Result<()> {
        let raw = snapshot(ledger, round)?;
        if raw != snapshot(&Ledger::load(&dir.join("memory"))?, round)? {
            return Err("refusing to index a different ledger".into());
        }
        let mut file = OpenOptions::new().write(true).create_new(true)
            .open(dir.join(format!("recall-{round}.txt")))?;
        file.write_all(raw.as_bytes())?;
        file.sync_all()?;
        Ok(())
    }

    pub fn open(dir: &Path, round: usize) -> Result<Self> {
        // A valid checksum alone cannot exclude a stale or unrelated file.
        let expected = snapshot(&Ledger::load(&dir.join("memory"))?, round)?;
        let mut raw = String::new();
        File::open(dir.join(format!("recall-{round}.txt")))?
            .take(expected.len() as u64 + 1).read_to_string(&mut raw)?;
        if raw != expected {
            return Err("recall snapshot disagrees with active lessons".into());
        }
        Ok(Self(InMemoryExternalMemory::decode(&raw)?))
    }

    pub fn lookup(&self, name: &str) -> Result<Option<Hit>> {
        let mut query = MemoryQuery::exact(NAMESPACE, name).with_class(MemoryClass::Persistent);
        query.limit = 2; // The default limit of one would hide duplicate matches.
        let hits = self.0.query(&query)?;
        let row = match hits.as_slice() {
            [] => return Ok(None),
            [row] => row,
            _ => return Err("ambiguous recall key".into()),
        };
        // open() has checked all records byte for byte against the ledger.
        let [letter, origin] = row.value.as_slice() else {
            return Err("invalid recall value".into());
        };
        Ok(Some(Hit {
            answer: char::from(*letter as u8).to_string(),
            round: *origin as usize,
            id: row.id,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn only_a_current_complete_snapshot_can_answer() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("c5-recall-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let mut ledger = Ledger::create(&dir.join("memory")).unwrap();
        ledger.record(0, &[("Luma", None, "R"), ("Naro", None, "G")]).unwrap();
        Recall::save(&dir, 0, &ledger).unwrap();
        assert!(Recall::save(&dir, 0, &ledger).is_err());
        let initial = Recall::open(&dir, 0).unwrap();
        assert_eq!(initial.lookup("Luma").unwrap().unwrap().answer, "R");
        assert!(initial.lookup("luma").unwrap().is_none());
        assert!(initial.lookup("Lum").unwrap().is_none());
        ledger.record(1, &[("Luma", Some("R"), "Z")]).unwrap();
        assert!(Recall::open(&dir, 0).is_err());
        assert!(Recall::open(&dir, 1).is_err());
        Recall::save(&dir, 1, &ledger).unwrap();
        let current = Recall::open(&dir, 1).unwrap();
        assert_eq!(current.lookup("Luma").unwrap().unwrap(),
                   Hit { answer: "Z".into(), round: 1, id: 0 });
        assert_eq!(current.lookup("Naro").unwrap().unwrap().round, 0);
        let file = dir.join("recall-1.txt");
        let valid = fs::read(&file).unwrap();
        fs::write(&file, &valid[..valid.len() - 1]).unwrap();
        assert!(Recall::open(&dir, 1).is_err());
        fs::copy(dir.join("recall-0.txt"), &file).unwrap();
        assert!(Recall::open(&dir, 1).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn lookup_is_scoped_and_rejects_duplicate_hits() {
        let mut index = InMemoryExternalMemory::new(4).unwrap();
        for (ns, class) in [("other", MemoryClass::Persistent), (NAMESPACE, MemoryClass::Session)] {
            index.write(MemoryWrite::new(ns, "Luma", vec![82.0, 0.0], class)).unwrap();
        }
        let mut recall = Recall(index);
        assert!(recall.lookup("Luma").unwrap().is_none());
        for letter in [82.0, 90.0] {
            recall.0.write(MemoryWrite::new(
                NAMESPACE, "Luma", vec![letter, 1.0], MemoryClass::Persistent,
            )).unwrap();
        }
        assert!(recall.lookup("Luma").is_err());
    }
}
