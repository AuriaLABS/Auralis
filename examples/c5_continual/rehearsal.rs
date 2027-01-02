//! A bounded repair pass driven only by errors on training cards 1–4.
use super::ledger::{Entry, Ledger};

/// Number of missed training cards for each active name.
pub type Audit = std::collections::BTreeMap<String, u8>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct Plan<'a> {
    pub weak: usize,
    pub forgotten: usize,
    pub selected: Vec<&'a Entry>,
}

fn validate(a: &Audit, b: &Audit) -> Result<()> {
    if a.is_empty() || !a.keys().eq(b.keys())
        || a.values().chain(b.values()).any(|&misses| misses > 4)
    {
        return Err("invalid or incomparable training audits".into());
    }
    Ok(())
}

pub fn plan<'a>(
    ledger: &'a Ledger, round: usize, before: &Audit, mid: &Audit,
) -> Result<Plan<'a>> {
    validate(before, mid)?;
    if round == 0 || ledger.active().map(|e| e.round).max() != Some(round)
        || !ledger.active().map(|e| &e.name).eq(mid.keys())
    {
        return Err("audit does not match the current round".into());
    }
    let weak = mid.values().filter(|&&misses| misses > 0).count();
    if weak == 0 {
        return Ok(Plan { weak, forgotten: 0, selected: Vec::new() });
    }

    let mut forgotten = 0;
    let mut selected = Vec::new();
    let mut anchors = Vec::new();
    for e in ledger.active() {
        let missed = mid[&e.name] > 0;
        // A new or changed target cannot count as a forgotten old answer.
        if missed && e.round < round && before[&e.name] == 0 {
            forgotten += 1;
        }
        if missed || e.round == round || e.corrected {
            selected.push(e);
        } else {
            anchors.push(e);
        }
    }
    // Rotate among mastered, unchanged names not already in the repair set.
    if !anchors.is_empty() {
        selected.push(anchors[(round - 1) % anchors.len()]);
        selected.sort_by(|a, b| a.name.cmp(&b.name));
    }
    Ok(Plan { weak, forgotten, selected })
}

/// Count names crossing the zero-error threshold in each direction.
pub fn changes(mid: &Audit, final_audit: &Audit) -> Result<(usize, usize)> {
    validate(mid, final_audit)?;
    let (mut recovered, mut weakened) = (0, 0);
    for (name, &misses) in mid {
        match (misses, final_audit[name]) {
            (1.., 0) => recovered += 1,
            (0, 1..) => weakened += 1,
            _ => {}
        }
    }
    Ok((recovered, weakened))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Ledger, Audit) {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("c5-plan-{}-{stamp}", std::process::id()));
        let mut ledger = Ledger::create(&dir).unwrap();
        ledger.record(0, &[
            ("A", None, "A"), ("B", None, "B"), ("C", None, "C"),
            ("D", None, "D"), ("Luma", None, "R"),
        ]).unwrap();
        ledger.record(1, &[("Luma", Some("R"), "Z")]).unwrap();
        ledger.record(2, &[("E", None, "E"), ("D", Some("D"), "Y")]).unwrap();
        let ledger = Ledger::load(&dir).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        let clean = ledger.active().map(|e| (e.name.clone(), 0)).collect();
        (ledger, clean)
    }

    #[test]
    fn protects_corrections_and_rotates_one_anchor_without_duplicates() {
        let (ledger, clean) = fixture();
        let mut mid = clean.clone();
        mid.insert("C".into(), 1);
        mid.insert("D".into(), 4);
        let p = plan(&ledger, 2, &clean, &mid).unwrap();
        assert_eq!((p.weak, p.forgotten), (2, 1));
        let rows: Vec<_> = p.selected.iter().map(|e| (e.name.as_str(), e.answer.as_str())).collect();
        // B is the second strong unprotected name. D changed this round.
        assert_eq!(rows, [("B", "B"), ("C", "C"), ("D", "Y"), ("E", "E"), ("Luma", "Z")]);
        assert_eq!(plan(&ledger, 2, &mid, &mid).unwrap().forgotten, 0);
    }

    #[test]
    fn skips_clean_rounds_and_handles_no_remaining_anchor() {
        let (ledger, clean) = fixture();
        let mut all = clean.clone();
        all.values_mut().for_each(|n| *n = 4);
        let skipped = plan(&ledger, 2, &all, &clean).unwrap();
        assert_eq!((skipped.weak, skipped.forgotten, skipped.selected.len()), (0, 0, 0));
        let full = plan(&ledger, 2, &clean, &all).unwrap();
        assert_eq!((full.weak, full.forgotten, full.selected.len()), (6, 4, 6));
    }

    #[test]
    fn detects_regressions_even_when_more_names_recover() {
        let (mut mid, mut end) = (Audit::new(), Audit::new());
        for (name, a, b) in [("A", 4, 0), ("B", 2, 0), ("C", 0, 1), ("D", 4, 1)] {
            mid.insert(name.into(), a);
            end.insert(name.into(), b);
        }
        assert_eq!(changes(&mid, &end).unwrap(), (2, 1));
    }

    #[test]
    fn rejects_missing_extra_and_invalid_audits_and_stale_rounds() {
        let (ledger, clean) = fixture();
        for round in [0, 1, 3] {
            assert!(plan(&ledger, round, &clean, &clean).is_err());
        }
        let mut bad = clean.clone();
        bad.remove("A");
        assert!(plan(&ledger, 2, &bad, &bad).is_err());
        bad.insert("Other".into(), 0);
        assert!(plan(&ledger, 2, &bad, &bad).is_err());
        assert!(changes(&bad, &clean).is_err());
        let mut invalid = clean.clone();
        invalid.insert("C".into(), 5);
        assert!(plan(&ledger, 2, &invalid, &clean).is_err());
        assert!(changes(&clean, &invalid).is_err());
        assert!(changes(&Audit::new(), &Audit::new()).is_err());
    }
}
