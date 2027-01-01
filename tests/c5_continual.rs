//! Exercise the real CPU SFT binary without reading a training run.
#[path = "../examples/c5_continual/metrics.rs"]
mod metrics;
#[path = "../examples/c5_continual/study.rs"]
mod study;

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn isolated_update_measures_both_branches_and_never_reuses_output() {
    let binary = Path::new(env!("CARGO_BIN_EXE_auralis"));
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("auralis-c5-{}-{stamp}", std::process::id()));
    study::run(binary, &dir).unwrap();
    let report = fs::read_to_string(dir.join("report.txt")).unwrap();
    assert_eq!(report.lines().count(), 6);
    for seed in [7, 19, 41] {
        let root = dir.join(format!("seed-{seed}"));
        let scores = fs::read_to_string(root.join("scores.tsv")).unwrap();
        assert_eq!(scores.lines().count(), 1 + 3 * 4);
        for row in scores.lines().skip(1) {
            let nll: f64 = row.split('\t').last().unwrap().parse().unwrap();
            assert!(nll.is_finite() && nll >= 0.0);
        }
        for mode in ["new_only", "replay"] {
            assert!(report.contains(&format!("seed={seed} mode={mode} ")));
        }
        assert_ne!(fs::read(root.join("new_only.bin")).unwrap(),
                   fs::read(root.join("replay.bin")).unwrap());
        for group in ["old", "new"] {
            let data = fs::read_to_string(root.join(format!("{group}.jsonl"))).unwrap();
            assert_eq!(data.lines().count(), 8);
            assert!(!data.contains("Sello 5 de"));
        }
    }
    // A negative experiment is valid evidence, not a workflow error.
    assert!(study::run(binary, &dir).is_err());
    assert_eq!(fs::read_to_string(dir.join("report.txt")).unwrap(), report);
    fs::remove_dir_all(dir).unwrap();
}

mod decision_tests {
    use super::metrics::*;

    fn score(id: &str, correct: bool) -> Score {
        Score { id: id.into(), correct, nll: if correct { 0.2 } else { 2.0 } }
    }

    #[test]
    fn compares_ids_and_requires_improvement_in_both_metrics() {
        let old = [score("a", true)];
        let new = [score("b", false), score("c", true)];
        let mut after = [score("c", true), score("b", true)];
        let check = |rows: &[Score]| compare(&old, &old, &new, rows).unwrap();
        assert_eq!(check(&after), Decision { lost: 0, gained: 1, eligible: true });
        after[1].nll = 3.0;
        assert!(!check(&after).eligible);
        after[1] = score("b", false);
        after[1].nll = 1.0;
        assert!(!check(&after).eligible);
    }

    #[test]
    fn gains_cannot_hide_regressions_or_an_empty_retention_baseline() {
        let old = [score("a", true), score("b", false)];
        let swapped = [score("a", false), score("b", true)];
        let new = [score("c", true), score("d", false), score("e", false)];
        let mut after = [score("c", true), score("d", true), score("e", true)];
        let d = compare(&old, &swapped, &new, &after).unwrap();
        assert_eq!(d, Decision { lost: 1, gained: 2, eligible: false });
        assert!(!compare(&old[1..], &old[1..], &new, &after).unwrap().eligible);
        after[0] = score("c", false);
        assert!(!compare(&old, &old, &new, &after).unwrap().eligible);
    }

    #[test]
    fn rejects_incomparable_or_invalid_scores() {
        let old = [score("a", true)];
        let new = [score("b", false)];
        assert!(compare(&[], &[], &new, &new).is_err());
        assert!(compare(&old, &old, &old, &old).is_err());
        assert!(compare(&old, &old, &new, &[score("c", true)]).is_err());
        assert!(compare(&old, &old, &new, &[score("b", true), score("b", false)]).is_err());
        for nll in [f64::NAN, f64::INFINITY, -1.0] {
            let bad = [Score { nll, ..score("a", true) }];
            assert!(compare(&bad, &old, &new, &new).is_err());
        }
    }
}
