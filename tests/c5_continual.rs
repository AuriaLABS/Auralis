//! Exercise the real CPU SFT binary without reading a training run.
#[path = "../examples/c5_continual/ledger.rs"]
mod ledger;
#[path = "../examples/c5_continual/metrics.rs"]
mod metrics;
#[path = "../examples/c5_continual/recall.rs"]
mod recall;
#[path = "../examples/c5_continual/selection.rs"]
mod selection;
#[path = "../examples/c5_continual/study.rs"]
mod study;

use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

fn check_scores(line: &str, scores: &str, round: usize, model: &str) {
    let prefix = format!("{round}\t{model}\t");
    let rows: Vec<_> = scores.lines().filter(|row| row.starts_with(&prefix)).collect();
    let total = [0, 4, 6, 7, 8][round];
    assert_eq!(rows.len(), total);
    let hits = rows.iter().filter(|row| row.split('\t').nth(5) == Some("true")).count();
    assert!(line.contains(&format!(" total={hits}/{total} ")));
    assert!(line.contains(&format!(" memory={total}/{total} ")));
    assert!(line.contains(&format!(" rescued={} ", total - hits)));
    if hits < total {
        assert!(line.ends_with("review=false"));
    }
}

fn check_selection(root: &Path, mode: &str, round: usize, line: &str) {
    let picked = line.split_whitespace().find_map(|s| s.strip_prefix("picked=")).unwrap();
    if !matches!(mode, "uniform" | "selective") {
        assert_eq!(picked, "-");
        return;
    }
    let names: Vec<_> = picked.split(',').collect();
    assert_eq!(names.len(), 2);
    assert!(names[0] < names[1]);
    if mode == "selective" && round == 4 {
        assert!(names.contains(&"Luma"));
    }
    // Reconstruct the examples from the eligible pool, excluding current
    // updates, superseded labels and reserved prompts.
    let pool = fs::read_to_string(root.join(format!("retained-{round}.jsonl"))).unwrap();
    let expected: Vec<_> = pool.lines().filter(|row| {
        let messages = auralis::sft::parse_conversation(row).unwrap();
        let name = messages[0].content.split_whitespace().last().unwrap();
        names.contains(&name)
    }).collect();
    assert_eq!(expected.len(), 8);
    let actual = fs::read_to_string(root.join(format!("{mode}-{round}.jsonl"))).unwrap();
    assert_eq!(actual.lines().collect::<Vec<_>>(), expected);
}

#[test]
fn sequential_updates_measure_all_trajectories_and_never_reuse_output() {
    let binary = Path::new(env!("CARGO_BIN_EXE_auralis"));
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("auralis-c5-{}-{stamp}", std::process::id()));
    study::run(binary, &dir).unwrap();
    let report = fs::read_to_string(dir.join("report.txt")).unwrap();
    assert_eq!(report.lines().count(), 3 * (4 * 4 + 1));
    for seed in [7, 19, 41] {
        let root = dir.join(format!("seed-{seed}"));
        let scores = fs::read_to_string(root.join("scores.tsv")).unwrap();
        assert_eq!(scores.lines().count(), 1 + 2 * 4 * (4 + 6 + 7 + 8) + 2 * 8);
        for row in scores.lines().skip(1) {
            let nll: f64 = row.split('\t').last().unwrap().parse().unwrap();
            assert!(nll.is_finite() && nll >= 0.0);
        }
        let memory = ledger::Ledger::load(&root.join("memory")).unwrap();
        assert_eq!(memory.active().count(), 8);
        let luma = memory.active().find(|e| e.name == "Luma").unwrap();
        assert_eq!((&*luma.answer, luma.round), ("Z", 3));
        assert!(study::lookup(&root, "Luma").unwrap()
            .starts_with("source=memory name=Luma answer=Z snapshot=4 round=3 id="));
        assert_eq!(study::lookup(&root, "Lum").unwrap(), "source=none name=Lum snapshot=4");
        let control = fs::read_to_string(root.join("without-luma.jsonl")).unwrap();
        assert_eq!(control.lines().count(), 6 * 4);
        assert!(!control.contains("Luma"));
        assert!(!control.contains("Sello 5 de"));
        let key = format!("c5 | seed={seed} mode=withheld round=4 parent=replay-3.bin ");
        let withheld = report.lines().find(|l| l.starts_with(&key)).unwrap();
        check_scores(withheld, &scores, 4, "withheld-4.bin");
        check_selection(&root, "withheld", 4, withheld);
        assert!(scores.lines().any(|row| row.starts_with("4\twithheld-4.bin\told\tLuma\tZ\t")));
        for mode in ["new_only", "replay", "selective", "uniform"] {
            let mut parent = "base.bin".to_owned();
            let mut rejected = false;
            for round in 1..=4 {
                let key = format!("c5 | seed={seed} mode={mode} round={round} parent={parent} ");
                let line = report.lines().find(|l| l.starts_with(&key)).unwrap();
                if rejected {
                    assert!(line.ends_with("review=false"));
                }
                rejected |= line.ends_with("review=false");
                parent = format!("{mode}-{round}.bin");
                check_scores(line, &scores, round, &parent);
                check_selection(&root, mode, round, line);
                assert!(root.join(&parent).is_file());
            }
        }
        for (round, updates, retained) in [(1, 2, 2), (2, 2, 4), (3, 2, 5), (4, 1, 7)] {
            let delta = fs::read_to_string(root.join(format!("update-{round}.jsonl"))).unwrap();
            let old = fs::read_to_string(root.join(format!("retained-{round}.jsonl"))).unwrap();
            assert_eq!(delta.lines().count(), updates * 4);
            assert_eq!(old.lines().count(), retained * 4);
            let all = format!("{delta}{old}");
            assert!(!all.contains("Sello 5 de"));
            for line in all.lines() {
                let messages = auralis::sft::parse_conversation(line).unwrap();
                if messages[0].content.ends_with("de Luma") {
                    assert_eq!(messages[1].content, if round < 3 { "R" } else { "Z" });
                }
            }
            assert_eq!(all.matches("de Luma").count(), 4);
            assert_ne!(fs::read(root.join(format!("new_only-{round}.bin"))).unwrap(),
                       fs::read(root.join(format!("replay-{round}.bin"))).unwrap());
        }
    }
    // A negative experiment is valid evidence, not a workflow error.
    assert!(study::run(binary, &dir).is_err());
    assert_eq!(fs::read_to_string(dir.join("report.txt")).unwrap(), report);
    fs::remove_dir_all(dir).unwrap();
}

mod selection_tests {
    use super::ledger::Entry;
    use super::selection::{choose, Policy};

    fn entries() -> [Entry; 4] {
        ["Luma", "Vela", "Naro", "Duna"].map(|name| Entry {
            name: name.into(),
            answer: "Z".into(),
            round: 3,
            corrected: name == "Luma",
        })
    }

    #[test]
    fn prioritizes_corrections_then_loss_then_name() {
        let pool = entries();
        let selected = choose(pool.iter(), Policy::Selective, |e| {
            Ok(match e.name.as_str() {
                "Luma" => 0.1,
                "Duna" => 0.2,
                _ => 1.0,
            })
        }).unwrap();
        let names: Vec<_> = selected.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, vec!["Luma", "Naro"]);
        for invalid in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(choose(pool.iter(), Policy::Selective, |_| Ok(invalid)).is_err());
        }
    }

    #[test]
    fn uniform_sampling_is_seeded_and_does_not_read_losses() {
        let pool = entries();
        let first = choose(pool.iter(), Policy::Uniform(7), |_| unreachable!()).unwrap();
        let second = choose(pool.iter().rev(), Policy::Uniform(7), |_| unreachable!()).unwrap();
        assert_eq!(first.len(), 2);
        assert!(first[0].name < first[1].name);
        assert!(first.iter().map(|e| &e.name).eq(second.iter().map(|e| &e.name)));
    }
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
