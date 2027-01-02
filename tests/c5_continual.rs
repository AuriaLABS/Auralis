//! Exercise the real CPU SFT binary without reading a training run.
#[path = "../examples/c5_continual/hybrid.rs"]
mod hybrid;
#[path = "../examples/c5_continual/ledger.rs"]
mod ledger;
#[path = "../examples/c5_continual/metrics.rs"]
mod metrics;
#[path = "../examples/c5_continual/recall.rs"]
mod recall;
#[path = "../examples/c5_continual/rehearsal.rs"]
mod rehearsal;
#[path = "../examples/c5_continual/selection.rs"]
mod selection;
#[path = "../examples/c5_continual/session.rs"]
mod session;
#[path = "../examples/c5_continual/study.rs"]
mod study;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

fn scores_for<'a>(scores: &'a str, round: usize, model: &str) -> BTreeMap<&'a str, (&'a str, bool)> {
    let prefix = format!("{round}\t{model}\t");
    let mut rows = BTreeMap::new();
    for row in scores.lines().filter(|row| row.starts_with(&prefix)) {
        let fields: Vec<_> = row.split('\t').collect();
        let outcome = (fields[4], fields[5].parse::<bool>().unwrap());
        assert!(rows.insert(fields[3], outcome).is_none());
    }
    assert_eq!(rows.len(), [0, 4, 6, 7, 8][round]);
    rows
}

fn check_scores(line: &str, scores: &str, routes: &str, round: usize, model: &str) {
    let mut rows = scores_for(scores, round, model);
    let total = rows.len();
    let hits = rows.values().filter(|v| v.1).count();
    assert!(line.contains(&format!(" total={hits}/{total} ")));
    assert!(line.contains(&format!(" memory={total}/{total} ")));
    assert!(line.contains(&format!(" rescued={} ", total - hits)));
    if hits < total {
        assert!(line.ends_with("review=false"));
    }
    // Join by question, so a change of row order cannot conceal a mistake.
    let prefix = format!("{round}\t{model}\t");
    let (mut queries, mut helped, mut harmed, mut abstained) = (0, 0, 0, 0);
    for route in routes.lines().filter(|row| row.starts_with(&prefix)) {
        let r: Vec<_> = route.split('\t').collect();
        assert_eq!(r.len(), 12);
        let (target, raw) = rows.remove(r[2]).unwrap();
        assert_eq!(r[11].parse::<bool>().unwrap(), raw);
        assert!((0.0..=1.0).contains(&r[5].parse::<f64>().unwrap()));
        let queried = r[6].parse::<bool>().unwrap();
        let correct = r[7] == target;
        assert_eq!(r[8].parse::<bool>().unwrap(), correct);
        match r[3] {
            "model" => {
                assert_eq!((r[4], queried, correct), ("confident", false, raw));
                assert_eq!((r[9], r[10]), ("-", "-"));
            }
            "memory" => {
                assert!(queried && correct);
                assert!(matches!(r[4], "corrected" | "weak" | "invalid" | "uncertain"));
                assert!(r[9].parse::<usize>().unwrap() <= round);
                assert!(r[10].parse::<usize>().unwrap() < total);
            }
            "none" => {
                assert_eq!((r[7], r[9], r[10]), ("-", "-", "-"));
                abstained += 1;
            }
            _ => panic!("invalid route: {route}"),
        }
        if round >= 3 && r[2] == "Luma" {
            assert_eq!((r[3], r[4], r[7], r[9]), ("memory", "corrected", "Z", "3"));
        }
        queries += queried as usize;
        helped += (!raw && correct) as usize;
        harmed += (raw && !correct) as usize;
    }
    assert!(rows.is_empty());
    let hybrid = hits + helped - harmed;
    assert!(line.contains(&format!(" hybrid={hybrid}/{total} ")));
    for (field, n) in [("queries", queries), ("helped", helped), ("harmed", harmed),
                       ("abstained", abstained)] {
        assert!(line.contains(&format!(" {field}={n} ")));
    }
}

fn check_rehearsal(root: &Path, round: usize, scores: &str, line: &str) {
    let mut interim = scores_for(scores, round, &format!("mid-{round}.bin"));
    let hits = interim.values().filter(|v| v.1).count();
    assert!(line.contains(&format!(" interim={hits}/{} ", interim.len())));
    let audit = fs::read_to_string(root.join(format!("audit-{round}.tsv"))).unwrap();
    let (mut weak, mut forgotten, mut restored, mut weakened) = (0, 0, 0, 0);
    let mut selected = Vec::new();
    let mut protected = Vec::new();
    let mut expected = Vec::new();
    for row in audit.lines().skip(1) {
        let a: Vec<_> = row.split('\t').collect();
        assert_eq!(a.len(), 8);
        assert_eq!(a[0].parse::<usize>().unwrap(), round);
        let (target, _) = interim.remove(a[1]).unwrap();
        let origin = a[2].parse::<usize>().unwrap();
        let corrected = a[3].parse::<bool>().unwrap();
        assert_eq!(corrected, a[1] == "Luma" && round >= 3);
        let [before, mid, after] = [a[4], a[5], a[6]].map(|s| s.parse::<u8>().unwrap());
        assert!(origin <= round && before <= 4 && mid <= 4 && after <= 4);
        weak += (mid > 0) as usize;
        forgotten += (origin < round && before == 0 && mid > 0) as usize;
        restored += (mid > 0 && after == 0) as usize;
        weakened += (mid == 0 && after > 0) as usize;
        let picked = a[7].parse::<bool>().unwrap();
        assert!(mid == 0 || picked);
        if origin == round || corrected {
            protected.push(a[1]);
        }
        if picked {
            selected.push(a[1]);
            for card in 1..=4 {
                expected.push((format!("Sello {card} de {}", a[1]), target.to_owned()));
            }
        }
    }
    assert!(interim.is_empty());
    assert!(line.contains(" warm=40 "));
    for (field, n) in [("weak", weak), ("forgotten", forgotten), ("restored", restored),
                       ("weakened", weakened), ("remaining", weak - restored + weakened)] {
        assert!(line.contains(&format!(" {field}={n} ")));
    }
    let file = root.join(format!("repair-{round}.jsonl"));
    if weak == 0 {
        assert!(selected.is_empty() && !file.exists());
        assert_eq!(weakened, 0);
        assert!(line.contains(" repair=0 ") && line.contains(" rehearsed=- "));
    } else {
        assert!(line.contains(" repair=100 "));
        assert!(protected.iter().all(|name| selected.contains(name)));
        selected.sort_unstable();
        assert!(line.contains(&format!(" rehearsed={} ", selected.join(","))));
        let data = fs::read_to_string(file).unwrap();
        let mut actual = Vec::new();
        for sample in data.lines() {
            let messages = auralis::sft::parse_conversation(sample).unwrap();
            assert_eq!(messages.len(), 2);
            actual.push((messages[0].content.clone(), messages[1].content.clone()));
        }
        actual.sort();
        expected.sort();
        assert_eq!(actual, expected);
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
    assert_eq!(report.lines().count(), 3 * (5 * 4 + 1));
    for seed in [7, 19, 41] {
        let root = dir.join(format!("seed-{seed}"));
        let scores = fs::read_to_string(root.join("scores.tsv")).unwrap();
        assert_eq!(scores.lines().count(), 1 + (2 * 5 + 1) * (4 + 6 + 7 + 8) + 2 * 8);
        let routes = fs::read_to_string(root.join("routes.tsv")).unwrap();
        assert_eq!(routes.lines().count(), 1 + 5 * (4 + 6 + 7 + 8) + 8);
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
        assert!(study::ask(&root, "Luma").unwrap()
            .starts_with("source=memory name=Luma answer=Z snapshot=4 round=3 id="));
        assert!(study::ask(&root, "Lum").unwrap().starts_with("source=none name=Lum "));
        let control = fs::read_to_string(root.join("without-luma.jsonl")).unwrap();
        assert_eq!(control.lines().count(), 6 * 4);
        assert!(!control.contains("Luma"));
        assert!(!control.contains("Sello 5 de"));
        let key = format!("c5 | seed={seed} mode=withheld round=4 parent=replay-3.bin ");
        let withheld = report.lines().find(|l| l.starts_with(&key)).unwrap();
        check_scores(withheld, &scores, &routes, 4, "withheld-4.bin");
        check_selection(&root, "withheld", 4, withheld);
        assert!(scores.lines().any(|row| row.starts_with("4\twithheld-4.bin\told\tLuma\tZ\t")));
        for mode in ["new_only", "replay", "selective", "uniform", "auto"] {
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
                check_scores(line, &scores, &routes, round, &parent);
                check_selection(&root, mode, round, line);
                if mode == "auto" {
                    check_rehearsal(&root, round, &scores, line);
                }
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
