//! C1 evidence gate for local release-check.
//!
//! v1.0 is "reproducible platform + C1 model published" (ROADMAP.md, Release).
//! This gate replaces the reasoning/code/memory/agent suites as the v1
//! capability gate: those suites belong to C3 and stay in `release_suites`.
//!
//! The snapshot copies the results of `docs/c1-evidence.md`; it does not
//! train, evaluate or invent scores.

use crate::release::{Gate, GateStatus};

pub const C1_RELEASE_SCHEMA_VERSION: u32 = 1;

/// Seeds that must finish below the bar, as in the C1 milestone.
pub const C1_MIN_SEEDS: usize = 3;

#[derive(Clone, Debug, PartialEq)]
pub struct C1Seed {
    pub seed: u64,
    /// Test loss (nats/token).
    pub test: f64,
    /// Published bar: test must be `<=` this.
    pub bar: f64,
    /// First 16 hex of the checkpoint's sha256.
    pub checkpoint: String,
    /// This seed's checkpoint is the one attached to the release.
    pub published: bool,
}

fn fail(detail: String) -> Gate {
    Gate {
        id: "c1_evidence",
        status: GateStatus::Fail,
        kind: "automated",
        detail,
    }
}

/// Absent snapshot → pending. Present: at least [`C1_MIN_SEEDS`] distinct
/// seeds, one shared bar, every test `<=` bar, and exactly one published
/// checkpoint. Anything else is fail-closed.
pub fn c1_evidence_gate(seeds: Option<&[C1Seed]>) -> Gate {
    let Some(seeds) = seeds else {
        return Gate {
            id: "c1_evidence",
            status: GateStatus::Pending,
            kind: "pending-external",
            detail: "C1 evidence not supplied; release-check does not invent scores".into(),
        };
    };
    if seeds.len() < C1_MIN_SEEDS {
        return fail(format!("{} seeds, need {C1_MIN_SEEDS}", seeds.len()));
    }
    let bar = seeds[0].bar;
    if seeds.iter().any(|s| s.bar != bar) {
        return fail("seeds disagree on the bar".into());
    }
    if let Some(s) = seeds.iter().find(|s| !(s.test <= bar)) {
        return fail(format!("seed {} test {} above bar {bar}", s.seed, s.test));
    }
    let published: Vec<&C1Seed> = seeds.iter().filter(|s| s.published).collect();
    if published.len() != 1 {
        return fail(format!("{} published checkpoints, need exactly 1", published.len()));
    }
    let worst = seeds.iter().map(|s| s.test).fold(f64::MIN, f64::max);
    Gate {
        id: "c1_evidence",
        status: GateStatus::Pass,
        kind: "automated",
        detail: format!(
            "{} seeds below bar {bar} (worst {worst}); published seed {} checkpoint {}",
            seeds.len(),
            published[0].seed,
            published[0].checkpoint
        ),
    }
}

/// Parse a supplied snapshot. Does not invent scores.
/// Line form: `seed=N test=F bar=F checkpoint=<16 hex> [published=true|false]`.
pub fn parse_c1(text: &str) -> Result<Vec<C1Seed>, String> {
    let mut seeds: Vec<C1Seed> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let n = i + 1;
        let (mut seed, mut test, mut bar, mut checkpoint) = (None, None, None, None);
        let mut published = false;
        for part in line.split_whitespace() {
            let (key, value) = part
                .split_once('=')
                .ok_or_else(|| format!("invalid c1 line {n}"))?;
            match key {
                "seed" => seed = Some(value.parse::<u64>().map_err(|_| format!("invalid seed on line {n}"))?),
                "test" => test = Some(parse_loss(value, "test", n)?),
                "bar" => bar = Some(parse_loss(value, "bar", n)?),
                "checkpoint" => {
                    if value.len() != 16 || !value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                        return Err(format!("checkpoint on line {n} must be 16 lowercase hex"));
                    }
                    checkpoint = Some(value.to_string());
                }
                "published" => {
                    published = match value {
                        "true" => true,
                        "false" => false,
                        _ => return Err(format!("invalid published on line {n}")),
                    }
                }
                other => return Err(format!("unknown c1 field {other}")),
            }
        }
        let seed = seed.ok_or_else(|| format!("c1 line {n} missing seed"))?;
        if seeds.iter().any(|s| s.seed == seed) {
            return Err(format!("duplicate seed {seed}"));
        }
        seeds.push(C1Seed {
            seed,
            test: test.ok_or_else(|| format!("seed {seed} missing test"))?,
            bar: bar.ok_or_else(|| format!("seed {seed} missing bar"))?,
            checkpoint: checkpoint.ok_or_else(|| format!("seed {seed} missing checkpoint"))?,
            published,
        });
    }
    Ok(seeds)
}

fn parse_loss(value: &str, key: &str, line: usize) -> Result<f64, String> {
    match value.parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err(format!("invalid {key} on line {line}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVIDENCE: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/release/v1.0/c1"));

    #[test]
    fn committed_snapshot_matches_c1_evidence_and_passes() {
        let seeds = parse_c1(EVIDENCE).unwrap();
        assert_eq!(c1_evidence_gate(Some(&seeds)).status, GateStatus::Pass);
        let doc = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/docs/c1-evidence.md"));
        assert!(doc.contains(&format!("test ≤ **{}**", seeds[0].bar)));
        for s in &seeds {
            let row = format!("| {} |", s.seed);
            let line = doc.lines().find(|l| l.starts_with(&row) && l.contains("cumple")).unwrap();
            assert!(line.contains(&format!("| {:.4} ±", s.test)), "seed {}", s.seed);
            assert!(line.contains(&format!("`{}`", s.checkpoint)), "seed {}", s.seed);
        }
    }

    #[test]
    fn gate_fails_closed() {
        assert_eq!(c1_evidence_gate(None).status, GateStatus::Pending);
        let good = parse_c1(EVIDENCE).unwrap();
        let mut two = good.clone();
        two.pop();
        assert_eq!(c1_evidence_gate(Some(&two)).status, GateStatus::Fail);
        let mut above = good.clone();
        above[1].test = above[1].bar + 0.001;
        assert_eq!(c1_evidence_gate(Some(&above)).status, GateStatus::Fail);
        let mut bars = good.clone();
        bars[2].bar += 0.1;
        assert_eq!(c1_evidence_gate(Some(&bars)).status, GateStatus::Fail);
        let mut none: Vec<C1Seed> = good.clone();
        none.iter_mut().for_each(|s| s.published = false);
        assert_eq!(c1_evidence_gate(Some(&none)).status, GateStatus::Fail);
        let mut both = good.clone();
        both.iter_mut().for_each(|s| s.published = true);
        assert_eq!(c1_evidence_gate(Some(&both)).status, GateStatus::Fail);
    }

    #[test]
    fn parser_rejects_bad_lines() {
        let ok = "seed=1 test=3.3 bar=3.6 checkpoint=0123456789abcdef\n";
        assert!(parse_c1(ok).is_ok());
        for bad in [
            "seed=1 test=3.3 bar=3.6\n",
            "seed=1 test=nan bar=3.6 checkpoint=0123456789abcdef\n",
            "seed=1 test=3.3 bar=3.6 checkpoint=0123\n",
            "seed=1 test=3.3 bar=3.6 checkpoint=0123456789ABCDEF\n",
            "seed=1 test=3.3 bar=3.6 checkpoint=0123456789abcdef score=1\n",
            "seed=1 test=3.3 bar=3.6 checkpoint=0123456789abcdef published=yes\n",
            "seed=1 test=3.3 bar=3.6 checkpoint=0123456789abcdef\nseed=1 test=3.3 bar=3.6 checkpoint=0123456789abcdef\n",
        ] {
            assert!(parse_c1(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn release_report_uses_c1_not_suites() {
        let root = std::env::temp_dir().join(format!("auralis-release-c1-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for rel in crate::release::DEFAULT_RELEASE_ARTIFACTS {
            let path = root.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "ok\n").unwrap();
        }
        crate::release_card::write_stub(&root);
        let good = parse_c1(EVIDENCE).unwrap();
        let mut bad = good.clone();
        bad[0].test = 9.0;
        let pending = crate::release::check_release(&root);
        let pass = crate::release::check_release_full(&root, None, None, None, None, Some(&good), None, None);
        let fail = crate::release::check_release_full(&root, None, None, None, None, Some(&bad), None, None);
        let _ = std::fs::remove_dir_all(&root);
        assert!(pending.gates.iter().any(|g| g.id == "c1_evidence" && g.status == GateStatus::Pending));
        assert!(!pending.gates.iter().any(|g| g.id == "suites_evals"));
        assert!(pass.automated_pass);
        assert!(!fail.automated_pass);
    }
}
