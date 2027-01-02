//! Build routing flags from training cards before the first held-out question.
//! No target, test score or per-question correctness flag enters Session::query.
use super::hybrid::{self, Decision, Status};
use super::ledger::Ledger;
use super::recall::Recall;
use super::rehearsal::Audit;
use super::study::prompt;
use auralis::checkpoint;
use auralis::model::Gpt;
use auralis::sft_eval::greedy_reply;
use auralis::tokenizer::AnyTok;
use std::collections::BTreeMap;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const HEADER: &str = "round\tmodel\tid\tsource\treason\tconfidence\tqueried\tanswer\tcorrect\torigin\tlocal_id\traw_correct\n";

fn inspect(gpt: &Gpt, tok: &AnyTok, ledger: &Ledger) -> Result<Audit> {
    let mut misses = Audit::new();
    for e in ledger.active() {
        let mut count = 0;
        for card in 1..=4 {
            let question = prompt(&e.name, card);
            let tokens = tok.encode(&question);
            if tokens.len() + 12 > gpt.cfg.block || tok.decode(&tokens) != question {
                return Err("invalid or truncated audit card".into());
            }
            if greedy_reply(gpt, tok, &question, 12)? != e.answer {
                count += 1;
            }
        }
        misses.insert(e.name.clone(), count);
    }
    Ok(misses)
}

pub fn audit(dir: &Path, file: &str, ledger: &Ledger) -> Result<Audit> {
    let (gpt, tok) = checkpoint::load(dir.join(file))?;
    inspect(&gpt, &tok, ledger)
}

pub struct Session {
    gpt: Gpt,
    tok: AnyTok,
    index: Recall,
    status: BTreeMap<String, Status>,
}

impl Session {
    // At startup re-check the snapshot and audit the whole synthetic model.
    // The audit never depends on which name the caller will ask about.
    pub fn open(dir: &Path, file: &str, round: usize, ledger: &Ledger) -> Result<(Self, Audit)> {
        let index = Recall::open(dir, round)?;
        let (gpt, tok) = checkpoint::load(dir.join(file))?;
        let misses = inspect(&gpt, &tok, ledger)?;
        let status = ledger.active().map(|e| {
            let flags = Status { corrected: e.corrected, weak: misses[&e.name] != 0 };
            (e.name.clone(), flags)
        }).collect();
        Ok((Self { gpt, tok, index, status }, misses))
    }

    pub fn query(&self, name: &str) -> Result<Decision> {
        hybrid::answer(
            &self.gpt, &self.tok, &prompt(name, 5), name, &self.index,
            self.status.get(name).copied(),
        )
    }
}

/// Record the counterfactual raw reply and the actual decision on the same input.
/// Direct-index readback is a different control and does not count as a routed query.
pub fn measure(
    session: &Session, ledger: &Ledger, round: usize, model: &str, rows: &mut String,
) -> Result<(usize, String)> {
    let (mut raw_hits, mut hybrid_hits, mut queries, mut helped, mut harmed, mut abstained) =
        (0, 0, 0, 0, 0, 0);
    let (mut corrections, mut weak_keys, mut invalid, mut uncertain) = (0usize, 0usize, 0usize, 0usize);
    for e in ledger.active() {
        let d = session.query(&e.name)?;
        let raw_ok = d.raw == e.answer;
        let ok = d.answer.as_deref() == Some(e.answer.as_str());
        raw_hits += raw_ok as usize;
        hybrid_hits += ok as usize;
        queries += d.queried as usize;
        helped += (!raw_ok && ok) as usize;
        harmed += (raw_ok && !ok) as usize;
        abstained += d.answer.is_none() as usize;
        match d.reason {
            "corrected" => corrections += 1,
            "weak" => weak_keys += 1,
            "invalid" => invalid += 1,
            "uncertain" => uncertain += 1,
            "confident" => (),
            _ => return Err("unrecognized route for a registered key".into()),
        }
        let (origin, id) = match d.citation {
            Some((r, id)) if r == e.round => (r.to_string(), id.to_string()),
            Some(_) => return Err("hybrid cited a superseded lesson".into()),
            None => ("-".to_owned(), "-".to_owned()),
        };
        rows.push_str(&format!(
            "{round}\t{model}\t{}\t{}\t{}\t{:.10}\t{}\t{}\t{ok}\t{origin}\t{id}\t{raw_ok}\n",
            e.name, d.source, d.reason, d.confidence, d.queried, d.answer.as_deref().unwrap_or("-")
        ));
    }
    for name in ["Lum", "luma", "LumaX"] {
        let d = session.query(name)?;
        if d.answer.is_some() || d.queried || !d.raw.is_empty() || d.reason != "unknown" {
            return Err("hybrid answered an unknown key".into());
        }
    }
    let total = ledger.active().count();
    if queries != corrections + weak_keys + invalid + uncertain {
        return Err("unaccounted memory lookup".into());
    }
    Ok((raw_hits, format!(
        "hybrid={hybrid_hits}/{total} queries={queries} helped={helped} harmed={harmed} abstained={abstained} corrections={corrections} weak_keys={weak_keys} invalid={invalid} uncertain={uncertain}"
    )))
}
