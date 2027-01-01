//! Compare the same probes before and after a candidate update.
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct Score {
    pub id: String,
    pub correct: bool,
    pub nll: f64,
}

#[derive(Debug, PartialEq)]
pub struct Decision {
    /// Previously correct answers lost on the old task.
    pub lost: usize,
    /// Previously incorrect answers learned on the new task.
    pub gained: usize,
    /// Permission for review only. Never promote a checkpoint here.
    pub eligible: bool,
}

fn index(scores: &[Score]) -> Result<BTreeMap<&str, &Score>, String> {
    if scores.is_empty() {
        return Err("empty evaluation group".into());
    }
    let mut by_id = BTreeMap::new();
    for score in scores {
        let id = score.id.as_str();
        if id.trim().is_empty() || id.trim() != id || by_id.insert(id, score).is_some() {
            return Err("invalid or duplicate evaluation ID".into());
        }
        if !score.nll.is_finite() || score.nll < 0.0 {
            return Err("invalid answer NLL".into());
        }
    }
    Ok(by_id)
}

// Sorted ID order makes both averages independent of input order. Updating
// the mean incrementally avoids summing large nonnegative losses to infinity.
fn mean(scores: &BTreeMap<&str, &Score>) -> f64 {
    let mut avg = 0.0;
    for (i, score) in scores.values().enumerate() {
        avg += (score.nll - avg) / (i + 1) as f64;
    }
    avg
}

pub fn compare(
    old_before: &[Score],
    old_after: &[Score],
    new_before: &[Score],
    new_after: &[Score],
) -> Result<Decision, String> {
    let (old, retained) = (index(old_before)?, index(old_after)?);
    let (new, updated) = (index(new_before)?, index(new_after)?);
    if !old.keys().eq(retained.keys()) || !new.keys().eq(updated.keys()) {
        return Err("evaluation IDs changed across the update".into());
    }
    if old.keys().any(|&id| new.contains_key(id)) {
        return Err("old and new evaluation IDs overlap".into());
    }

    // Both pairs of sorted maps now have identical keys in identical order.
    let lost = old.values().zip(retained.values())
        .filter(|(a, b)| a.correct && !b.correct).count();
    let gained = new.values().zip(updated.values())
        .filter(|(a, b)| !a.correct && b.correct).count();
    // A gain elsewhere cannot compensate for a single forgotten answer,
    // including answers already known on the new task.
    let eligible = old.values().any(|s| s.correct)
        && lost == 0
        && gained > 0
        && new.values().zip(updated.values()).all(|(a, b)| !a.correct || b.correct)
        && mean(&updated) < mean(&new);
    Ok(Decision { lost, gained, eligible })
}
