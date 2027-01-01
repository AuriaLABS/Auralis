//! Fixed-size rehearsal sets, selected before the reserved probe runs.
use super::ledger::Entry;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};

const BUDGET: usize = 2;

pub enum Policy {
    Uniform(u64),
    Selective,
}

pub fn choose<'a>(
    eligible: impl Iterator<Item = &'a Entry>,
    policy: Policy,
    mut training_loss: impl FnMut(&Entry) -> Result<f64, Box<dyn std::error::Error>>,
) -> Result<Vec<&'a Entry>, Box<dyn std::error::Error>> {
    let mut items: Vec<_> = eligible.collect();
    items.sort_by(|a, b| a.name.cmp(&b.name));
    match policy {
        Policy::Uniform(seed) => items.shuffle(&mut StdRng::seed_from_u64(seed)),
        Policy::Selective => {
            let mut rows = Vec::new();
            for entry in items {
                let loss = training_loss(entry)?;
                if !loss.is_finite() || loss < 0.0 {
                    return Err("invalid training loss for rehearsal".into());
                }
                rows.push((entry, loss));
            }
            rows.sort_by(|(a, x), (b, y)| {
                b.corrected.cmp(&a.corrected)
                    .then_with(|| y.total_cmp(x))
                    .then_with(|| a.name.cmp(&b.name))
            });
            items = rows.into_iter().map(|(entry, _)| entry).collect();
        }
    }
    items.truncate(BUDGET);
    // Keep lesson order identical when the policies select the same facts.
    items.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(items)
}
