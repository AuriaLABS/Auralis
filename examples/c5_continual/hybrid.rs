//! Label-free routing at inference. Only the optional lookup can supply a stored answer.
use super::recall::{Hit, Recall};
use auralis::model::Gpt;
use auralis::sft_eval::greedy_reply;
use auralis::tokenizer::AnyTok;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const THRESHOLD: f64 = 0.90;
const MAX_REPLY: usize = 12;

#[derive(Clone, Copy)]
pub struct Status {
    pub corrected: bool,
    pub weak: bool,
}

#[derive(Debug)]
pub struct Decision {
    pub answer: Option<String>,
    pub source: &'static str,
    pub reason: &'static str,
    pub confidence: f64,
    pub citation: Option<(usize, u64)>,
    pub queried: bool,
    pub raw: String,
}

// Probability of the model's own top token, never of a supplied label.
// This is a routing heuristic for single-letter seals, not a calibration claim.
fn top_probability(row: &[f32]) -> Result<f64> {
    if row.is_empty() || !row.iter().all(|x| x.is_finite()) {
        return Err("invalid first-token logits".into());
    }
    let peak = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let mass: f64 = row.iter().map(|&x| (f64::from(x) - peak).exp()).sum();
    Ok(1.0 / mass)
}

fn route(
    status: Option<Status>,
    generate: impl FnOnce() -> Result<(String, f64)>,
    lookup: impl FnOnce() -> Result<Option<Hit>>,
) -> Result<Decision> {
    let mut result = Decision {
        answer: None, source: "none", reason: "unknown", confidence: 0.0,
        citation: None, queried: false, raw: String::new(),
    };
    let Some(status) = status else {
        return Ok(result);
    };
    let (raw, confidence) = generate()?;
    result.raw = raw;
    result.confidence = confidence;
    result.reason = if status.corrected {
        "corrected"
    } else if status.weak {
        "weak"
    } else if result.raw.len() != 1 || !result.raw.as_bytes()[0].is_ascii_uppercase() {
        "invalid"
    } else if confidence < THRESHOLD {
        "uncertain"
    } else {
        result.answer = Some(result.raw.clone());
        result.source = "model";
        result.reason = "confident";
        return Ok(result);
    };
    result.queried = true;
    if let Some(hit) = lookup()? {
        result.source = "memory";
        result.answer = Some(hit.answer);
        result.citation = Some((hit.round, hit.id));
    }
    Ok(result)
}

pub fn answer(
    gpt: &Gpt, tok: &AnyTok, prompt: &str, name: &str, index: &Recall, status: Option<Status>,
) -> Result<Decision> {
    route(status, || {
        let ids = tok.encode(prompt);
        if ids.is_empty() || ids.len() + MAX_REPLY > gpt.cfg.block || tok.decode(&ids) != prompt {
            return Err("invalid or truncated hybrid prompt".into());
        }
        let mut cache = gpt.new_kv_cache();
        let logits = gpt.prefill_kv_cache(&ids, &mut cache)?;
        let width = gpt.cfg.vocab;
        if logits.len() != ids.len() * width {
            return Err("unexpected shape for first-token logits".into());
        }
        let confidence = top_probability(&logits[logits.len() - width..])?;
        let raw = greedy_reply(gpt, tok, prompt, MAX_REPLY)?;
        Ok((raw, confidence))
    }, || index.lookup(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLEAN: Status = Status { corrected: false, weak: false };

    #[test]
    fn confidence_is_stable_and_rejects_bad_logits() {
        assert_eq!(top_probability(&[10000.0, 10000.0]).unwrap(), 0.5);
        assert_eq!(top_probability(&[-10000.0, -10000.0]).unwrap(), 0.5);
        assert!((top_probability(&[0.0, 1.0]).unwrap() - 0.73105858).abs() < 1e-7);
        assert!(top_probability(&[]).is_err());
        for bad in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            assert!(top_probability(&[0.0, bad]).is_err());
        }
    }

    #[test]
    fn unknown_skips_both_and_confident_mistakes_are_not_silently_fixed() {
        let unknown = route(None, || unreachable!(), || unreachable!()).unwrap();
        assert_eq!((unknown.source, unknown.reason), ("none", "unknown"));
        assert!(!unknown.queried && unknown.raw.is_empty() && unknown.answer.is_none());
        // Even when the evaluator expects Z, a confident R must stay wrong.
        let d = route(Some(CLEAN), || Ok(("R".into(), 0.90)), || unreachable!()).unwrap();
        assert_eq!((d.source, d.reason), ("model", "confident"));
        assert_eq!(d.answer.as_deref(), Some("R"));
        assert!(!d.queried && d.citation.is_none());
    }

    #[test]
    fn each_trigger_uses_one_cited_lookup() {
        for (status, raw, p, reason) in [
            (Status { corrected: true, weak: true }, "R", 0.99, "corrected"),
            (Status { weak: true, ..CLEAN }, "R", 1.0, "weak"),
            (CLEAN, "R", 0.899, "uncertain"),
            (CLEAN, "", 1.0, "invalid"),
            (CLEAN, "r", 1.0, "invalid"),
            (CLEAN, "ZZ", 1.0, "invalid"),
        ] {
            let d = route(Some(status), || Ok((raw.into(), p)), || {
                Ok(Some(Hit { answer: "Z".into(), round: 3, id: 8 }))
            }).unwrap();
            assert_eq!((d.source, d.reason, d.queried), ("memory", reason, true));
            assert_eq!(d.raw, raw);
            assert_eq!(d.answer.as_deref(), Some("Z"));
            assert_eq!(d.citation, Some((3, 8)));
        }
    }

    #[test]
    fn missing_hit_abstains_and_index_errors_propagate() {
        let generate = || -> Result<(String, f64)> { Ok(("R".into(), 0.5)) };
        let missing = route(Some(CLEAN), generate, || Ok(None)).unwrap();
        assert!(missing.queried && missing.citation.is_none() && missing.answer.is_none());
        assert_eq!(missing.source, "none");
        assert!(route(Some(CLEAN), generate, || Err("bad index".into())).is_err());
    }
}
