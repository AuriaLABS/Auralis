//! ECA-2 experimental calibration and advisory response policy.
//! This is an offline single-token classifier, not an uncertainty oracle for
//! free-form replies. Evidence categories and digest identity are host assertions.
use super::{Digest, SelfState};

const MAX_VOCAB: usize = 65_536;
const MIN_CAL_ROWS: usize = 32;
const MAX_CAL_ROWS: usize = 4096;
const MAX_CANDIDATES: usize = 64;
const GRID: [f64; 9] = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaError {
    InvalidLogits,
    InvalidLabel,
    InvalidCalibrationSet,
    InvalidThreshold,
    InvalidCandidates,
    BindingMismatch,
    VocabularyMismatch,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CalibrationKey {
    model: Digest,
    tokenizer: Digest,
    config: Digest,
    policy: Digest,
}
impl CalibrationKey {
    pub fn from_state(s: SelfState) -> Self {
        Self {
            model: s.model(),
            tokenizer: s.tokenizer(),
            config: s.config(),
            policy: s.policy(),
        }
    }
}
/// Host-selected status of evidence for the specific question, NOT a neural estimate.
/// Supported means relevant evidence supplied, not proof of answer correctness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceStatus {
    Supported,
    Missing,
    Conflicting,
    Stale,
    Unverified,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Respond { token: usize },
    Verify,
    Abstain,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub prediction: usize,
    pub probability: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetaReport {
    pub estimate: Estimate,
    pub status: EvidenceStatus,
    pub decision: Decision,
}
/// Label from an independent held-out calibration set, not from inference or test.
pub struct CalibrationRow<'a> {
    pub logits: &'a [f32],
    pub target: usize,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Calibration {
    key: CalibrationKey,
    vocab: usize,
    temperature: f64,
    rows: usize,
}
impl Calibration {
    pub fn temperature(self) -> f64 {
        self.temperature
    }
    pub fn rows(self) -> usize {
        self.rows
    }
}
fn validate(logits: &[f32]) -> Result<(), MetaError> {
    if logits.len() < 2 || logits.len() > MAX_VOCAB || logits.iter().any(|v| !v.is_finite()) {
        Err(MetaError::InvalidLogits)
    } else {
        Ok(())
    }
}
fn top(logits: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i
        }
    }
    best
}
/// Stable full-vocabulary softmax. Convert to f64 before subtraction to avoid
/// overflow at finite f32 extremes. Lowest token id wins ties deterministically.
fn sum_exp(logits: &[f32], max: f64, t: f64) -> f64 {
    logits
        .iter()
        .map(|&v| ((f64::from(v) - max) / t).exp())
        .sum()
}
fn estimate_with(logits: &[f32], temperature: f64) -> Result<Estimate, MetaError> {
    validate(logits)?;
    let prediction = top(logits);
    let sum = sum_exp(logits, f64::from(logits[prediction]), temperature);
    Ok(Estimate {
        prediction,
        probability: 1.0 / sum,
    })
}
pub fn estimate_raw(logits: &[f32]) -> Result<Estimate, MetaError> {
    estimate_with(logits, 1.0)
}
/// Fit one predeclared scalar temperature by grid search on mean multiclass NLL.
/// No model mutation or gradient update. Does not read test labels. Caller must
/// ensure split independence and appropriate task distribution; key is host-provided.
pub fn fit(key: CalibrationKey, data: &[CalibrationRow<'_>]) -> Result<Calibration, MetaError> {
    if !(MIN_CAL_ROWS..=MAX_CAL_ROWS).contains(&data.len()) {
        return Err(MetaError::InvalidCalibrationSet);
    }
    let vocab = data[0].logits.len();
    let mut maxima = Vec::with_capacity(data.len());
    for r in data {
        validate(r.logits)?;
        if r.logits.len() != vocab {
            return Err(MetaError::VocabularyMismatch);
        }
        if r.target >= vocab {
            return Err(MetaError::InvalidLabel);
        }
        maxima.push(f64::from(r.logits[top(r.logits)]));
    }
    let mut best = (f64::INFINITY, 1.0);
    for t in GRID {
        let nll = data
            .iter()
            .zip(&maxima)
            .map(|(r, &m)| sum_exp(r.logits, m, t).ln() + (m - f64::from(r.logits[r.target])) / t)
            .sum::<f64>()
            / (data.len() as f64);
        // Prefer temperature 1 if scores tie, then the first fixed-grid candidate.
        if nll < best.0 || (nll == best.0 && t == 1.0) {
            best = (nll, t)
        }
    }
    Ok(Calibration {
        key,
        vocab,
        temperature: best.1,
        rows: data.len(),
    })
}
pub fn estimate(
    cal: Calibration,
    key: CalibrationKey,
    logits: &[f32],
) -> Result<Estimate, MetaError> {
    if key != cal.key {
        return Err(MetaError::BindingMismatch);
    }
    if logits.len() != cal.vocab {
        return Err(MetaError::VocabularyMismatch);
    }
    estimate_with(logits, cal.temperature)
}
/// Advisory only: never return a response token for absent/conflicting/stale/
/// unverified evidence, even at p=1. Never choose an alternative allowed token
/// by silently renormalizing over a subset. Nothing invokes verification or tools.
pub fn decide(
    cal: Calibration,
    key: CalibrationKey,
    logits: &[f32],
    status: EvidenceStatus,
    allowed: &[usize],
    threshold: f64,
) -> Result<MetaReport, MetaError> {
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(MetaError::InvalidThreshold);
    }
    if allowed.is_empty()
        || allowed.len() > MAX_CANDIDATES
        || allowed
            .iter()
            .enumerate()
            .any(|(i, &t)| t >= logits.len() || allowed[..i].contains(&t))
    {
        return Err(MetaError::InvalidCandidates);
    }
    let estimate = estimate(cal, key, logits)?;
    let decision = match status {
        EvidenceStatus::Missing => Decision::Abstain,
        EvidenceStatus::Conflicting | EvidenceStatus::Stale | EvidenceStatus::Unverified => {
            Decision::Verify
        }
        // A missing allowed candidate or insufficient confidence requests verification.
        EvidenceStatus::Supported
            if estimate.probability >= threshold && allowed.contains(&estimate.prediction) =>
        {
            Decision::Respond {
                token: estimate.prediction,
            }
        }
        EvidenceStatus::Supported => Decision::Verify,
    };
    Ok(MetaReport {
        estimate,
        status,
        decision,
    })
}
