//! ECA-2.1: experimental risk certification of a frozen, family-scoped filter.
//! Statistical claims require independent representative labelled draws, a frozen
//! model and fixed policy. Host must enforce split independence and family routing.
use super::{metacognition as m, Digest};

pub const THRESHOLD: f64 = 0.8;
pub const RISK_LIMIT: f64 = 0.05;
pub const ALPHA: f64 = 0.005;
const MAX_ROWS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    Confidence,
    FamilyOnly,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiskSummary {
    pub selected: usize,
    pub errors: usize,
    pub upper: f64,
}
impl RiskSummary {
    pub fn passes(self) -> bool {
        self.selected > 0 && self.upper <= RISK_LIMIT
    }
}
// Invert P_p(X <= k) = alpha by bisection. Stable log-sum-exp recurrence.
pub fn upper_bound(n: usize, k: usize) -> Option<f64> {
    if n > MAX_ROWS || k > n {
        return None;
    }
    if n == 0 || k == n {
        return Some(1.0);
    }
    if k == 0 {
        return Some(-(ALPHA.ln() / n as f64).exp_m1());
    }
    let log_cdf = |p: f64| {
        let q = (-p).ln_1p();
        let mut term = n as f64 * q;
        let mut sum = term;
        for i in 1..=k {
            term += (((n - i + 1) as f64) / (i as f64)).ln() + p.ln() - q;
            let max = sum.max(term);
            sum = max + ((sum - max).exp() + (term - max).exp()).ln();
        }
        sum
    };
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if mid == lo || mid == hi {
            break;
        }
        if log_cdf(mid) > ALPHA.ln() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(hi)
}

#[derive(Debug, Clone)]
pub struct CertifiedFilter {
    family: Digest,
    key: m::CalibrationKey,
    calibration: m::Calibration,
    allowed: Vec<usize>,
    mode: Filter,
    risk: RiskSummary,
}
impl CertifiedFilter {
    pub fn risk(&self) -> RiskSummary {
        self.risk
    }
    /// Family, model/config/tokenizer/policy, and candidate set are bound at fit.
    /// No tool execution; missing/suspect evidence remains fail closed.
    pub fn decide(
        &self,
        family: Digest,
        key: m::CalibrationKey,
        logits: &[f32],
        status: m::EvidenceStatus,
    ) -> Result<m::MetaReport, m::MetaError> {
        if family != self.family || key != self.key {
            return Err(m::MetaError::BindingMismatch);
        }
        let mut report = m::decide(
            self.calibration,
            key,
            logits,
            status,
            &self.allowed,
            threshold(self.mode),
        )?;
        if !self.risk.passes() && matches!(report.decision, m::Decision::Respond { .. }) {
            report.decision = m::Decision::Verify;
        }
        Ok(report)
    }
}
fn threshold(mode: Filter) -> f64 {
    match mode {
        Filter::Confidence => THRESHOLD,
        Filter::FamilyOnly => 0.0,
    }
}
/// Fit temperature on one split; certify the immutable selection rule on another.
/// Rows must be supported evidence only. Caller attests independence, and must
/// invalidate on distribution or policy changes. Failed certification never responds.
pub fn certify(
    family: Digest,
    key: m::CalibrationKey,
    allowed: &[usize],
    mode: Filter,
    fit_rows: &[m::CalibrationRow<'_>],
    risk_rows: &[m::CalibrationRow<'_>],
) -> Result<CertifiedFilter, m::MetaError> {
    if risk_rows.is_empty() || risk_rows.len() > MAX_ROWS {
        return Err(m::MetaError::InvalidCalibrationSet);
    }
    let cal = m::fit(key, fit_rows)?;
    let (mut selected, mut errors) = (0, 0);
    for row in risk_rows {
        if row.target >= row.logits.len() || !allowed.contains(&row.target) {
            return Err(m::MetaError::InvalidLabel);
        }
        let r = m::decide(
            cal,
            key,
            row.logits,
            m::EvidenceStatus::Supported,
            allowed,
            threshold(mode),
        )?;
        if let m::Decision::Respond { token } = r.decision {
            selected += 1;
            errors += usize::from(token != row.target);
        }
    }
    Ok(CertifiedFilter {
        family,
        key,
        calibration: cal,
        allowed: allowed.to_vec(),
        mode,
        risk: RiskSummary {
            selected,
            errors,
            upper: upper_bound(selected, errors).unwrap(),
        },
    })
}
