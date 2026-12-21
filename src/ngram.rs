//! Baselines n-grama sobre los mismos tokens BPE que ve el modelo.
//!
//! Sirven de referencia para la pérdida de validation/test del transformer:
//! una pérdida que no baja de un trigrama no demuestra que el modelo use el
//! contexto. Interpolación Jelinek-Mercer:
//!
//! - `p1(t) = (c(t) + 1) / (N + V)`
//! - `p2(t|a) = l2 · c(a,t)/c(a) + (1 - l2) · p1(t)`, o `p1(t)` si `c(a) = 0`
//! - `p3(t|a,b) = l3 · c(a,b,t)/c(a,b) + (1 - l3) · p2(t|b)`, o `p2(t|b)` si `c(a,b) = 0`
//!
//! Cada nivel es una mezcla de distribuciones normalizadas, así que suma 1
//! sobre el vocabulario. `l2` y `l3` se eligen en validation y se reportan
//! en test. Contadores solo de train.

use std::collections::HashMap;

/// Pesos que se prueban para `l2` y `l3`.
pub const LAMBDA_GRID: [f64; 19] = [
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
];

#[derive(Clone, Debug)]
pub struct NgramCounts {
    vocab: usize,
    total: u64,
    uni: Vec<u64>,
    bi_ctx: HashMap<usize, u64>,
    bi: HashMap<(usize, usize), u64>,
    tri_ctx: HashMap<(usize, usize), u64>,
    tri: HashMap<(usize, usize, usize), u64>,
}

impl NgramCounts {
    /// Cuenta unigramas, bigramas y trigramas de `train`.
    pub fn fit(train: &[usize], vocab: usize) -> Result<Self, &'static str> {
        if vocab == 0 {
            return Err("ngram vocab must be positive");
        }
        if train.iter().any(|&t| t >= vocab) {
            return Err("ngram train token is outside vocabulary");
        }
        let mut c = Self {
            vocab,
            total: train.len() as u64,
            uni: vec![0; vocab],
            bi_ctx: HashMap::new(),
            bi: HashMap::new(),
            tri_ctx: HashMap::new(),
            tri: HashMap::new(),
        };
        for (i, &t) in train.iter().enumerate() {
            c.uni[t] += 1;
            if i >= 1 {
                let a = train[i - 1];
                *c.bi_ctx.entry(a).or_default() += 1;
                *c.bi.entry((a, t)).or_default() += 1;
            }
            if i >= 2 {
                let (a, b) = (train[i - 2], train[i - 1]);
                *c.tri_ctx.entry((a, b)).or_default() += 1;
                *c.tri.entry((a, b, t)).or_default() += 1;
            }
        }
        Ok(c)
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn p1(&self, t: usize) -> f64 {
        (self.uni[t] as f64 + 1.0) / (self.total as f64 + self.vocab as f64)
    }

    pub fn p2(&self, a: usize, t: usize, l2: f64) -> f64 {
        let base = self.p1(t);
        match self.bi_ctx.get(&a) {
            Some(&ctx) if ctx > 0 => {
                let ml = *self.bi.get(&(a, t)).unwrap_or(&0) as f64 / ctx as f64;
                l2 * ml + (1.0 - l2) * base
            }
            _ => base,
        }
    }

    pub fn p3(&self, a: usize, b: usize, t: usize, l2: f64, l3: f64) -> f64 {
        let base = self.p2(b, t, l2);
        match self.tri_ctx.get(&(a, b)) {
            Some(&ctx) if ctx > 0 => {
                let ml = *self.tri.get(&(a, b, t)).unwrap_or(&0) as f64 / ctx as f64;
                l3 * ml + (1.0 - l3) * base
            }
            _ => base,
        }
    }

    /// Pérdida media (nats/token) prediciendo `tokens[1..]`, igual que
    /// `eval::evaluate_tokens_reference`. `order` es 1, 2 o 3. El contexto
    /// no cruza el inicio del split.
    pub fn mean_loss(&self, tokens: &[usize], order: usize, l2: f64, l3: f64) -> Result<f64, &'static str> {
        if !(1..=3).contains(&order) {
            return Err("ngram order must be 1, 2 or 3");
        }
        if tokens.len() < 2 {
            return Err("ngram evaluation needs at least two tokens");
        }
        if tokens.iter().any(|&t| t >= self.vocab) {
            return Err("ngram evaluation token is outside vocabulary");
        }
        let mut nll = 0.0;
        for i in 1..tokens.len() {
            let t = tokens[i];
            let p = match order {
                1 => self.p1(t),
                2 => self.p2(tokens[i - 1], t, l2),
                _ if i >= 2 => self.p3(tokens[i - 2], tokens[i - 1], t, l2, l3),
                _ => self.p2(tokens[i - 1], t, l2),
            };
            nll -= p.ln();
        }
        Ok(nll / (tokens.len() - 1) as f64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramReport {
    pub unigram_validation: f64,
    pub unigram_test: f64,
    pub bigram_validation: f64,
    pub bigram_test: f64,
    pub trigram_validation: f64,
    pub trigram_test: f64,
    pub lambda2: f64,
    pub lambda3: f64,
}

impl NgramReport {
    pub fn line(&self) -> String {
        format!(
            "ngram_baseline | unigram_validation_loss={:.6} unigram_test_loss={:.6} bigram_validation_loss={:.6} bigram_test_loss={:.6} trigram_validation_loss={:.6} trigram_test_loss={:.6} lambda2={:.2} lambda3={:.2}",
            self.unigram_validation,
            self.unigram_test,
            self.bigram_validation,
            self.bigram_test,
            self.trigram_validation,
            self.trigram_test,
            self.lambda2,
            self.lambda3,
        )
    }
}

/// Ajusta en `train`, elige `l2` (bigrama) y después `l3` (trigrama) en
/// `validation`, y reporta los tres órdenes en validation y test.
pub fn baseline_report(
    train: &[usize],
    validation: &[usize],
    test: &[usize],
    vocab: usize,
) -> Result<NgramReport, &'static str> {
    let c = NgramCounts::fit(train, vocab)?;
    let pick = |order: usize, fixed_l2: f64| -> Result<(f64, f64), &'static str> {
        let mut best = (f64::INFINITY, LAMBDA_GRID[0]);
        for &l in &LAMBDA_GRID {
            let (l2, l3) = if order == 2 { (l, 0.0) } else { (fixed_l2, l) };
            let loss = c.mean_loss(validation, order, l2, l3)?;
            if loss < best.0 {
                best = (loss, l);
            }
        }
        Ok(best)
    };
    let (bigram_validation, lambda2) = pick(2, 0.0)?;
    let (trigram_validation, lambda3) = pick(3, lambda2)?;
    Ok(NgramReport {
        unigram_validation: c.mean_loss(validation, 1, 0.0, 0.0)?,
        unigram_test: c.mean_loss(test, 1, 0.0, 0.0)?,
        bigram_validation,
        bigram_test: c.mean_loss(test, 2, lambda2, 0.0)?,
        trigram_validation,
        trigram_test: c.mean_loss(test, 3, lambda2, lambda3)?,
        lambda2,
        lambda3,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> Vec<usize> {
        // "a b c a b c ... a b d" sobre vocab 5 (4 nunca aparece).
        let mut v = Vec::new();
        for _ in 0..20 {
            v.extend_from_slice(&[0, 1, 2]);
        }
        v.extend_from_slice(&[0, 1, 3]);
        v
    }

    #[test]
    fn every_order_is_a_distribution_over_the_vocab() {
        let c = NgramCounts::fit(&corpus(), 5).unwrap();
        for &(a, b) in &[(0, 1), (2, 0), (4, 4), (3, 0)] {
            let s1: f64 = (0..5).map(|t| c.p1(t)).sum();
            let s2: f64 = (0..5).map(|t| c.p2(b, t, 0.7)).sum();
            let s3: f64 = (0..5).map(|t| c.p3(a, b, t, 0.7, 0.6)).sum();
            assert!((s1 - 1.0).abs() < 1e-12);
            assert!((s2 - 1.0).abs() < 1e-12, "p2 sum {s2}");
            assert!((s3 - 1.0).abs() < 1e-12, "p3 sum {s3}");
        }
    }

    #[test]
    fn unseen_token_keeps_positive_probability() {
        let c = NgramCounts::fit(&corpus(), 5).unwrap();
        assert!(c.p1(4) > 0.0);
        assert!(c.p3(0, 1, 4, 0.9, 0.9) > 0.0);
    }

    #[test]
    fn more_context_helps_on_a_predictable_sequence() {
        let train = corpus();
        let held = [0, 1, 2, 0, 1, 2, 0, 1, 2];
        let r = baseline_report(&train, &held, &held, 5).unwrap();
        assert!(r.bigram_validation < r.unigram_validation);
        assert!(r.trigram_validation <= r.bigram_validation);
        assert!(LAMBDA_GRID.contains(&r.lambda2));
        assert!(LAMBDA_GRID.contains(&r.lambda3));
    }

    #[test]
    fn unigram_matches_closed_form() {
        let c = NgramCounts::fit(&[0, 0, 1], 2).unwrap();
        // p1(0) = 3/5, p1(1) = 2/5; target is tokens[1..] = [0, 1].
        let want = -((3.0f64 / 5.0).ln() + (2.0f64 / 5.0).ln()) / 2.0;
        assert!((c.mean_loss(&[0, 0, 1], 1, 0.0, 0.0).unwrap() - want).abs() < 1e-12);
    }

    #[test]
    fn invalid_inputs_fail_closed() {
        assert!(NgramCounts::fit(&[0, 5], 5).is_err());
        assert!(NgramCounts::fit(&[0], 0).is_err());
        let c = NgramCounts::fit(&corpus(), 5).unwrap();
        assert!(c.mean_loss(&[0], 1, 0.0, 0.0).is_err());
        assert!(c.mean_loss(&[0, 9], 1, 0.0, 0.0).is_err());
        assert!(c.mean_loss(&[0, 1], 4, 0.0, 0.0).is_err());
    }
}
