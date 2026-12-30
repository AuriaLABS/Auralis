//! Baseline n-grama de orden alto (hasta 5) para el listón de C2.
//!
//! Misma interpolación Jelinek-Mercer que [`crate::ngram`], extendida por
//! recursión:
//!
//! - `p1(t) = (c(t) + 1) / (N + V)`
//! - `pn(t|h) = ln · c(h,t)/c(h) + (1 - ln) · p(n-1)(t|h')`, o
//!   `p(n-1)(t|h')` si `c(h) = 0`, con `h'` la historia sin su token más
//!   antiguo.
//!
//! Con orden 3 da lo mismo que [`crate::ngram`]. Lo que cambia es cómo se
//! cuenta: en vez de tablas hash, cada orden es un array ordenado de claves
//! empaquetadas (los `n` tokens en `n · bits` bits de un `u64`, o de un
//! `u128` cuando no caben, como un 5-grama de más de 4096 tokens) con su
//! cuenta, y se busca por bisección. Así un 5-grama sobre 100 M tokens cabe
//! en unos pocos GB y se puede calcular en la misma máquina que entrena.
//!
//! `c(h)`, las veces que `h` va seguida de algún token en train, es la
//! cuenta de `h` como (n-1)-grama menos uno si `h` es el final de train: no
//! hace falta una tabla aparte. Los `ln` se eligen en validation de menor a
//! mayor orden, cada uno con los anteriores fijados, y se reportan en test.
//! El contexto no cruza el inicio del split.

use crate::ngram::LAMBDA_GRID;

/// Orden máximo admitido.
pub const MAX_ORDER: usize = 5;

/// Cuentas de un orden: claves ordenadas sin repetir y su número de apariciones.
#[derive(Clone, Debug, Default)]
struct Keyed<K> {
    keys: Vec<K>,
    counts: Vec<u32>,
}

impl<K: Ord + Copy> Keyed<K> {
    fn build(mut keys: Vec<K>) -> Self {
        keys.sort_unstable();
        let mut out = Keyed {
            keys: Vec::new(),
            counts: Vec::new(),
        };
        let mut i = 0;
        while i < keys.len() {
            let k = keys[i];
            let mut j = i + 1;
            while j < keys.len() && keys[j] == k {
                j += 1;
            }
            out.keys.push(k);
            out.counts.push((j - i) as u32);
            i = j;
        }
        out.keys.shrink_to_fit();
        out.counts.shrink_to_fit();
        out
    }

    fn get(&self, key: K) -> u64 {
        match self.keys.binary_search(&key) {
            Ok(i) => self.counts[i] as u64,
            Err(_) => 0,
        }
    }
}

/// Un orden: claves de 64 bits si los `n` tokens caben, de 128 si no (por
/// ejemplo un 5-grama de un vocabulario de más de 4096 tokens).
#[derive(Clone, Debug)]
enum Table {
    Narrow(Keyed<u64>),
    Wide(Keyed<u128>),
}

impl Table {
    fn build(train: &[u16], n: usize, bits: u32) -> Self {
        let windows = || train.windows(n);
        if n as u32 * bits <= 64 {
            Table::Narrow(Keyed::build(windows().map(|w| pack(w, bits)).collect()))
        } else {
            Table::Wide(Keyed::build(
                windows().map(|w| pack_wide(w, bits)).collect(),
            ))
        }
    }

    fn get(&self, gram: &[u16], bits: u32) -> u64 {
        match self {
            Table::Narrow(t) => t.get(pack(gram, bits)),
            Table::Wide(t) => t.get(pack_wide(gram, bits)),
        }
    }

    fn len(&self) -> usize {
        match self {
            Table::Narrow(t) => t.keys.len(),
            Table::Wide(t) => t.keys.len(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct NgramTables {
    vocab: usize,
    bits: u32,
    order: usize,
    total: u64,
    uni: Vec<u64>,
    /// `tables[n - 2]`: cuentas de los n-gramas, `n` en `2..=order`.
    tables: Vec<Table>,
    /// Los últimos `order - 1` tokens de train (o menos, si train es corto).
    tail: Vec<u16>,
}

/// Bits por token para empaquetar un vocabulario de `vocab` tokens.
fn bits_for(vocab: usize) -> u32 {
    (usize::BITS - (vocab.max(2) - 1).leading_zeros()).max(1)
}

impl NgramTables {
    /// Cuenta los n-gramas de `train` hasta `order`.
    pub fn fit(train: &[u16], vocab: usize, order: usize) -> Result<Self, String> {
        if vocab == 0 {
            return Err("ngram vocab must be positive".into());
        }
        if !(1..=MAX_ORDER).contains(&order) {
            return Err(format!("ngram order must be between 1 and {MAX_ORDER}"));
        }
        let bits = bits_for(vocab);
        if train.len() > u32::MAX as usize {
            return Err("ngram train too long for u32 counts".into());
        }
        if train.iter().any(|&t| t as usize >= vocab) {
            return Err("ngram train token is outside vocabulary".into());
        }
        let mut uni = vec![0u64; vocab];
        for &t in train {
            uni[t as usize] += 1;
        }
        let mut tables = Vec::new();
        for n in 2..=order {
            tables.push(Table::build(train, n, bits));
        }
        let tail = train[train.len().saturating_sub(order.saturating_sub(1))..].to_vec();
        Ok(Self {
            vocab,
            bits,
            order,
            total: train.len() as u64,
            uni,
            tables,
            tail,
        })
    }

    pub fn order(&self) -> usize {
        self.order
    }

    /// n-gramas distintos de cada orden, de 1 a `order`.
    pub fn distinct(&self) -> Vec<usize> {
        let mut v = vec![self.uni.iter().filter(|&&c| c > 0).count()];
        v.extend(self.tables.iter().map(Table::len));
        v
    }

    fn count(&self, gram: &[u16]) -> u64 {
        match gram.len() {
            0 => self.total,
            1 => self.uni[gram[0] as usize],
            n => self.tables[n - 2].get(gram, self.bits),
        }
    }

    /// Veces que `h` va seguida de un token en train.
    fn context_count(&self, h: &[u16]) -> u64 {
        let c = self.count(h);
        let at_end = self.tail.len() >= h.len() && self.tail[self.tail.len() - h.len()..] == *h;
        c - u64::from(at_end && c > 0)
    }

    fn p1(&self, t: u16) -> f64 {
        (self.uni[t as usize] as f64 + 1.0) / (self.total as f64 + self.vocab as f64)
    }

    /// Probabilidad interpolada de `t` tras `hist` (los tokens más recientes
    /// al final), con `lambdas[n - 2]` para el orden `n`. El orden efectivo
    /// es `min(order, hist.len() + 1, lambdas.len() + 1)`.
    pub fn prob(&self, hist: &[u16], t: u16, lambdas: &[f64]) -> f64 {
        let top = self.order.min(hist.len() + 1).min(lambdas.len() + 1);
        let mut p = self.p1(t);
        for n in 2..=top {
            if let Some(ml) = self.ml(&hist[hist.len() - (n - 1)..], t) {
                let l = lambdas[n - 2];
                p = l * ml + (1.0 - l) * p;
            }
        }
        p
    }

    fn ml(&self, h: &[u16], t: u16) -> Option<f64> {
        let ctx = self.context_count(h);
        if ctx == 0 {
            return None;
        }
        let mut gram = h.to_vec();
        gram.push(t);
        Some(self.count(&gram) as f64 / ctx as f64)
    }

    /// Lo que no depende de los `ln` para cada posición de `tokens[1..]`:
    /// `p1` y la estimación de máxima verosimilitud de cada orden.
    fn precompute(&self, tokens: &[u16]) -> Result<Precomputed, String> {
        if tokens.len() < 2 {
            return Err("ngram evaluation needs at least two tokens".into());
        }
        if tokens.iter().any(|&t| t as usize >= self.vocab) {
            return Err("ngram evaluation token is outside vocabulary".into());
        }
        let higher = self.order - 1;
        let positions = tokens.len() - 1;
        let mut p1 = Vec::with_capacity(positions);
        let mut ml = vec![f32::NAN; positions * higher];
        for i in 1..tokens.len() {
            let t = tokens[i];
            p1.push(self.p1(t));
            let top = self.order.min(i + 1);
            for n in 2..=top {
                if let Some(v) = self.ml(&tokens[i + 1 - n..i], t) {
                    ml[(i - 1) * higher + n - 2] = v as f32;
                }
            }
        }
        Ok(Precomputed { p1, ml, higher })
    }
}

fn pack(gram: &[u16], bits: u32) -> u64 {
    gram.iter().fold(0u64, |k, &t| (k << bits) | t as u64)
}

fn pack_wide(gram: &[u16], bits: u32) -> u128 {
    gram.iter().fold(0u128, |k, &t| (k << bits) | t as u128)
}

struct Precomputed {
    p1: Vec<f64>,
    ml: Vec<f32>,
    higher: usize,
}

impl Precomputed {
    /// Pérdida media (nats/token) usando los órdenes `2..=lambdas.len() + 1`.
    fn loss(&self, lambdas: &[f64]) -> f64 {
        let mut nll = 0.0;
        for (pos, &base) in self.p1.iter().enumerate() {
            let row = &self.ml[pos * self.higher..pos * self.higher + lambdas.len()];
            let mut p = base;
            for (&ml, &l) in row.iter().zip(lambdas) {
                if !ml.is_nan() {
                    p = l * ml as f64 + (1.0 - l) * p;
                }
            }
            nll -= p.ln();
        }
        nll / self.p1.len() as f64
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NgramNReport {
    pub order: usize,
    pub fit_tokens: usize,
    /// Pérdida de cada orden `1..=order`.
    pub validation: Vec<f64>,
    pub test: Vec<f64>,
    /// `lambdas[n - 2]` para el orden `n`.
    pub lambdas: Vec<f64>,
    pub distinct: Vec<usize>,
}

impl NgramNReport {
    pub fn line(&self) -> String {
        let mut s = format!(
            "ngram_n | order={} fit_tokens={}",
            self.order, self.fit_tokens
        );
        for n in 1..=self.order {
            s += &format!(
                " n{n}_validation_loss={:.6} n{n}_test_loss={:.6}",
                self.validation[n - 1],
                self.test[n - 1]
            );
        }
        let ls: Vec<String> = self.lambdas.iter().map(|l| format!("{l:.2}")).collect();
        let ds: Vec<String> = self.distinct.iter().map(|d| d.to_string()).collect();
        s += &format!(
            " lambdas={} distinct={}",
            if ls.is_empty() {
                "-".into()
            } else {
                ls.join(",")
            },
            ds.join(",")
        );
        s
    }
}

/// Ajusta en `train`, elige cada `ln` en `validation` y reporta todos los
/// órdenes en validation y test.
pub fn baseline_report(
    train: &[u16],
    validation: &[u16],
    test: &[u16],
    vocab: usize,
    order: usize,
) -> Result<NgramNReport, String> {
    let c = NgramTables::fit(train, vocab, order)?;
    let val = c.precompute(validation)?;
    let tst = c.precompute(test)?;
    let mut lambdas = Vec::new();
    let mut validation_loss = vec![val.loss(&[])];
    for _ in 2..=order {
        let mut best = (f64::INFINITY, LAMBDA_GRID[0]);
        for &l in &LAMBDA_GRID {
            lambdas.push(l);
            let loss = val.loss(&lambdas);
            lambdas.pop();
            if loss < best.0 {
                best = (loss, l);
            }
        }
        lambdas.push(best.1);
        validation_loss.push(best.0);
    }
    let test_loss = (1..=order).map(|n| tst.loss(&lambdas[..n - 1])).collect();
    Ok(NgramNReport {
        order,
        fit_tokens: train.len(),
        validation: validation_loss,
        test: test_loss,
        lambdas,
        distinct: c.distinct(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ngram;

    fn corpus() -> Vec<u16> {
        let mut v = Vec::new();
        for i in 0..40u16 {
            v.extend_from_slice(&[0, 1, 2, (i % 3) + 3, 1, 2]);
        }
        v.extend_from_slice(&[0, 1, 6]);
        v
    }

    fn usize_of(v: &[u16]) -> Vec<usize> {
        v.iter().map(|&t| t as usize).collect()
    }

    #[test]
    fn every_order_is_a_distribution_over_the_vocab() {
        let c = NgramTables::fit(&corpus(), 8, 5).unwrap();
        let lambdas = [0.7, 0.6, 0.5, 0.4];
        for hist in [
            &[0u16, 1, 2, 3][..],
            &[7, 7, 7, 7],
            &[2, 3, 1, 2],
            &[1, 6],
            &[],
        ] {
            let s: f64 = (0..8).map(|t| c.prob(hist, t, &lambdas)).sum();
            assert!((s - 1.0).abs() < 1e-12, "suma {s} tras {hist:?}");
        }
    }

    #[test]
    fn order_three_matches_the_trigram_baseline() {
        let train = corpus();
        let held: Vec<u16> = [0, 1, 2, 4, 1, 2, 0, 1, 2, 3, 1, 6, 7, 0, 1].to_vec();
        let old = ngram::baseline_report(&usize_of(&train), &usize_of(&held), &usize_of(&held), 8)
            .unwrap();
        let new = baseline_report(&train, &held, &held, 8, 3).unwrap();
        assert_eq!(new.lambdas, vec![old.lambda2, old.lambda3]);
        for (a, b) in [
            (new.validation[0], old.unigram_validation),
            (new.validation[1], old.bigram_validation),
            (new.validation[2], old.trigram_validation),
            (new.test[2], old.trigram_test),
        ] {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn context_counts_match_the_trigram_tables() {
        // Mismas p3 que ngram::NgramCounts, que guarda c(h) aparte.
        let train = corpus();
        let old = ngram::NgramCounts::fit(&usize_of(&train), 8).unwrap();
        let new = NgramTables::fit(&train, 8, 3).unwrap();
        for a in 0..8u16 {
            for b in 0..8u16 {
                for t in 0..8u16 {
                    let p_old = old.p3(a as usize, b as usize, t as usize, 0.6, 0.7);
                    let p_new = new.prob(&[a, b], t, &[0.6, 0.7]);
                    assert!((p_old - p_new).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn longer_context_helps_on_a_long_pattern() {
        // El token tras «x 1 2» depende de x, dos posiciones antes del 1.
        let train = corpus();
        let held: Vec<u16> = train[..120].to_vec();
        let r = baseline_report(&train, &held, &held, 8, 5).unwrap();
        assert!(r.validation[3] < r.validation[2], "{:?}", r.validation);
        assert!(r.validation[4] <= r.validation[3] + 1e-12);
        assert_eq!(r.lambdas.len(), 4);
        assert_eq!(r.distinct.len(), 5);
        assert!(r
            .line()
            .starts_with("ngram_n | order=5 fit_tokens=243 n1_validation_loss="));
    }

    #[test]
    fn invalid_inputs_fail_closed() {
        assert!(NgramTables::fit(&[0, 5], 5, 3).is_err());
        assert!(NgramTables::fit(&[0], 0, 3).is_err());
        assert!(NgramTables::fit(&[0, 1], 4, 6).is_err());
        // 5 tokens de 16 bits no caben en un u64: van en claves de 128 bits.
        assert!(NgramTables::fit(&[0, 1], 40_000, 5).is_ok());
        assert!(NgramTables::fit(&[0, 1], 40_000, 4).is_ok());
        let c = NgramTables::fit(&corpus(), 8, 3).unwrap();
        assert!(c.precompute(&[0]).is_err());
        assert!(c.precompute(&[0, 9]).is_err());
    }

    /// Con claves de 128 bits (vocabulario de 6292, 13 bits por token, como
    /// C2) el 5-grama da lo mismo que con el corpus en un vocabulario pequeño.
    #[test]
    fn wide_keys_match_narrow_keys() {
        let train = corpus();
        let narrow = NgramTables::fit(&train, 8, 5).unwrap();
        let wide = NgramTables::fit(&train, 6292, 5).unwrap();
        assert!(matches!(narrow.tables[3], Table::Narrow(_)));
        assert!(matches!(wide.tables[3], Table::Wide(_)));
        assert_eq!(narrow.distinct()[1..], wide.distinct()[1..]);
        for gram in train.windows(5).take(50) {
            assert_eq!(narrow.count(gram), wide.count(gram));
            assert_eq!(narrow.count(&gram[..4]), wide.count(&gram[..4]));
        }
        assert_eq!(wide.count(&[7, 7, 7, 7, 7]), narrow.count(&[7, 7, 7, 7, 7]));
    }

    #[test]
    fn packing_width() {
        assert_eq!(bits_for(2), 1);
        assert_eq!(bits_for(4096), 12);
        assert_eq!(bits_for(4097), 13);
        assert_eq!(bits_for(65536), 16);
    }
}
