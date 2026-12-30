//! BPE sobre bytes para el tokenizador multilingüe de C3.
//!
//! - **Base de 256 bytes.** Todo texto se puede codificar: no hay `<|unk|>`.
//!   El id `b` (0..256) es el byte `b`; el id `256 + i`, la fusión `i`.
//! - **Pre-tokenización.** El texto se parte en piezas y las fusiones no
//!   cruzan piezas ([`pieces`]). Así el entrenamiento trabaja sobre la tabla
//!   de piezas distintas con su frecuencia, no sobre el texto entero.
//! - **Entrenamiento determinista.** Cada paso fusiona el par adyacente más
//!   frecuente (contando cada pieza tantas veces como aparece); los empates
//!   se deshacen por el par con los bytes lexicográficamente menores. Da lo
//!   mismo con cualquier número de hilos.
//! - **Codificación** de cada pieza por rango: se aplica la fusión de menor
//!   rango presente, en todas sus apariciones de izquierda a derecha, hasta
//!   que no queda ninguna. Equivale a aplicar las fusiones en el orden en que
//!   se aprendieron, que es lo que hace el entrenamiento.
//!
//! Las piezas no dependen de lo que hay antes de un salto de línea seguido de
//! otra cosa, así que un texto largo se codifica en trozos cortados justo
//! ahí, en paralelo, con exactamente los mismos ids ([`ByteBpe::encode`]).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// Ids de los bytes: `0..BYTES`.
pub const BYTES: usize = 256;

/// Texts longer than this many bytes are encoded in parallel chunks.
const PARALLEL_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Newline,
    Space,
    Letter,
    Digit,
    Other,
}

fn class(c: char) -> Class {
    if c == '\n' || c == '\r' {
        Class::Newline
    } else if c.is_whitespace() {
        Class::Space
    } else if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else {
        Class::Other
    }
}

/// Byte ranges of the pieces of `text`, in order, covering all of it:
///
/// - a run of line breaks (`\n`, `\r`);
/// - a run of other spaces, without its last space when a letter, a digit or
///   another symbol follows: that space starts the next piece;
/// - an optional space, then a run of letters (`char::is_alphabetic`), a
///   single digit (`char::is_numeric`) or a run of other symbols.
///
/// A piece never spans a line break, and the pieces after a line break that
/// is followed by something else do not depend on the text before it.
pub fn pieces(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let end_of = |i: usize| {
        if i < chars.len() {
            chars[i].0
        } else {
            text.len()
        }
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let start = i;
        match class(chars[i].1) {
            Class::Newline => {
                while i < chars.len() && class(chars[i].1) == Class::Newline {
                    i += 1;
                }
            }
            Class::Space => {
                while i < chars.len() && class(chars[i].1) == Class::Space {
                    i += 1;
                }
                let followed = i < chars.len() && class(chars[i].1) != Class::Newline;
                if followed && chars[i - 1].1 == ' ' {
                    // The last space goes with what follows.
                    if i - 1 > start {
                        out.push((chars[start].0, chars[i - 1].0));
                    }
                    let end = word(&chars, i - 1);
                    out.push((chars[i - 1].0, end_of(end)));
                    i = end;
                    continue;
                }
            }
            _ => i = word(&chars, i),
        }
        out.push((chars[start].0, end_of(i)));
    }
    out
}

/// End (char index) of the word starting at `i`: an optional leading space,
/// then a run of letters, one digit or a run of other symbols.
fn word(chars: &[(usize, char)], mut i: usize) -> usize {
    if chars[i].1 == ' '
        && i + 1 < chars.len()
        && !matches!(class(chars[i + 1].1), Class::Space | Class::Newline)
    {
        i += 1;
    }
    match class(chars[i].1) {
        Class::Digit => i + 1,
        c @ (Class::Letter | Class::Other) => {
            while i < chars.len() && class(chars[i].1) == c {
                i += 1;
            }
            i
        }
        _ => i + 1,
    }
}

/// Tokenizador BPE sobre bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteBpe {
    /// Fusión `i`: los ids que une; produce el id `256 + i`.
    pub merges: Vec<(u32, u32)>,
    /// Bytes de cada id.
    pub vocab: Vec<Vec<u8>>,
    ranks: HashMap<(u32, u32), u32>,
}

/// A candidate merge in the heap: most frequent first, then the pair with
/// the smallest bytes.
struct Candidate {
    count: i64,
    pair: (u32, u32),
    key: Vec<u8>,
    split: usize,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count.cmp(&other.count).then_with(|| {
            // Smaller (bytes of a, bytes of b) wins: reverse for the max-heap.
            let a = (&self.key[..self.split], &self.key[self.split..]);
            let b = (&other.key[..other.split], &other.key[other.split..]);
            b.cmp(&a)
        })
    }
}

/// Counts of the distinct pieces of `text`, on `threads` threads.
pub fn piece_counts(text: &str, threads: usize) -> HashMap<Vec<u8>, u64> {
    let chunks = split_at_lines(text, threads.max(1));
    let parts: Vec<HashMap<Vec<u8>, u64>> = std::thread::scope(|s| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|&chunk| {
                s.spawn(move || {
                    let mut m: HashMap<Vec<u8>, u64> = HashMap::new();
                    for (a, b) in pieces(chunk) {
                        *m.entry(chunk.as_bytes()[a..b].to_vec()).or_insert(0) += 1;
                    }
                    m
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("piece counting thread"))
            .collect()
    });
    let mut total = HashMap::new();
    for part in parts {
        for (k, v) in part {
            *total.entry(k).or_insert(0) += v;
        }
    }
    total
}

/// `text` in about `n` pieces, each cut after a line break that is followed
/// by something else (where the pieces do not depend on what came before).
fn split_at_lines(text: &str, n: usize) -> Vec<&str> {
    if n <= 1 || text.len() < 2 * n {
        return vec![text];
    }
    let bytes = text.as_bytes();
    let target = text.len() / n;
    let mut out = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let mut cut = (start + target).min(text.len());
        while cut < text.len()
            && !(bytes[cut - 1] == b'\n' && bytes[cut] != b'\n' && bytes[cut] != b'\r')
        {
            cut += 1;
        }
        out.push(&text[start..cut]);
        start = cut;
    }
    out
}

impl ByteBpe {
    /// Learns up to `num_merges` merges on `text`. Stops early when no pair
    /// occurs twice.
    pub fn fit(text: &str, num_merges: usize, threads: usize) -> Self {
        Self::fit_counts(piece_counts(text, threads), num_merges)
    }

    /// As [`Self::fit`], from the counts of the distinct pieces.
    pub fn fit_counts(counts: HashMap<Vec<u8>, u64>, num_merges: usize) -> Self {
        let mut words: Vec<(Vec<u8>, u64)> = counts.into_iter().collect();
        words.sort_unstable();
        let freq: Vec<i64> = words.iter().map(|w| w.1 as i64).collect();
        let mut syms: Vec<Vec<u32>> = words
            .iter()
            .map(|w| w.0.iter().map(|&b| b as u32).collect())
            .collect();
        drop(words);
        let mut vocab: Vec<Vec<u8>> = (0..BYTES as u32).map(|b| vec![b as u8]).collect();

        let mut pair_count: HashMap<(u32, u32), i64> = HashMap::new();
        let mut where_: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (w, s) in syms.iter().enumerate() {
            for p in s.windows(2) {
                let pair = (p[0], p[1]);
                *pair_count.entry(pair).or_insert(0) += freq[w];
                let list = where_.entry(pair).or_default();
                if list.last() != Some(&(w as u32)) {
                    list.push(w as u32);
                }
            }
        }
        let candidate = |vocab: &[Vec<u8>], pair: (u32, u32), count: i64| {
            let mut key = vocab[pair.0 as usize].clone();
            let split = key.len();
            key.extend_from_slice(&vocab[pair.1 as usize]);
            Candidate {
                count,
                pair,
                key,
                split,
            }
        };
        let mut heap: BinaryHeap<Candidate> = pair_count
            .iter()
            .map(|(&p, &c)| candidate(&vocab, p, c))
            .collect();
        let mut merges = Vec::with_capacity(num_merges);

        while merges.len() < num_merges {
            let Some(top) = heap.pop() else { break };
            let current = pair_count.get(&top.pair).copied().unwrap_or(0);
            if current != top.count {
                continue; // stale entry; the current count has its own
            }
            if current < 2 {
                break;
            }
            let (a, b) = top.pair;
            let new_id = vocab.len() as u32;
            vocab.push(top.key);
            merges.push((a, b));
            let mut changed: HashMap<(u32, u32), i64> = HashMap::new();
            let words_with = where_.remove(&top.pair).unwrap_or_default();
            for w in words_with {
                let w = w as usize;
                let s = &syms[w];
                if !s.windows(2).any(|p| p[0] == a && p[1] == b) {
                    continue; // stale: the pair left this word earlier
                }
                let f = freq[w];
                for p in s.windows(2) {
                    *changed.entry((p[0], p[1])).or_insert(0) -= f;
                }
                let mut out = Vec::with_capacity(s.len());
                let mut i = 0;
                while i < s.len() {
                    if i + 1 < s.len() && s[i] == a && s[i + 1] == b {
                        out.push(new_id);
                        i += 2;
                    } else {
                        out.push(s[i]);
                        i += 1;
                    }
                }
                for p in out.windows(2) {
                    let pair = (p[0], p[1]);
                    *changed.entry(pair).or_insert(0) += f;
                    if p[0] == new_id || p[1] == new_id {
                        let list = where_.entry(pair).or_default();
                        if list.last() != Some(&(w as u32)) {
                            list.push(w as u32);
                        }
                    }
                }
                syms[w] = out;
            }
            let mut changed: Vec<((u32, u32), i64)> =
                changed.into_iter().filter(|e| e.1 != 0).collect();
            changed.sort_unstable();
            for (pair, delta) in changed {
                let c = pair_count.entry(pair).or_insert(0);
                *c += delta;
                if *c <= 0 {
                    pair_count.remove(&pair);
                } else {
                    heap.push(candidate(&vocab, pair, *c));
                }
            }
            pair_count.remove(&(a, b));
        }
        Self::from_merges(merges).expect("merges learned in order")
    }

    /// Rebuilds a tokenizer from its merges (as saved in a checkpoint).
    pub fn from_merges(merges: Vec<(u32, u32)>) -> Result<Self, String> {
        let mut vocab: Vec<Vec<u8>> = (0..BYTES as u32).map(|b| vec![b as u8]).collect();
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, &(a, b)) in merges.iter().enumerate() {
            let n = vocab.len() as u32;
            if a >= n || b >= n {
                return Err(format!("la fusión {i} usa un id que aún no existe"));
            }
            if ranks.insert((a, b), i as u32).is_some() {
                return Err(format!("la fusión {i} está repetida"));
            }
            let mut v = vocab[a as usize].clone();
            v.extend_from_slice(&vocab[b as usize]);
            vocab.push(v);
        }
        Ok(Self {
            merges,
            vocab,
            ranks,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Ids of one piece.
    fn encode_piece(&self, piece: &[u8], out: &mut Vec<usize>) {
        let mut s: Vec<u32> = piece.iter().map(|&b| b as u32).collect();
        loop {
            let mut best: Option<(u32, (u32, u32))> = None;
            for p in s.windows(2) {
                if let Some(&r) = self.ranks.get(&(p[0], p[1])) {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, (p[0], p[1])));
                    }
                }
            }
            let Some((r, (a, b))) = best else { break };
            let new_id = BYTES as u32 + r;
            let mut merged = Vec::with_capacity(s.len());
            let mut i = 0;
            while i < s.len() {
                if i + 1 < s.len() && s[i] == a && s[i + 1] == b {
                    merged.push(new_id);
                    i += 2;
                } else {
                    merged.push(s[i]);
                    i += 1;
                }
            }
            s = merged;
        }
        out.extend(s.into_iter().map(|t| t as usize));
    }

    fn encode_serial(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::with_capacity(text.len() / 3);
        let mut cache: HashMap<&[u8], (usize, usize)> = HashMap::new();
        let mut store: Vec<usize> = Vec::new();
        for (a, b) in pieces(text) {
            let piece = &text.as_bytes()[a..b];
            let (from, to) = *cache.entry(piece).or_insert_with(|| {
                let from = store.len();
                self.encode_piece(piece, &mut store);
                (from, store.len())
            });
            out.extend_from_slice(&store[from..to]);
        }
        out
    }

    /// Ids of `text`. Long texts are encoded in parallel chunks cut after a
    /// line break followed by something else, with the same result.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let threads = crate::threads::effective_threads(None);
        if text.len() <= PARALLEL_BYTES || threads <= 1 {
            return self.encode_serial(text);
        }
        self.encode_with_threads(text, threads)
    }

    /// As [`Self::encode`] on `threads` threads (tests compare thread counts).
    pub fn encode_with_threads(&self, text: &str, threads: usize) -> Vec<usize> {
        let chunks = split_at_lines(text, threads.max(1) * 4);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut done: Vec<(usize, Vec<usize>)> = std::thread::scope(|s| {
            let workers: Vec<_> = (0..threads.max(1).min(chunks.len()))
                .map(|_| {
                    s.spawn(|| {
                        let mut mine = Vec::new();
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(chunk) = chunks.get(i) else { break };
                            mine.push((i, self.encode_serial(chunk)));
                        }
                        mine
                    })
                })
                .collect();
            workers
                .into_iter()
                .flat_map(|w| w.join().expect("encoding thread"))
                .collect()
        });
        done.sort_unstable_by_key(|e| e.0);
        done.into_iter().flat_map(|e| e.1).collect()
    }

    /// Text form: a header line, then one merge per line (`a b`).
    pub fn to_text(&self) -> String {
        let mut out = format!("auralis_bytebpe=1\nmerges={}\n", self.merges.len());
        for (a, b) in &self.merges {
            out.push_str(&format!("{a} {b}\n"));
        }
        out
    }

    /// Reads [`Self::to_text`].
    pub fn from_text(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        if lines.next() != Some("auralis_bytebpe=1") {
            return Err("no es un tokenizador auralis_bytebpe=1".into());
        }
        let n: usize = lines
            .next()
            .and_then(|l| l.strip_prefix("merges="))
            .and_then(|v| v.parse().ok())
            .ok_or("falta merges=N")?;
        let mut merges = Vec::with_capacity(n);
        for (i, line) in lines.enumerate() {
            let mut it = line.split(' ');
            let pair = (
                it.next().and_then(|x| x.parse().ok()),
                it.next().and_then(|x| x.parse().ok()),
            );
            match (pair, it.next()) {
                ((Some(a), Some(b)), None) => merges.push((a, b)),
                _ => return Err(format!("línea {} de fusiones mal formada", i + 3)),
            }
        }
        if merges.len() != n {
            return Err(format!("se esperaban {n} fusiones y hay {}", merges.len()));
        }
        Self::from_merges(merges)
    }

    /// Bytes of `ids`, as text (invalid UTF-8 sequences become U+FFFD).
    pub fn decode(&self, ids: &[usize]) -> String {
        let bytes: Vec<u8> = ids
            .iter()
            .filter_map(|&i| self.vocab.get(i))
            .flatten()
            .copied()
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        pieces(text).into_iter().map(|(a, b)| &text[a..b]).collect()
    }

    #[test]
    fn pieces_follow_the_rules() {
        assert_eq!(split("Hola, mundo"), ["Hola", ",", " mundo"]);
        assert_eq!(split("año 2024."), ["año", " 2", "0", "2", "4", "."]);
        assert_eq!(split("a  b\n\nc"), ["a", " ", " b", "\n\n", "c"]);
        assert_eq!(split("  x"), [" ", " x"]);
        assert_eq!(split("fin  \nluego"), ["fin", "  ", "\n", "luego"]);
        assert_eq!(split("d'água ¿qué?"), ["d", "'", "água", " ¿", "qué", "?"]);
        assert_eq!(split("x\t y"), ["x", "\t", " y"]);
        assert_eq!(split(""), Vec::<&str>::new());
        for t in [
            "Hola, mundo",
            "  x",
            "a\r\n\r\nb  ",
            "日本語 テキスト",
            "1 2  3",
        ] {
            assert_eq!(split(t).concat(), t);
        }
    }

    #[test]
    fn pieces_after_a_line_break_do_not_depend_on_what_came_before() {
        let tail = "Luego, 12 casas.\n  y más";
        for head in ["", "abc\n", "x y z  \n", "123\n\n"] {
            let text = format!("{head}{tail}");
            let ps: Vec<&str> = split(&text);
            let own = split(tail);
            assert!(ps.ends_with(&own), "{head:?}");
        }
    }

    /// Straightforward reference: recount every pair and rewrite every word
    /// on each step.
    fn reference_fit(text: &str, num_merges: usize) -> Vec<(u32, u32)> {
        let counts = piece_counts(text, 1);
        let mut words: Vec<(Vec<u32>, i64)> = counts
            .into_iter()
            .map(|(k, v)| (k.into_iter().map(|b| b as u32).collect(), v as i64))
            .collect();
        let mut vocab: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
        let mut merges = Vec::new();
        for _ in 0..num_merges {
            let mut c: HashMap<(u32, u32), i64> = HashMap::new();
            for (s, f) in &words {
                for p in s.windows(2) {
                    *c.entry((p[0], p[1])).or_insert(0) += f;
                }
            }
            let best = c.iter().max_by(|x, y| {
                x.1.cmp(y.1).then_with(|| {
                    let kx = (&vocab[x.0 .0 as usize], &vocab[x.0 .1 as usize]);
                    let ky = (&vocab[y.0 .0 as usize], &vocab[y.0 .1 as usize]);
                    ky.cmp(&kx)
                })
            });
            let Some((&(a, b), &n)) = best else { break };
            if n < 2 {
                break;
            }
            let id = vocab.len() as u32;
            let mut v = vocab[a as usize].clone();
            v.extend_from_slice(&vocab[b as usize]);
            vocab.push(v);
            merges.push((a, b));
            for (s, _) in &mut words {
                let mut out = Vec::new();
                let mut i = 0;
                while i < s.len() {
                    if i + 1 < s.len() && s[i] == a && s[i + 1] == b {
                        out.push(id);
                        i += 2;
                    } else {
                        out.push(s[i]);
                        i += 1;
                    }
                }
                *s = out;
            }
        }
        merges
    }

    const TEXT: &str = "El perro come. El gato come pescado. Los perros y los gatos comen.\n\
        A casa é grande. La casa és gran. A casa é grande e bonita.\n\
        aaaa aaaa aaa ababab 2024 2025 1999.\nThe dog eats. The cats eat fish.\n";

    #[test]
    fn incremental_fit_matches_the_reference() {
        for n in [0, 1, 5, 40, 200] {
            assert_eq!(
                ByteBpe::fit(TEXT, n, 1).merges,
                reference_fit(TEXT, n),
                "{n} fusiones"
            );
        }
    }

    #[test]
    fn fit_is_the_same_on_any_number_of_threads() {
        let text = TEXT.repeat(30);
        let one = ByteBpe::fit(&text, 120, 1);
        for t in [2, 3, 8] {
            assert_eq!(ByteBpe::fit(&text, 120, t), one, "{t} hilos");
        }
    }

    #[test]
    fn encoding_round_trips_any_text_and_matches_merges_in_order() {
        let tok = ByteBpe::fit(TEXT, 150, 2);
        for t in [
            TEXT,
            "texto nuevo con ñ, ç, ã y 日本語 🙂",
            "",
            "\n\n\n",
            "zzz\u{0}\u{7f}",
        ] {
            let ids = tok.encode(t);
            assert_eq!(tok.decode(&ids), t);
            assert!(ids.iter().all(|&i| i < tok.vocab_size()));
        }
        // Rank-based encoding equals applying every merge in order to each piece.
        for (a, b) in pieces(TEXT) {
            let piece = &TEXT.as_bytes()[a..b];
            let mut s: Vec<u32> = piece.iter().map(|&x| x as u32).collect();
            for (r, &(x, y)) in tok.merges.iter().enumerate() {
                let mut out = Vec::new();
                let mut i = 0;
                while i < s.len() {
                    if i + 1 < s.len() && s[i] == x && s[i + 1] == y {
                        out.push(256 + r as u32);
                        i += 2;
                    } else {
                        out.push(s[i]);
                        i += 1;
                    }
                }
                s = out;
            }
            let mut got = Vec::new();
            tok.encode_piece(piece, &mut got);
            assert_eq!(got, s.into_iter().map(|t| t as usize).collect::<Vec<_>>());
        }
        let n = tok.encode(TEXT).len();
        assert!(
            n * 10 < TEXT.len() * 7,
            "las fusiones tienen que comprimir: {n} ids para {} bytes",
            TEXT.len()
        );
    }

    #[test]
    fn parallel_encoding_gives_the_same_ids() {
        let tok = ByteBpe::fit(TEXT, 100, 1);
        let text = format!("{}sin salto final", TEXT.repeat(50));
        let one = tok.encode_serial(&text);
        for t in [1, 2, 5, 16] {
            assert_eq!(tok.encode_with_threads(&text, t), one, "{t} hilos");
        }
    }

    #[test]
    fn text_form_round_trips() {
        let tok = ByteBpe::fit(TEXT, 80, 1);
        assert_eq!(ByteBpe::from_text(&tok.to_text()).unwrap(), tok);
        assert!(ByteBpe::from_text("auralis_bytebpe=1\nmerges=2\n1 2\n").is_err());
        assert!(ByteBpe::from_text("otra cosa\n").is_err());
    }

    #[test]
    fn from_merges_rebuilds_and_rejects_bad_tables() {
        let tok = ByteBpe::fit(TEXT, 60, 1);
        assert_eq!(ByteBpe::from_merges(tok.merges.clone()).unwrap(), tok);
        assert!(ByteBpe::from_merges(vec![(0, 300)]).is_err());
        assert!(ByteBpe::from_merges(vec![(1, 2), (1, 2)]).is_err());
    }
}
