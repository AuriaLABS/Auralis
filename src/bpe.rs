//! BPE mínimo sobre caracteres Unicode, con entrenamiento determinista.
//!
//! Dos ejecuciones sobre el mismo texto deben producir exactamente los mismos
//! merges y el mismo vocabulario. Los caracteres no vistos durante `fit` no se
//! descartan: se representan mediante `<|unk|>`.

use std::collections::HashMap;

const UNK: &str = "<|unk|>";

/// Texts longer than this (in bytes) are encoded in chunks of about this many
/// characters. Each chunk needs about 23 bytes per character while it is
/// encoded.
pub const ENCODE_CHUNK_CHARS: usize = 1 << 21;

#[derive(Clone, Debug)]
pub struct BpeTokenizer {
    pub itos: Vec<String>,
    pub stoi: HashMap<String, usize>,
    pub merges: Vec<(String, String)>,
}

impl BpeTokenizer {
    /// Learns up to `num_merges` merges. Each step merges the most frequent
    /// adjacent pair (overlapping windows counted), ties broken by the
    /// lexicographically smallest pair, and stops when no pair occurs twice.
    ///
    /// Pair counts are kept incrementally over a linked list of tokens, so a
    /// step costs the occurrences it merges, not a pass over the text. The
    /// result is identical to the straightforward definition (one full
    /// recount and rewrite per merge), kept as a test reference.
    pub fn fit(text: &str, num_merges: usize) -> Self {
        let mut seq = Sequence::new(text);
        let mut vocab: Vec<String> = {
            let mut v: Vec<String> = seq.symbols.clone();
            v.sort();
            v
        };
        let mut counts = seq.pair_counts();
        let mut merges = Vec::new();

        for _ in 0..num_merges {
            let mut best: Option<((u32, u32), i64)> = None;
            for (&pair, &count) in &counts {
                let better = match best {
                    None => true,
                    Some((best_pair, best_count)) => {
                        count > best_count
                            || (count == best_count && seq.pair_lt(pair, best_pair))
                    }
                };
                if better {
                    best = Some((pair, count));
                }
            }
            let Some(((a, b), count)) = best else { break };
            if count < 2 {
                break;
            }
            let merged = seq.merge(a, b, Some(&mut counts));
            let merged_str = &seq.symbols[merged as usize];
            if !vocab.contains(merged_str) {
                vocab.push(merged_str.clone());
            }
            merges.push((seq.symbols[a as usize].clone(), seq.symbols[b as usize].clone()));
        }

        for extra in ["\n", " ", UNK] {
            if !vocab.iter().any(|s| s == extra) { vocab.push(extra.to_string()); }
        }
        vocab.sort();
        vocab.dedup();
        let stoi = vocab.iter().cloned().enumerate().map(|(i, s)| (s, i)).collect();
        Self { itos: vocab, stoi, merges }
    }

    pub fn vocab_size(&self) -> usize { self.itos.len() }

    /// Applies every merge in order, each left to right without overlaps,
    /// then maps tokens to ids (`<|unk|>` for strings outside the vocab).
    /// Identical to rewriting the whole sequence once per merge.
    ///
    /// Long texts are encoded in chunks of about [`ENCODE_CHUNK_CHARS`]
    /// characters on `AURALIS_THREADS` threads, with the same result: see
    /// [`BpeTokenizer::encode_chunked`].
    pub fn encode(&self, text: &str) -> Vec<usize> {
        if text.len() <= ENCODE_CHUNK_CHARS {
            return self.encode_whole(text);
        }
        self.encode_chunked(text, ENCODE_CHUNK_CHARS, crate::threads::effective_threads(None))
    }

    /// Encodes `text` in pieces of at least `chunk_chars` characters, cut only
    /// between two characters `x`, `y` such that no vocabulary string contains
    /// `xy`. Every token the whole-text encoding forms is a single character
    /// or a vocabulary string, so none can span such a cut, no occurrence of
    /// a merge pair straddles it, and the left-to-right choices on each side
    /// are independent: the tokens are exactly those of encoding the whole
    /// text at once. Memory is bounded by `threads` chunks, not by the text.
    /// Pairs of adjacent characters inside some vocabulary string: a cut
    /// between any other two characters does not change the encoding (see
    /// [`BpeTokenizer::encode_chunked`]).
    pub fn joined_pairs(&self) -> std::collections::HashSet<(char, char)> {
        self.itos
            .iter()
            .flat_map(|s| {
                let chars: Vec<char> = s.chars().collect();
                chars.windows(2).map(|w| (w[0], w[1])).collect::<Vec<_>>()
            })
            .collect()
    }

    pub fn encode_chunked(&self, text: &str, chunk_chars: usize, threads: usize) -> Vec<usize> {
        let joined = self.joined_pairs();
        let mut cuts = vec![0usize];
        let (mut count, mut prev) = (0usize, None::<char>);
        for (at, c) in text.char_indices() {
            if count >= chunk_chars.max(1) {
                if let Some(p) = prev {
                    if !joined.contains(&(p, c)) {
                        cuts.push(at);
                        count = 0;
                    }
                }
            }
            count += 1;
            prev = Some(c);
        }
        cuts.push(text.len());
        let pieces: Vec<&str> = cuts.windows(2).map(|w| &text[w[0]..w[1]]).collect();
        let threads = threads.clamp(1, pieces.len().max(1));
        let mut parts: Vec<Vec<usize>> = vec![Vec::new(); pieces.len()];
        if threads == 1 {
            for (part, piece) in parts.iter_mut().zip(&pieces) {
                *part = self.encode_whole(piece);
            }
        } else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let done = std::sync::Mutex::new(&mut parts);
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(piece) = pieces.get(i) else { break };
                        let tokens = self.encode_whole(piece);
                        done.lock().expect("encode worker panicked")[i] = tokens;
                    });
                }
            });
        }
        let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
        for part in parts {
            out.extend(part);
        }
        out
    }

    fn encode_whole(&self, text: &str) -> Vec<usize> {
        let mut seq = Sequence::new(text);
        for (a, b) in &self.merges {
            // A side that never formed in this text: the pair cannot occur.
            let (Some(&a), Some(&b)) = (seq.ids.get(a.as_str()), seq.ids.get(b.as_str())) else {
                continue;
            };
            seq.merge(a, b, None);
        }
        let unk = self.stoi.get(UNK).copied();
        seq.tokens()
            .filter_map(|id| self.stoi.get(&seq.symbols[id as usize]).copied().or(unk))
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().filter_map(|&i| self.itos.get(i).cloned()).collect()
    }
}

const NONE: u32 = u32::MAX;

/// A token sequence as a doubly linked list over the original character
/// positions. A merge keeps the left node and unlinks the right one, so node
/// indices of live tokens stay in text order. Token strings are interned:
/// equal strings share one id, however they were formed.
struct Sequence {
    symbols: Vec<String>,
    ids: HashMap<String, u32>,
    tok: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    /// Start nodes where each pair has occurred. Entries can be stale; they
    /// are checked against the list before use.
    where_: HashMap<(u32, u32), Vec<u32>>,
}

impl Sequence {
    fn new(text: &str) -> Self {
        let mut seq = Sequence {
            symbols: Vec::new(),
            ids: HashMap::new(),
            tok: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            head: NONE,
            where_: HashMap::new(),
        };
        let mut buf = [0u8; 4];
        for c in text.chars() {
            let id = seq.intern(c.encode_utf8(&mut buf));
            seq.tok.push(id);
        }
        let n = seq.tok.len();
        assert!(n < NONE as usize, "text too long for the BPE sequence");
        seq.prev = (0..n as u32).map(|i| if i == 0 { NONE } else { i - 1 }).collect();
        seq.next = (0..n as u32).map(|i| if i + 1 == n as u32 { NONE } else { i + 1 }).collect();
        seq.head = if n == 0 { NONE } else { 0 };
        for i in 0..n.saturating_sub(1) {
            seq.where_.entry((seq.tok[i], seq.tok[i + 1])).or_default().push(i as u32);
        }
        seq
    }

    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.ids.get(s) {
            return id;
        }
        let id = self.symbols.len() as u32;
        self.symbols.push(s.to_string());
        self.ids.insert(s.to_string(), id);
        id
    }

    fn pair_counts(&self) -> HashMap<(u32, u32), i64> {
        self.where_.iter().map(|(&pair, at)| (pair, at.len() as i64)).collect()
    }

    /// Lexicographic order of pairs by their strings, as `(String, String)`.
    fn pair_lt(&self, x: (u32, u32), y: (u32, u32)) -> bool {
        let s = |id: u32| self.symbols[id as usize].as_str();
        (s(x.0), s(x.1)) < (s(y.0), s(y.1))
    }

    fn tokens(&self) -> impl Iterator<Item = u32> + '_ {
        let mut at = self.head;
        std::iter::from_fn(move || {
            if at == NONE {
                return None;
            }
            let id = self.tok[at as usize];
            at = self.next[at as usize];
            Some(id)
        })
    }

    fn bump(counts: &mut Option<&mut HashMap<(u32, u32), i64>>, pair: (u32, u32), delta: i64) {
        if let Some(counts) = counts.as_deref_mut() {
            let c = counts.entry(pair).or_insert(0);
            *c += delta;
            if *c == 0 {
                counts.remove(&pair);
            }
        }
    }

    /// Merges every occurrence of `(a, b)` left to right without overlaps,
    /// updating `counts` (adjacent-window counts) when given. Returns the id
    /// of the merged string.
    fn merge(&mut self, a: u32, b: u32, mut counts: Option<&mut HashMap<(u32, u32), i64>>) -> u32 {
        let merged_str = format!("{}{}", self.symbols[a as usize], self.symbols[b as usize]);
        let m = self.intern(&merged_str);
        let mut at = self.where_.remove(&(a, b)).unwrap_or_default();
        at.sort_unstable();
        at.dedup();
        for i in at {
            let iu = i as usize;
            let j = self.next[iu];
            // Stale entry: the left node was absorbed, or the pair changed.
            if self.tok[iu] != a || j == NONE || self.tok[j as usize] != b {
                continue;
            }
            let ju = j as usize;
            let left = self.prev[iu];
            let right = self.next[ju];
            if left != NONE {
                let x = self.tok[left as usize];
                Self::bump(&mut counts, (x, a), -1);
                Self::bump(&mut counts, (x, m), 1);
                self.where_.entry((x, m)).or_default().push(left);
            }
            Self::bump(&mut counts, (a, b), -1);
            if right != NONE {
                let y = self.tok[right as usize];
                Self::bump(&mut counts, (b, y), -1);
                Self::bump(&mut counts, (m, y), 1);
                self.where_.entry((m, y)).or_default().push(i);
                self.prev[right as usize] = i;
            }
            self.tok[iu] = m;
            self.next[iu] = right;
            self.tok[ju] = NONE;
            self.prev[ju] = NONE;
            self.next[ju] = NONE;
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::{BpeTokenizer, UNK};

    #[test]
    fn chunked_encoding_is_identical() {
        let alphabets: [&[char]; 3] = [&['a', 'b', ' '], &['a', 'b', 'c', 'ñ', ' ', '\n'], &['x', 'x', 'y', '\n', '\n']];
        for (k, alphabet) in alphabets.iter().enumerate() {
            for seed in 0..6u64 {
                let text = pseudo_text(seed * 7 + k as u64, 3000, alphabet);
                let t = BpeTokenizer::fit(&text[..1500], 40);
                let whole = t.encode_whole(&text);
                // Text with characters the tokenizer never saw, too.
                let other = format!("{text}zé{text}");
                let whole_other = t.encode_whole(&other);
                for chunk in [1, 2, 3, 17, 100, 999] {
                    for threads in [1, 3] {
                        assert_eq!(t.encode_chunked(&text, chunk, threads), whole, "chunk {chunk}");
                        assert_eq!(t.encode_chunked(&other, chunk, threads), whole_other);
                    }
                }
            }
        }
        let t = BpeTokenizer::fit("", 4);
        assert!(t.encode_chunked("", 3, 2).is_empty());
        // Real Spanish prose with many merges, cut every few hundred characters.
        let quijote = include_str!("../data/quijote-i-x.txt");
        let t = BpeTokenizer::fit(&quijote[..60_000], 300);
        let whole = t.encode_whole(quijote);
        for chunk in [50, 400, 5000] {
            assert_eq!(t.encode_chunked(quijote, chunk, 4), whole, "chunk {chunk}");
        }
    }

    fn apply_merge(tokens: Vec<String>, a: &str, b: &str, merged: &str) -> Vec<String> {
        let mut out = Vec::with_capacity(tokens.len());
        let mut i = 0;
        while i < tokens.len() {
            if i + 1 < tokens.len() && tokens[i] == a && tokens[i + 1] == b {
                out.push(merged.to_string());
                i += 2;
            } else {
                out.push(tokens[i].clone());
                i += 1;
            }
        }
        out
    }

    /// The definition the incremental `fit`/`encode` must reproduce: a full
    /// recount and a full rewrite of the sequence for every merge.
    fn reference_fit(text: &str, num_merges: usize) -> (Vec<(String, String)>, Vec<String>) {
        use std::collections::HashMap;
        let mut tokens: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        let mut merges = Vec::new();
        let mut vocab: Vec<String> = {
            let mut v = tokens.clone();
            v.sort();
            v.dedup();
            v
        };
        for _ in 0..num_merges {
            let mut counts: HashMap<(String, String), usize> = HashMap::new();
            for w in tokens.windows(2) {
                *counts.entry((w[0].clone(), w[1].clone())).or_insert(0) += 1;
            }
            let best = counts.into_iter().max_by(|(pa, ca), (pb, cb)| ca.cmp(cb).then_with(|| pb.cmp(pa)));
            let Some(((a, b), count)) = best else { break };
            if count < 2 {
                break;
            }
            let merged = format!("{a}{b}");
            tokens = apply_merge(tokens, &a, &b, &merged);
            if !vocab.contains(&merged) {
                vocab.push(merged);
            }
            merges.push((a, b));
        }
        for extra in ["\n", " ", UNK] {
            if !vocab.iter().any(|s| s == extra) {
                vocab.push(extra.to_string());
            }
        }
        vocab.sort();
        vocab.dedup();
        (merges, vocab)
    }

    fn reference_encode(t: &BpeTokenizer, text: &str) -> Vec<usize> {
        let mut tokens: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        for (a, b) in &t.merges {
            tokens = apply_merge(tokens, a, b, &format!("{a}{b}"));
        }
        let unk = t.stoi.get(UNK).copied();
        tokens.into_iter().filter_map(|s| t.stoi.get(&s).copied().or(unk)).collect()
    }

    fn pseudo_text(seed: u64, len: usize, alphabet: &[char]) -> String {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                alphabet[(x % alphabet.len() as u64) as usize]
            })
            .collect()
    }

    fn assert_matches_reference(text: &str, merges: usize, probes: &[&str]) {
        let t = BpeTokenizer::fit(text, merges);
        let (ref_merges, ref_vocab) = reference_fit(text, merges);
        assert_eq!(t.merges, ref_merges, "merges for {:?}", &text[..text.len().min(40)]);
        assert_eq!(t.itos, ref_vocab);
        assert_eq!(t.encode(text), reference_encode(&t, text));
        for probe in probes {
            assert_eq!(t.encode(probe), reference_encode(&t, probe), "probe {probe:?}");
        }
    }

    #[test]
    fn incremental_fit_and_encode_match_the_reference_definition() {
        // Runs of one symbol (overlapping pairs), heavy ties, strings formed
        // by different merges, unicode, empty and one-character texts.
        let fixed = [
            "", "a", "aa", "aaa", "aaaa", "aaaaaaa", "abababab rust rust rust",
            "abacabadabacaba", "abcabcabc abcab cabc", "ñandú ñandú ñandú añoñoño",
            "aab aab aba baa abab", "xyzxyz\nxyz\n\nxy zx",
        ];
        for text in fixed {
            for merges in [0, 1, 3, 8, 40] {
                assert_matches_reference(text, merges, &["", "a", "aaaa", "abc", "ñaΩ"]);
            }
        }
        for seed in 0..40 {
            let alphabet: &[char] = match seed % 4 {
                0 => &['a', 'b'],
                1 => &['a', 'b', 'c', ' '],
                2 => &['a', 'a', 'b', 'ñ', ' ', '\n'],
                _ => &['x', 'y', 'z', 'w', 'v', ' ', 'é'],
            };
            let text = pseudo_text(seed, 300 + 37 * seed as usize, alphabet);
            let probe = pseudo_text(seed + 1000, 120, alphabet);
            assert_matches_reference(&text, 12 + seed as usize % 30, &[&probe, "qa b"]);
        }
    }

    #[test]
    fn incremental_fit_matches_the_reference_on_real_text() {
        let text = include_str!("../data/quijote-i-x.txt");
        let sample: String = text.chars().take(20_000).collect();
        let later: String = text.chars().skip(60_000).take(5_000).collect();
        assert_matches_reference(&sample, 120, &[&later]);
    }

    #[test]
    fn bpe_roundtrip_and_merges() {
        let text = "abababab rust rust rust";
        let t = BpeTokenizer::fit(text, 8);
        assert!(!t.merges.is_empty());
        assert_eq!(t.decode(&t.encode(text)), text);
        assert!(t.vocab_size() >= 8);
    }

    #[test]
    fn fit_is_exactly_deterministic_even_with_frequency_ties() {
        let text = "abacabadabacaba";
        let first = BpeTokenizer::fit(text, 12);
        for _ in 0..32 {
            let next = BpeTokenizer::fit(text, 12);
            assert_eq!(next.itos, first.itos);
            assert_eq!(next.merges, first.merges);
            assert_eq!(next.encode(text), first.encode(text));
        }
    }

    #[test]
    fn unseen_characters_are_not_silently_dropped() {
        let t = BpeTokenizer::fit("abc abc", 4);
        let ids = t.encode("aΩc");
        assert_eq!(ids.len(), 3);
        let unk = t.stoi[UNK];
        assert_eq!(ids[1], unk);
        assert!(t.decode(&ids).contains(UNK));
    }

    #[test]
    fn legacy_vocab_without_unk_remains_readable() {
        let mut t = BpeTokenizer::fit("abc", 0);
        if let Some(unk) = t.stoi.remove(UNK) { t.itos[unk] = "<legacy-unused>".to_string(); }
        let ids = t.encode("aΩc");
        assert_eq!(ids.len(), 2);
    }
}
