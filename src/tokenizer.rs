//! Tokenizadores: caracteres y fachada común (char | BPE | BPE sobre bytes).

use crate::bpe::BpeTokenizer;
use crate::byte_bpe::ByteBpe;
use std::collections::HashMap;

#[derive(Clone)]
pub struct CharTokenizer {
    pub stoi: HashMap<char, usize>,
    pub itos: Vec<char>,
}

impl CharTokenizer {
    pub fn fit(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort_unstable();
        chars.dedup();
        for extra in ['\n', ' '] {
            if !chars.contains(&extra) {
                chars.push(extra);
            }
        }
        let itos = chars;
        let stoi = itos.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        Self { stoi, itos }
    }
    pub fn vocab_size(&self) -> usize { self.itos.len() }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars().filter_map(|c| self.stoi.get(&c).copied()).collect()
    }
    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().filter_map(|&i| self.itos.get(i).copied()).collect()
    }
}

#[derive(Clone)]
pub enum AnyTok {
    Char(CharTokenizer),
    Bpe(BpeTokenizer),
    ByteBpe(ByteBpe),
}

impl AnyTok {
    pub fn encode(&self, text: &str) -> Vec<usize> {
        match self {
            AnyTok::Char(t) => t.encode(text),
            AnyTok::Bpe(t) => t.encode(text),
            AnyTok::ByteBpe(t) => t.encode(text),
        }
    }
    pub fn decode(&self, ids: &[usize]) -> String {
        match self {
            AnyTok::Char(t) => t.decode(ids),
            AnyTok::Bpe(t) => t.decode(ids),
            AnyTok::ByteBpe(t) => t.decode(ids),
        }
    }
    pub fn vocab_size(&self) -> usize {
        match self {
            AnyTok::Char(t) => t.vocab_size(),
            AnyTok::Bpe(t) => t.vocab_size(),
            AnyTok::ByteBpe(t) => t.vocab_size(),
        }
    }
    pub fn kind(&self) -> &'static str {
        match self {
            AnyTok::Char(_) => "char",
            AnyTok::Bpe(_) => "bpe",
            AnyTok::ByteBpe(_) => "bytebpe",
        }
    }
}

/// Encodes a text that arrives in pieces into a `u16` stream (#124), with
/// exactly the tokens of encoding the whole text at once. Pieces are joined
/// in a buffer that is encoded, up to its last safe cut, whenever it passes
/// `flush_bytes`: a cut between two characters that no vocabulary string
/// joins never changes the tokens ([`BpeTokenizer::encode_chunked`]); with
/// characters as tokens every cut is safe; with BPE over bytes, a cut after
/// a line break followed by something else ([`crate::byte_bpe`]). Memory:
/// the buffer and the tokens.
pub struct StreamEncoder<'a> {
    tok: &'a AnyTok,
    cuts: Cuts,
    pending: String,
    flush_bytes: usize,
    out: Vec<u16>,
    /// Characters encoded so far and expected in total (0: unknown).
    chars_done: usize,
    chars_expected: usize,
}

/// Where a stream can be cut without changing the tokens.
enum Cuts {
    Any,
    NotJoined(std::collections::HashSet<(char, char)>),
    AfterLine,
}

impl<'a> StreamEncoder<'a> {
    /// Fails when the vocabulary does not fit in `u16`.
    pub fn new(tok: &'a AnyTok, flush_bytes: usize) -> Result<Self, String> {
        if tok.vocab_size() > crate::experiment::U16_VOCAB_LIMIT {
            return Err(format!("vocabulario de {} tokens: no cabe en u16", tok.vocab_size()));
        }
        let cuts = match tok {
            AnyTok::Char(_) => Cuts::Any,
            AnyTok::Bpe(t) => Cuts::NotJoined(t.joined_pairs()),
            AnyTok::ByteBpe(_) => Cuts::AfterLine,
        };
        Ok(Self {
            tok,
            cuts,
            pending: String::new(),
            flush_bytes: flush_bytes.max(1),
            out: Vec::new(),
            chars_done: 0,
            chars_expected: 0,
        })
    }

    /// The text will have about `chars` characters: when the tokens outgrow
    /// their vector it is grown to the projected total (tokens per character
    /// so far, plus 2 %) instead of doubled, so a multi-GB stream is not
    /// held twice. Only memory changes, never the tokens.
    pub fn expect_chars(&mut self, chars: usize) {
        self.chars_expected = chars;
    }

    pub fn push(&mut self, text: &str) {
        self.pending.push_str(text);
        if self.pending.len() >= self.flush_bytes {
            if let Some(cut) = self.last_safe_cut() {
                let rest = self.pending.split_off(cut);
                let head = std::mem::replace(&mut self.pending, rest);
                self.encode(&head);
            }
        }
    }

    /// The byte offset of the last safe cut in the buffer, if any.
    fn last_safe_cut(&self) -> Option<usize> {
        let mut next: Option<(usize, char)> = None;
        for (at, c) in self.pending.char_indices().rev() {
            if let Some((cut, after)) = next {
                let safe = match &self.cuts {
                    Cuts::Any => true,
                    Cuts::NotJoined(j) => !j.contains(&(c, after)),
                    Cuts::AfterLine => c == '\n' && after != '\n' && after != '\r',
                };
                if safe {
                    return Some(cut);
                }
            }
            next = Some((at, c));
        }
        None
    }

    fn encode(&mut self, text: &str) {
        let tokens = self.tok.encode(text);
        self.chars_done += text.chars().count();
        let needed = self.out.len() + tokens.len();
        if needed > self.out.capacity() && self.chars_expected > self.chars_done {
            let per_char = needed as f64 / self.chars_done.max(1) as f64;
            let projected = (per_char * self.chars_expected as f64 * 1.02).ceil() as usize;
            self.out.reserve_exact(projected.max(needed) - self.out.len());
        }
        // Every id is below the vocabulary size, checked to fit in u16.
        self.out.extend(tokens.into_iter().map(|t| t as u16));
    }

    pub fn finish(mut self) -> Vec<u16> {
        let rest = std::mem::take(&mut self.pending);
        self.encode(&rest);
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::CharTokenizer;

    #[test]
    fn stream_encoder_matches_whole_encoding() {
        use super::{AnyTok, StreamEncoder};
        let text = "En un lugar de la Mancha, de cuyo nombre no quiero acordarme,\nno ha mucho tiempo que vivía un hidalgo.\n\n".repeat(40);
        for tok in [
            AnyTok::Char(CharTokenizer::fit(&text)),
            AnyTok::Bpe(crate::bpe::BpeTokenizer::fit(&text, 120)),
            AnyTok::ByteBpe(crate::byte_bpe::ByteBpe::fit(&text, 120, 2)),
        ] {
            let whole: Vec<u16> = tok.encode(&text).into_iter().map(|t| t as u16).collect();
            for (piece, flush) in [(1usize, 7usize), (13, 64), (97, 1), (5000, 100_000)] {
                let mut enc = StreamEncoder::new(&tok, flush).unwrap();
                let chars: Vec<char> = text.chars().collect();
                for chunk in chars.chunks(piece) {
                    enc.push(&chunk.iter().collect::<String>());
                }
                assert_eq!(enc.finish(), whole, "{} piece={piece} flush={flush}", tok.kind());
            }
        }
    }
    #[test]
    fn roundtrip() {
        let t = CharTokenizer::fit("hola rust");
        assert_eq!(t.decode(&t.encode("hola")), "hola");
    }
}
