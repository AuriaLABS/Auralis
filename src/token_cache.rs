//! Cache of the tokenized splits (#138).
//!
//! Resuming `train` re-encodes the whole corpus: with BPE that is every merge
//! over every character, minutes for a large vocabulary. The cache keeps the
//! three token streams in a file next to the checkpoint. It is used only when
//! its key matches: a fingerprint of the tokenizer (kind, vocabulary, merges
//! in order) and of the exact text of each split, so a different tokenizer,
//! corpus or split never reads stale tokens. The tokens carry their own
//! fingerprint too, so a damaged file is rejected and rebuilt, never used.
//!
//! Format (little-endian): `AURTOKC1`, key u64, lengths of train, validation
//! and test u64, the tokens as u32, and the fingerprint of the token bytes
//! u64.

use crate::experiment::{fingerprint_bytes, TextSplit, TokenSplit};
use crate::tokenizer::AnyTok;
use std::io::Write;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"AURTOKC1";

/// Key of the cache for `tok` and `raw`.
pub fn cache_key(tok: &AnyTok, raw: &TextSplit) -> u64 {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"auralis_token_cache=1\n");
    match tok {
        AnyTok::Char(t) => {
            bytes.extend_from_slice(b"char\n");
            for c in &t.itos {
                bytes.extend_from_slice(c.to_string().as_bytes());
                bytes.push(0);
            }
        }
        AnyTok::Bpe(t) => {
            bytes.extend_from_slice(b"bpe\n");
            for s in &t.itos {
                bytes.extend_from_slice(s.as_bytes());
                bytes.push(0);
            }
            bytes.push(1);
            for (a, b) in &t.merges {
                bytes.extend_from_slice(a.as_bytes());
                bytes.push(0);
                bytes.extend_from_slice(b.as_bytes());
                bytes.push(0);
            }
        }
    }
    for text in [&raw.train, &raw.validation, &raw.test] {
        bytes.extend_from_slice(&fingerprint_bytes(text.as_bytes()).to_le_bytes());
        bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
    }
    fingerprint_bytes(&bytes)
}

/// Where the cache of a checkpoint lives: `<checkpoint>.tokens`.
pub fn cache_path(checkpoint: &Path) -> PathBuf {
    let mut p = checkpoint.as_os_str().to_owned();
    p.push(".tokens");
    PathBuf::from(p)
}

/// The cached splits, or `None` when the file is missing, has another key,
/// or does not verify.
pub fn load(path: &Path, key: u64, vocab: usize) -> Option<TokenSplit> {
    let data = std::fs::read(path).ok()?;
    if data.len() < 8 + 8 * 4 + 8 || &data[..8] != MAGIC {
        return None;
    }
    let u64_at = |at: usize| u64::from_le_bytes(data[at..at + 8].try_into().unwrap());
    if u64_at(8) != key {
        return None;
    }
    let lens = [u64_at(16), u64_at(24), u64_at(32)];
    let total: u64 = lens.iter().sum();
    let body = 40usize;
    let end = body.checked_add(usize::try_from(total).ok()?.checked_mul(4)?)?;
    if data.len() != end + 8 || fingerprint_bytes(&data[body..end]) != u64_at(end) {
        return None;
    }
    let mut ids = data[body..end].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as usize);
    let mut take = |n: u64| -> Option<Vec<usize>> {
        let v: Vec<usize> = ids.by_ref().take(n as usize).collect();
        (v.iter().all(|&t| t < vocab)).then_some(v)
    };
    Some(TokenSplit { train: take(lens[0])?, validation: take(lens[1])?, test: take(lens[2])? })
}

/// Writes the cache atomically (a temporary file renamed into place).
pub fn store(path: &Path, key: u64, split: &TokenSplit) -> std::io::Result<()> {
    let mut tokens = Vec::with_capacity(4 * (split.train.len() + split.validation.len() + split.test.len()));
    for t in split.train.iter().chain(&split.validation).chain(&split.test) {
        let t = u32::try_from(*t).map_err(|_| std::io::Error::other("token id over u32"))?;
        tokens.extend_from_slice(&t.to_le_bytes());
    }
    let tmp = path.with_extension("tokens.tmp");
    {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(MAGIC)?;
        f.write_all(&key.to_le_bytes())?;
        for n in [split.train.len(), split.validation.len(), split.test.len()] {
            f.write_all(&(n as u64).to_le_bytes())?;
        }
        f.write_all(&tokens)?;
        f.write_all(&fingerprint_bytes(&tokens).to_le_bytes())?;
        f.flush()?;
    }
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe::BpeTokenizer;

    fn split(text: &str) -> TextSplit {
        TextSplit { train: text[..40].to_string(), validation: text[40..50].to_string(), test: text[50..].to_string() }
    }

    fn encode(tok: &AnyTok, raw: &TextSplit) -> TokenSplit {
        TokenSplit { train: tok.encode(&raw.train), validation: tok.encode(&raw.validation), test: tok.encode(&raw.test) }
    }

    #[test]
    fn round_trip_and_key_changes() {
        let text = "en un lugar de la mancha de cuyo nombre no quiero acordarme no ha mucho tiempo";
        let tok = AnyTok::Bpe(BpeTokenizer::fit(text, 12));
        let raw = split(text);
        let tokens = encode(&tok, &raw);
        let dir = std::env::temp_dir().join(format!("auralis-tokcache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = cache_path(&dir.join("m.bin"));
        let key = cache_key(&tok, &raw);
        store(&path, key, &tokens).unwrap();
        let back = load(&path, key, tok.vocab_size()).unwrap();
        assert_eq!((back.train, back.validation, back.test), (tokens.train.clone(), tokens.validation.clone(), tokens.test.clone()));

        // Another tokenizer, or another split text, has another key.
        let other = AnyTok::Bpe(BpeTokenizer::fit(text, 3));
        assert_ne!(cache_key(&other, &raw), key);
        let mut moved = raw.clone();
        moved.test.push('x');
        assert_ne!(cache_key(&tok, &moved), key);
        assert!(load(&path, key ^ 1, tok.vocab_size()).is_none());

        // A flipped token byte fails the fingerprint; a truncated file too.
        let mut data = std::fs::read(&path).unwrap();
        data[41] ^= 1;
        std::fs::write(&path, &data).unwrap();
        assert!(load(&path, key, tok.vocab_size()).is_none());
        std::fs::write(&path, &data[..data.len() - 3]).unwrap();
        assert!(load(&path, key, tok.vocab_size()).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
