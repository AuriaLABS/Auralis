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

use crate::experiment::{fingerprint_bytes, TextSplit, Token, TokenSplit};
use crate::tokenizer::AnyTok;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"AURTOKC1";

/// Key of the cache for `tok` and `raw`.
pub fn cache_key(tok: &AnyTok, raw: &TextSplit) -> u64 {
    let part = |t: &String| (fingerprint_bytes(t.as_bytes()), t.len());
    cache_key_parts(tok, [part(&raw.train), part(&raw.validation), part(&raw.test)])
}

/// [`cache_key`] from the fingerprint and byte length of each split's text,
/// as a streamed dataset measures them without keeping the text (#124):
/// the same key as from the text itself.
pub fn cache_key_parts(tok: &AnyTok, parts: [(u64, usize); 3]) -> u64 {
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
        AnyTok::ByteBpe(t) => {
            bytes.extend_from_slice(b"bytebpe\n");
            for &(a, b) in &t.merges {
                bytes.extend_from_slice(&a.to_le_bytes());
                bytes.extend_from_slice(&b.to_le_bytes());
            }
        }
    }
    for (fingerprint, len) in parts {
        bytes.extend_from_slice(&fingerprint.to_le_bytes());
        bytes.extend_from_slice(&(len as u64).to_le_bytes());
    }
    fingerprint_bytes(&bytes)
}

/// Where the cache of a checkpoint lives: `<checkpoint>.tokens`.
pub fn cache_path(checkpoint: &Path) -> PathBuf {
    let mut p = checkpoint.as_os_str().to_owned();
    p.push(".tokens");
    PathBuf::from(p)
}

/// FNV-1a fed in pieces, as [`fingerprint_bytes`] of the concatenation.
struct Fnv(u64);

impl Fnv {
    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
}

/// Element types the cache can be read into.
pub trait CacheToken: Token {
    fn from_id(id: u32) -> Option<Self>;
}

impl CacheToken for usize {
    fn from_id(id: u32) -> Option<Self> {
        Some(id as usize)
    }
}

impl CacheToken for u16 {
    fn from_id(id: u32) -> Option<Self> {
        u16::try_from(id).ok()
    }
}

/// The cached splits, or `None` when the file is missing, has another key,
/// or does not verify. Read in blocks: memory is the tokens, not the file.
pub fn load<T: CacheToken>(path: &Path, key: u64, vocab: usize) -> Option<TokenSplit<T>> {
    let file = std::fs::File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    let mut r = std::io::BufReader::with_capacity(1 << 20, file);
    let mut head = [0u8; 40];
    r.read_exact(&mut head).ok()?;
    if &head[..8] != MAGIC {
        return None;
    }
    let u64_at = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    if u64_at(&head, 8) != key {
        return None;
    }
    let lens = [u64_at(&head, 16), u64_at(&head, 24), u64_at(&head, 32)];
    let total = lens.iter().try_fold(0u64, |a, &n| a.checked_add(n))?;
    if size != 40u64.checked_add(total.checked_mul(4)?)?.checked_add(8)? {
        return None;
    }
    let mut fnv = Fnv(0xcbf29ce484222325);
    let mut buf = vec![0u8; 1 << 20];
    let mut read = |n: u64, fnv: &mut Fnv| -> Option<Vec<T>> {
        let mut out = Vec::with_capacity(usize::try_from(n).ok()?);
        let mut left = n as usize * 4;
        while left > 0 {
            let chunk = left.min(buf.len());
            r.read_exact(&mut buf[..chunk]).ok()?;
            fnv.update(&buf[..chunk]);
            for c in buf[..chunk].chunks_exact(4) {
                let id = u32::from_le_bytes(c.try_into().unwrap());
                if id as usize >= vocab {
                    return None;
                }
                out.push(T::from_id(id)?);
            }
            left -= chunk;
        }
        Some(out)
    };
    let train = read(lens[0], &mut fnv)?;
    let validation = read(lens[1], &mut fnv)?;
    let test = read(lens[2], &mut fnv)?;
    let mut tail = [0u8; 8];
    r.read_exact(&mut tail).ok()?;
    (u64::from_le_bytes(tail) == fnv.0).then_some(TokenSplit { train, validation, test })
}

/// Writes the cache atomically (a temporary file renamed into place), in
/// blocks. Same bytes for `usize` and `u16` streams.
pub fn store<T: Token>(path: &Path, key: u64, split: &TokenSplit<T>) -> std::io::Result<()> {
    let tmp = path.with_extension("tokens.tmp");
    {
        let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        f.write_all(MAGIC)?;
        f.write_all(&key.to_le_bytes())?;
        for n in [split.train.len(), split.validation.len(), split.test.len()] {
            f.write_all(&(n as u64).to_le_bytes())?;
        }
        let mut fnv = Fnv(0xcbf29ce484222325);
        let mut buf = Vec::with_capacity(1 << 20);
        for part in [&split.train, &split.validation, &split.test] {
            for chunk in part.chunks(1 << 18) {
                buf.clear();
                for t in chunk {
                    let t = u32::try_from(t.id()).map_err(|_| std::io::Error::other("token id over u32"))?;
                    buf.extend_from_slice(&t.to_le_bytes());
                }
                fnv.update(&buf);
                f.write_all(&buf)?;
            }
        }
        f.write_all(&fnv.0.to_le_bytes())?;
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
        let bytes = std::fs::read(&path).unwrap();
        let back: TokenSplit = load(&path, key, tok.vocab_size()).unwrap();
        assert_eq!((back.train, back.validation, back.test), (tokens.train.clone(), tokens.validation.clone(), tokens.test.clone()));
        // A u16 stream reads the same file and writes the same bytes.
        let small: TokenSplit<u16> = load(&path, key, tok.vocab_size()).unwrap();
        assert_eq!(small.train, crate::experiment::to_u16_tokens(&tokens.train).unwrap());
        store(&path, key, &small).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        let part = |t: &String| (fingerprint_bytes(t.as_bytes()), t.len());
        assert_eq!(cache_key_parts(&tok, [part(&raw.train), part(&raw.validation), part(&raw.test)]), key);

        // Another tokenizer, or another split text, has another key.
        let other = AnyTok::Bpe(BpeTokenizer::fit(text, 3));
        assert_ne!(cache_key(&other, &raw), key);
        let mut moved = raw.clone();
        moved.test.push('x');
        assert_ne!(cache_key(&tok, &moved), key);
        assert!(load::<usize>(&path, key ^ 1, tok.vocab_size()).is_none());

        // A flipped token byte fails the fingerprint; a truncated file too.
        let mut data = std::fs::read(&path).unwrap();
        data[41] ^= 1;
        std::fs::write(&path, &data).unwrap();
        assert!(load::<usize>(&path, key, tok.vocab_size()).is_none());
        std::fs::write(&path, &data[..data.len() - 3]).unwrap();
        assert!(load::<usize>(&path, key, tok.vocab_size()).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
