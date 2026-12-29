//! Experimental C2 byte BPE. The file format also fixes the piece boundaries.
use std::collections::HashMap;

pub const VOCAB: usize = 32_000;
pub type Pair = (u16, u16);
const MAGIC: &[u8; 8] = b"AURBBP01";
const MAX_PIECE: usize = 64;
pub const MAX_FILE: usize = 18 + 4 * (VOCAB - 256);

// No Unicode tables, normalization or locale dependency. Non-ASCII bytes
// stay together with letters. Even a cut inside UTF-8 loses no information.
fn class(byte: u8) -> u8 {
    match byte {
        b'a'..=b'z' | b'A'..=b'Z' | 128..=255 => 0,
        b'0'..=b'9' => 1,
        b' ' | 9..=13 => 2,
        _ => 3,
    }
}

pub fn pieces(mut input: &[u8]) -> impl Iterator<Item = &[u8]> {
    std::iter::from_fn(move || {
        let first = class(*input.first()?);
        let mut n = 1;
        while n < input.len().min(MAX_PIECE) && class(input[n]) == first {
            n += 1;
        }
        let (piece, tail) = input.split_at(n);
        input = tail;
        Some(piece)
    })
}

#[derive(Debug)]
pub struct ByteBpe {
    tokens: Vec<Vec<u8>>,
    ranks: HashMap<Pair, u16>,
    merges: Vec<Pair>,
}

impl ByteBpe {
    pub fn from_merges(merges: Vec<Pair>) -> Result<Self, String> {
        if merges.len() > VOCAB - 256 {
            return Err("too many merges".into());
        }
        let mut model = Self {
            tokens: (0..=255u8).map(|b| vec![b]).collect(),
            ranks: HashMap::with_capacity(merges.len()),
            merges: Vec::with_capacity(merges.len()),
        };
        for (a, b) in merges {
            let id = model.tokens.len() as u16;
            if a >= id || b >= id {
                return Err(format!("invalid reference at token {id}"));
            }
            let mut raw = model.tokens[a as usize].clone();
            raw.extend_from_slice(&model.tokens[b as usize]);
            // Replaying earlier ranks must yield exactly these two children.
            // This also excludes duplicate byte strings and unreachable rules.
            if raw.len() > MAX_PIECE
                || pieces(&raw).count() != 1
                || model.encode(&raw) != [a, b]
            {
                return Err(format!("invalid or unreachable merge at token {id}"));
            }
            model.tokens.push(raw);
            model.ranks.insert((a, b), id);
            model.merges.push((a, b));
        }
        Ok(model)
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn merges(&self) -> &[Pair] {
        &self.merges
    }

    pub fn encode(&self, input: &[u8]) -> Vec<u16> {
        let mut ids = Vec::new();
        for piece in pieces(input) {
            let start = ids.len();
            ids.extend(piece.iter().copied().map(u16::from));
            // IDs increase with merge rank. A newly formed pair can only
            // match a later rule. Equal ranks resolve to the leftmost pair.
            while let Some((id, i)) = ids[start..]
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| self.ranks.get(&(w[0], w[1])).map(|&id| (id, i)))
                .min()
            {
                ids[start + i] = id;
                ids.remove(start + i + 1);
            }
        }
        ids
    }

    pub fn decode(&self, ids: &[u16]) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        for &id in ids {
            let raw = self.tokens.get(id as usize).ok_or_else(|| format!("unknown ID {id}"))?;
            out.extend_from_slice(raw);
        }
        Ok(out)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(18 + 4 * self.merges.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.vocab_size() as u16).to_le_bytes());
        for &(a, b) in self.merges() {
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
        }
        let check = checksum(&out);
        out.extend_from_slice(&check.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if !(18..=MAX_FILE).contains(&raw.len()) || !raw.starts_with(MAGIC) {
            return Err("expected an AURBBP01 tokenizer".into());
        }
        let size = u16::from_le_bytes([raw[8], raw[9]]) as usize;
        if !(256..=VOCAB).contains(&size) || raw.len() != 18 + 4 * (size - 256) {
            return Err("invalid vocabulary size or file length".into());
        }
        let (body, check) = raw.split_at(raw.len() - 8);
        if checksum(body).to_le_bytes().as_slice() != check {
            return Err("tokenizer checksum mismatch".into());
        }
        let merges = body[10..].chunks_exact(4).map(|p| {
            (u16::from_le_bytes([p[0], p[1]]), u16::from_le_bytes([p[2], p[3]]))
        }).collect();
        Self::from_merges(merges)
    }
}

// FNV-1a for accidental corruption only.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}
