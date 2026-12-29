//! Weighted byte BPE. Piece boundaries are fixed throughout training.

use super::model::{pieces, ByteBpe, Pair, VOCAB};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const MAX_UNIQUE_PIECES: usize = 1_000_000;

struct Word {
    ids: Vec<u16>,
    weight: usize,
}

#[derive(Default)]
struct Counts {
    frequency: usize,
    // At most one posting per word. A stale posting is harmless: the scan
    // checks which occurrences are still present before rewriting the word.
    words: Vec<u32>,
}

#[derive(Default)]
struct Index {
    pairs: HashMap<Pair, Counts>,
    fresh: Vec<Pair>,
    heap: BinaryHeap<(usize, Reverse<Pair>)>,
}

impl Index {
    // All occurrences of a new pair are added in one pass, grouped by word.
    fn add(&mut self, pair: Pair, word: u32, weight: usize) {
        let counts = self.pairs.entry(pair).or_insert_with(|| {
            self.fresh.push(pair);
            Counts::default()
        });
        counts.frequency += weight;
        if counts.words.last() != Some(&word) {
            counts.words.push(word);
        }
    }

    fn enqueue(&mut self) {
        for pair in self.fresh.drain(..) {
            let frequency = self.pairs[&pair].frequency;
            if frequency >= 2 {
                self.heap.push((frequency, Reverse(pair)));
            } else {
                self.pairs.remove(&pair);
            }
        }
        // Drop obsolete low-frequency entries even if they never reach the top.
        if self.heap.len() > self.pairs.len() * 2 + 65_536 {
            self.heap = self
                .pairs
                .iter()
                .map(|(&pair, c)| (c.frequency, Reverse(pair)))
                .collect();
        }
    }

    // Every new adjacency contains the newly assigned ID. An older pair
    // therefore only loses occurrences and can be forgotten below frequency 2.
    fn subtract(&mut self, pair: Pair, weight: usize) {
        if let Some(counts) = self.pairs.get_mut(&pair) {
            counts.frequency -= weight;
            if counts.frequency < 2 {
                self.pairs.remove(&pair);
            }
        }
    }

    fn best(&mut self) -> Option<(Pair, Vec<u32>)> {
        // Heap priorities are upper bounds. Refresh only the top until exact.
        while let Some((bound, Reverse(pair))) = self.heap.pop() {
            let Some(counts) = self.pairs.get(&pair) else {
                continue;
            };
            if counts.frequency == bound {
                return Some((pair, self.pairs.remove(&pair)?.words));
            }
            self.heap.push((counts.frequency, Reverse(pair)));
        }
        None
    }

    fn rewrite(&mut self, word: u32, entry: &mut Word, pair: Pair, new_id: u16) {
        let ids = &mut entry.ids;
        let mut read = 0;
        let mut written = 0;
        let mut previous_old = 0;
        while read < ids.len() {
            let first = ids[read];
            let matched = first == pair.0 && ids.get(read + 1) == Some(&pair.1);
            let next = if matched { new_id } else { first };
            // The chosen pair was removed wholesale. Only boundaries between
            // output tokens need updates, once even for adjacent replacements.
            if written > 0 && (matched || ids[written - 1] == new_id) {
                self.subtract((previous_old, first), entry.weight);
                self.add((ids[written - 1], next), word, entry.weight);
            }
            read += if matched { 2 } else { 1 };
            previous_old = ids[read - 1];
            ids[written] = next;
            written += 1;
        }
        ids.truncate(written);
    }
}

pub fn fit(sample: &[u8], target: usize) -> Result<ByteBpe, String> {
    if sample.is_empty() {
        return Err("La muestra de entrenamiento está vacía".into());
    }
    if !(256..=VOCAB).contains(&target) {
        return Err(format!("El vocabulario debe estar entre 256 y {VOCAB}"));
    }
    if target == 256 {
        return ByteBpe::from_merges(Vec::new());
    }

    let mut weights = HashMap::new();
    for piece in pieces(sample) {
        *weights.entry(piece).or_insert(0usize) += 1;
        if weights.len() > MAX_UNIQUE_PIECES {
            return Err(format!(
                "Más de {MAX_UNIQUE_PIECES} piezas únicas. Reduce la muestra de entrenamiento"
            ));
        }
    }
    let mut words = Vec::with_capacity(weights.len());
    let mut index = Index::default();
    for (piece, weight) in weights {
        let ids: Vec<u16> = piece.iter().copied().map(u16::from).collect();
        for window in ids.windows(2) {
            index.add((window[0], window[1]), words.len() as u32, weight);
        }
        words.push(Word { ids, weight });
    }
    index.enqueue();

    let mut merges = Vec::with_capacity(target - 256);
    for id in 256..target {
        let (pair, affected) = index.best().ok_or_else(|| {
            format!("Muestra insuficiente para {target} tokens. Sin pares repetidos al llegar a {id}")
        })?;
        for word in affected {
            index.rewrite(word, &mut words[word as usize], pair, id as u16);
        }
        merges.push(pair);
        index.enqueue();
    }
    ByteBpe::from_merges(merges)
}
