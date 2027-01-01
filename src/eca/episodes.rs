use super::{Binding, Digest, Error, Result, SelfState};

pub const MAX_RECORDS: usize = 4096;
const MAGIC: &[u8; 4] = b"ECA0";
const VERSION: u8 = 1;
const HEADER: usize = 4 + 1 + 48 + 4;
const RECORD: usize = 4 + 3 + 32 + 32;
pub(super) const MAX_BYTES: usize = HEADER + MAX_RECORDS * RECORD + 4;

/// Closed vocabulary: never ingest free-form model responses, instructions, or secrets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Event {
    CheckpointObserved = 1,
    ToolResult = 2,
    Evaluation = 3,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Origin {
    Runtime = 1,
    Sandbox = 2,
    Reviewer = 3,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Outcome {
    Observed = 1,
    Simulated = 2,
    Verified = 3,
    Failed = 4,
}

fn valid(event: Event, origin: Origin, outcome: Outcome) -> bool {
    matches!(
        (event, origin, outcome),
        (
            Event::CheckpointObserved,
            Origin::Runtime,
            Outcome::Observed
        ) | (
            Event::ToolResult,
            Origin::Sandbox,
            Outcome::Simulated | Outcome::Failed
        ) | (
            Event::Evaluation,
            Origin::Reviewer,
            Outcome::Verified | Outcome::Failed
        )
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Episode {
    id: u32,
    event: Event,
    origin: Origin,
    outcome: Outcome,
    evidence: Digest,
    model: Digest,
}
impl Episode {
    pub fn id(self) -> u32 {
        self.id
    }
    pub fn event(self) -> Event {
        self.event
    }
    pub fn origin(self) -> Origin {
        self.origin
    }
    pub fn outcome(self) -> Outcome {
        self.outcome
    }
    pub fn evidence(self) -> Digest {
        self.evidence
    }
    pub fn model(self) -> Digest {
        self.model
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ledger {
    binding: Binding,
    records: Vec<Episode>,
}
impl Ledger {
    pub fn new(binding: Binding) -> Self {
        Self {
            binding,
            records: Vec::new(),
        }
    }
    fn check(&self, binding: Binding) -> Result<()> {
        if self.binding != binding {
            Err(Error::BindingMismatch)
        } else {
            Ok(())
        }
    }
    /// Host must vet evidence and consent before calling. The type checks distinguish
    /// observations, sandbox simulations and review verdicts; they do not prove truth.
    /// No user input/LLM text is accepted; no direct model write path exists.
    pub fn append(
        &mut self,
        state: SelfState,
        event: Event,
        origin: Origin,
        outcome: Outcome,
        evidence: Digest,
    ) -> Result<Episode> {
        self.check(state.binding())?;
        if !valid(event, origin, outcome) {
            return Err(Error::InvalidEvidence);
        }
        if self.records.len() >= MAX_RECORDS {
            return Err(Error::Capacity);
        }
        let episode = Episode {
            id: self.records.len() as u32 + 1,
            event,
            origin,
            outcome,
            evidence,
            model: state.model(),
        };
        self.records.push(episode);
        Ok(episode)
    }
    pub fn get(&self, binding: Binding, id: u32) -> Result<Option<Episode>> {
        self.check(binding)?;
        Ok(id
            .checked_sub(1)
            .and_then(|i| self.records.get(i as usize).copied()))
    }
    pub fn latest(&self, binding: Binding, event: Event) -> Result<Option<Episode>> {
        self.check(binding)?;
        Ok(self
            .records
            .iter()
            .rev()
            .find(|r| r.event == event)
            .copied())
    }
    pub fn len(&self, binding: Binding) -> Result<usize> {
        self.check(binding)?;
        Ok(self.records.len())
    }
    pub fn encode(&self, binding: Binding) -> Result<Vec<u8>> {
        self.check(binding)?;
        let mut bytes = Vec::with_capacity(HEADER + self.records.len() * RECORD + 4);
        bytes.extend(MAGIC);
        bytes.push(VERSION);
        bytes.extend(binding.instance());
        bytes.extend(binding.lineage());
        bytes.extend(binding.owner());
        bytes.extend((self.records.len() as u32).to_le_bytes());
        for r in &self.records {
            bytes.extend(r.id.to_le_bytes());
            bytes.extend([r.event as u8, r.origin as u8, r.outcome as u8]);
            bytes.extend(r.evidence.bytes());
            bytes.extend(r.model.bytes());
        }
        bytes.extend(crc32(&bytes).to_le_bytes());
        Ok(bytes)
    }
    pub fn decode(binding: Binding, bytes: &[u8]) -> Result<Self> {
        if bytes.len() < HEADER + 4 || bytes.len() > MAX_BYTES || &bytes[..4] != MAGIC {
            return Err(Error::Corrupt);
        }
        if bytes[4] != VERSION {
            return Err(Error::UnsupportedVersion);
        }
        let (body, checksum) = bytes.split_at(bytes.len() - 4);
        if crc32(body).to_le_bytes().as_slice() != checksum {
            return Err(Error::Corrupt);
        }
        let found = Binding::from_host(
            array(&body[5..21])?,
            array(&body[21..37])?,
            array(&body[37..53])?,
        )
        .map_err(|_| Error::Corrupt)?;
        if binding != found {
            return Err(Error::BindingMismatch);
        }
        let count = u32::from_le_bytes(array(&body[53..57])?) as usize;
        if count > MAX_RECORDS || body.len() != HEADER + count * RECORD {
            return Err(Error::Corrupt);
        }
        let mut records = Vec::with_capacity(count);
        for (i, chunk) in body[HEADER..].as_chunks::<RECORD>().0.iter().enumerate() {
            let id = u32::from_le_bytes(array(&chunk[..4])?);
            if id != i as u32 + 1 {
                return Err(Error::Corrupt);
            }
            let event = match chunk[4] {
                1 => Event::CheckpointObserved,
                2 => Event::ToolResult,
                3 => Event::Evaluation,
                _ => return Err(Error::Corrupt),
            };
            let origin = match chunk[5] {
                1 => Origin::Runtime,
                2 => Origin::Sandbox,
                3 => Origin::Reviewer,
                _ => return Err(Error::Corrupt),
            };
            let outcome = match chunk[6] {
                1 => Outcome::Observed,
                2 => Outcome::Simulated,
                3 => Outcome::Verified,
                4 => Outcome::Failed,
                _ => return Err(Error::Corrupt),
            };
            if !valid(event, origin, outcome) {
                return Err(Error::Corrupt);
            }
            let evidence = Digest::from_host(array(&chunk[7..39])?).map_err(|_| Error::Corrupt)?;
            let model = Digest::from_host(array(&chunk[39..71])?).map_err(|_| Error::Corrupt)?;
            records.push(Episode {
                id,
                event,
                origin,
                outcome,
                evidence,
                model,
            });
        }
        Ok(Self { binding, records })
    }
}
fn array<const N: usize>(slice: &[u8]) -> Result<[u8; N]> {
    slice.try_into().map_err(|_| Error::Corrupt)
}
// IEEE CRC-32: accidental corruption detector ONLY, not authentication.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crc_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
    }
    #[test]
    fn recomputed_checksum_does_not_bypass_schema_validation() {
        let b = Binding::from_host([1; 16], [2; 16], [3; 16]).unwrap();
        let state = SelfState::from_host(
            b,
            Digest::from_host([1; 32]).unwrap(),
            Digest::from_host([2; 32]).unwrap(),
            Digest::from_host([3; 32]).unwrap(),
            Digest::from_host([4; 32]).unwrap(),
            super::super::Capabilities::from_host(1).unwrap(),
            512,
            16,
        )
        .unwrap();
        let mut l = Ledger::new(b);
        l.append(
            state,
            Event::ToolResult,
            Origin::Sandbox,
            Outcome::Simulated,
            Digest::from_host([5; 32]).unwrap(),
        )
        .unwrap();
        let original = l.encode(b).unwrap();
        for (index, value) in [
            (HEADER, 2),
            (HEADER + 4, 99),
            (HEADER + 5, 1),
            (HEADER + 6, 3),
            (53, 2),
        ] {
            let mut changed = original.clone();
            changed[index] = value;
            let end = changed.len() - 4;
            let checksum = crc32(&changed[..end]);
            changed[end..].copy_from_slice(&checksum.to_le_bytes());
            assert_eq!(Ledger::decode(b, &changed), Err(Error::Corrupt));
        }
    }
}
