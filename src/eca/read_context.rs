//! ECA-1 experimental read-only inference adapter.
//! Only the trusted host may select the binding, mode, state or ledger.
//! A model receives tokens, not authority to invoke these APIs.
use super::{Binding, Error, Event, Experiment};
use crate::{model::Gpt, tokenizer::AnyTok};
use std::borrow::Cow;

pub const MAX_METADATA_TOKENS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadMode {
    Off,
    StateOnly(Event),
    StateAndEpisode(Event),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    Disabled,
    Scope,
    TokenizerMismatch,
    ContextMismatch,
    InvalidPrompt,
    Budget,
    MetadataTooLarge,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Prepared<'a> {
    tokens: Cow<'a, [usize]>,
    prefix_len: usize,
}
impl Prepared<'_> {
    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }
}

/// Read-only. The off route borrows the exact prompt, never reads ECA state.
/// Metadata has a version, fixed alphabet/width, no owner/instance/lineage IDs,
/// raw digests, free text or tool commands. Append only the host-selected latest
/// episode. Zero outcome/origin/id means "no evidence supplied", not a negative.
/// Tokenize metadata separately from user tokens, preventing cross-boundary merges.
/// Reject overflows instead of truncating the prompt, episode or reserve.
pub fn prepare<'a>(
    model: &Gpt,
    tokenizer: &AnyTok,
    experiment: &Experiment,
    host_binding: Binding,
    mode: ReadMode,
    prompt: &'a [usize],
    reserve: usize,
) -> Result<Prepared<'a>, ReadError> {
    if prompt.is_empty() || prompt.iter().any(|&t| t >= model.cfg.vocab) {
        return Err(ReadError::InvalidPrompt);
    }
    let fits = |added: usize| {
        prompt
            .len()
            .checked_add(added)
            .and_then(|n| n.checked_add(reserve))
            .is_some_and(|n| n <= model.cfg.block)
    };
    if !fits(0) {
        return Err(ReadError::Budget);
    }
    if mode == ReadMode::Off {
        return Ok(Prepared {
            tokens: Cow::Borrowed(prompt),
            prefix_len: 0,
        });
    }
    let state = experiment.state().ok_or(ReadError::Disabled)?;
    let ledger = experiment.ledger().ok_or(ReadError::Disabled)?;
    if state.binding() != host_binding {
        return Err(ReadError::Scope);
    }
    // Even state-only: reject manually assembled inconsistent Experiment.
    ledger.len(host_binding).map_err(|_| ReadError::Scope)?;
    if tokenizer.vocab_size() != model.cfg.vocab {
        return Err(ReadError::TokenizerMismatch);
    }
    if state.context_tokens() as usize != model.cfg.block {
        return Err(ReadError::ContextMismatch);
    }
    if reserve > state.budget_tokens() as usize {
        return Err(ReadError::Budget);
    }
    let (requested, episode) = match mode {
        ReadMode::Off => unreachable!(),
        ReadMode::StateOnly(event) => (event, None),
        ReadMode::StateAndEpisode(event) => (
            event,
            ledger.latest(host_binding, event).map_err(|e| {
                if e == Error::BindingMismatch {
                    ReadError::Scope
                } else {
                    ReadError::Disabled
                }
            })?,
        ),
    };
    let (outcome, origin, historical_model_same, id) = episode.map_or((0, 0, 0, 0), |r| {
        (
            r.outcome() as u8,
            r.origin() as u8,
            u8::from(r.model() == state.model()),
            r.id(),
        )
    });
    let metadata = format!(
        "\nECA1 C={} B={:07} T={:07} E={} O={} R={} H={} I={:04}\n",
        state.capabilities().bits(),
        state.budget_tokens(),
        state.context_tokens(),
        requested as u8,
        outcome,
        origin,
        historical_model_same,
        id
    );
    let mut prefix = tokenizer.encode(&metadata);
    if prefix.is_empty() || prefix.len() > MAX_METADATA_TOKENS {
        return Err(ReadError::MetadataTooLarge);
    }
    if prefix.iter().any(|&t| t >= model.cfg.vocab) || tokenizer.decode(&prefix) != metadata {
        return Err(ReadError::TokenizerMismatch);
    }
    let prefix_len = prefix.len();
    if !fits(prefix_len) {
        return Err(ReadError::Budget);
    }
    prefix.extend_from_slice(prompt);
    Ok(Prepared {
        tokens: Cow::Owned(prefix),
        prefix_len,
    })
}

/// Actual Auralis inference, no cache, no writes, no tools. The caller retains
/// the exact prepared sequence to interpret the row-major logits.
pub fn logits(model: &Gpt, prepared: &Prepared<'_>) -> Result<Vec<f32>, ReadError> {
    // Revalidate against the actual model even if prepared using another config.
    if prepared.tokens().is_empty()
        || prepared.tokens().len() > model.cfg.block
        || prepared.tokens().iter().any(|&t| t >= model.cfg.vocab)
    {
        return Err(ReadError::InvalidPrompt);
    }
    Ok(model.logits(prepared.tokens()))
}
