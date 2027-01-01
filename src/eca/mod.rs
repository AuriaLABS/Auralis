//! ECA-0: trusted-host reference contracts, not an authorization server.
//! Never expose constructors, mutation or paths to the model or untrusted clients.
mod episodes;
mod identity;
mod storage;

pub use episodes::{Episode, Event, Ledger, Origin, Outcome};
pub use identity::{Binding, Capabilities, Digest, SelfState};
pub use storage::{open, save_atomic, Experiment};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidIdentity,
    InvalidEvidence,
    BindingMismatch,
    Capacity,
    Disabled,
    Corrupt,
    UnsupportedVersion,
    Io,
    CommitUncertain,
    InvalidPath,
}
pub type Result<T> = std::result::Result<T, Error>;

pub mod read_context;

pub mod metacognition;

pub mod selective;
