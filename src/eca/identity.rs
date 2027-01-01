use super::{Error, Result};

/// Opaque caller-supplied SHA-256 digest; the trusted host must compute/verify it.
/// This type alone does not authenticate bytes or a source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Digest([u8; 32]);
impl Digest {
    pub fn from_host(bytes: [u8; 32]) -> Result<Self> {
        if bytes == [0; 32] {
            return Err(Error::InvalidEvidence);
        }
        Ok(Self(bytes))
    }
    pub fn bytes(self) -> [u8; 32] {
        self.0
    }
}

/// Host-assigned identifiers, not credentials. 16 opaque bytes each.
/// Owner scope is assigned by the trusted host, NEVER by model/user text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    instance: [u8; 16],
    lineage: [u8; 16],
    owner: [u8; 16],
}
impl Binding {
    pub fn from_host(instance: [u8; 16], lineage: [u8; 16], owner: [u8; 16]) -> Result<Self> {
        if [instance, lineage, owner].contains(&[0; 16]) {
            return Err(Error::InvalidIdentity);
        }
        Ok(Self {
            instance,
            lineage,
            owner,
        })
    }
    pub fn instance(self) -> [u8; 16] {
        self.instance
    }
    pub fn lineage(self) -> [u8; 16] {
        self.lineage
    }
    pub fn owner(self) -> [u8; 16] {
        self.owner
    }
}

/// Observed capability bits, not permission grants. Unknown bits rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities(u8);
impl Capabilities {
    pub const TEXT: u8 = 1;
    pub const MOCK_TOOL: u8 = 2;
    pub const MEMORY: u8 = 4;
    pub fn from_host(bits: u8) -> Result<Self> {
        if bits & !7 != 0 {
            return Err(Error::InvalidIdentity);
        }
        Ok(Self(bits))
    }
    pub fn contains(self, bit: u8) -> bool {
        bit != 0 && bit & !7 == 0 && (self.0 & bit) == bit
    }
    pub fn bits(self) -> u8 {
        self.0
    }
}

/// Immutable read view. Only the trusted host constructs a new view on change.
/// This state is not persisted as truth: every start reconstructs current metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelfState {
    binding: Binding,
    model: Digest,
    tokenizer: Digest,
    config: Digest,
    policy: Digest,
    capabilities: Capabilities,
    context_tokens: u32,
    budget_tokens: u32,
}
impl SelfState {
    #[allow(clippy::too_many_arguments)]
    pub fn from_host(
        binding: Binding,
        model: Digest,
        tokenizer: Digest,
        config: Digest,
        policy: Digest,
        capabilities: Capabilities,
        context_tokens: u32,
        budget_tokens: u32,
    ) -> Result<Self> {
        if context_tokens == 0 || context_tokens > 1_048_576 || budget_tokens > context_tokens {
            return Err(Error::InvalidIdentity);
        }
        Ok(Self {
            binding,
            model,
            tokenizer,
            config,
            policy,
            capabilities,
            context_tokens,
            budget_tokens,
        })
    }
    pub fn binding(self) -> Binding {
        self.binding
    }
    pub fn model(self) -> Digest {
        self.model
    }
    pub fn tokenizer(self) -> Digest {
        self.tokenizer
    }
    pub fn config(self) -> Digest {
        self.config
    }
    pub fn policy(self) -> Digest {
        self.policy
    }
    pub fn capabilities(self) -> Capabilities {
        self.capabilities
    }
    pub fn context_tokens(self) -> u32 {
        self.context_tokens
    }
    pub fn budget_tokens(self) -> u32 {
        self.budget_tokens
    }
    pub fn memory_schema(self) -> u8 {
        1
    }
}
