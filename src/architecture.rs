//! Versioned model-architecture configuration for Brain experiments.
//!
//! Architecture policy is intentionally separate from RunConfig so model
//! experiments do not reinterpret training/data/optimizer semantics.

use crate::model::{Config, NormalizationKind};
use crate::position::PositionKind;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;

pub const ARCHITECTURE_CONFIG_SCHEMA_VERSION: u32 = 5;
/// Schema written only by models with tied embeddings: schema 5 plus
/// `embeddings=tied`. Untied models keep writing schema 5, so their text and
/// fingerprint do not change.
pub const ARCHITECTURE_TIED_SCHEMA_VERSION: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchitectureConfig {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub attention_window: usize,
    pub n_layer: usize,
    pub block: usize,
    pub n_ff: usize,
    pub normalization: NormalizationKind,
    pub position: PositionKind,
    /// Output projection tied to the token embedding.
    pub tied_embeddings: bool,
    /// With tied embeddings, scale the output projection by `1/√n_embd`
    /// (`output_scale=inv_sqrt_d`, schema 6 only).
    pub scaled_tied_output: bool,
}

impl Default for ArchitectureConfig {
    fn default() -> Self {
        Self {
            n_embd: 32,
            n_head: 4,
            n_kv_head: 4,
            attention_window: 0,
            n_layer: 2,
            block: 32,
            n_ff: 96,
            normalization: NormalizationKind::LayerNorm,
            position: PositionKind::LearnedAbsolute,
            tied_embeddings: false,
            scaled_tied_output: false,
        }
    }
}

impl ArchitectureConfig {
    pub fn from_model(
        cfg: Config,
        normalization: NormalizationKind,
        position: PositionKind,
    ) -> Self {
        Self::from_model_with_kv_heads(cfg, normalization, position, cfg.n_head)
    }

    pub fn from_model_with_kv_heads(
        cfg: Config,
        normalization: NormalizationKind,
        position: PositionKind,
        n_kv_head: usize,
    ) -> Self {
        Self::from_model_with_attention(
            cfg,
            normalization,
            position,
            n_kv_head,
            0,
        )
    }

    pub fn from_model_with_attention(
        cfg: Config,
        normalization: NormalizationKind,
        position: PositionKind,
        n_kv_head: usize,
        attention_window: usize,
    ) -> Self {
        Self {
            n_embd: cfg.n_embd,
            n_head: cfg.n_head,
            n_kv_head,
            attention_window,
            n_layer: cfg.n_layer,
            block: cfg.block,
            n_ff: cfg.n_ff,
            normalization,
            position,
            tied_embeddings: false,
            scaled_tied_output: false,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_embd == 0 || self.n_embd > 4096 {
            return Err("n_embd must be in 1..=4096".into());
        }
        if self.n_head == 0 || self.n_head > 256 {
            return Err("n_head must be in 1..=256".into());
        }
        if self.n_kv_head == 0 || self.n_kv_head > self.n_head {
            return Err("n_kv_head must be in 1..=n_head".into());
        }
        if self.n_head % self.n_kv_head != 0 {
            return Err("n_head must be divisible by n_kv_head".into());
        }
        if self.attention_window > self.block {
            return Err("attention_window must be 0 (dense) or <= block".into());
        }
        if self.n_layer == 0 || self.n_layer > 64 {
            return Err("n_layer must be in 1..=64".into());
        }
        if self.block == 0 || self.block > 8192 {
            return Err("block must be in 1..=8192".into());
        }
        if self.n_ff == 0 || self.n_ff > 16384 {
            return Err("n_ff must be in 1..=16384".into());
        }
        if self.n_embd % self.n_head != 0 {
            return Err("n_embd must be divisible by n_head".into());
        }
        if self.position == PositionKind::Rope && (self.n_embd / self.n_head) % 2 != 0 {
            return Err("RoPE requires an even per-head width".into());
        }
        Ok(())
    }

    pub fn model_config(&self, vocab: usize) -> Result<Config, String> {
        self.validate()?;
        if vocab <= 1 || vocab > 65_536 {
            return Err("vocab must be in 2..=65536".into());
        }
        Ok(Config {
            vocab,
            n_embd: self.n_embd,
            n_head: self.n_head,
            n_layer: self.n_layer,
            block: self.block,
            n_ff: self.n_ff,
        })
    }

    pub fn matches_model(&self, cfg: Config) -> bool {
        self.n_embd == cfg.n_embd
            && self.n_head == cfg.n_head
            && self.n_layer == cfg.n_layer
            && self.block == cfg.block
            && self.n_ff == cfg.n_ff
    }

    pub fn encode(&self) -> String {
        let text = self.encode_untied();
        if self.tied_embeddings {
            let v5 = format!("auralis_architecture={ARCHITECTURE_CONFIG_SCHEMA_VERSION}\n");
            let v6 = format!("auralis_architecture={ARCHITECTURE_TIED_SCHEMA_VERSION}\n");
            let scaled = if self.scaled_tied_output { "output_scale=inv_sqrt_d\n" } else { "" };
            format!("{}embeddings=tied\n{scaled}", text.replacen(&v5, &v6, 1))
        } else {
            text
        }
    }

    fn encode_untied(&self) -> String {
        format!(
            concat!(
                "auralis_architecture={}\n",
                "n_embd={}\n",
                "n_head={}\n",
                "n_kv_head={}\n",
                "attention_window={}\n",
                "n_layer={}\n",
                "block={}\n",
                "n_ff={}\n",
                "normalization={}\n",
                "position={}\n"
            ),
            ARCHITECTURE_CONFIG_SCHEMA_VERSION,
            self.n_embd,
            self.n_head,
            self.n_kv_head,
            self.attention_window,
            self.n_layer,
            self.block,
            self.n_ff,
            self.normalization.as_str(),
            self.position.as_str(),
        )
    }

    /// Decode schema 2 and migrate historical schema 1 to LayerNorm.
    pub fn decode(text: &str) -> Result<Self, String> {
        let mut version = None;
        let mut n_embd = None;
        let mut n_head = None;
        let mut n_kv_head = None;
        let mut attention_window = None;
        let mut n_layer = None;
        let mut block = None;
        let mut n_ff = None;
        let mut normalization = None;
        let mut position = None;
        let mut embeddings = None;
        let mut output_scale = None;

        for (line_index, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (key, value) = line
                .split_once('=')
                .ok_or_else(|| format!("invalid architecture line {}: expected key=value", line_index + 1))?;
            let key = key.trim();
            let value = value.trim();
            match key {
                "auralis_architecture" => set_once(&mut version, value, key)?,
                "n_embd" => set_once(&mut n_embd, value, key)?,
                "n_head" => set_once(&mut n_head, value, key)?,
                "n_kv_head" => set_once(&mut n_kv_head, value, key)?,
                "attention_window" => set_once(&mut attention_window, value, key)?,
                "n_layer" => set_once(&mut n_layer, value, key)?,
                "block" => set_once(&mut block, value, key)?,
                "n_ff" => set_once(&mut n_ff, value, key)?,
                "normalization" => set_once(&mut normalization, value, key)?,
                "position" => set_once(&mut position, value, key)?,
                "embeddings" => set_once(&mut embeddings, value, key)?,
                "output_scale" => set_once(&mut output_scale, value, key)?,
                other => return Err(format!("unknown architecture field {other}")),
            }
        }

        let version: u32 = required(version, "auralis_architecture")?;
        let tied_embeddings = match (version, embeddings.as_deref()) {
            (ARCHITECTURE_TIED_SCHEMA_VERSION, Some("tied")) => true,
            (ARCHITECTURE_TIED_SCHEMA_VERSION, Some(other)) => {
                return Err(format!("embeddings={other} is not supported (schema 6 only writes tied)"))
            }
            (ARCHITECTURE_TIED_SCHEMA_VERSION, None) => return Err("architecture schema 6 requires embeddings=tied".into()),
            (_, Some(_)) => return Err(format!("architecture schema {version} must not contain embeddings")),
            (_, None) => false,
        };
        let scaled_tied_output = match output_scale.as_deref() {
            None => false,
            Some("inv_sqrt_d") if tied_embeddings => true,
            Some("inv_sqrt_d") => return Err("output_scale needs embeddings=tied".into()),
            Some(other) => return Err(format!("output_scale={other} is not supported (inv_sqrt_d)")),
        };
        let n_head_value: usize = required(n_head.clone(), "n_head")?;
        let (normalization, position, n_kv_head_value, attention_window_value) = match version {
            1 => {
                if normalization.is_some()
                    || position.is_some()
                    || n_kv_head.is_some()
                    || attention_window.is_some()
                {
                    return Err(
                        "architecture schema 1 must not contain normalization, position, n_kv_head or attention_window".into(),
                    );
                }
                (
                    NormalizationKind::LayerNorm,
                    PositionKind::LearnedAbsolute,
                    n_head_value,
                    0,
                )
            }
            2 => {
                if position.is_some() || n_kv_head.is_some() || attention_window.is_some() {
                    return Err(
                        "architecture schema 2 must not contain position, n_kv_head or attention_window".into(),
                    );
                }
                (
                    required::<NormalizationKind>(normalization, "normalization")?,
                    PositionKind::LearnedAbsolute,
                    n_head_value,
                    0,
                )
            }
            3 => {
                if n_kv_head.is_some() || attention_window.is_some() {
                    return Err(
                        "architecture schema 3 must not contain n_kv_head or attention_window".into(),
                    );
                }
                (
                    required::<NormalizationKind>(normalization, "normalization")?,
                    required::<PositionKind>(position, "position")?,
                    n_head_value,
                    0,
                )
            }
            4 => {
                if attention_window.is_some() {
                    return Err("architecture schema 4 must not contain attention_window".into());
                }
                (
                    required::<NormalizationKind>(normalization, "normalization")?,
                    required::<PositionKind>(position, "position")?,
                    required::<usize>(n_kv_head, "n_kv_head")?,
                    0,
                )
            }
            ARCHITECTURE_CONFIG_SCHEMA_VERSION | ARCHITECTURE_TIED_SCHEMA_VERSION => (
                required::<NormalizationKind>(normalization, "normalization")?,
                required::<PositionKind>(position, "position")?,
                required::<usize>(n_kv_head, "n_kv_head")?,
                required::<usize>(attention_window, "attention_window")?,
            ),
            other => {
                return Err(format!(
                    "architecture schema version {other} is unsupported (expected 1, 2, 3, 4, {ARCHITECTURE_CONFIG_SCHEMA_VERSION} or {ARCHITECTURE_TIED_SCHEMA_VERSION}); explicit migration required"
                ))
            }
        };
        let cfg = Self {
            n_embd: required(n_embd, "n_embd")?,
            n_head: n_head_value,
            n_kv_head: n_kv_head_value,
            attention_window: attention_window_value,
            n_layer: required(n_layer, "n_layer")?,
            block: required(block, "block")?,
            n_ff: required(n_ff, "n_ff")?,
            normalization,
            position,
            tied_embeddings,
            scaled_tied_output,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .map_err(|e| format!("cannot read architecture config {}: {e}", path.display()))?;
        Self::decode(&text)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        fs::write(path, self.encode())
            .map_err(|e| format!("cannot write architecture config {}: {e}", path.display()))
    }

    pub fn fingerprint(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for byte in self.encode().bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    pub fn line(&self) -> String {
        let schema = if self.tied_embeddings { ARCHITECTURE_TIED_SCHEMA_VERSION } else { ARCHITECTURE_CONFIG_SCHEMA_VERSION };
        let tied = match (self.tied_embeddings, self.scaled_tied_output) {
            (true, true) => " embeddings=tied output_scale=inv_sqrt_d",
            (true, false) => " embeddings=tied",
            _ => "",
        };
        format!(
            "architecture | schema={} n_embd={} n_head={} n_kv_head={} attention_window={} n_layer={} block={} n_ff={} normalization={} position={}{tied} fingerprint={:016x}",
            schema,
            self.n_embd,
            self.n_head,
            self.n_kv_head,
            self.attention_window,
            self.n_layer,
            self.block,
            self.n_ff,
            self.normalization.as_str(),
            self.position.as_str(),
            self.fingerprint(),
        )
    }
}

pub fn architecture_path(checkpoint: impl AsRef<Path>) -> PathBuf {
    let mut raw = checkpoint.as_ref().as_os_str().to_os_string();
    raw.push(".architecture");
    PathBuf::from(raw)
}

fn set_once(slot: &mut Option<String>, value: &str, key: &str) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("duplicate architecture field {key}"));
    }
    if value.is_empty() {
        return Err(format!("empty architecture field {key}"));
    }
    *slot = Some(value.to_string());
    Ok(())
}

fn required<T: FromStr>(value: Option<String>, key: &str) -> Result<T, String> {
    value
        .ok_or_else(|| format!("architecture missing {key}"))?
        .parse()
        .map_err(|_| format!("invalid architecture value for {key}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_matches_historical_tiny_architecture() {
        let a = ArchitectureConfig::default();
        let cfg = a.model_config(101).unwrap();
        assert_eq!(cfg, Config::tiny(101));
        assert_eq!(a.normalization, NormalizationKind::LayerNorm);
        assert_eq!(a.position, PositionKind::LearnedAbsolute);
        assert_eq!(a.n_kv_head, a.n_head);
        assert_eq!(a.attention_window, 0);
    }

    #[test]
    fn local_attention_window_roundtrips_and_invalid_window_fails_closed() {
        let mut cfg = ArchitectureConfig::default();
        cfg.attention_window = 8;
        cfg.validate().unwrap();
        let decoded = ArchitectureConfig::decode(&cfg.encode()).unwrap();
        assert_eq!(decoded.attention_window, 8);

        cfg.attention_window = cfg.block + 1;
        assert!(cfg.validate().unwrap_err().contains("attention_window"));
    }

    #[test]
    fn schema_four_migrates_to_dense_attention() {
        let text = concat!(
            "auralis_architecture=4\n",
            "n_embd=16\n",
            "n_head=4\n",
            "n_kv_head=2\n",
            "n_layer=2\n",
            "block=8\n",
            "n_ff=32\n",
            "normalization=layernorm\n",
            "position=learned_absolute\n",
        );
        let cfg = ArchitectureConfig::decode(text).unwrap();
        assert_eq!(cfg.n_kv_head, 2);
        assert_eq!(cfg.attention_window, 0);
    }

    #[test]
    fn grouped_query_head_counts_validate_and_mha_is_default() {
        let mut cfg = ArchitectureConfig::default();
        assert_eq!(cfg.n_kv_head, cfg.n_head);
        for kv_heads in [1usize, 2, 4] {
            cfg.n_kv_head = kv_heads;
            cfg.validate().unwrap();
            let decoded = ArchitectureConfig::decode(&cfg.encode()).unwrap();
            assert_eq!(decoded.n_kv_head, kv_heads);
        }
        cfg.n_kv_head = 3;
        assert!(cfg.validate().unwrap_err().contains("divisible"));
        cfg.n_kv_head = 0;
        assert!(cfg.validate().unwrap_err().contains("n_kv_head"));
    }

    #[test]
    fn schema_three_migrates_to_mha_kv_heads() {
        let text = concat!(
            "auralis_architecture=3\n",
            "n_embd=16\n",
            "n_head=4\n",
            "n_layer=2\n",
            "block=8\n",
            "n_ff=32\n",
            "normalization=layernorm\n",
            "position=learned_absolute\n",
        );
        let cfg = ArchitectureConfig::decode(text).unwrap();
        assert_eq!(cfg.n_head, 4);
        assert_eq!(cfg.n_kv_head, 4);
    }

    #[test]
    fn one_and_multi_layer_head_configs_validate() {
        for cfg in [
            ArchitectureConfig { n_embd: 8, n_head: 1, n_kv_head: 1, n_layer: 1, block: 8, n_ff: 16, ..ArchitectureConfig::default() },
            ArchitectureConfig { n_embd: 16, n_head: 2, n_kv_head: 2, n_layer: 3, block: 16, n_ff: 32, ..ArchitectureConfig::default() },
            ArchitectureConfig { n_embd: 32, n_head: 4, n_kv_head: 4, attention_window: 0, n_layer: 4, block: 32, n_ff: 96, normalization: NormalizationKind::RmsNorm, position: PositionKind::Rope, tied_embeddings: false, scaled_tied_output: false },
        ] {
            cfg.validate().unwrap();
            assert_eq!(ArchitectureConfig::decode(&cfg.encode()).unwrap(), cfg);
        }
    }

    #[test]
    fn schema_one_migrates_exactly_to_layernorm() {
        let old = "auralis_architecture=1\nn_embd=32\nn_head=4\nn_layer=2\nblock=32\nn_ff=96\n";
        let decoded = ArchitectureConfig::decode(old).unwrap();
        assert_eq!(decoded, ArchitectureConfig::default());
        assert!(decoded.encode().starts_with("auralis_architecture=5\n"));
        assert!(decoded.encode().contains("normalization=layernorm\n"));
        assert!(decoded.encode().contains("position=learned_absolute\n"));
    }

    #[test]
    fn schema_two_migrates_to_learned_absolute() {
        let old = concat!(
            "auralis_architecture=2\n",
            "n_embd=32\n",
            "n_head=4\n",
            "n_layer=2\n",
            "block=32\n",
            "n_ff=96\n",
            "normalization=rmsnorm\n"
        );
        let decoded = ArchitectureConfig::decode(old).unwrap();
        assert_eq!(decoded.normalization, NormalizationKind::RmsNorm);
        assert_eq!(decoded.position, PositionKind::LearnedAbsolute);
        assert!(decoded.encode().starts_with("auralis_architecture=5\n"));
    }

    #[test]
    fn alibi_roundtrips_in_current_schema_without_rope_head_width_constraint() {
        let cfg = ArchitectureConfig {
            n_embd: 6,
            n_head: 2,
            n_kv_head: 2,
            attention_window: 0,
            n_layer: 1,
            block: 8,
            n_ff: 12,
            normalization: NormalizationKind::LayerNorm,
            position: PositionKind::Alibi,
            tied_embeddings: false,
            scaled_tied_output: false,
        };
        cfg.validate().unwrap();
        let decoded = ArchitectureConfig::decode(&cfg.encode()).unwrap();
        assert_eq!(decoded, cfg);
        assert!(decoded.encode().contains("position=alibi\n"));
    }

    #[test]
    fn rope_requires_even_head_width() {
        let bad = ArchitectureConfig {
            n_embd: 6,
            n_head: 2,
            n_kv_head: 2,
            attention_window: 0,
            n_layer: 1,
            block: 8,
            n_ff: 12,
            normalization: NormalizationKind::LayerNorm,
            position: PositionKind::Rope,
            tied_embeddings: false,
            scaled_tied_output: false,
        };
        assert!(bad.validate().is_err());

        let learned = ArchitectureConfig {
            position: PositionKind::LearnedAbsolute,
            ..bad
        };
        learned.validate().unwrap();
    }

    #[test]
    fn invalid_or_future_configs_fail_closed() {
        let bad = ArchitectureConfig { n_embd: 10, n_head: 3, ..ArchitectureConfig::default() };
        assert!(bad.validate().is_err());
        assert!(ArchitectureConfig::decode(
            "auralis_architecture=4\nn_embd=32\nn_head=4\nn_layer=2\nblock=32\nn_ff=96\nnormalization=layernorm\nposition=learned_absolute\n"
        ).is_err());
        assert!(ArchitectureConfig::decode(
            "auralis_architecture=3\nn_embd=32\nn_head=4\nn_layer=2\nblock=32\nn_ff=96\nnormalization=unknown\nposition=learned_absolute\n"
        ).is_err());
        assert!(ArchitectureConfig::decode(
            "auralis_architecture=3\nn_embd=32\nn_head=4\nn_layer=2\nblock=32\nn_ff=96\nnormalization=layernorm\nposition=learned_absolute\nunknown=1\n"
        ).is_err());
    }

    #[test]
    fn sidecar_path_and_save_roundtrip_are_stable() {
        let cfg = ArchitectureConfig {
            normalization: NormalizationKind::RmsNorm,
            ..ArchitectureConfig::default()
        };
        let dir = std::env::temp_dir();
        let checkpoint = dir.join(format!("auralis-architecture-{}.bin", std::process::id()));
        let sidecar = architecture_path(&checkpoint);
        cfg.save(&sidecar).unwrap();
        assert_eq!(ArchitectureConfig::load(&sidecar).unwrap(), cfg);
        let _ = fs::remove_file(sidecar);
    }

    #[test]
    fn tied_embeddings_use_schema_6_and_untied_text_is_unchanged() {
        let untied = ArchitectureConfig::default();
        let text = untied.encode();
        assert!(text.starts_with("auralis_architecture=5\n"));
        assert!(!text.contains("embeddings"));
        let tied = ArchitectureConfig { tied_embeddings: true, ..untied };
        let tied_text = tied.encode();
        assert!(tied_text.starts_with("auralis_architecture=6\n"));
        assert!(tied_text.ends_with("embeddings=tied\n"));
        assert_eq!(ArchitectureConfig::decode(&tied_text).unwrap(), tied);
        assert_eq!(ArchitectureConfig::decode(&text).unwrap(), untied);
        assert_ne!(tied.fingerprint(), untied.fingerprint());
        assert!(tied.line().contains("schema=6") && tied.line().contains("embeddings=tied"));
        // Schema 6 needs embeddings=tied; older schemas reject the field.
        assert!(ArchitectureConfig::decode(&tied_text.replace("embeddings=tied\n", "")).is_err());
        assert!(ArchitectureConfig::decode(&tied_text.replace("embeddings=tied", "embeddings=untied")).is_err());
        assert!(ArchitectureConfig::decode(&format!("{text}embeddings=tied\n")).is_err());
        let scaled = ArchitectureConfig { scaled_tied_output: true, ..tied };
        let scaled_text = scaled.encode();
        assert!(scaled_text.ends_with("embeddings=tied\noutput_scale=inv_sqrt_d\n"));
        assert_eq!(ArchitectureConfig::decode(&scaled_text).unwrap(), scaled);
        assert_ne!(scaled.fingerprint(), tied.fingerprint());
        assert!(ArchitectureConfig::decode(&scaled_text.replace("embeddings=tied\n", "")).is_err());
        assert!(ArchitectureConfig::decode(&scaled_text.replace("inv_sqrt_d", "two")).is_err());
    }
}
