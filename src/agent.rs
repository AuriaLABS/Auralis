//! Bucle cognitivo mínimo: contexto persistente + generación.

use crate::model::Gpt;
use crate::tokenizer::AnyTok;
use rand::rngs::ThreadRng;

pub struct Agent {
    pub memory: String,
    pub max_memory_chars: usize,
}

impl Agent {
    pub fn new() -> Self {
        Self {
            memory: String::new(),
            max_memory_chars: 400,
        }
    }

    pub fn remember(&mut self, turn: &str) {
        self.memory.push_str(turn);
        self.memory.push('\n');
        if self.memory.chars().count() > self.max_memory_chars {
            let drop_n = self.memory.chars().count() - self.max_memory_chars;
            self.memory = self.memory.chars().skip(drop_n).collect();
        }
    }

    pub fn reply(
        &mut self,
        user: &str,
        gpt: &Gpt,
        tok: &AnyTok,
        rng: &mut ThreadRng,
        n_tokens: usize,
    ) -> String {
        // The format auralis sft trains on (docs/sft.md): "Usuario: …",
        // "Auralis: …<|fin|>", one turn after another.
        self.remember(&format!("Usuario: {user}"));
        let prompt = format!("{}Auralis: ", self.memory);
        let mut ids = tok.encode(&prompt);
        if ids.is_empty() {
            ids = tok.encode("Auralis");
        }
        let start = ids.len();
        gpt.generate(&mut ids, n_tokens, 0.85, rng);
        let raw = tok.decode(&ids[start..]);
        let cut: String = crate::sft::cut_reply(&raw).chars().take(4000).collect();
        self.remember(&format!("Auralis: {cut}{}", crate::sft::END));
        cut
    }
}

impl Default for Agent {
    fn default() -> Self {
        Self::new()
    }
}
