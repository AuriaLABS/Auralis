//! Supervised fine-tuning on conversations (C3a, docs/sft.md).
//!
//! A conversation is rendered in the chat's format, one turn per line:
//!
//! ```text
//! Sistema: …        (optional, only first)
//! Usuario: …
//! Auralis: …
//! ```
//!
//! and the loss counts only the assistant's tokens: its reply and the `\n`
//! that ends it, so the model learns where a reply stops. Each turn's prefix
//! (`Usuario: …\nAuralis: `) is encoded on its own, as the chat encodes its
//! prompt, so the tokens trained on are the ones generated at inference.

use crate::experiment::deterministic_index;
use crate::json::Json;
use crate::model::{BackwardWorkspace, Gpt};
use crate::optim::Adam;
use crate::tokenizer::AnyTok;

pub const USER: &str = "Usuario: ";
pub const ASSISTANT: &str = "Auralis: ";
pub const SYSTEM: &str = "Sistema: ";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

/// Reads one JSONL line: `{"messages": [{"role": "user", "content": "…"}, …]}`.
/// Roles: `system` (only first), `user`, `assistant` (`auralis` too);
/// turns alternate and the last is the assistant's.
pub fn parse_conversation(line: &str) -> Result<Vec<Message>, String> {
    let v = Json::parse(line)?;
    let msgs = v
        .get("messages")
        .and_then(Json::as_array)
        .ok_or("falta \"messages\": [...]")?;
    let mut out = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let role = match m.get("role").and_then(Json::as_str) {
            Some("system") if i == 0 => Role::System,
            Some("user") => Role::User,
            Some("assistant" | "auralis") => Role::Assistant,
            Some(other) => return Err(format!("mensaje {i}: rol {other:?} no válido aquí")),
            None => return Err(format!("mensaje {i}: falta \"role\"")),
        };
        let content = m
            .get("content")
            .and_then(Json::as_str)
            .ok_or(format!("mensaje {i}: falta \"content\""))?;
        // A line break inside a turn would start what looks like a new turn.
        let content = content.trim().replace("\r\n", "\n").replace('\n', " ");
        if content.is_empty() {
            return Err(format!("mensaje {i}: vacío"));
        }
        out.push(Message { role, content });
    }
    let turns: Vec<Role> = out
        .iter()
        .map(|m| m.role)
        .filter(|r| *r != Role::System)
        .collect();
    if turns.is_empty() {
        return Err("conversación sin turnos".into());
    }
    for (i, r) in turns.iter().enumerate() {
        let want = if i % 2 == 0 {
            Role::User
        } else {
            Role::Assistant
        };
        if *r != want {
            return Err(
                "los turnos tienen que alternar usuario y asistente, empezando por el usuario"
                    .into(),
            );
        }
    }
    if *turns.last().unwrap() != Role::Assistant {
        return Err("la conversación tiene que acabar en una respuesta del asistente".into());
    }
    Ok(out)
}

/// A tokenized conversation: `weights[i]` is 1 where `tokens[i]` is a token
/// the assistant wrote.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub tokens: Vec<usize>,
    pub weights: Vec<f32>,
}

pub fn encode(conv: &[Message], tok: &AnyTok) -> Sample {
    let (mut tokens, mut weights) = (Vec::new(), Vec::new());
    let mut prefix = String::new();
    for m in conv {
        match m.role {
            Role::System => prefix.push_str(&format!("{SYSTEM}{}\n", m.content)),
            Role::User => prefix.push_str(&format!("{USER}{}\n{ASSISTANT}", m.content)),
            Role::Assistant => {
                let p = tok.encode(&prefix);
                weights.extend(std::iter::repeat_n(0.0, p.len()));
                tokens.extend(p);
                prefix.clear();
                let r = tok.encode(&format!("{}\n", m.content));
                weights.extend(std::iter::repeat_n(1.0, r.len()));
                tokens.extend(r);
            }
        }
    }
    Sample { tokens, weights }
}

/// The training window of a sample: its first `block + 1` tokens, so that
/// `x = w[..n]`, `y = w[1..]` and the weight of each target is that of the
/// token it predicts. `None` when no assistant token is left in it.
pub fn window(s: &Sample, block: usize) -> Option<(&[usize], &[usize], &[f32])> {
    let n = s.tokens.len().min(block + 1);
    if n < 2 {
        return None;
    }
    let w = &s.weights[1..n];
    if !w.iter().any(|v| *v > 0.0) {
        return None;
    }
    Some((&s.tokens[..n - 1], &s.tokens[1..n], w))
}

/// Reads a JSONL file into samples. Lines that are empty or start with `#`
/// are skipped; a bad line is an error naming it.
pub fn load(text: &str, tok: &AnyTok, block: usize) -> Result<SftData, String> {
    let mut data = SftData::default();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let conv = parse_conversation(line).map_err(|e| format!("línea {}: {e}", ln + 1))?;
        let s = encode(&conv, tok);
        if s.tokens.iter().any(|&t| t >= tok.vocab_size()) {
            return Err(format!("línea {}: token fuera del vocabulario", ln + 1));
        }
        data.conversations += 1;
        if s.tokens.len() > block + 1 {
            data.truncated += 1;
        }
        if window(&s, block).is_none() {
            data.skipped += 1;
            continue;
        }
        data.samples.push(s);
    }
    Ok(data)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SftData {
    pub samples: Vec<Sample>,
    pub conversations: usize,
    /// Longer than the context: only their first `block + 1` tokens count.
    pub truncated: usize,
    /// No assistant token fits in the context: left out.
    pub skipped: usize,
}

impl SftData {
    /// Splits off every `k`-th sample (by a fixed hash of its tokens, so the
    /// split does not depend on the order of the file) for evaluation.
    pub fn split_eval(self, fraction: f64) -> (Vec<Sample>, Vec<Sample>) {
        let (mut train, mut eval) = (Vec::new(), Vec::new());
        for s in self.samples {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &t in &s.tokens {
                h = (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            if ((h >> 11) as f64 / (1u64 << 53) as f64) < fraction {
                eval.push(s);
            } else {
                train.push(s);
            }
        }
        (train, eval)
    }
}

/// Assistant-token cross-entropy of `samples` (nats per token).
pub fn eval_loss(gpt: &Gpt, samples: &[Sample]) -> f32 {
    let block = gpt.cfg.block;
    let v = gpt.cfg.vocab;
    let (mut sum, mut count) = (0.0f64, 0.0f64);
    for s in samples {
        let Some((x, y, w)) = window(s, block) else {
            continue;
        };
        let logits = gpt.logits(x);
        for i in 0..x.len() {
            if w[i] == 0.0 {
                continue;
            }
            let row = &logits[i * v..(i + 1) * v];
            let maxv = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = maxv as f64
                + row
                    .iter()
                    .map(|&l| ((l - maxv) as f64).exp())
                    .sum::<f64>()
                    .ln();
            sum += w[i] as f64 * (lse - row[y[i]] as f64);
            count += w[i] as f64;
        }
    }
    if count == 0.0 {
        f32::NAN
    } else {
        (sum / count) as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SftConfig {
    pub seed: u64,
    pub batch_size: usize,
    pub grad_clip_norm: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SftStep {
    pub loss: f32,
    pub grad_norm: f32,
    /// Assistant tokens in the batch.
    pub tokens: usize,
}

/// Reusable buffers for [`step`].
pub struct SftWorkspace {
    params: Vec<f32>,
    grads: Vec<f32>,
    per_worker: Vec<(Vec<f32>, BackwardWorkspace)>,
}

impl SftWorkspace {
    pub fn new(gpt: &Gpt, threads: usize) -> Self {
        let n = gpt.collect_params().len();
        let threads = threads.max(1);
        Self {
            params: gpt.collect_params(),
            grads: vec![0.0; n],
            per_worker: (0..threads)
                .map(|_| (vec![0.0; n], BackwardWorkspace::new(gpt)))
                .collect(),
        }
    }
}

/// One optimizer step on `batch_size` conversations chosen by
/// `(seed, step)`. Each conversation's loss is its mean over assistant
/// tokens, and the batch averages conversations, so short and long replies
/// weigh the same. The result is the same bits with any number of workers:
/// each sample gets its own zeroed gradient, summed in sample order.
pub fn step(
    gpt: &mut Gpt,
    adam: &mut Adam,
    samples: &[Sample],
    cfg: SftConfig,
    ws: &mut SftWorkspace,
) -> Result<SftStep, String> {
    if samples.is_empty() {
        return Err("sft: no hay conversaciones".into());
    }
    if cfg.batch_size == 0 {
        return Err("sft: batch tiene que ser positivo".into());
    }
    let block = gpt.cfg.block;
    let global_step = crate::optim::Optimizer::global_step(adam);
    let picks: Vec<usize> = (0..cfg.batch_size)
        .map(|i| deterministic_index(cfg.seed, global_step, i as u64, samples.len()))
        .collect();
    ws.grads.fill(0.0);
    let (mut loss, mut tokens) = (0.0f32, 0usize);
    let workers = ws.per_worker.len();
    for chunk in picks.chunks(workers) {
        let model: &Gpt = gpt;
        let results: Vec<f32> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .zip(ws.per_worker.iter_mut())
                .map(|(&idx, (g, bw))| {
                    let s = &samples[idx];
                    scope.spawn(move || {
                        let (x, y, w) =
                            window(s, block).expect("samples were filtered by window()");
                        g.fill(0.0);
                        model.backward_into_reuse_weighted(x, y, Some(w), g, bw)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("sft worker panicked"))
                .collect()
        });
        for (k, (&idx, l)) in chunk.iter().zip(results).enumerate() {
            loss += l;
            tokens += window(&samples[idx], block)
                .map_or(0, |(_, _, w)| w.iter().filter(|v| **v > 0.0).count());
            for (dst, src) in ws.grads.iter_mut().zip(&ws.per_worker[k].0) {
                *dst += *src;
            }
        }
    }
    let inv = 1.0 / cfg.batch_size as f32;
    for g in &mut ws.grads {
        *g *= inv;
    }
    let norm = crate::training::global_l2_norm(&ws.grads);
    if !norm.is_finite() {
        return Err(format!("sft: gradiente no finito en el paso {global_step}"));
    }
    if norm > cfg.grad_clip_norm {
        let scale = cfg.grad_clip_norm / norm;
        for g in &mut ws.grads {
            *g *= scale;
        }
    }
    adam.step(&mut ws.params, &ws.grads);
    if ws.params.iter().any(|x| !x.is_finite()) {
        return Err(format!(
            "sft: parámetros no finitos tras el paso {global_step}"
        ));
    }
    gpt.write_params(&ws.params);
    Ok(SftStep {
        loss: loss * inv,
        grad_norm: norm,
        tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Config;
    use crate::tokenizer::CharTokenizer;
    use rand::{rngs::StdRng, SeedableRng};

    fn tok() -> AnyTok {
        AnyTok::Char(CharTokenizer::fit(
            "abcdefghijklmnopqrstuvwxyzáéíóúñ ¿?¡!.,:\nUASI",
        ))
    }

    const LINE: &str = r#"{"messages": [{"role": "system", "content": "sé breve"}, {"role": "user", "content": "hola"}, {"role": "assistant", "content": "hola, ¿qué tal?"}, {"role": "user", "content": "bien"}, {"role": "assistant", "content": "me alegro."}]}"#;

    #[test]
    fn renders_the_chat_format_and_weights_only_the_assistant() {
        let t = tok();
        let conv = parse_conversation(LINE).unwrap();
        let s = encode(&conv, &t);
        assert_eq!(t.decode(&s.tokens), "Sistema: sé breve\nUsuario: hola\nAuralis: hola, ¿qué tal?\nUsuario: bien\nAuralis: me alegro.\n");
        let trained: String = s
            .tokens
            .iter()
            .zip(&s.weights)
            .filter(|(_, w)| **w > 0.0)
            .map(|(t2, _)| t.decode(&[*t2]))
            .collect();
        assert_eq!(trained, "hola, ¿qué tal?\nme alegro.\n");
    }

    #[test]
    fn refuses_malformed_conversations() {
        for bad in [
            r#"{"messages": []}"#,
            r#"{"messages": [{"role": "user", "content": "hola"}]}"#,
            r#"{"messages": [{"role": "assistant", "content": "hola"}]}"#,
            r#"{"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]}"#,
            r#"{"messages": [{"role": "user", "content": "a"}, {"role": "system", "content": "b"}]}"#,
            r#"{"messages": [{"role": "user", "content": "  "}, {"role": "assistant", "content": "b"}]}"#,
            r#"{"conversation": []}"#,
        ] {
            assert!(parse_conversation(bad).is_err(), "{bad}");
        }
        let c = parse_conversation(r#"{"messages": [{"role": "user", "content": "a\nb"}, {"role": "auralis", "content": "c\r\nd"}]}"#).unwrap();
        assert_eq!(c[0].content, "a b");
        assert_eq!(c[1].content, "c d");
    }

    #[test]
    fn weighted_backward_without_weights_is_the_plain_backward_and_zero_weights_add_nothing() {
        let gpt = Gpt::new(
            Config {
                vocab: 12,
                n_embd: 16,
                n_head: 2,
                n_layer: 2,
                block: 8,
                n_ff: 32,
            },
            &mut StdRng::seed_from_u64(5),
        );
        let n = gpt.collect_params().len();
        let x = [1usize, 4, 2, 7, 3, 9];
        let y = [4usize, 2, 7, 3, 9, 1];
        let mut ws = BackwardWorkspace::new(&gpt);
        let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
        let la = gpt.backward_into_reuse(&x, &y, &mut a, &mut ws);
        let lb = gpt.backward_into_reuse_weighted(&x, &y, Some(&[1.0; 6]), &mut b, &mut ws);
        assert!((la - lb).abs() < 1e-6);
        assert!(a.iter().zip(&b).all(|(p, q)| (p - q).abs() < 1e-6));
        // Only the last two positions: same as the masked loss computed by hand.
        let w = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
        let mut c = vec![0.0; n];
        let lc = gpt.backward_into_reuse_weighted(&x, &y, Some(&w), &mut c, &mut ws);
        let logits = gpt.logits(&x);
        let ce = |i: usize| {
            let row = &logits[i * 12..(i + 1) * 12];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            m + row.iter().map(|l| (l - m).exp()).sum::<f32>().ln() - row[y[i]]
        };
        assert!((lc - (ce(4) + ce(5)) / 2.0).abs() < 1e-5, "{lc}");
        // Finite differences on one parameter confirm the masked gradient.
        let mut p = gpt.collect_params();
        let k = n / 3;
        let h = 1e-2;
        p[k] += h;
        let mut g2 = gpt.clone();
        g2.write_params(&p);
        let mut ws2 = BackwardWorkspace::new(&g2);
        let up = g2.backward_into_reuse_weighted(&x, &y, Some(&w), &mut vec![0.0; n], &mut ws2);
        p[k] -= 2.0 * h;
        g2.write_params(&p);
        let down = g2.backward_into_reuse_weighted(&x, &y, Some(&w), &mut vec![0.0; n], &mut ws2);
        let fd = (up - down) / (2.0 * h);
        assert!(
            (fd - c[k]).abs() < 2e-3 + 0.05 * fd.abs(),
            "fd {fd} vs {}",
            c[k]
        );
    }

    #[test]
    fn fine_tuning_lowers_the_assistant_loss_and_is_the_same_with_any_workers() {
        let t = tok();
        let mut text = String::new();
        for (q, a) in [
            ("hola", "hola, ¿qué tal?"),
            ("adiós", "hasta luego."),
            ("gracias", "de nada."),
            ("cómo estás", "bien, gracias."),
        ] {
            text.push_str(&format!("{{\"messages\": [{{\"role\": \"user\", \"content\": \"{q}\"}}, {{\"role\": \"assistant\", \"content\": \"{a}\"}}]}}\n"));
        }
        let data = load(&text, &t, 64).unwrap();
        assert_eq!(
            (data.conversations, data.truncated, data.skipped),
            (4, 0, 0)
        );
        let base = Gpt::new(
            Config {
                vocab: t.vocab_size(),
                n_embd: 32,
                n_head: 4,
                n_layer: 2,
                block: 64,
                n_ff: 64,
            },
            &mut StdRng::seed_from_u64(9),
        );
        let cfg = SftConfig {
            seed: 3,
            batch_size: 4,
            grad_clip_norm: 1.0,
        };
        let run = |workers: usize| {
            let mut gpt = base.clone();
            let mut adam = Adam::new(gpt.collect_params().len(), 3e-3);
            let mut ws = SftWorkspace::new(&gpt, workers);
            let before = eval_loss(&gpt, &data.samples);
            for _ in 0..60 {
                step(&mut gpt, &mut adam, &data.samples, cfg, &mut ws).unwrap();
            }
            (before, eval_loss(&gpt, &data.samples), gpt.collect_params())
        };
        let (before, after, p1) = run(1);
        assert!(after < before * 0.5, "{before} -> {after}");
        let (_, _, p3) = run(3);
        assert!(p1.iter().zip(&p3).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn long_conversations_are_truncated_and_those_without_a_reply_in_context_skipped() {
        let t = tok();
        let long = "a".repeat(40);
        let text = format!(
            "{{\"messages\": [{{\"role\": \"user\", \"content\": \"{long}\"}}, {{\"role\": \"assistant\", \"content\": \"b\"}}]}}\n\
             {{\"messages\": [{{\"role\": \"user\", \"content\": \"a\"}}, {{\"role\": \"assistant\", \"content\": \"{long}\"}}]}}\n"
        );
        let d = load(&text, &t, 24).unwrap();
        assert_eq!(
            (d.conversations, d.truncated, d.skipped, d.samples.len()),
            (2, 2, 1, 1)
        );
        assert!(load("{\"messages\": 3}\n", &t, 16)
            .unwrap_err()
            .starts_with("línea 1:"));
    }
}
