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
/// Ends every reply of the assistant (and is trained on): replies may span
/// several lines, and the chats stop generating here.
pub const END: &str = "<|fin|>";

/// The reply in a generated text: up to [`END`], or, for models trained
/// before it existed, up to the next turn's label.
pub fn cut_reply(text: &str) -> &str {
    let mut end = text.len();
    for stop in [END, "\nUsuario:", "\nSistema:", "\nAuralis:"] {
        if let Some(i) = text.find(stop) {
            end = end.min(i);
        }
    }
    text[..end].trim()
}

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
    parse_line(line).map(|(c, _)| c)
}

/// The ECA-1 context of a conversation (identity and latest episode, as
/// `eca::read_context` puts it in front of the prompt): the fields of the line
/// `ECA1 C=… B=… T=… E=… O=… R=… H=… I=…`. Optional `"eca"` object of a JSONL
/// line, with keys `c b t e o r h i`. 0 in `o`, `r`, `h`, `i` means "no
/// episode supplied".
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct EcaContext {
    /// Capability bits: 1 text, 2 mock tool, 4 memory.
    pub c: u8,
    /// Token budget and context length.
    pub b: u32,
    pub t: u32,
    /// Requested event: 1 checkpoint observed, 2 tool result, 3 evaluation.
    pub e: u8,
    /// Outcome: 1 observed, 2 simulated, 3 verified, 4 failed.
    pub o: u8,
    /// Origin: 1 runtime, 2 sandbox, 3 reviewer.
    pub r: u8,
    /// 1 if the episode was recorded by this same model.
    pub h: u8,
    /// Episode id.
    pub i: u32,
}

/// The exact line `eca::read_context::prepare` puts in front of the prompt,
/// tokenized on its own so it never merges with the prompt's tokens.
pub fn eca_line(e: &EcaContext) -> String {
    format!(
        "\nECA1 C={} B={:07} T={:07} E={} O={} R={} H={} I={:04}\n",
        e.c, e.b, e.t, e.e, e.o, e.r, e.h, e.i
    )
}

pub fn parse_eca(v: &Json) -> Result<EcaContext, String> {
    let num = |k: &str, max: f64| -> Result<u32, String> {
        match v.get(k) {
            Some(Json::Number(n)) if *n >= 0.0 && *n <= max && n.fract() == 0.0 => Ok(*n as u32),
            _ => Err(format!("eca.{k}: entero entre 0 y {max}")),
        }
    };
    let e = EcaContext {
        c: num("c", 7.0)? as u8,
        b: num("b", 9_999_999.0)?,
        t: num("t", 9_999_999.0)?,
        e: num("e", 3.0)? as u8,
        o: num("o", 4.0)? as u8,
        r: num("r", 3.0)? as u8,
        h: num("h", 1.0)? as u8,
        i: num("i", 9_999.0)?,
    };
    if e.e == 0 {
        return Err("eca.e: evento 1, 2 o 3".into());
    }
    Ok(e)
}

/// `parse_conversation` plus the optional ECA context of the line.
pub fn parse_line(line: &str) -> Result<(Vec<Message>, Option<EcaContext>), String> {
    let v = Json::parse(line)?;
    let eca = v.get("eca").map(parse_eca).transpose()?;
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
        // Line breaks stay (lists, code); a turn ends at END, not at "\n".
        let content = content.replace("\r\n", "\n").replace('\r', "\n").replace(END, "").trim().to_string();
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
    Ok((out, eca))
}

/// A tokenized conversation: `weights[i]` is 1 where `tokens[i]` is a token
/// the assistant wrote.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub tokens: Vec<usize>,
    pub weights: Vec<f32>,
}

pub fn encode(conv: &[Message], tok: &AnyTok) -> Sample {
    encode_with(conv, None, tok)
}

/// `encode` with the ECA context, if any, in front: tokenized on its own and
/// weighted 0, like the prompt.
pub fn encode_with(conv: &[Message], eca: Option<&EcaContext>, tok: &AnyTok) -> Sample {
    let (mut tokens, mut weights) = (Vec::new(), Vec::new());
    if let Some(e) = eca {
        tokens = tok.encode(&eca_line(e));
        weights = vec![0.0; tokens.len()];
    }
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
                let r = tok.encode(&format!("{}{END}\n", m.content));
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
        let (conv, eca) = parse_line(line).map_err(|e| format!("línea {}: {e}", ln + 1))?;
        let s = encode_with(&conv, eca.as_ref(), tok);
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
    /// Fill every row up to the context with whole conversations, one after
    /// another (the GPU needs rows of one length, and short conversations
    /// would otherwise leave most of the context empty). Off: one
    /// conversation per row, as long as it is.
    pub pack: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SftStep {
    pub loss: f32,
    pub grad_norm: f32,
    /// Assistant tokens in the batch.
    pub tokens: usize,
}

/// One batch: `inputs[i]`, `targets[i]` and the weight of each target.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rows {
    pub inputs: Vec<Vec<usize>>,
    pub targets: Vec<Vec<usize>>,
    pub weights: Vec<Vec<f32>>,
}

impl Rows {
    pub fn assistant_tokens(&self) -> usize {
        self.weights.iter().flatten().filter(|w| **w > 0.0).count()
    }
}

/// The batch of `step`: conversations chosen by `(seed, step)`. Packed rows
/// are exactly `block` long; the first conversation of a row always has an
/// assistant token in it ([`load`] keeps only those), later ones are cut
/// where the row ends.
pub fn batch_rows(
    samples: &[Sample],
    cfg: SftConfig,
    step: u64,
    block: usize,
) -> Result<Rows, String> {
    if samples.is_empty() {
        return Err("sft: no hay conversaciones".into());
    }
    if cfg.batch_size == 0 {
        return Err("sft: batch tiene que ser positivo".into());
    }
    let mut rows = Rows::default();
    for i in 0..cfg.batch_size {
        let (mut toks, mut ws) = (Vec::with_capacity(block + 1), Vec::with_capacity(block + 1));
        let mut k = 0u64;
        loop {
            let idx = deterministic_index(cfg.seed, step, (i as u64) << 20 | k, samples.len());
            k += 1;
            let s = &samples[idx];
            let take = s.tokens.len().min(block + 1 - toks.len());
            toks.extend_from_slice(&s.tokens[..take]);
            ws.extend_from_slice(&s.weights[..take]);
            if !cfg.pack || toks.len() == block + 1 {
                break;
            }
        }
        rows.inputs.push(toks[..toks.len() - 1].to_vec());
        rows.targets.push(toks[1..].to_vec());
        rows.weights.push(ws[1..].to_vec());
    }
    Ok(rows)
}

/// Pads a row to `t` targets with token 0 and weight 0: causal attention
/// keeps the padding from changing the earlier positions.
pub fn pad_row(
    x: &[usize],
    y: &[usize],
    w: &[f32],
    t: usize,
) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    let mut x = x[..x.len().min(t)].to_vec();
    let mut y = y[..y.len().min(t)].to_vec();
    let mut w = w[..w.len().min(t)].to_vec();
    x.resize(t, 0);
    y.resize(t, 0);
    w.resize(t, 0.0);
    (x, y, w)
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

/// Loss and mean gradient of a batch on the CPU: each row's mean over its
/// weighted targets, averaged over rows (the definition the GPU follows).
/// The same bits with any number of workers: each row gets its own zeroed
/// gradient, summed in row order.
pub fn loss_and_grads(gpt: &Gpt, rows: &Rows, ws: &mut SftWorkspace) -> f32 {
    ws.grads.fill(0.0);
    let n_rows = rows.inputs.len();
    let mut loss = 0.0f32;
    let workers = ws.per_worker.len();
    let order: Vec<usize> = (0..n_rows).collect();
    for chunk in order.chunks(workers) {
        let results: Vec<f32> = std::thread::scope(|scope| {
            let handles: Vec<_> = chunk
                .iter()
                .zip(ws.per_worker.iter_mut())
                .map(|(&r, (g, bw))| {
                    let (x, y, w) = (&rows.inputs[r], &rows.targets[r], &rows.weights[r]);
                    scope.spawn(move || {
                        g.fill(0.0);
                        gpt.backward_into_reuse_weighted(x, y, Some(w), g, bw)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("sft worker panicked"))
                .collect()
        });
        for (k, l) in results.into_iter().enumerate() {
            loss += l;
            for (dst, src) in ws.grads.iter_mut().zip(&ws.per_worker[k].0) {
                *dst += *src;
            }
        }
    }
    let inv = 1.0 / n_rows as f32;
    for g in &mut ws.grads {
        *g *= inv;
    }
    loss * inv
}

/// The gradient of the last [`loss_and_grads`].
pub fn last_grads(ws: &SftWorkspace) -> &[f32] {
    &ws.grads
}

/// One optimizer step on the CPU with the batch of `adam`'s next step.
pub fn step(
    gpt: &mut Gpt,
    adam: &mut Adam,
    samples: &[Sample],
    cfg: SftConfig,
    ws: &mut SftWorkspace,
) -> Result<SftStep, String> {
    let global_step = crate::optim::Optimizer::global_step(adam);
    let rows = batch_rows(samples, cfg, global_step, gpt.cfg.block)?;
    let loss = loss_and_grads(gpt, &rows, ws);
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
        loss,
        grad_norm: norm,
        tokens: rows.assistant_tokens(),
    })
}

/// Fine-tuning with parameters and Adam resident on the GPU: packed rows
/// of the full context, the same loss as [`step`] with `pack` on.
#[cfg(feature = "gpu")]
pub struct SftGpu {
    trainer: crate::gpu_train::GpuTrainer,
    batch: usize,
    t: usize,
}

#[cfg(feature = "gpu")]
impl SftGpu {
    pub fn new(
        gpt: &Gpt,
        adam: &Adam,
        batch: usize,
    ) -> Result<(Self, crate::gpu_wgpu::GpuInfo), String> {
        let ctx = crate::gpu_wgpu::GpuContext::new().map_err(|e| e.to_string())?;
        let info = ctx.info().clone();
        let t = gpt.cfg.block;
        let trainer =
            crate::gpu_train::GpuTrainer::with_options(&ctx, gpt, batch, t, Default::default())
                .map_err(|e| e.to_string())?;
        let (_, _, m, v) = adam.export();
        trainer
            .upload_params(&gpt.collect_params())
            .map_err(|e| e.to_string())?;
        trainer.upload_optimizer(m, v).map_err(|e| e.to_string())?;
        Ok((Self { trainer, batch, t }, info))
    }

    pub fn step(
        &self,
        adam: &mut Adam,
        samples: &[Sample],
        cfg: SftConfig,
    ) -> Result<SftStep, String> {
        if !cfg.pack || cfg.batch_size != self.batch {
            return Err(
                "sft: en la GPU las filas van empaquetadas y con el batch del entrenador".into(),
            );
        }
        let global_step = crate::optim::Optimizer::global_step(adam);
        let rows = batch_rows(samples, cfg, global_step, self.t)?;
        let config = adam.config();
        let (bias1, bias2) = adam.begin_external_step()?;
        let step = crate::gpu_train::GpuAdamStep {
            learning_rate: crate::optim::Optimizer::learning_rate(adam),
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
            bias1,
            bias2,
            clip: cfg.grad_clip_norm,
            prefix_len: 0,
            prefix_lr_scale: 1.0,
        };
        let (loss, norm) = self
            .trainer
            .train_step_resident_weighted(&rows.inputs, &rows.targets, Some(&rows.weights), step)
            .map_err(|e| format!("sft: paso {global_step} en la GPU: {e}"))?;
        if !loss.is_finite() || !norm.is_finite() {
            return Err(format!(
                "sft: pérdida o gradiente no finitos en el paso {global_step}"
            ));
        }
        Ok(SftStep {
            loss,
            grad_norm: norm,
            tokens: rows.assistant_tokens(),
        })
    }

    /// Assistant-token cross-entropy of `samples` on the GPU (as
    /// [`eval_loss`]): each window padded to the context, `batch` at a time.
    pub fn eval_loss(&self, samples: &[Sample]) -> Result<f32, String> {
        let windows: Vec<_> = samples.iter().filter_map(|s| window(s, self.t)).collect();
        let (mut sum, mut count) = (0.0f64, 0.0f64);
        for chunk in windows.chunks(self.batch) {
            let (mut xs, mut ys, mut ws) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..self.batch {
                let (x, y, w) = chunk.get(i).copied().unwrap_or(chunk[0]);
                let (x, y, mut w) = pad_row(x, y, w, self.t);
                if i >= chunk.len() {
                    w.fill(0.0);
                }
                xs.push(x);
                ys.push(y);
                ws.push(w);
            }
            let ce = self
                .trainer
                .row_losses(&xs, &ys)
                .map_err(|e| e.to_string())?;
            for (r, w) in ws.iter().flatten().enumerate() {
                sum += *w as f64 * ce[r] as f64;
                count += *w as f64;
            }
        }
        Ok(if count == 0.0 {
            f32::NAN
        } else {
            (sum / count) as f32
        })
    }

    /// Parameters and moments back into `gpt` and `adam`, in place.
    pub fn sync(&self, gpt: &mut Gpt, adam: &mut Adam) -> Result<(), String> {
        let mut params = vec![0.0f32; gpt.collect_params().len()];
        let (m, v) = adam.moments_mut();
        self.trainer
            .download_state_into(&mut params, m, v)
            .map_err(|e| e.to_string())?;
        if params.iter().any(|x| !x.is_finite()) {
            return Err("sft: parámetros no finitos en la GPU".into());
        }
        gpt.write_params(&params);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Config;
    use crate::tokenizer::CharTokenizer;
    use rand::{rngs::StdRng, SeedableRng};

    fn tok() -> AnyTok {
        AnyTok::Char(CharTokenizer::fit(
            "abcdefghijklmnopqrstuvwxyzáéíóúñ ¿?¡!.,:\nUASI<|>ECBTORH=0123456789",
        ))
    }

    const LINE: &str = r#"{"messages": [{"role": "system", "content": "sé breve"}, {"role": "user", "content": "hola"}, {"role": "assistant", "content": "hola, ¿qué tal?"}, {"role": "user", "content": "bien"}, {"role": "assistant", "content": "me alegro."}]}"#;

    #[test]
    fn the_eca_line_goes_first_tokenized_apart_and_unweighted() {
        let t = tok();
        let (conv, eca) = parse_line(r#"{"eca": {"c": 1, "b": 64, "t": 128, "e": 1, "o": 1, "r": 1, "h": 1, "i": 3}, "messages": [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "hola"}]}"#).unwrap();
        let eca = eca.unwrap();
        let with = encode_with(&conv, Some(&eca), &t);
        let plain = encode(&conv, &t);
        let line = t.encode(&eca_line(&eca));
        assert_eq!(&with.tokens[..line.len()], &line[..]);
        assert!(with.weights[..line.len()].iter().all(|w| *w == 0.0));
        assert_eq!(&with.tokens[line.len()..], &plain.tokens[..]);
        assert_eq!(&with.weights[line.len()..], &plain.weights[..]);
    }

    #[test]
    fn renders_the_chat_format_and_weights_only_the_assistant() {
        let t = tok();
        let conv = parse_conversation(LINE).unwrap();
        let s = encode(&conv, &t);
        assert_eq!(t.decode(&s.tokens), "Sistema: sé breve\nUsuario: hola\nAuralis: hola, ¿qué tal?<|fin|>\nUsuario: bien\nAuralis: me alegro.<|fin|>\n");
        let trained: String = s
            .tokens
            .iter()
            .zip(&s.weights)
            .filter(|(_, w)| **w > 0.0)
            .map(|(t2, _)| t.decode(&[*t2]))
            .collect();
        assert_eq!(trained, "hola, ¿qué tal?<|fin|>\nme alegro.<|fin|>\n");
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
        let (c, eca) = parse_line(r#"{"eca": {"c": 5, "b": 256, "t": 512, "e": 3, "o": 4, "r": 3, "h": 1, "i": 12}, "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]}"#).unwrap();
        assert_eq!(c.len(), 2);
        let eca = eca.unwrap();
        assert_eq!(eca_line(&eca), "\nECA1 C=5 B=0000256 T=0000512 E=3 O=4 R=3 H=1 I=0012\n");
        for bad in [r#""c": 8"#, r#""e": 0"#, r#""o": 5"#, r#""b": -1"#, r#""h": 0.5"#] {
            let line = format!(r#"{{"eca": {{"c": 1, "b": 1, "t": 1, "e": 1, "o": 0, "r": 0, "h": 0, "i": 0, {bad}}}, "messages": [{{"role": "user", "content": "x"}}, {{"role": "assistant", "content": "y"}}]}}"#);
            assert!(parse_line(&line).is_err(), "{bad}");
        }
        let c = parse_conversation(r#"{"messages": [{"role": "user", "content": "a\nb"}, {"role": "auralis", "content": "c\r\nd"}]}"#).unwrap();
        assert_eq!(c[0].content, "a\nb");
        assert_eq!(c[1].content, "c\nd");
        // The marker cannot be smuggled into a reply.
        let c = parse_conversation(r#"{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b<|fin|>c"}]}"#).unwrap();
        assert_eq!(c[1].content, "bc");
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
            pack: false,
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

    #[test]
    fn packed_rows_fill_the_context_and_are_deterministic() {
        let t = tok();
        let mut text = String::new();
        for (q, a) in [
            ("hola", "hola."),
            ("adiós", "hasta luego."),
            ("gracias", "de nada."),
            ("sí", "bien."),
            ("no", "vale."),
        ] {
            text.push_str(&format!("{{\"messages\": [{{\"role\": \"user\", \"content\": \"{q}\"}}, {{\"role\": \"assistant\", \"content\": \"{a}\"}}]}}\n"));
        }
        let data = load(&text, &t, 64).unwrap();
        assert!(data.samples.iter().all(|s| s.tokens.len() < 48));
        let cfg = SftConfig {
            seed: 7,
            batch_size: 3,
            grad_clip_norm: 1.0,
            pack: true,
        };
        let a = batch_rows(&data.samples, cfg, 4, 64).unwrap();
        assert!(a.inputs.iter().chain(&a.targets).all(|r| r.len() == 64));
        assert!(a
            .weights
            .iter()
            .all(|w| w.len() == 64 && w.iter().any(|x| *x > 0.0)));
        assert_eq!(a, batch_rows(&data.samples, cfg, 4, 64).unwrap());
        assert_ne!(a, batch_rows(&data.samples, cfg, 5, 64).unwrap());
        // Unpacked: one conversation per row, as long as it is.
        let b = batch_rows(&data.samples, SftConfig { pack: false, ..cfg }, 4, 64).unwrap();
        assert!(b.inputs.iter().all(|r| r.len() < 64));
        let (x, y, w) = pad_row(&b.inputs[0], &b.targets[0], &b.weights[0], 64);
        assert_eq!((x.len(), y.len(), w.len()), (64, 64, 64));
        assert!(w[b.weights[0].len()..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn cut_reply_stops_at_the_marker_or_the_next_turn() {
        assert_eq!(cut_reply(" Hola.\nQué tal.<|fin|>\nUsuario: x"), "Hola.\nQué tal.");
        assert_eq!(cut_reply("Hola\nUsuario: otra"), "Hola");
        assert_eq!(cut_reply("una línea\ny otra."), "una línea\ny otra.");
        assert_eq!(cut_reply("<|fin|>"), "");
    }
}
