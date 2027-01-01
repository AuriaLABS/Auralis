//! Learn a second set of fictional associations, with and without rehearsal.
//! Only a fresh directory, a locally built executable and synthetic data.
use super::metrics::{compare, Score};
use auralis::byte_bpe::ByteBpe;
use auralis::checkpoint;
use auralis::model::{Config, Gpt};
use auralis::sft::{self, Sample};
use auralis::sft_eval::greedy_reply;
use auralis::tokenizer::AnyTok;
use rand::{rngs::StdRng, SeedableRng};
use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Command;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Fact = (&'static str, &'static str);
const OLD: [Fact; 2] = [("Luma", "R"), ("Naro", "G")];
const NEW: [Fact; 2] = [("Vela", "T"), ("Siro", "J")];
const SEEDS: [u64; 3] = [7, 19, 41];
const STEPS: &str = "140";
const BLOCK: usize = 32;

fn question(name: &str, card: u8) -> String {
    format!("Sello {card} de {name}")
}

fn lessons(facts: &[Fact]) -> String {
    let mut out = String::new();
    for &(name, answer) in facts {
        for card in 1..=4 {
            let prompt = question(name, card);
            out.push_str(&format!(
                r#"{{"messages":[{{"role":"user","content":"{prompt}"}},{{"role":"assistant","content":"{answer}"}}]}}"#
            ));
            out.push('\n');
        }
    }
    out
}

fn tokenizer() -> AnyTok {
    // Learn the alphabet and formatting, never the mapping or probe prompts.
    let template = "Usuario: Sello 1 de Luma de Naro de Vela de Siro\nAuralis: <|fin|>\n";
    AnyTok::ByteBpe(ByteBpe::fit(&template.repeat(8), 64, 1))
}

fn train(
    binary: &Path,
    dir: &Path,
    seed: u64,
    parent: &str,
    dataset: &str,
    candidate: &str,
) -> Result<()> {
    let before = fs::read(dir.join(parent))?;
    let result = Command::new(binary)
        .current_dir(dir)
        .env("AURALIS_THREADS", "1")
        .env("AURALIS_DEVICE", "cpu")
        .env("AURALIS_KERNELS", "exact")
        .args(["sft", parent, dataset, "--out", candidate])
        .args(["--device", "cpu", "--pack", "off", "--eval-fraction", "0"])
        .args(["--steps", STEPS, "--batch", "4", "--lr", "0.004", "--seed"])
        .arg(seed.to_string())
        .output()?;
    if fs::read(dir.join(parent))? != before {
        return Err("SFT modified its parent".into());
    }
    if !result.status.success() {
        return Err(format!("SFT {candidate}: {}", String::from_utf8_lossy(&result.stderr)).into());
    }
    let log = String::from_utf8(result.stdout)?;
    fs::write(dir.join(format!("{candidate}.log")), &log)?;
    if !log.contains("truncated=0 skipped=0 ")
        || !log.contains(&format!("step={STEPS}/{STEPS} "))
        || fs::read(dir.join(candidate))? == before
    {
        return Err(format!("incomplete SFT run: {candidate}").into());
    }
    Ok(())
}

fn probe(gpt: &Gpt, tok: &AnyTok, fact: Fact) -> Result<Score> {
    let (name, answer) = fact;
    // Card 5 is held out. The association is known to the corresponding
    // lesson: this measures recall under a small prompt change, not reasoning.
    let prompt = format!("{}{}\n{}", sft::USER, question(name, 5), sft::ASSISTANT);
    let mut tokens = tok.encode(&prompt);
    let label = tok.encode(answer);
    if tokens.len() + 12 > gpt.cfg.block
        || tok.decode(&tokens) != prompt
        || label.len() != 1
        || tok.decode(&label) != answer
        || !tok.encode(&format!("{answer}{}\n", sft::END)).starts_with(&label)
    {
        return Err("invalid or truncated probe".into());
    }
    // Only the answer contributes to NLL. Learning to end a turn cannot
    // improve this score. Exact match is checked on the actual greedy reply.
    let mut weights = vec![0.0; tokens.len()];
    tokens.push(label[0]);
    weights.push(1.0);
    let nll = sft::eval_loss(gpt, &[Sample { tokens, weights }]) as f64;
    let reply = greedy_reply(gpt, tok, &prompt, 12)?;
    Ok(Score { id: name.into(), correct: reply == answer, nll })
}

struct Evaluation {
    old: Vec<Score>,
    new: Vec<Score>,
}

fn evaluate(dir: &Path, file: &str, details: &mut String) -> Result<Evaluation> {
    let (gpt, tok) = checkpoint::load(dir.join(file))?;
    let mut group = |kind: &str, facts: &[Fact]| -> Result<Vec<Score>> {
        let mut scores = Vec::new();
        for &fact in facts {
            let item = probe(&gpt, &tok, fact)?;
            details.push_str(&format!(
                "{file}\t{kind}\t{}\t{}\t{:.8}\n", item.id, item.correct, item.nll
            ));
            scores.push(item);
        }
        Ok(scores)
    };
    Ok(Evaluation { old: group("old", &OLD)?, new: group("new", &NEW)? })
}

fn correct(scores: &[Score]) -> usize {
    scores.iter().filter(|s| s.correct).count()
}

fn mean_loss(scores: &[Score]) -> f64 {
    scores.iter().map(|s| s.nll).sum::<f64>() / scores.len() as f64
}

fn experiment(binary: &Path, dir: &Path, seed: u64) -> Result<String> {
    fs::create_dir(dir)?;
    let tok = tokenizer();
    let cfg = Config {
        vocab: tok.vocab_size(), n_embd: 32, n_head: 4, n_layer: 1, block: BLOCK, n_ff: 64,
    };
    let initial = Gpt::new(cfg, &mut StdRng::seed_from_u64(seed));
    checkpoint::save(dir.join("init.bin"), &initial, &tok)?;
    fs::write(dir.join("old.jsonl"), lessons(&OLD))?;
    fs::write(dir.join("new.jsonl"), lessons(&NEW))?;
    train(binary, dir, seed, "init.bin", "old.jsonl", "base.bin")?;
    let mut details = String::from("model\tgroup\tid\tcorrect\tanswer_nll\n");
    let base = evaluate(dir, "base.bin", &mut details)?;
    let mut summary = String::new();
    for (mode, dataset, file) in [
        ("new_only", "new.jsonl", "new_only.bin"),
        ("replay", "new.jsonl,old.jsonl", "replay.bin"),
    ] {
        // Both children start at exactly the same base. Each SFT call has
        // a fresh Adam, identical seed, learning rate, batch and step budget.
        train(binary, dir, seed, "base.bin", dataset, file)?;
        let after = evaluate(dir, file, &mut details)?;
        let d = compare(&base.old, &after.old, &base.new, &after.new)?;
        summary.push_str(&format!(
            "c5 | seed={seed} mode={mode} old={}->{} new={}->{} lost={} gained={} new_nll={:.5}->{:.5} review={}\n",
            correct(&base.old), correct(&after.old), correct(&base.new), correct(&after.new),
            d.lost, d.gained, mean_loss(&base.new), mean_loss(&after.new), d.eligible
        ));
    }
    fs::write(dir.join("scores.tsv"), details)?;
    Ok(summary)
}

pub fn run(binary: &Path, dir: &Path) -> Result<()> {
    let binary = binary.canonicalize()?;
    if !binary.is_file() {
        return Err("expected the auralis executable".into());
    }
    // Atomic refusal of existing paths. No option to supply a checkpoint,
    // a chat log, training data or a live run directory.
    fs::create_dir(dir)?;
    let mut report = String::new();
    for seed in SEEDS {
        let summary = experiment(&binary, &dir.join(format!("seed-{seed}")), seed)?;
        std::io::stdout().write_all(summary.as_bytes())?;
        report.push_str(&summary);
    }
    // A missing report indicates an incomplete trial. Never promote weights.
    fs::write(dir.join("report.txt"), report)?;
    Ok(())
}
