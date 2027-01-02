//! Four consecutive updates, including a correction, with and without rehearsal.
//! Only a fresh directory, a locally built executable and synthetic data.
use super::ledger::{Entry, Ledger};
use super::metrics::{compare, Score};
use super::recall::Recall;
use super::rehearsal;
use super::selection::{self, Policy};
use super::session::{self, Session};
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
type Update = (&'static str, Option<&'static str>, &'static str);
// The old value must match before an explicit correction can replace it.
const ROUNDS: [&[Update]; 5] = [
    &[("Luma", None, "R"), ("Naro", None, "G")],
    &[("Vela", None, "T"), ("Siro", None, "J")],
    &[("Mira", None, "D"), ("Duna", None, "K")],
    &[("Luma", Some("R"), "Z"), ("Eira", None, "P")],
    &[("Runa", None, "B")],
];
const SEEDS: [u64; 3] = [7, 19, 41];
const STEPS: usize = 140;
const WARM: usize = 40;
const BLOCK: usize = 32;

fn question(name: &str, card: u8) -> String {
    format!("Sello {card} de {name}")
}

pub fn prompt(name: &str, card: u8) -> String {
    format!("{}{}\n{}", sft::USER, question(name, card), sft::ASSISTANT)
}

fn lessons<'a>(facts: impl Iterator<Item = &'a Entry>) -> String {
    let mut out = String::new();
    for entry in facts {
        let (name, answer) = (&entry.name, &entry.answer);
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
    let template = "Usuario: Sello 1 de Luma de Naro de Vela de Siro de Mira de Duna de Eira de Runa\nAuralis: <|fin|>\n";
    AnyTok::ByteBpe(ByteBpe::fit(&template.repeat(8), 64, 1))
}

fn train(
    binary: &Path,
    dir: &Path,
    seed: u64,
    parent: &str,
    dataset: &str,
    candidate: &str,
    steps: usize,
) -> Result<()> {
    let before = fs::read(dir.join(parent))?;
    let result = Command::new(binary)
        .current_dir(dir)
        .env("AURALIS_THREADS", "1")
        .env("AURALIS_DEVICE", "cpu")
        .env("AURALIS_KERNELS", "exact")
        .args(["sft", parent, dataset, "--out", candidate])
        .args(["--device", "cpu", "--pack", "off", "--eval-fraction", "0"])
        .arg("--steps").arg(steps.to_string())
        .args(["--batch", "4", "--lr", "0.004", "--seed"])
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
        || !log.contains(&format!("step={steps}/{steps} "))
        || fs::read(dir.join(candidate))? == before
    {
        return Err(format!("incomplete SFT run: {candidate}").into());
    }
    Ok(())
}

fn prompt_loss(
    gpt: &Gpt, tok: &AnyTok, name: &str, answer: &str, card: u8,
) -> Result<(String, f64)> {
    let prompt = prompt(name, card);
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
    Ok((prompt, nll))
}

fn probe(gpt: &Gpt, tok: &AnyTok, name: &str, answer: &str) -> Result<(Score, String)> {
    // Only the evaluator sees card 5, never the rehearsal selector.
    let (prompt, nll) = prompt_loss(gpt, tok, name, answer, 5)?;
    let reply = greedy_reply(gpt, tok, &prompt, 12)?;
    Ok((Score { id: name.into(), correct: reply == answer, nll }, reply))
}

fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 64 || !name.bytes().all(|b| b.is_ascii_alphabetic()) {
        return Err("expected a short ASCII lesson name".into());
    }
    Ok(())
}

/// Read only the final index. This command never loads a model.
pub fn lookup(dir: &Path, name: &str) -> Result<String> {
    validate_name(name)?;
    let snapshot = ROUNDS.len() - 1;
    let index = Recall::open(dir, snapshot)?;
    Ok(match index.lookup(name)? {
        Some(hit) => format!(
            "source=memory name={name} answer={} snapshot={snapshot} round={} id={}",
            hit.answer, hit.round, hit.id
        ),
        None => format!("source=none name={name} snapshot={snapshot}"),
    })
}

/// Read-only inference with the pilot's last automatic checkpoint.
pub fn ask(dir: &Path, name: &str) -> Result<String> {
    validate_name(name)?;
    let snapshot = ROUNDS.len() - 1;
    let ledger = Ledger::load(&dir.join("memory"))?;
    let file = format!("auto-{snapshot}.bin");
    let (session, _) = Session::open(dir, &file, snapshot, &ledger)?;
    let d = session.query(name)?;
    let citation = match d.citation {
        Some((round, id)) => format!(" round={round} id={id}"),
        None => String::new(),
    };
    Ok(format!(
        "source={} name={name} answer={} snapshot={snapshot}{citation} reason={} confidence={:.6} queried={}",
        d.source, d.answer.as_deref().unwrap_or("-"), d.reason, d.confidence, d.queried
    ))
}

struct Evaluation {
    luma_r: bool,
    old: Vec<Score>,
    new: Vec<Score>,
}

fn evaluate(
    dir: &Path,
    file: &str,
    ledger: &Ledger,
    round: usize,
    details: &mut String,
) -> Result<Evaluation> {
    let (gpt, tok) = checkpoint::load(dir.join(file))?;
    let mut scores = Evaluation { luma_r: false, old: Vec::new(), new: Vec::new() };
    // Only the name enters the model prompt. The ledger supplies targets for
    // scoring, never a lookup answer or a hint during generation.
    for entry in ledger.active() {
        let (item, reply) = probe(&gpt, &tok, &entry.name, &entry.answer)?;
        if entry.name == "Luma" {
            scores.luma_r = reply == "R";
        }
        let group = if entry.round == round { "update" } else { "old" };
        details.push_str(&format!(
            "{round}\t{file}\t{group}\t{}\t{}\t{}\t{:.8}\n",
            item.id, entry.answer, item.correct, item.nll
        ));
        if entry.round == round {
            scores.new.push(item);
        } else {
            scores.old.push(item);
        }
    }
    Ok(scores)
}

fn correct(scores: &[Score]) -> usize {
    scores.iter().filter(|s| s.correct).count()
}

fn mean_loss(scores: &[Score]) -> f64 {
    scores.iter().map(|s| s.nll).sum::<f64>() / scores.len() as f64
}

impl Evaluation {
    fn all(&self) -> impl Iterator<Item = &Score> {
        self.old.iter().chain(&self.new)
    }

    fn hit(&self, name: &str) -> Result<bool> {
        Ok(self.all().find(|s| s.id == name).ok_or("missing probe")?.correct)
    }

    // Query every key independently of the model's success. Compare with
    // the original fixtures, including the round that supplied the value.
    fn check_recall(&self, dir: &Path, round: usize) -> Result<(usize, usize)> {
        let index = Recall::open(dir, round)?;
        for unknown in ["Lum", "luma", "LumaX"] {
            if index.lookup(unknown)?.is_some() {
                return Err("unexpected memory hit".into());
            }
        }
        let mut hits = 0;
        let mut rescued = 0;
        for item in self.all() {
            let (origin, value) = ROUNDS[..=round].iter().enumerate().rev()
                .find_map(|(i, facts)| facts.iter().find(|f| f.0 == item.id.as_str())
                    .map(|f| (i, f.2)))
                .ok_or("unrecognized probe")?;
            if let Some(hit) = index.lookup(&item.id)? {
                if hit.round == origin && hit.answer == value {
                    hits += 1;
                    if !item.correct {
                        rescued += 1;
                    }
                }
            }
        }
        Ok((hits, rescued))
    }
}

struct Reports {
    scores: String,
    routes: String,
}

struct Arm {
    name: &'static str,
    parent: String,
    clean: bool,
}

impl Arm {
    fn new(name: &'static str) -> Self {
        Self { name, parent: "base.bin".into(), clean: true }
    }

    // At most one repair per round. Decide and train before evaluating card 5
    // on any of this arm's checkpoints. No test result enters the next plan.
    fn automatic(
        &self, binary: &Path, dir: &Path, seed: u64, ledger: &Ledger, round: usize,
        scores: &mut String,
    ) -> Result<(Session, String)> {
        let interim = format!("mid-{round}.bin");
        let file = format!("auto-{round}.bin");
        let delta = format!("update-{round}.jsonl");
        let before = session::audit(dir, &self.parent, ledger)?;
        train(binary, dir, seed, &self.parent, &delta, &interim, WARM)?;
        let mid = session::audit(dir, &interim, ledger)?;
        let plan = rehearsal::plan(ledger, round, &before, &mid)?;
        let (repair, rehearsed) = if plan.selected.is_empty() {
            fs::copy(dir.join(&interim), dir.join(&file))?;
            (0, String::from("-"))
        } else {
            let part = format!("repair-{round}.jsonl");
            fs::write(dir.join(&part), lessons(plan.selected.iter().copied()))?;
            let steps = STEPS - WARM;
            train(binary, dir, seed, &interim, &part, &file, steps)?;
            let names = plan.selected.iter().map(|e| e.name.as_str()).collect::<Vec<_>>();
            (steps, names.join(","))
        };
        let (session, after) = Session::open(dir, &file, round, ledger)?;
        let (restored, weakened) = rehearsal::changes(&mid, &after)?;
        let remaining = after.values().filter(|&&misses| misses > 0).count();
        let mut rows = String::from("round\tid\torigin\tcorrected\tbefore\tmid\tafter\tselected\n");
        for e in ledger.active() {
            let selected = plan.selected.iter().any(|entry| entry.name == e.name);
            rows.push_str(&format!(
                "{round}\t{}\t{}\t{}\t{}\t{}\t{}\t{selected}\n",
                e.name, e.round, e.corrected, before[&e.name], mid[&e.name], after[&e.name]
            ));
        }
        fs::write(dir.join(format!("audit-{round}.tsv")), rows)?;
        let probe = evaluate(dir, &interim, ledger, round, scores)?;
        let hits = probe.all().filter(|s| s.correct).count();
        let total = probe.all().count();
        Ok((session, format!(
            " warm={WARM} repair={repair} weak={} forgotten={} restored={restored} weakened={weakened} remaining={remaining} rehearsed={rehearsed} interim={hits}/{total}",
            plan.weak, plan.forgotten
        )))
    }

    fn update(
        &mut self,
        binary: &Path,
        dir: &Path,
        seed: u64,
        ledger: &Ledger,
        round: usize,
        reports: &mut Reports,
    ) -> Result<String> {
        let mode = self.name;
        let file = format!("{mode}-{round}.bin");
        let delta = format!("update-{round}.jsonl");
        let mut picked = String::from("-");
        let dataset = match mode {
            "new_only" | "auto" => delta,
            "replay" => format!("{delta},retained-{round}.jsonl"),
            "selective" | "uniform" => {
                // Choose from the active, unchanged lessons *before* probing
                // either model. Use a separate RNG for the uniform control.
                let policy = if mode == "selective" {
                    Policy::Selective
                } else {
                    Policy::Uniform(seed.wrapping_add(round as u64 * 7001))
                };
                let (gpt, tok) = checkpoint::load(dir.join(&self.parent))?;
                let prior = ledger.active().filter(|e| e.round < round);
                let chosen = selection::choose(prior, policy, |entry| {
                    let mut sum = 0.0;
                    for card in 1..=4 {
                        sum += prompt_loss(&gpt, &tok, &entry.name, &entry.answer, card)?.1;
                    }
                    Ok(sum / 4.0)
                })?;
                picked = chosen.iter().map(|e| e.name.as_str()).collect::<Vec<_>>().join(",");
                let part = format!("{mode}-{round}.jsonl");
                fs::write(dir.join(&part), lessons(chosen.into_iter()))?;
                format!("{delta},{part}")
            }
            "withheld" if round == 4 => format!("{delta},without-luma.jsonl"),
            _ => return Err("unsupported experiment arm".into()),
        };
        let (router, audit) = if mode == "auto" {
            self.automatic(binary, dir, seed, ledger, round, &mut reports.scores)?
        } else {
            train(binary, dir, seed, &self.parent, &dataset, &file, STEPS)?;
            let (session, _) = Session::open(dir, &file, round, ledger)?;
            (session, String::new())
        };
        let (raw_hits, routing) = session::measure(&router, ledger, round, &file, &mut reports.routes)?;
        let before = evaluate(dir, &self.parent, ledger, round, &mut reports.scores)?;
        let after = evaluate(dir, &file, ledger, round, &mut reports.scores)?;
        let d = compare(&before.old, &after.old, &before.new, &after.new)?;

        // Count superseded answers separately. A model that never knew the
        // former answer cannot demonstrate successful replacement of it.
        let (old_r, still_r) = (before.luma_r, after.luma_r);
        let luma = after.hit("Luma")?;
        let total = after.all().count();
        let hits = after.all().filter(|s| s.correct).count();
        if hits != raw_hits {
            return Err("hybrid baseline disagrees with unassisted model".into());
        }
        let (memory, rescued) = after.check_recall(dir, round)?;
        let correction_ok = round != 3 || (old_r && !still_r && luma);
        // Keep trajectories for analysis even after a failure. A later
        // recovery cannot turn a broken chain into a clean one.
        self.clean &= d.eligible && correction_ok && hits == total
            && correct(&before.old) == before.old.len();
        let line = format!(
            "c5 | seed={seed} mode={mode} round={round} parent={} old={}->{} update={}->{} total={hits}/{total} lost={} gained={} update_nll={:.5}->{:.5} luma_r={old_r}->{still_r} luma_current={luma} picked={picked} memory={memory}/{total} rescued={rescued} {routing}{audit} review={}\n",
            self.parent, correct(&before.old), correct(&after.old), correct(&before.new),
            correct(&after.new), d.lost, d.gained, mean_loss(&before.new),
            mean_loss(&after.new), self.clean
        );
        self.parent = file;
        Ok(line)
    }
}

fn experiment(binary: &Path, dir: &Path, seed: u64) -> Result<String> {
    fs::create_dir(dir)?;
    let tok = tokenizer();
    let cfg = Config {
        vocab: tok.vocab_size(), n_embd: 32, n_head: 4, n_layer: 1, block: BLOCK, n_ff: 64,
    };
    let initial = Gpt::new(cfg, &mut StdRng::seed_from_u64(seed));
    checkpoint::save(dir.join("init.bin"), &initial, &tok)?;
    let memory = dir.join("memory");
    let mut ledger = Ledger::create(&memory)?;
    let mut arms = [
        Arm::new("new_only"), Arm::new("replay"), Arm::new("selective"), Arm::new("uniform"),
        Arm::new("auto"),
    ];
    let mut reports = Reports {
        scores: String::from("round\tmodel\tgroup\tid\ttarget\tcorrect\tanswer_nll\n"),
        routes: String::from(session::HEADER),
    };
    let mut summary = String::new();
    for (round, updates) in ROUNDS.iter().enumerate() {
        ledger.record(round, updates)?;
        ledger = Ledger::load(&memory)?;
        if ledger.active().filter(|e| e.round == round).count() != updates.len() {
            return Err("missing or incomplete memory round".into());
        }
        Recall::save(dir, round, &ledger)?;
        let delta = format!("update-{round}.jsonl");
        fs::write(dir.join(&delta), lessons(ledger.active().filter(|e| e.round == round)))?;
        if round == 0 {
            train(binary, dir, seed, "init.bin", &delta, "base.bin", STEPS)?;
            continue;
        }
        // Exclude the obsolete version of any corrected association.
        fs::write(
            dir.join(format!("retained-{round}.jsonl")),
            lessons(ledger.active().filter(|e| e.round < round)),
        )?;
        if round == 4 {
            // Same round-3 replay parent, no further practice of the
            // corrected fact. Keep it in the probes and in the ledger.
            fs::write(
                dir.join("without-luma.jsonl"),
                lessons(ledger.active().filter(|e| e.round < round && e.name != "Luma")),
            )?;
            let mut withheld = Arm {
                name: "withheld",
                parent: arms[1].parent.clone(),
                clean: arms[1].clean,
            };
            summary.push_str(&withheld.update(binary, dir, seed, &ledger, round, &mut reports)?);
        }
        for arm in &mut arms {
            summary.push_str(&arm.update(binary, dir, seed, &ledger, round, &mut reports)?);
        }
    }
    fs::write(dir.join("scores.tsv"), reports.scores)?;
    fs::write(dir.join("routes.tsv"), reports.routes)?;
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
