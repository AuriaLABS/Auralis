use auralis::agent::Agent;
use auralis::architecture::{architecture_path, ArchitectureConfig};
use auralis::bench;
use auralis::bench_format::{self, CatalogFormat};
use auralis::bench_runner::{self, BenchProtocol};
use auralis::bpe::BpeTokenizer;
use auralis::checkpoint;
use auralis::eval::{evaluate_tokens, EvalMetrics};
use auralis::experiment::{fingerprint_bytes, split_text, ExperimentIdentity, TokenSplit};
use auralis::gradcheck;
use auralis::inspect::inspect_checkpoint;
use auralis::manifest::{self, ExperimentManifest};
use auralis::metrics::Throughput;
use auralis::model::{Config, Gpt};
use auralis::numeric::{self, Diagnostics};
use auralis::optim::{Adam, Optimizer};
use auralis::release::{check_release_full, default_root, record_features, ReleaseManifest, DEFAULT_RELEASE_ARTIFACTS};
use auralis::run_config::RunConfig;
use auralis::scheduler::{scheduler_path, SchedulerConfig};
use auralis::sec::scan_tree;
use auralis::tokenizer::{AnyTok, CharTokenizer};
use auralis::training::{
    train_step_reuse, train_step_reuse_diagnostics, TrainWorkspace,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn load_corpus() -> String {
    let base = {
        let mut found = String::new();
        for p in ["data/corpus.txt", "auralis/data/corpus.txt"] {
            if let Ok(s) = fs::read_to_string(p) {
                if !s.trim().is_empty() {
                    found = s;
                    break;
                }
            }
        }
        if found.is_empty() {
            "Auralis es una inteligencia escrita en Rust.\n".repeat(20)
        } else {
            found
        }
    };
    let anchor = "Auralis es una inteligencia.\nAuralis recuerda el contexto.\nEl siguiente carácter importa.\n";
    format!("{base}\n{}", anchor.repeat(8))
}

/// Corpus elegido con `--corpus FILE`: se usa tal cual, sin el ancla repetida
/// de `load_corpus()`, para que validation/test no compartan texto con train.
fn load_corpus_file(path: &Path) -> Result<String, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("--corpus {}: {e}", path.display()))?;
    if text.trim().is_empty() {
        return Err(format!("--corpus {}: el archivo está vacío", path.display()));
    }
    Ok(text)
}

fn sample_prompt(
    gpt: &Gpt,
    tok: &AnyTok,
    prompt: &str,
    n: usize,
    temp: f32,
    rng: &mut impl Rng,
) -> String {
    let mut out = tok.encode(prompt);
    if out.is_empty() {
        out = tok.encode("A");
    }
    gpt.generate(&mut out, n, temp, rng);
    tok.decode(&out)
}

fn new_model(
    train_text: &str,
    run: &RunConfig,
    architecture: ArchitectureConfig,
    byte_level: bool,
) -> Result<(Gpt, AnyTok), String> {
    let tok = if byte_level {
        let threads = auralis::threads::effective_threads(None);
        AnyTok::ByteBpe(auralis::byte_bpe::ByteBpe::fit(train_text, run.bpe_merges, threads))
    } else {
        AnyTok::Bpe(BpeTokenizer::fit(train_text, run.bpe_merges))
    };
    let mut rng = StdRng::seed_from_u64(run.seed);
    let cfg = architecture.model_config(tok.vocab_size())?;
    let mut gpt = Gpt::new_with_attention_policy(
        cfg,
        architecture.normalization,
        architecture.position,
        architecture.n_kv_head,
        architecture.attention_window,
        &mut rng,
    );
    gpt.set_tied_embeddings(architecture.tied_embeddings);
    if architecture.scaled_tied_output {
        gpt.set_output_scale(1.0 / (architecture.n_embd as f32).sqrt())?;
    }
    Ok((gpt, tok))
}

fn resolve_model_architecture(
    ckpt: &Path,
    gpt: &mut Gpt,
    requested: Option<ArchitectureConfig>,
) -> Result<(ArchitectureConfig, bool), String> {
    let sidecar = architecture_path(ckpt);
    let selected = if sidecar.exists() {
        let persisted = ArchitectureConfig::load(&sidecar)?;
        if !persisted.matches_model(gpt.cfg) {
            return Err(format!(
                "architecture metadata/model mismatch: metadata={} checkpoint={}",
                persisted.line(),
                ArchitectureConfig::from_model_with_attention(
                    gpt.cfg,
                    gpt.normalization(),
                    gpt.position_kind(),
                    gpt.n_kv_head(),
                    gpt.attention_window(),
                ).line(),
            ));
        }
        if let Some(requested) = requested {
            if requested != persisted {
                return Err(format!(
                    "architecture mismatch on resume: persisted={} requested={}",
                    persisted.line(),
                    requested.line(),
                ));
            }
        }
        persisted
    } else {
        let mut legacy = ArchitectureConfig::from_model_with_attention(
                    gpt.cfg,
                    gpt.normalization(),
                    gpt.position_kind(),
                    gpt.n_kv_head(),
                    gpt.attention_window(),
                );
        // Tied embeddings are inferred from the parameter count, like the KV heads.
        legacy.tied_embeddings = gpt.tied_embeddings();
        if let Some(requested) = requested {
            if !requested.matches_model(gpt.cfg) {
                return Err(format!(
                    "architecture mismatch on resume: checkpoint={} requested={}",
                    legacy.line(),
                    requested.line(),
                ));
            }
            if requested.normalization != legacy.normalization {
                return Err(
                    "checkpoint has no architecture metadata; non-LayerNorm normalization cannot be inferred safely"
                        .into(),
                );
            }
            if requested.position != legacy.position {
                return Err(
                    "checkpoint has no architecture metadata; non-default positional policy cannot be inferred safely"
                        .into(),
                );
            }
            if requested.n_kv_head != legacy.n_kv_head {
                return Err(
                    "checkpoint has no architecture metadata; non-MHA KV-head layout cannot be inferred safely"
                        .into(),
                );
            }
            if requested.attention_window != 0 {
                return Err(
                    "checkpoint has no architecture metadata; local attention window cannot be inferred safely"
                        .into(),
                );
            }
            requested
        } else {
            legacy
        }
    };
    if selected.tied_embeddings != gpt.tied_embeddings() {
        return Err(format!(
            "architecture embeddings mismatch: metadata={} checkpoint_tied_embeddings={}",
            selected.line(),
            gpt.tied_embeddings(),
        ));
    }
    if selected.scaled_tied_output {
        // Not visible in the parameters: the architecture metadata sets it.
        gpt.set_output_scale(1.0 / (selected.n_embd as f32).sqrt())?;
    }
    if selected.n_kv_head != gpt.n_kv_head() {
        return Err(format!(
            "architecture KV-head mismatch: metadata={} checkpoint_n_kv_head={}",
            selected.line(),
            gpt.n_kv_head(),
        ));
    }
    gpt.set_normalization(selected.normalization);
    gpt.set_position_kind(selected.position);
    gpt.set_attention_window(selected.attention_window)?;
    Ok((selected, sidecar.exists() || requested.is_some()))
}

fn load_checkpoint_with_architecture(ckpt: &Path) -> Result<(Gpt, AnyTok), String> {
    let (mut gpt, tok) = checkpoint::load(ckpt)
        .map_err(|e| format!("cannot load checkpoint {}: {e}", ckpt.display()))?;
    let _ = resolve_model_architecture(ckpt, &mut gpt, None)?;
    Ok((gpt, tok))
}

fn encode_split(tok: &AnyTok, raw: &auralis::experiment::TextSplit) -> TokenSplit {
    TokenSplit {
        train: tok.encode(&raw.train),
        validation: tok.encode(&raw.validation),
        test: tok.encode(&raw.test),
    }
}

/// The text a run trains on: in memory (`--corpus` or the embedded corpus),
/// or a dataset read one file at a time (`--dataset`, #124), so a corpus
/// larger than memory is never held whole.
enum TrainText {
    Inline(auralis::experiment::TextSplit),
    Streamed(Box<auralis::dataset::StreamedDataset>),
}

impl TrainText {
    /// `fingerprint_bytes` of the whole text (the dataset fingerprint).
    fn fingerprint(&self) -> u64 {
        match self {
            TrainText::Inline(s) => auralis::experiment::fingerprint_parts(&[
                s.train.as_bytes(),
                s.validation.as_bytes(),
                s.test.as_bytes(),
            ]),
            TrainText::Streamed(d) => d.summary.content_fingerprint,
        }
    }

    /// Characters of train, validation and test.
    fn split_chars(&self) -> [usize; 3] {
        match self {
            TrainText::Inline(s) => [s.train.chars().count(), s.validation.chars().count(), s.test.chars().count()],
            TrainText::Streamed(d) => d.summary.split_chars,
        }
    }

    /// Fingerprint and byte length of each split: the token cache key.
    fn key_parts(&self) -> [(u64, usize); 3] {
        match self {
            TrainText::Inline(s) => {
                let part = |t: &String| (fingerprint_bytes(t.as_bytes()), t.len());
                [part(&s.train), part(&s.validation), part(&s.test)]
            }
            TrainText::Streamed(d) => {
                let f = d.summary.split_fingerprints;
                let b = d.summary.split_bytes;
                [(f.train, b[0]), (f.validation, b[1]), (f.test, b[2])]
            }
        }
    }

    /// The text the tokenizer is fitted on: train, or its prefix.
    fn fit_text(&self, preprocess: Option<auralis::dataset::Preprocess>) -> Result<std::borrow::Cow<'_, str>, String> {
        match self {
            TrainText::Inline(s) => Ok(std::borrow::Cow::Borrowed(preprocess.map_or(s.train.as_str(), |p| p.fit_text(&s.train)))),
            TrainText::Streamed(d) => {
                let fit_chars = preprocess.and_then(|p| p.fit_chars);
                d.train_prefix(fit_chars).map(std::borrow::Cow::Owned).map_err(|e| format!("--dataset: {e}"))
            }
        }
    }

    /// The three token streams, as `u16` (2 bytes a token, #124).
    fn encode(&self, tok: &AnyTok) -> Result<TokenSplit<u16>, String> {
        use auralis::tokenizer::StreamEncoder;
        // Pieces of 32 MB, encoded on AURALIS_THREADS threads in chunks of
        // 2 M characters: enough work for 8 threads, and each piece's
        // temporary `usize` ids stay in the hundreds of MB.
        const FLUSH_BYTES: usize = 32 << 20;
        match self {
            TrainText::Inline(s) => {
                let one = |t: &str| -> Result<Vec<u16>, String> {
                    let mut e = StreamEncoder::new(tok, FLUSH_BYTES)?;
                    e.push(t);
                    Ok(e.finish())
                };
                Ok(TokenSplit { train: one(&s.train)?, validation: one(&s.validation)?, test: one(&s.test)? })
            }
            TrainText::Streamed(d) => {
                let mut enc = [
                    StreamEncoder::new(tok, FLUSH_BYTES)?,
                    StreamEncoder::new(tok, FLUSH_BYTES)?,
                    StreamEncoder::new(tok, FLUSH_BYTES)?,
                ];
                for (e, &chars) in enc.iter_mut().zip(&d.summary.split_chars) {
                    e.expect_chars(chars);
                }
                d.for_each_piece(|part, piece| {
                    enc[part].push(piece);
                    Ok(())
                })
                .map_err(|e| format!("--dataset: {e}"))?;
                let [train, validation, test] = enc;
                Ok(TokenSplit { train: train.finish(), validation: validation.finish(), test: test.finish() })
            }
        }
    }
}

/// [`TrainText::encode`] through the cache next to the checkpoint
/// (`<checkpoint>.tokens`, [`auralis::token_cache`]): its key covers the
/// tokenizer and the exact split texts, so a hit gives the same tokens.
/// `AURALIS_TOKEN_CACHE=0` turns it off. A cache that cannot be written is
/// only a warning: training goes on with the tokens just encoded.
fn encode_split_cached(tok: &AnyTok, raw: &TrainText, ckpt: &Path) -> Result<TokenSplit<u16>, String> {
    use auralis::token_cache;
    let start = std::time::Instant::now();
    if std::env::var("AURALIS_TOKEN_CACHE").as_deref() == Ok("0") {
        let split = raw.encode(tok)?;
        println!("tokens | cache=off encode_ms={}", start.elapsed().as_millis());
        return Ok(split);
    }
    let path = token_cache::cache_path(ckpt);
    let key = token_cache::cache_key_parts(tok, raw.key_parts());
    if let Some(split) = token_cache::load::<u16>(&path, key, tok.vocab_size()) {
        println!("tokens | cache=hit key={key:016x} load_ms={}", start.elapsed().as_millis());
        return Ok(split);
    }
    let split = raw.encode(tok)?;
    let encode_ms = start.elapsed().as_millis();
    match token_cache::store(&path, key, &split) {
        Ok(()) => println!("tokens | cache=miss key={key:016x} encode_ms={encode_ms} → {}", path.display()),
        Err(e) => println!("tokens | cache=miss key={key:016x} encode_ms={encode_ms} (no se pudo escribir {}: {e})", path.display()),
    }
    Ok(split)
}

/// Holdout evaluation. Window losses run on `AURALIS_THREADS` threads and
/// are accumulated in order, so the result does not depend on the thread
/// count. With `--eval-windows N` only N evenly spread windows are evaluated
/// and the line adds the window total and the standard error of the mean.
///
/// `chars` is the length of the split's text: the line ends with
/// `bits_per_char`, the mean loss per token times the split's tokens per
/// character, in bits. Unlike the loss per token it compares models with
/// different tokenizers on the same text.
/// Most train tokens the n-gram baseline is fitted on.
const NGRAM_MAX_TRAIN_TOKENS: usize = 100_000_000;

fn evaluate_holdout(
    name: &str,
    gpt: &Gpt,
    tokens: &[usize],
    chars: usize,
    eval_windows: Option<usize>,
) -> Result<EvalMetrics, String> {
    evaluate_holdout_on(name, gpt, tokens, chars, eval_windows, None)
}

/// [`evaluate_holdout`], on the GPU trainer of `workspace` when it has one
/// (`AURALIS_GPU_EVAL=0` keeps the CPU). The line then says `device=gpu`;
/// the result is within the GPU tolerance of the CPU one (ADR 0002). A GPU
/// failure falls back to the CPU instead of losing the run.
fn evaluate_holdout_on<T: auralis::experiment::Token>(
    name: &str,
    gpt: &Gpt,
    tokens: &[T],
    chars: usize,
    eval_windows: Option<usize>,
    workspace: Option<&mut TrainWorkspace>,
) -> Result<EvalMetrics, String> {
    // Holdout splits are small (1 % of the corpus): their ids as `usize`.
    let tokens = &*T::ids(tokens);
    let threads = auralis::threads::effective_threads(None);
    let on_gpu = match workspace {
        #[cfg(feature = "gpu")]
        Some(w) if std::env::var("AURALIS_GPU_EVAL").as_deref() != Ok("0") => {
            match w.evaluate_on_gpu(gpt, tokens, eval_windows) {
                Some(Ok(m)) => Some(m),
                Some(Err(e)) => {
                    eprintln!("gpu | evaluación de {name} en GPU fallida ({e}); se repite en CPU");
                    None
                }
                None => None,
            }
        }
        _ => None,
    };
    let device = if on_gpu.is_some() { " device=gpu" } else { "" };
    let m = match on_gpu {
        Some(m) => m,
        None => evaluate_tokens(gpt, tokens, eval_windows, threads).map_err(|e| format!("{name} no evaluable: {e}"))?,
    };
    let bounded = if m.windows < m.total_windows {
        format!(" total_windows={} stderr={:.4}", m.total_windows, m.window_loss_stderr)
    } else {
        String::new()
    };
    let bpc = bits_per_char(m.mean_loss, tokens.len(), chars);
    println!(
        "{name} | loss={:.4} ppl={:.3} predictions={} windows={}{bounded} bits_per_char={bpc:.4}{device}",
        m.mean_loss, m.perplexity, m.predicted_tokens, m.windows
    );
    Ok(m)
}

/// Mean loss per token (nats) as bits per character of a text of `chars`
/// characters that encodes to `tokens` tokens.
fn bits_per_char(mean_loss: f32, tokens: usize, chars: usize) -> f64 {
    mean_loss as f64 * tokens as f64 / chars.max(1) as f64 / std::f64::consts::LN_2
}

fn validate_resume_manifest(
    ckpt: &Path,
    gpt: &Gpt,
    tok: &AnyTok,
    adam: Option<&Adam>,
    run: &RunConfig,
    dataset_fingerprint: u64,
) -> Result<(), String> {
    let Some(adam) = adam else {
        return Err("checkpoint de reanudación sin estado Adam; no es una reanudación exacta".into());
    };
    let manifest_path = manifest::manifest_path(ckpt);
    if !manifest_path.exists() {
        return Err(format!(
            "checkpoint {} no tiene manifiesto Foundation; reanudación rechazada. Usa train-fresh para iniciar un experimento reproducible",
            ckpt.display()
        ));
    }

    let m = manifest::load_manifest(ckpt)?;
    m.validate_resume(gpt, tok, run, dataset_fingerprint)?;
    let optimizer_step = adam.global_step();
    if m.global_step != optimizer_step {
        return Err(format!(
            "resume mismatch for global_step: manifest={} adam={}",
            m.global_step, optimizer_step
        ));
    }
    println!(
        "manifest | revision={} global_step={} verified=true",
        m.code_revision, m.global_step
    );
    Ok(())
}

fn resolve_scheduler(
    ckpt: &Path,
    fresh: bool,
    requested: Option<SchedulerConfig>,
) -> Result<(SchedulerConfig, bool), String> {
    let sidecar = scheduler_path(ckpt);
    if fresh || !ckpt.exists() {
        return Ok((requested.unwrap_or_default(), requested.is_some()));
    }

    if sidecar.exists() {
        let persisted = SchedulerConfig::load(&sidecar)?;
        if let Some(requested) = requested {
            if requested != persisted {
                return Err(format!(
                    "scheduler mismatch on resume: persisted={} requested={}",
                    persisted.line(),
                    requested.line()
                ));
            }
        }
        return Ok((persisted, true));
    }

    if let Some(requested) = requested {
        if requested != SchedulerConfig::default() {
            return Err(
                "checkpoint has no scheduler metadata; non-constant scheduler cannot start mid-run"
                    .into(),
            );
        }
    }
    Ok((SchedulerConfig::default(), false))
}

fn train(
    steps: usize,
    ckpt: &Path,
    fresh: bool,
    run: RunConfig,
    diagnostics: bool,
    architecture: Option<ArchitectureConfig>,
    requested_scheduler: Option<SchedulerConfig>,
    corpus: Option<&Path>,
    dataset: Option<&Path>,
    holdout: HoldoutOptions,
) -> Result<(), String> {
    let t_begin = std::time::Instant::now();
    let mut run = run;
    let verified = match dataset {
        Some(path) => {
            if corpus.is_some() {
                return Err("--dataset y --corpus son excluyentes".into());
            }
            // Verified one file at a time: the text is never held whole (#124).
            let v = auralis::dataset::open_streamed(path).map_err(|e| format!("--dataset {}: {e}", path.display()))?;
            // El dataset fija los splits y el preprocesado: el run los usa
            // tal cual y el manifest de experimento los registra.
            run.train_fraction = v.manifest.split.train;
            run.validation_fraction = v.manifest.split.validation;
            run.bpe_merges = v.manifest.preprocess.bpe_merges;
            println!(
                "dataset | id={} metadata={:016x} entries={} chars={} split={}/{} tokenizer={} bpe_merges={} source={}",
                v.manifest.id(),
                v.manifest.metadata_fingerprint(),
                v.manifest.entries.len(),
                v.manifest.content_chars,
                v.manifest.split.train,
                v.manifest.split.validation,
                v.manifest.preprocess.kind(),
                v.manifest.preprocess.bpe_merges,
                v.manifest.source
            );
            Some(v)
        }
        None => None,
    };
    run.validate()
        .map_err(|e| format!("configuración inválida: {e}"))?;
    print!("{}", run.effective_report());

    let (scheduler, persist_scheduler) =
        resolve_scheduler(ckpt, fresh, requested_scheduler)?;
    println!("{}", scheduler.line());

    let effective_batch = run
        .effective_batch_size()
        .map_err(|e| format!("configuración inválida: {e}"))?;
    // Con --dataset el texto se lee fichero a fichero cuando hace falta
    // (ajustar el BPE, codificar): nunca entero en memoria (#124).
    let (raw, preprocess) = match (verified, corpus) {
        (Some(v), _) => {
            let preprocess = v.manifest.preprocess;
            (TrainText::Streamed(Box::new(v)), Some(preprocess))
        }
        (None, Some(path)) => {
            let text = load_corpus_file(path)?;
            let split = split_text(&text, run.split_config()).map_err(|e| format!("dataset inválido: {e}"))?;
            (TrainText::Inline(split), None)
        }
        (None, None) => {
            let text = load_corpus();
            let split = split_text(&text, run.split_config()).map_err(|e| format!("dataset inválido: {e}"))?;
            (TrainText::Inline(split), None)
        }
    };
    let dataset_fingerprint = raw.fingerprint();
    let [train_chars, validation_chars, test_chars] = raw.split_chars();
    let text_chars = train_chars + validation_chars + test_chars;

    let (mut gpt, tok, saved_adam, resumed, selected_architecture, persist_architecture) =
        if !fresh && ckpt.exists() {
            let (mut g, t, a) = checkpoint::load_full(ckpt).map_err(|e| {
                format!(
                    "checkpoint incompatible ({e}); abortado para evitar sobrescribir un experimento. Usa train-fresh para empezar de cero"
                )
            })?;
            let (selected, persist) = resolve_model_architecture(ckpt, &mut g, architecture)?;
            println!("reanuda {} adam={}", ckpt.display(), a.is_some());
            (g, t, a, true, selected, persist)
        } else {
            let selected = architecture.unwrap_or_default();
            let fit = raw.fit_text(preprocess)?;
            let fit_chars = fit.chars().count();
            if fit_chars < train_chars {
                println!("bpe | fit_on=train_prefix chars={fit_chars} of {train_chars}");
            }
            let byte_level = preprocess.is_some_and(|p| p.byte_level);
            let (g, t) = new_model(&fit, &run, selected, byte_level)?;
            (g, t, None, false, selected, architecture.is_some())
        };

    let t_tokens = std::time::Instant::now();
    let load_ms = t_tokens.duration_since(t_begin).as_millis();
    let split = encode_split_cached(&tok, &raw, ckpt)?;
    let tokens_ms = t_tokens.elapsed().as_millis();
    let identity = ExperimentIdentity::from_fingerprint(run.seed, dataset_fingerprint, &split);
    let total_tokens = split.total_len();
    // Con los tokens hechos ya no hace falta el texto (en memoria con
    // --corpus): se libera.
    drop(raw);

    println!(
        "Auralis train | tok={} vocab={} tokens={} chars={} steps={} batch={} accum={} effective_batch={} seed={} lr={} clip_enabled={} clip_threshold={} split={:.3}/{:.3}/{:.3} bpe_merges={}",
        tok.kind(),
        tok.vocab_size(),
        total_tokens,
        text_chars,
        steps,
        run.batch_size,
        run.gradient_accumulation_steps,
        effective_batch,
        run.seed,
        run.learning_rate,
        run.grad_clip_enabled,
        run.grad_clip_norm,
        run.train_fraction,
        run.validation_fraction,
        1.0 - run.train_fraction - run.validation_fraction,
        run.bpe_merges,
    );
    println!("experiment | {}", identity.line());
    println!("{}", selected_architecture.line());

    if resumed {
        validate_resume_manifest(
            ckpt,
            &gpt,
            &tok,
            saved_adam.as_ref(),
            &run,
            dataset_fingerprint,
        )?;
    }

    if split.train.len() <= gpt.cfg.block {
        return Err(format!(
            "split de entrenamiento demasiado corto para block={}",
            gpt.cfg.block
        ));
    }

    if holdout.output_init_zero {
        if resumed {
            return Err("--output-init solo vale con train-fresh".into());
        }
        gpt.zero_output_projection()?;
        println!("init | output=zero");
    }
    let n_params = gpt.collect_params().len();
    let mut grads = vec![0.0; n_params];
    let mut adam = if resumed {
        saved_adam.ok_or_else(|| "resume validado sin estado Adam".to_string())?
    } else {
        Adam::new(n_params, run.learning_rate)
    };
    if let Some(scale) = holdout.embedding_lr_scale {
        // tok_emb is the first block of collect_params.
        adam.set_prefix_lr_scale(gpt.cfg.vocab * gpt.cfg.n_embd, scale)?;
        println!("optimizer | embedding_lr_scale={scale} (tok_emb, experimental, no se guarda)");
    }
    if adam.parameter_count() != n_params {
        return Err(format!(
            "estado optimizer incompatible con parámetros: optimizer={} model={}",
            adam.parameter_count(),
            n_params
        ));
    }

    let train_cfg = run.train_config();
    train_cfg
        .validate()
        .map_err(|e| format!("configuración de step inválida: {e}"))?;
    let mut workspace = TrainWorkspace::new(&gpt);
    match std::env::var("AURALIS_DEVICE").as_deref() {
        Err(_) | Ok("") | Ok("cpu") => {}
        Ok("gpu") => {
            #[cfg(feature = "gpu")]
            {
                let info = workspace
                    .use_gpu(&gpt)
                    .map_err(|e| format!("AURALIS_DEVICE=gpu: {e}"))?;
                println!(
                    "device | gpu name={:?} backend={} numeric=tolerant (docs/gpu.md)",
                    info.name, info.backend
                );
            }
            #[cfg(not(feature = "gpu"))]
            {
                return Err("AURALIS_DEVICE=gpu: este binario se compiló sin --features gpu".into());
            }
        }
        Ok(other) => {
            return Err(format!("AURALIS_DEVICE={other:?} no es válido; usa cpu o gpu"));
        }
    }
    let kernel_mode = auralis::kernels::kernel_mode();
    if kernel_mode != auralis::kernels::KernelMode::Exact {
        println!(
            "kernels | mode={} env={} fma={} numeric=tolerant",
            kernel_mode.id(),
            auralis::kernels::KERNELS_ENV,
            auralis::kernels::FMA_AVAILABLE
        );
    }
    if workspace.threads() > 1 {
        println!(
            "threads | workers={} env={} numeric=bitwise",
            workspace.threads(),
            auralis::threads::THREADS_ENV
        );
    }

    println!(
        "params={} optimizer={} global_step={} lr={}",
        n_params,
        adam.id().as_str(),
        adam.global_step(),
        adam.learning_rate()
    );
    println!("{}", adam.state_identity().line());
    let t0 = Instant::now();
    let mut processed_tokens = 0u64;

    if diagnostics {
        println!("numeric | training_diagnostics=on");
    }
    // Resident GPU training (E4): parameters, clipping and Adam stay on the
    // GPU; the host copies are synced to sample and at the end.
    // AURALIS_GPU_RESIDENT=0 keeps Adam on the CPU.
    let resident = workspace.on_gpu()
        && !diagnostics
        && train_cfg.gradient_accumulation_steps == 1
        && std::env::var("AURALIS_GPU_RESIDENT").as_deref() != Ok("0");
    if resident {
        println!("device | resident=on (parámetros, clipping y Adam en GPU)");
        // The CPU backward buffers are never used on this path.
        workspace.release_cpu_buffers();
    }

    let sample_every: usize = match std::env::var("AURALIS_SAMPLE_EVERY") {
        Ok(v) => v.parse().map_err(|_| "AURALIS_SAMPLE_EVERY debe ser un número de pasos")?,
        Err(_) => 500,
    };
    for local_step in 1..=steps {
        let global_step = adam.global_step();
        let scheduled_lr = scheduler.learning_rate(run.learning_rate, global_step)?;
        adam.set_learning_rate(scheduled_lr)
            .map_err(|e| format!("scheduler produjo LR inválido: {e}"))?;
        let metrics = if diagnostics {
            let (metrics, report) = train_step_reuse_diagnostics(
                &mut gpt,
                &mut adam,
                &split.train,
                train_cfg,
                global_step,
                &mut grads,
                &mut workspace,
                Diagnostics::on(),
            )
            .map_err(|e| format!("diagnóstico numérico abortó step {global_step}: {e}"))?;
            if let Some(report) = report {
                println!(
                    "numeric_train | global_step={} loss_max_abs={:.6} grad_l2={:.6} grad_max_abs={:.6} pre_slices={} post_slices={}",
                    metrics.global_step,
                    report.loss.max_abs,
                    report.pre_optimizer.gradient.l2.unwrap_or(f32::NAN),
                    report.pre_optimizer.gradient.max_abs,
                    report.pre_optimizer.slices.len(),
                    report.post_optimizer.slices.len(),
                );
            }
            metrics
        } else if resident {
            resident_step(&gpt, &mut adam, &split.train, train_cfg, global_step, &mut workspace)
                .map_err(|e| format!("entrenamiento abortado en step {global_step}: {e}"))?
        } else {
            train_step_reuse(
                &mut gpt,
                &mut adam,
                &split.train,
                train_cfg,
                global_step,
                &mut grads,
                &mut workspace,
            )
            .map_err(|e| format!("entrenamiento abortado en step {global_step}: {e}"))?
        };
        processed_tokens += metrics.tokens as u64;

        if local_step == 1 || local_step % 20 == 0 || local_step == steps {
            // The text sample needs the weights on the CPU and a CPU forward
            // pass per token: with a 44 M model that costs seconds, about a
            // third of the step time if done every 20 steps. So it is taken
            // every AURALIS_SAMPLE_EVERY steps (default 500, 0 = never) and on
            // the segment's first and last step; the loss line stays every 20.
            // Training does not depend on it: same results either way.
            let take_sample = local_step == 1
                || local_step == steps
                || (sample_every > 0 && local_step % sample_every == 0);
            let sample = if take_sample {
                if resident {
                    sync_resident_params(&mut workspace, &mut gpt)
                        .map_err(|e| format!("sincronizar GPU en step {global_step}: {e}"))?;
                }
                let mut eval_rng = StdRng::seed_from_u64(
                    run.seed ^ metrics.global_step.wrapping_mul(0x9e3779b97f4a7c15),
                );
                sample_prompt(&gpt, &tok, "Auralis es", 24, 0.2, &mut eval_rng)
            } else {
                "-".to_string()
            };
            println!(
                "step {:4} global={} loss {:.4} grad_pre {:.4} grad_post {:.4} clip_scale {:.3} clip_applied={} lr={:.8} microbatches={} effective_batch={} sample={}",
                local_step,
                metrics.global_step,
                metrics.loss,
                metrics.grad_norm_before_clip,
                metrics.grad_norm_after_clip,
                metrics.grad_scale,
                metrics.clip_applied,
                adam.learning_rate(),
                metrics.microbatches,
                metrics.effective_batch_size,
                sample
            );
        }
    }

    if resident {
        sync_resident(&mut workspace, &mut gpt, &mut adam).map_err(|e| format!("sincronizar GPU: {e}"))?;
    }
    let throughput = Throughput::from_duration(processed_tokens, t0.elapsed());
    let t_eval = std::time::Instant::now();
    let setup_ms = t0.duration_since(t_tokens).as_millis().saturating_sub(tokens_ms);
    println!(
        "train | tiempo={:.3}s tokens={} {:.0} tok/s optimizer_step={}",
        throughput.elapsed_seconds,
        throughput.tokens,
        throughput.tokens_per_second,
        adam.global_step()
    );

    let t_validation = std::time::Instant::now();
    let validation = evaluate_holdout_on(
        "validation",
        &gpt,
        &split.validation,
        validation_chars,
        holdout.eval_windows,
        Some(&mut workspace),
    )?;
    let validation_ms = t_validation.elapsed().as_millis();
    let test = if holdout.skip_test {
        println!("test | skipped (--skip-test)");
        println!("ngram_baseline | skipped (--skip-test)");
        None
    } else {
        let test = evaluate_holdout_on("test", &gpt, &split.test, test_chars, holdout.eval_windows, Some(&mut workspace))?;
        // Los conteos de trigramas crecen con el texto: con c2-es (unos 770 M
        // tokens) no cabrían en 16 GB. Por encima de NGRAM_MAX_TRAIN_TOKENS se
        // ajustan sobre el prefijo de train, y se dice; C1 no llega al tope.
        let fit = &split.train[..split.train.len().min(NGRAM_MAX_TRAIN_TOKENS)];
        if fit.len() < split.train.len() {
            println!("ngram | fit_tokens={} of {} (prefijo de train)", fit.len(), split.train.len());
        }
        let ids = |t: &[u16]| -> Vec<usize> { t.iter().map(|&t| t as usize).collect() };
        let ngram = auralis::ngram::baseline_report(
            &ids(fit),
            &ids(&split.validation),
            &ids(&split.test),
            tok.vocab_size(),
        )
        .map_err(|e| format!("baseline n-grama no evaluable: {e}"))?;
        println!("{}", ngram.line());
        Some(test)
    };
    let fmt6 = |v: Option<f32>| v.map_or_else(|| "skipped".to_string(), |v| format!("{v:.6}"));

    let eval_ms = t_eval.elapsed().as_millis();
    let t_save = std::time::Instant::now();
    checkpoint::save_full(ckpt, &gpt, &tok, Some(&adam))
        .map_err(|e| format!("no se pudo guardar {ckpt:?}: {e}"))?;

    let manifest = ExperimentManifest::capture(
        &gpt,
        &tok,
        &run,
        dataset_fingerprint,
        adam.global_step(),
    );
    let manifest_path = manifest::save_manifest(ckpt, &manifest)
        .map_err(|e| format!("checkpoint guardado pero falló el manifiesto: {e}"))?;
    let scheduler_sidecar = scheduler_path(ckpt);
    if persist_scheduler {
        scheduler
            .save(&scheduler_sidecar)
            .map_err(|e| format!("checkpoint guardado pero falló scheduler metadata: {e}"))?;
    } else if fresh && scheduler_sidecar.exists() {
        fs::remove_file(&scheduler_sidecar)
            .map_err(|e| format!("no se pudo limpiar scheduler metadata obsoleta: {e}"))?;
    }

    let architecture_sidecar = architecture_path(ckpt);
    if persist_architecture {
        selected_architecture
            .save(&architecture_sidecar)
            .map_err(|e| format!("checkpoint guardado pero falló architecture metadata: {e}"))?;
    } else if fresh && architecture_sidecar.exists() {
        fs::remove_file(&architecture_sidecar)
            .map_err(|e| format!("no se pudo limpiar architecture metadata obsoleta: {e}"))?;
    }
    let checkpoint_bytes = fs::metadata(ckpt)
        .map_err(|e| format!("no se pudo medir checkpoint {}: {e}", ckpt.display()))?
        .len();
    let manifest_bytes = fs::metadata(&manifest_path)
        .map_err(|e| format!("no se pudo medir manifiesto {}: {e}", manifest_path.display()))?
        .len();

    println!(
        "checkpoint → {} | manifest → {}",
        ckpt.display(),
        manifest_path.display()
    );
    if persist_scheduler {
        println!("scheduler_metadata → {}", scheduler_sidecar.display());
    }
    if persist_architecture {
        println!("architecture_metadata → {}", architecture_sidecar.display());
    }
    println!("{}", adam.state_identity().line());
    println!(
        "run_summary | params={} optimizer_steps={} normalization={} architecture_fingerprint={:016x} clip_enabled={} clip_threshold={} batch={} accum={} effective_batch={} train_tokens={} train_seconds={:.6} tok_per_s={:.3} validation_loss={:.6} validation_ppl={:.6} test_loss={} test_ppl={} checkpoint_bytes={} manifest_bytes={}",
        n_params,
        adam.global_step(),
        selected_architecture.normalization.as_str(),
        selected_architecture.fingerprint(),
        run.grad_clip_enabled,
        run.grad_clip_norm,
        run.batch_size,
        run.gradient_accumulation_steps,
        effective_batch,
        throughput.tokens,
        throughput.elapsed_seconds,
        throughput.tokens_per_second,
        validation.mean_loss,
        validation.perplexity,
        fmt6(test.map(|t| t.mean_loss)),
        fmt6(test.map(|t| t.perplexity)),
        checkpoint_bytes,
        manifest_bytes,
    );
    // Where the run's wall time went, phase by phase: prepare (dataset,
    // checkpoint or tokenizer fit), tokens, setup (model, GPU), the training
    // loop, everything after it (validation, test, baseline) and the save.
    println!(
        "timing | prepare_ms={load_ms} tokens_ms={tokens_ms} setup_ms={setup_ms} train_ms={} after_train_ms={eval_ms} validation_ms={validation_ms} save_ms={} total_ms={}",
        (throughput.elapsed_seconds * 1000.0) as u128,
        t_save.elapsed().as_millis(),
        t_begin.elapsed().as_millis()
    );
    Ok(())
}

#[cfg(feature = "gpu")]
fn resident_step<T: auralis::experiment::Token>(
    gpt: &Gpt,
    adam: &mut Adam,
    tokens: &[T],
    cfg: auralis::training::TrainConfig,
    global_step: u64,
    workspace: &mut TrainWorkspace,
) -> Result<auralis::training::StepMetrics, &'static str> {
    auralis::training::train_step_gpu_resident(gpt, adam, tokens, cfg, global_step, workspace)
}

#[cfg(not(feature = "gpu"))]
fn resident_step<T>(
    _: &Gpt,
    _: &mut Adam,
    _: &[T],
    _: auralis::training::TrainConfig,
    _: u64,
    _: &mut TrainWorkspace,
) -> Result<auralis::training::StepMetrics, &'static str> {
    Err("resident gpu training needs --features gpu")
}

#[cfg(feature = "gpu")]
fn sync_resident(workspace: &mut TrainWorkspace, gpt: &mut Gpt, adam: &mut Adam) -> Result<(), &'static str> {
    workspace.sync_gpu_resident(gpt, adam)
}

#[cfg(feature = "gpu")]
fn sync_resident_params(workspace: &mut TrainWorkspace, gpt: &mut Gpt) -> Result<(), &'static str> {
    workspace.sync_gpu_resident_params(gpt)
}

#[cfg(not(feature = "gpu"))]
fn sync_resident_params(_: &mut TrainWorkspace, _: &mut Gpt) -> Result<(), &'static str> {
    Ok(())
}

#[cfg(not(feature = "gpu"))]
fn sync_resident(_: &mut TrainWorkspace, _: &mut Gpt, _: &mut Adam) -> Result<(), &'static str> {
    Ok(())
}

fn run_train_or_exit(
    steps: usize,
    ckpt: &Path,
    fresh: bool,
    run: RunConfig,
    diagnostics: bool,
    architecture: Option<ArchitectureConfig>,
    scheduler: Option<SchedulerConfig>,
    corpus: Option<&Path>,
    dataset: Option<&Path>,
    holdout: HoldoutOptions,
) {
    if let Err(e) = train(
        steps,
        ckpt,
        fresh,
        run,
        diagnostics,
        architecture,
        scheduler,
        corpus,
        dataset,
        holdout,
    ) {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}

fn eval_ckpt(ckpt: &Path) {
    let (gpt, tok) = match load_checkpoint_with_architecture(ckpt) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("carga {ckpt:?}: {e}");
            return;
        }
    };
    let mut rng = rand::thread_rng();
    for prompt in ["Auralis es", "Hola", "El gato", "Pregunta"] {
        println!("-- {prompt:?} --");
        for temp in [0.3, 0.6] {
            let s = sample_prompt(&gpt, &tok, prompt, 36, temp, &mut rng);
            println!("T={temp:.1}  {s}");
        }
    }
}

/// Prompts of `auralis sample` when none is given: openings that fit the
/// 19th-century Spanish prose of the C1 corpus.
const SAMPLE_DEFAULT_PROMPTS: [&str; 4] =
    ["En un lugar de", "La señora", "Dijo el cura", "Cuando llegó la noche"];

#[derive(Debug, PartialEq)]
struct SampleOptions {
    ckpt: PathBuf,
    seed: u64,
    tokens: usize,
    temperatures: Vec<f32>,
    prompts: Vec<String>,
}

/// `auralis sample CKPT [--seed N] [--tokens N] [--temperature T]... [--prompt TEXT]...`
fn parse_sample_args(args: &[String]) -> Result<SampleOptions, String> {
    let ckpt = args
        .get(2)
        .filter(|a| !a.starts_with("--"))
        .ok_or("sample requires a checkpoint path")?;
    let mut opts = SampleOptions {
        ckpt: PathBuf::from(ckpt),
        seed: 0,
        tokens: 60,
        temperatures: Vec::new(),
        prompts: Vec::new(),
    };
    let mut i = 3;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = args.get(i + 1).ok_or_else(|| format!("{flag} requires a value"))?;
        match flag {
            "--seed" => {
                opts.seed = value.parse().map_err(|_| format!("--seed expects a number, got {value:?}"))?;
            }
            "--tokens" => {
                opts.tokens = value
                    .parse()
                    .ok()
                    .filter(|&n: &usize| n >= 1)
                    .ok_or_else(|| format!("--tokens expects a positive number, got {value:?}"))?;
            }
            "--temperature" => {
                let t: f32 = value
                    .parse()
                    .ok()
                    .filter(|t: &f32| t.is_finite() && *t > 0.0)
                    .ok_or_else(|| format!("--temperature expects a positive number, got {value:?}"))?;
                opts.temperatures.push(t);
            }
            "--prompt" => opts.prompts.push(value.clone()),
            other => return Err(format!("unknown sample option {other:?}")),
        }
        i += 2;
    }
    if opts.temperatures.is_empty() {
        opts.temperatures = vec![0.7];
    }
    if opts.prompts.is_empty() {
        opts.prompts = SAMPLE_DEFAULT_PROMPTS.iter().map(|p| p.to_string()).collect();
    }
    Ok(opts)
}

/// Reproducible samples: every (prompt, temperature) pair draws from its own
/// generator seeded from `--seed` and its position, so the same checkpoint
/// and arguments give the same text on the same build, whatever the order.
/// Summed log-probability of `cont`'s tokens after `ctx`, both encoded on
/// their own and joined; the context is cut from the left to fit the block.
fn continuation_logprob(gpt: &Gpt, tok: &AnyTok, ctx: &str, cont: &str) -> f64 {
    let c = tok.encode(ctx);
    let k = tok.encode(cont);
    if k.is_empty() {
        return 0.0;
    }
    let mut seq: Vec<usize> = c.iter().chain(&k).copied().collect();
    let keep = gpt.cfg.block + 1;
    if seq.len() > keep {
        seq.drain(..seq.len() - keep);
    }
    let first = seq.len() - k.len();
    if first == 0 {
        // No context left to condition the first token on: drop it.
        seq.remove(0);
    }
    let first = first.max(1);
    let v = gpt.cfg.vocab;
    let logits = gpt.logits(&seq[..seq.len() - 1]);
    let mut total = 0.0f64;
    for pos in first - 1..seq.len() - 1 {
        let row = &logits[pos * v..(pos + 1) * v];
        let max = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        let lse = max + row.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
        total += row[seq[pos + 1]] as f64 - lse;
    }
    total
}

fn run_eval_es(args: &[String]) -> Result<(), String> {
    use auralis::eval_es;
    let rest = &args[2..];
    if rest.first().map(String::as_str) == Some("--write") {
        let out = rest.get(1).ok_or("uso: auralis eval-es --write FILE")?;
        std::fs::write(out, eval_es::to_tsv(&eval_es::generate())).map_err(|e| format!("{out}: {e}"))?;
        println!("eval_es | escrito {out}");
        return Ok(());
    }
    let ckpt = rest.first().filter(|a| !a.starts_with("--")).ok_or("uso: auralis eval-es CKPT [--items FILE] [--limit N]")?;
    let (mut items_path, mut limit) = (None, None);
    let mut i = 1;
    while i < rest.len() {
        let value = rest.get(i + 1).ok_or_else(|| format!("{} necesita un valor", rest[i]))?;
        match rest[i].as_str() {
            "--items" => items_path = Some(value.clone()),
            "--limit" => limit = Some(value.parse::<usize>().map_err(|_| "--limit inválido")?),
            other => return Err(format!("opción desconocida {other}")),
        }
        i += 2;
    }
    let (text, published) = match &items_path {
        Some(p) => (std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?, false),
        None => (eval_es::to_tsv(&eval_es::generate()), true),
    };
    let fingerprint = fingerprint_bytes(text.as_bytes());
    let mut items = eval_es::parse_tsv(&text)?;
    if let Some(n) = limit {
        // The first n of each task, so every task is still covered.
        let mut seen = std::collections::HashMap::new();
        items.retain(|it| {
            let c = seen.entry(it.task.clone()).or_insert(0usize);
            *c += 1;
            *c <= n
        });
    }
    let (gpt, tok) = load_checkpoint_with_architecture(Path::new(ckpt)).map_err(|e| format!("carga {ckpt}: {e}"))?;
    let official = published && limit.is_none() && fingerprint == eval_es::EVAL_ES_V1_FINGERPRINT;
    println!(
        "eval_es | suite={} items={} fingerprint={fingerprint:016x} official={official} ckpt={ckpt}",
        eval_es::EVAL_ES_VERSION,
        items.len()
    );
    let start = std::time::Instant::now();
    let (per, total) = eval_es::score(&items, |c, k| continuation_logprob(&gpt, &tok, c, k));
    for t in per.iter().chain(std::iter::once(&total)) {
        println!(
            "eval_es | task={} items={} correct={} accuracy={:.4} stderr={:.4} chance={:.4}",
            t.task,
            t.items,
            t.correct,
            t.accuracy(),
            t.stderr(),
            t.chance
        );
    }
    println!("eval_es | seconds={:.1}", start.elapsed().as_secs_f64());
    Ok(())
}

/// `auralis ngram-baseline CKPT --dataset FILE [--order N] [--fit-tokens N] [--tokens-cache FILE]`:
/// the high-order n-gram baseline ([`auralis::ngram_n`]) on the same tokens
/// a run trains on. The tokenizer comes from the checkpoint and the tokens
/// from the run's cache (`<CKPT>.tokens`, or `--tokens-cache`) when its key
/// matches; otherwise the dataset is encoded again and no cache is written,
/// so this can run next to a training that owns that folder.
fn run_ngram_baseline(args: &[String]) -> Result<(), String> {
    let rest = &args[2..];
    let usage = "uso: auralis ngram-baseline CKPT --dataset FILE [--order N] [--fit-tokens N] [--tokens-cache FILE]";
    let ckpt = Path::new(rest.first().filter(|a| !a.starts_with("--")).ok_or(usage)?);
    let (mut dataset, mut order, mut fit_tokens, mut cache) = (None, 5usize, NGRAM_MAX_TRAIN_TOKENS, None);
    let mut i = 1;
    while i < rest.len() {
        let value = rest.get(i + 1).ok_or_else(|| format!("{} necesita un valor", rest[i]))?;
        match rest[i].as_str() {
            "--dataset" => dataset = Some(PathBuf::from(value)),
            "--tokens-cache" => cache = Some(PathBuf::from(value)),
            "--order" => order = value.parse().map_err(|_| "--order inválido")?,
            "--fit-tokens" => {
                fit_tokens = value.parse().ok().filter(|&n: &usize| n >= 2).ok_or("--fit-tokens inválido")?
            }
            other => return Err(format!("opción desconocida {other}")),
        }
        i += 2;
    }
    let dataset = dataset.ok_or(usage)?;
    if !(1..=auralis::ngram_n::MAX_ORDER).contains(&order) {
        return Err(format!("--order debe ir de 1 a {}", auralis::ngram_n::MAX_ORDER));
    }
    let start = std::time::Instant::now();
    let v = auralis::dataset::open_streamed(&dataset).map_err(|e| format!("--dataset {}: {e}", dataset.display()))?;
    println!("dataset | id={} chars={}", v.manifest.id(), v.manifest.content_chars);
    let raw = TrainText::Streamed(Box::new(v));
    let [_, validation_chars, test_chars] = raw.split_chars();
    let (_, tok) = load_checkpoint_with_architecture(ckpt)?;
    let path = cache.unwrap_or_else(|| auralis::token_cache::cache_path(ckpt));
    let key = auralis::token_cache::cache_key_parts(&tok, raw.key_parts());
    let split = match auralis::token_cache::load::<u16>(&path, key, tok.vocab_size()) {
        Some(split) => {
            println!("tokens | cache=hit key={key:016x} {}", path.display());
            split
        }
        None => {
            println!("tokens | cache=miss key={key:016x}: se codifica el dataset (no se escribe caché)");
            raw.encode(&tok)?
        }
    };
    drop(raw);
    let TokenSplit { mut train, validation, test } = split;
    let train_tokens = train.len();
    train.truncate(fit_tokens);
    train.shrink_to_fit();
    println!(
        "ngram_n | vocab={} train_tokens={train_tokens} fit_tokens={} validation_tokens={} test_tokens={}",
        tok.vocab_size(),
        train.len(),
        validation.len(),
        test.len()
    );
    let report = auralis::ngram_n::baseline_report(&train, &validation, &test, tok.vocab_size(), order)?;
    println!("{}", report.line());
    let bpc = |loss: f64, tokens: usize, chars: usize| loss * tokens as f64 / chars.max(1) as f64 / std::f64::consts::LN_2;
    println!(
        "ngram_n | order={order} validation_bits_per_char={:.4} test_bits_per_char={:.4} seconds={:.1}",
        bpc(report.validation[order - 1], validation.len(), validation_chars),
        bpc(report.test[order - 1], test.len(), test_chars),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_sample(opts: &SampleOptions) -> Result<(), String> {
    let (gpt, tok) = load_checkpoint_with_architecture(&opts.ckpt)
        .map_err(|e| format!("carga {:?}: {e}", opts.ckpt))?;
    println!(
        "sample | ckpt={} seed={} tokens={} temperatures={} prompts={}",
        opts.ckpt.display(),
        opts.seed,
        opts.tokens,
        opts.temperatures.iter().map(|t| format!("{t}")).collect::<Vec<_>>().join(","),
        opts.prompts.len()
    );
    for (pi, prompt) in opts.prompts.iter().enumerate() {
        for (ti, &temp) in opts.temperatures.iter().enumerate() {
            let stream = opts.seed ^ ((pi as u64) << 32 | ti as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut rng = StdRng::seed_from_u64(stream);
            let text = sample_prompt(&gpt, &tok, prompt, opts.tokens, temp, &mut rng);
            println!("-- prompt={prompt:?} temperature={temp} --");
            println!("{text}");
        }
    }
    Ok(())
}

fn chat(ckpt: &Path) {
    let (gpt, tok) = match load_checkpoint_with_architecture(ckpt) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("carga {ckpt:?}: {e}\nEntrena antes: auralis train 80");
            return;
        }
    };
    let mut agent = Agent::new();
    let mut rng = rand::thread_rng();
    println!("Auralis chat  (escribe /salir)");
    let stdin = io::stdin();
    loop {
        print!("tú> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).is_err() {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "/salir" || line == "/quit" {
            break;
        }
        let reply = agent.reply(line, &gpt, &tok, &mut rng, 60);
        println!("auralis> {reply}");
    }
}

fn run_check() {
    let text = load_corpus();
    let tok = CharTokenizer::fit(&text);
    let ids = tok.encode(&text);
    let mut rng = StdRng::seed_from_u64(RunConfig::default().seed);
    let cfg = gradcheck::tiny_check_config(tok.vocab_size());
    let block = cfg.block.min(ids.len().saturating_sub(2).max(2));
    let gpt = Gpt::new(Config { block, ..cfg }, &mut rng);
    let x = &ids[0..block];
    let y = &ids[1..block + 1];
    println!(
        "gradcheck | params={} block={} vocab={}",
        gpt.collect_params().len(),
        block,
        tok.vocab_size()
    );
    let report = gradcheck::check_random_params(&gpt, x, y, 24, 1e-3, &mut rng);
    let ok = report.ok_with(1e-3, 0.25);
    println!(
        "checked={} max_abs={:.4e} max_rel={:.4} mean_rel={:.4} ok={}",
        report.checked, report.max_abs_err, report.max_rel_err, report.mean_rel_err, ok
    );
    if !ok {
        std::process::exit(2);
    }
}

fn run_bpe() {
    let text = load_corpus();
    let bpe = BpeTokenizer::fit(&text, 80);
    let ids = bpe.encode(&text);
    println!(
        "bpe | merges={} vocab={} chars={} tokens={}",
        bpe.merges.len(),
        bpe.vocab_size(),
        text.chars().count(),
        ids.len()
    );
    for (i, (a, b)) in bpe.merges.iter().take(8).enumerate() {
        println!("  merge {i}: {a:?} + {b:?} -> {:?}", format!("{a}{b}"));
    }
    let sample = text.chars().take(80).collect::<String>();
    println!("roundtrip: {}", bpe.decode(&bpe.encode(&sample)) == sample);
}

fn print_config(path: Option<&Path>) {
    let run = match path {
        Some(p) => match RunConfig::load(p) {
            Ok(cfg) => cfg,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        },
        None => RunConfig::default(),
    };
    if let Err(e) = run.validate() {
        eprintln!("error: configuración inválida: {e}");
        std::process::exit(2);
    }
    print!("{}", run.effective_report());
}

fn run_inspect(args: &[String]) {
    let mut json = false;
    let mut path = PathBuf::from("auralis.bin");
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--json" {
            json = true;
            i += 1;
            continue;
        }
        path = PathBuf::from(&args[i]);
        i += 1;
    }
    match inspect_checkpoint(&path) {
        Ok(report) => {
            if json {
                println!("{}", report.json());
            } else {
                print!("{}", report.human());
            }
            if report.manifest_present && !report.manifest_ok {
                std::process::exit(2);
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}

fn run_release_check(args: &[String]) {
    let mut json = false;
    let mut manifest: Option<PathBuf> = None;
    let mut blockers: Option<PathBuf> = None;
    let mut c1: Option<PathBuf> = None;
    let mut benches: Option<PathBuf> = None;
    let mut ci: Option<PathBuf> = None;
    let mut compat: Option<PathBuf> = None;
    let mut tag: Option<PathBuf> = None;
    let mut snapshot_dir: Option<PathBuf> = None;
    let mut root = default_root();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--approve" {
            eprintln!("error: {}", auralis::release::approve().unwrap_err());
            std::process::exit(2);
        }
        if args[i] == "--create-tag" {
            eprintln!("error: {}", auralis::release::create_tag().unwrap_err());
            std::process::exit(2);
        }
        if args[i] == "--json" {
            json = true;
            i += 1;
            continue;
        }
        if args[i] == "--manifest" {
            let path = args.get(i + 1).expect("--manifest requires a path");
            manifest = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        if args[i] == "--blockers" {
            let path = args.get(i + 1).expect("--blockers requires a path");
            blockers = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        if args[i] == "--c1" {
            let path = args.get(i + 1).expect("--c1 requires a path");
            c1 = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        if args[i] == "--benches" {
            let path = args.get(i + 1).expect("--benches requires a path");
            benches = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        if args[i] == "--ci" {
            let path = args.get(i + 1).expect("--ci requires a path");
            ci = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        if args[i] == "--compat" {
            let path = args.get(i + 1).expect("--compat requires a path");
            compat = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        if args[i] == "--tag" {
            let path = args.get(i + 1).expect("--tag requires a path");
            tag = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        if args[i] == "--snapshot-dir" {
            let path = args.get(i + 1).expect("--snapshot-dir requires a path");
            snapshot_dir = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        root = PathBuf::from(&args[i]);
        i += 1;
    }
    if let Some(dir) = snapshot_dir {
        if !dir.is_dir() {
            eprintln!("error: snapshot dir {} is not a directory", dir.display());
            std::process::exit(2);
        }
        fill_snapshot(&dir, &mut manifest, "manifest");
        fill_snapshot(&dir, &mut blockers, "blockers");
        fill_snapshot(&dir, &mut c1, "c1");
        fill_snapshot(&dir, &mut benches, "benches");
        fill_snapshot(&dir, &mut ci, "ci");
        fill_snapshot(&dir, &mut compat, "compat");
        fill_snapshot(&dir, &mut tag, "tag");
    }
    let stored = if let Some(path) = manifest {
        match fs::read_to_string(&path) {
            Ok(text) => Some(text),
            Err(e) => {
                eprintln!("error: cannot read {}: {e}", path.display());
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let blocker_text = if let Some(path) = blockers {
        match fs::read_to_string(&path) {
            Ok(text) => Some(text),
            Err(e) => {
                eprintln!("error: cannot read {}: {e}", path.display());
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let parsed_blockers = if let Some(text) = blocker_text.as_deref() {
        match auralis::release_blockers::parse_blockers(text) {
            Ok(items) => Some(items),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let c1_text = if let Some(path) = c1 {
        match fs::read_to_string(&path) {
            Ok(text) => Some(text),
            Err(e) => {
                eprintln!("error: cannot read {}: {e}", path.display());
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let parsed_c1 = if let Some(text) = c1_text.as_deref() {
        match auralis::release_c1::parse_c1(text) {
            Ok(items) => Some(items),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let bench_text = if let Some(path) = benches {
        match fs::read_to_string(&path) {
            Ok(text) => Some(text),
            Err(e) => {
                eprintln!("error: cannot read {}: {e}", path.display());
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let parsed_benches = if let Some(text) = bench_text.as_deref() {
        match auralis::release_benchmarks::parse_benches(text) {
            Ok(items) => Some(items),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let ci_text = if let Some(path) = ci {
        match fs::read_to_string(&path) {
            Ok(text) => Some(text),
            Err(e) => {
                eprintln!("error: cannot read {}: {e}", path.display());
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let parsed_ci = if let Some(text) = ci_text.as_deref() {
        match auralis::release::parse_ci(text) {
            Ok(items) => Some(items),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let compat_text = if let Some(path) = compat {
        match fs::read_to_string(&path) {
            Ok(text) => Some(text),
            Err(e) => {
                eprintln!("error: cannot read {}: {e}", path.display());
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let parsed_compat = if let Some(text) = compat_text.as_deref() {
        match auralis::release_compat::parse_compat(text) {
            Ok(item) => Some(item),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let tag_text = if let Some(path) = tag {
        match fs::read_to_string(&path) {
            Ok(text) => Some(text),
            Err(e) => {
                eprintln!("error: cannot read {}: {e}", path.display());
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let parsed_tag = if let Some(text) = tag_text.as_deref() {
        match auralis::release::parse_tag(text) {
            Ok(item) => Some(item),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
    } else {
        None
    };
    let report = check_release_full(
        &root,
        parsed_tag,
        parsed_ci.as_deref(),
        stored.as_deref(),
        parsed_compat,
        parsed_c1.as_deref(),
        parsed_benches.as_deref(),
        parsed_blockers.as_deref(),
    );
    if json {
        println!("{}", report.json());
    } else {
        print!("{}", report.human());
    }
    if !report.automated_pass {
        std::process::exit(2);
    }
}

fn fill_snapshot(dir: &Path, slot: &mut Option<PathBuf>, name: &str) {
    if slot.is_some() {
        return;
    }
    let path = dir.join(name);
    if path.is_file() {
        *slot = Some(path);
    }
}

fn run_release_manifest(args: &[String]) {
    let mut verify: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut checkpoint: Option<String> = None;
    let mut model: Option<String> = None;
    let mut features: Option<String> = None;
    let mut root = default_root();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--approve" {
            eprintln!("error: {}", auralis::release::approve().unwrap_err());
            std::process::exit(2);
        }
        if args[i] == "--create-tag" {
            eprintln!("error: {}", auralis::release::create_tag().unwrap_err());
            std::process::exit(2);
        }
        if args[i] == "--verify" {
            let path = args.get(i + 1).expect("--verify requires a path");
            verify = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        if args[i] == "--out" {
            let path = args.get(i + 1).expect("--out requires a path");
            out = Some(PathBuf::from(path));
            i += 2;
            continue;
        }
        if args[i] == "--checkpoint" {
            let path = args.get(i + 1).expect("--checkpoint requires a path");
            checkpoint = Some(path.clone());
            i += 2;
            continue;
        }
        if args[i] == "--model" {
            let path = args.get(i + 1).expect("--model requires a path");
            model = Some(path.clone());
            i += 2;
            continue;
        }
        if args[i] == "--features" {
            let value = args.get(i + 1).expect("--features requires a list");
            features = Some(value.clone());
            i += 2;
            continue;
        }
        root = PathBuf::from(&args[i]);
        i += 1;
    }

    if let Some(path) = verify {
        let text = match fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: cannot read {}: {e}", path.display());
                std::process::exit(2);
            }
        };
        match ReleaseManifest::decode(&text).and_then(|m| m.verify(&root).map(|_| m)) {
            Ok(m) => {
                println!(
                    "release-manifest | verified=true artifacts={} revision={}",
                    m.artifacts.len(),
                    m.code_revision
                );
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
        return;
    }

    match ReleaseManifest::capture(&root, DEFAULT_RELEASE_ARTIFACTS) {
        Ok(mut m) => {
            if let Some(path) = checkpoint {
                m.checkpoint_id = path;
            }
            if let Some(path) = model {
                m.model_id = path;
            }
            if let Some(value) = features {
                match record_features(Some(&value)) {
                    Ok(recorded) => m.features = recorded,
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::process::exit(2);
                    }
                }
            }
            if let Err(e) = m.verify(&root) {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
            let encoded = m.encode();
            if let Some(path) = out {
                if let Err(e) = fs::write(&path, &encoded) {
                    eprintln!("error: cannot write {}: {e}", path.display());
                    std::process::exit(2);
                }
                println!(
                    "release-manifest → {} artifacts={}",
                    path.display(),
                    m.artifacts.len()
                );
            } else {
                print!("{encoded}");
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}

fn run_sec_audit(args: &[String]) {
    let root = args
        .get(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("src"));
    match scan_tree(&root) {
        Ok(report) => {
            print!("{}", report.human());
            if !report.ok() {
                std::process::exit(2);
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}

fn parse_bench_run_protocol(rest: &[&str], id: &str) -> Result<BenchProtocol, String> {
    let mut protocol = bench_runner::default_protocol(id)?;
    let mut i = 2usize;
    while i < rest.len() {
        let flag = rest[i];
        let value = rest
            .get(i + 1)
            .ok_or_else(|| format!("{flag} requires an integer value"))?
            .parse::<usize>()
            .map_err(|_| format!("{flag} requires an integer value"))?;
        match flag {
            "--warmup" => protocol.warmup = value,
            "--iterations" | "--steps" => protocol.iterations = value,
            "--repeats" => protocol.repetitions = value,
            other => return Err(format!("unknown bench run option {other}")),
        }
        i += 2;
    }
    protocol.validate()
}

fn run_bench(args: &[String]) {
    let json = args.iter().any(|a| a == "--json");
    let csv = args.iter().any(|a| a == "--csv");
    let fmt = match CatalogFormat::from_flags(json, csv) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let rest: Vec<&str> = args
        .iter()
        .skip(2)
        .map(|s| s.as_str())
        .filter(|s| *s != "--json" && *s != "--csv")
        .collect();
    let command = rest.first().copied().unwrap_or("list");

    if command == "run" {
        let Some(id) = rest.get(1).copied() else {
            eprintln!("error: bench run requires an id");
            std::process::exit(2);
        };
        let protocol = match parse_bench_run_protocol(&rest, id) {
            Ok(protocol) => protocol,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        };
        let execution = match bench_runner::run(id, protocol) {
            Ok(execution) => execution,
            Err(e) => {
                eprintln!("benchmark failed: {e}");
                std::process::exit(3);
            }
        };
        match execution.render(fmt) {
            Ok(out) => print!("{out}"),
            Err(e) => {
                eprintln!("benchmark output failed: {e}");
                std::process::exit(3);
            }
        }
        return;
    }

    let id = rest.get(1).copied();
    match bench_format::render(command, id, fmt) {
        Ok(out) => print!("{out}"),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}


#[derive(Clone, Debug, Default, PartialEq)]
struct TrainCliOptions {
    diagnostics: bool,
    architecture: Option<ArchitectureConfig>,
    scheduler: Option<SchedulerConfig>,
    corpus: Option<PathBuf>,
    dataset: Option<PathBuf>,
    /// `--eval-windows N` and `--skip-test`.
    holdout: HoldoutOptions,
}

/// How the holdout splits are read after a training run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct HoldoutOptions {
    /// `--eval-windows N`: bound each holdout evaluation to N windows.
    eval_windows: Option<usize>,
    /// `--skip-test`: evaluate validation only, and skip the n-gram baseline
    /// (which reads test), so intermediate runs never look at test.
    skip_test: bool,
    /// `--embedding-lr-scale X` (experimental): the token embedding uses
    /// X × the learning rate. Not saved: pass it on every resume.
    embedding_lr_scale: Option<f32>,
    /// `--output-init zero` (experimental, `train-fresh` only): an untied
    /// output projection starts at zero.
    output_init_zero: bool,
}

fn parse_token_ids(spec: &str) -> Result<Vec<usize>, String> {
    if spec.trim().is_empty() {
        return Err("--tokens requires at least one token id".into());
    }
    spec.split(',')
        .map(|part| {
            let part = part.trim();
            if part.is_empty() {
                return Err("empty token id in --tokens".into());
            }
            part.parse::<usize>()
                .map_err(|_| format!("invalid token id {part:?}"))
        })
        .collect()
}

fn numeric_forward(rest: &[String]) -> Result<(), String> {
    let checkpoint_path = rest
        .first()
        .ok_or("numeric forward requires CHECKPOINT")?;
    let mut token_spec: Option<&str> = None;
    let mut i = 1usize;
    while i < rest.len() {
        match rest[i].as_str() {
            "--tokens" => {
                token_spec = Some(
                    rest.get(i + 1)
                        .ok_or("--tokens requires a comma-separated value")?
                        .as_str(),
                );
                i += 2;
            }
            other => return Err(format!("unknown numeric forward option {other}")),
        }
    }
    let tokens = parse_token_ids(token_spec.ok_or("numeric forward requires --tokens IDS")?)?;
    let checkpoint = Path::new(checkpoint_path);
    let (gpt, _) = load_checkpoint_with_architecture(checkpoint)?;
    if tokens.len() > gpt.cfg.block {
        return Err(format!(
            "token count {} exceeds model block {}",
            tokens.len(),
            gpt.cfg.block
        ));
    }
    if let Some((index, token)) = tokens
        .iter()
        .copied()
        .enumerate()
        .find(|(_, token)| *token >= gpt.cfg.vocab)
    {
        return Err(format!(
            "token id {token} at position {index} exceeds vocab {}",
            gpt.cfg.vocab
        ));
    }

    let (_, report) = gpt
        .forward_diagnostics(&tokens)
        .map_err(|e| format!("numerical fault: {e}"))?;
    println!(
        "numeric_forward | checkpoint={} tokens={} summaries={} finite=true",
        checkpoint_path,
        tokens.len(),
        report.tensors.len()
    );
    for summary in report.tensors {
        let layer = summary
            .layer
            .map(|layer| layer.to_string())
            .unwrap_or_else(|| "-".into());
        println!(
            "numeric_tensor | layer={} name={} stage={:?} len={} nans={} infs={} max_abs={:.6}",
            layer,
            summary.name,
            summary.stage,
            summary.scan.len,
            summary.scan.nans,
            summary.scan.infs,
            summary.scan.max_abs,
        );
    }
    Ok(())
}

fn numeric_command(args: &[String]) -> Result<i32, String> {
    let rest = &args[2..];
    if rest.first().map(String::as_str) == Some("forward") {
        return numeric_forward(&rest[1..]).map(|_| 0);
    }
    let out = numeric::cli(rest)?;
    print!("{}", out.text);
    Ok(if out.finite { 0 } else { 3 })
}

fn run_numeric(args: &[String]) {
    match numeric_command(args) {
        Ok(0) => {}
        Ok(code) => std::process::exit(code),
        Err(e) if e.starts_with("numerical fault:") => {
            eprintln!("error: {e}");
            std::process::exit(3);
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}

fn parse_train_args(
    args: &[String],
) -> Result<(usize, PathBuf, RunConfig, TrainCliOptions), String> {
    let mut config_path: Option<&str> = None;
    let mut model_config_path: Option<&str> = None;
    let mut scheduler_config_path: Option<&str> = None;
    let mut corpus_path: Option<&str> = None;
    let mut dataset_path: Option<&str> = None;
    let mut eval_windows: Option<usize> = None;
    let mut skip_test = false;
    let mut embedding_lr_scale: Option<f32> = None;
    let mut output_init_zero = false;
    let mut diagnostics = false;
    let mut positional: Vec<&str> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--config" {
            let path = args.get(i + 1).ok_or("--config requires a path")?;
            config_path = Some(path.as_str());
            i += 2;
            continue;
        }
        if args[i] == "--model-config" {
            let path = args.get(i + 1).ok_or("--model-config requires a path")?;
            model_config_path = Some(path.as_str());
            i += 2;
            continue;
        }
        if args[i] == "--scheduler-config" {
            let path = args.get(i + 1).ok_or("--scheduler-config requires a path")?;
            scheduler_config_path = Some(path.as_str());
            i += 2;
            continue;
        }
        if args[i] == "--dataset" {
            let path = args.get(i + 1).ok_or("--dataset requires a path")?;
            dataset_path = Some(path.as_str());
            i += 2;
            continue;
        }
        if args[i] == "--corpus" {
            let path = args.get(i + 1).ok_or("--corpus requires a path")?;
            corpus_path = Some(path.as_str());
            i += 2;
            continue;
        }
        if args[i] == "--skip-test" {
            skip_test = true;
            i += 1;
            continue;
        }
        if args[i] == "--eval-windows" {
            let raw = args.get(i + 1).ok_or("--eval-windows requires a number")?;
            let n: usize = raw
                .parse()
                .map_err(|_| format!("--eval-windows expects a positive number, got {raw:?}"))?;
            if n == 0 {
                return Err("--eval-windows must be at least 1".into());
            }
            eval_windows = Some(n);
            i += 2;
            continue;
        }
        if args[i] == "--embedding-lr-scale" {
            let raw = args.get(i + 1).ok_or("--embedding-lr-scale requires a number")?;
            let x: f32 = raw.parse().map_err(|_| format!("--embedding-lr-scale expects a number, got {raw:?}"))?;
            if !(x.is_finite() && x > 0.0) {
                return Err("--embedding-lr-scale must be finite and positive".into());
            }
            embedding_lr_scale = Some(x);
            i += 2;
            continue;
        }
        if args[i] == "--output-init" {
            match args.get(i + 1).map(String::as_str) {
                Some("zero") => output_init_zero = true,
                other => return Err(format!("--output-init expects zero, got {other:?}")),
            }
            i += 2;
            continue;
        }
        if args[i] == "--diagnostics" {
            diagnostics = true;
            i += 1;
            continue;
        }
        if args[i].starts_with("--") {
            return Err(format!("unknown training option {}", args[i]));
        }
        positional.push(args[i].as_str());
        i += 1;
    }

    if positional.len() > 5 {
        return Err("too many positional training arguments".into());
    }

    let mut run = match config_path {
        Some(path) => RunConfig::load(path)?,
        None => RunConfig::default(),
    };
    run.validate()
        .map_err(|e| format!("configuración inválida: {e}"))?;

    let steps = positional
        .first()
        .and_then(|s| s.parse().ok())
        .unwrap_or(80);
    let ckpt = positional
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("auralis.bin"));
    if let Some(seed) = positional.get(2).and_then(|s| s.parse().ok()) {
        run.seed = seed;
    }
    if let Some(batch) = positional.get(3).and_then(|s| s.parse().ok()) {
        run.batch_size = batch;
    }
    if let Some(accum) = positional.get(4).and_then(|s| s.parse().ok()) {
        run.gradient_accumulation_steps = accum;
    }
    run.validate()
        .map_err(|e| format!("configuración inválida: {e}"))?;
    let architecture = match model_config_path {
        Some(path) => Some(ArchitectureConfig::load(path)?),
        None => None,
    };
    let scheduler = match scheduler_config_path {
        Some(path) => Some(SchedulerConfig::load(path)?),
        None => None,
    };
    Ok((
        steps,
        ckpt,
        run,
        TrainCliOptions {
            diagnostics,
            architecture,
            scheduler,
            corpus: corpus_path.map(PathBuf::from),
            dataset: dataset_path.map(PathBuf::from),
            holdout: HoldoutOptions { eval_windows, skip_test, embedding_lr_scale, output_init_zero },
        },
    ))
}

/// `auralis dp-smoke`: el mismo entrenamiento en single-device y en N ranks
/// data parallel simulados (#69 sobre los collectives mock de #103).
fn run_dp_smoke(args: &[String]) -> Result<(), String> {
    use auralis::collectives::run_mock;
    use auralis::data_parallel::{params_fingerprint, train_step_data_parallel};
    use auralis::sharding::{shard_adam, train_step_sharded, ShardLayout};
    use std::time::Duration;

    let mut positional = Vec::new();
    let mut corpus: Option<PathBuf> = None;
    let mut architecture: Option<ArchitectureConfig> = None;
    let mut shard = false;
    let mut save_dir: Option<PathBuf> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--corpus" => {
                corpus = Some(PathBuf::from(args.get(i + 1).ok_or("--corpus requires a path")?));
                i += 2;
            }
            "--model-config" => {
                let path = args.get(i + 1).ok_or("--model-config requires a path")?;
                architecture = Some(ArchitectureConfig::load(Path::new(path))?);
                i += 2;
            }
            "--shard" => {
                shard = true;
                i += 1;
            }
            "--save" => {
                save_dir = Some(PathBuf::from(args.get(i + 1).ok_or("--save requires a directory")?));
                i += 2;
            }
            other if other.starts_with("--") => return Err(format!("dp-smoke: unknown flag {other}")),
            other => {
                positional.push(other.parse::<usize>().map_err(|_| format!("dp-smoke: expected a number, got {other:?}"))?);
                i += 1;
            }
        }
    }
    let steps = *positional.first().unwrap_or(&20);
    let world = *positional.get(1).unwrap_or(&2);
    let batch = *positional.get(2).unwrap_or(&4);
    let accum = *positional.get(3).unwrap_or(&world);
    if positional.len() > 4 {
        return Err("dp-smoke takes at most [steps] [world] [batch] [accum]".into());
    }
    if steps == 0 {
        return Err("dp-smoke: steps must be positive".into());
    }
    if save_dir.is_some() && !shard {
        return Err("dp-smoke: --save requires --shard".into());
    }

    let run = RunConfig { batch_size: batch, gradient_accumulation_steps: accum, ..RunConfig::default() };
    run.validate()?;
    let text = match corpus.as_deref() {
        Some(path) => load_corpus_file(path)?,
        None => load_corpus(),
    };
    let raw_split = split_text(&text, run.split_config()).map_err(|e| e.to_string())?;
    let (gpt0, tok) = new_model(&raw_split.train, &run, architecture.unwrap_or_default(), false)?;
    let split = encode_split(&tok, &raw_split);
    let cfg = run.train_config();
    let n = gpt0.collect_params().len();
    println!(
        "dp_smoke | world={world} steps={steps} batch={batch} accum={accum} effective_batch={} params={n} train_tokens={} transport=mock optimizer_state={}",
        batch * accum,
        split.train.len(),
        if shard { "sharded" } else { "replicated" }
    );
    let layout = ShardLayout::new(n, world).map_err(|e| e.to_string())?;

    let start = Instant::now();
    let mut single = gpt0.clone();
    let mut adam = Adam::new(n, run.learning_rate);
    let mut grads = vec![0.0f32; n];
    let mut ws = TrainWorkspace::with_threads(&single, 1);
    let mut single_loss = 0.0f32;
    for step in 0..steps as u64 {
        single_loss = train_step_reuse(&mut single, &mut adam, &split.train, cfg, step, &mut grads, &mut ws)?.loss;
    }
    let single_s = start.elapsed().as_secs_f64();
    let want = single.collect_params();

    let start = Instant::now();
    let ranks = run_mock(world, Duration::from_secs(120), &[], |comm| {
        let mut gpt = gpt0.clone();
        let mut grads = vec![0.0f32; n];
        let mut ws = TrainWorkspace::with_threads(&gpt, 1);
        let (mut compute, mut comm_ns, mut bytes, mut loss) = (0u64, 0u64, 0u64, 0.0f32);
        let state_bytes;
        if shard {
            let mut adam = shard_adam(layout, comm.rank(), run.learning_rate);
            state_bytes = adam.state_vector_bytes();
            for step in 0..steps as u64 {
                let s = train_step_sharded(comm, layout, &mut gpt, &mut adam, &split.train, cfg, step, &mut grads, &mut ws)
                    .map_err(|e| e.to_string())?;
                compute += s.compute_nanos;
                comm_ns += s.comm_nanos;
                bytes += s.comm_bytes;
                loss = s.metrics.loss;
            }
            if let Some(dir) = save_dir.as_deref() {
                let meta = auralis::dist_checkpoint::CheckpointMeta {
                    architecture: architecture.unwrap_or_default().line(),
                    dataset_fingerprint: format!("{:016x}", fingerprint_bytes(text.as_bytes())),
                    commit: "-".into(),
                    train_config_fingerprint: format!(
                        "seed={} batch={} accum={} clip={}",
                        cfg.seed, cfg.batch_size, cfg.gradient_accumulation_steps, cfg.grad_clip_norm
                    ),
                };
                auralis::dist_checkpoint::save(comm, dir, layout, &gpt, &tok, &adam, steps as u64, &meta)
                    .map_err(|e| e.to_string())?;
            }
        } else {
            let mut adam = Adam::new(n, run.learning_rate);
            state_bytes = adam.state_vector_bytes();
            for step in 0..steps as u64 {
                let s = train_step_data_parallel(comm, &mut gpt, &mut adam, &split.train, cfg, step, &mut grads, &mut ws)
                    .map_err(|e| e.to_string())?;
                compute += s.compute_nanos;
                comm_ns += s.comm_nanos;
                bytes += s.comm_bytes;
                loss = s.metrics.loss;
            }
        }
        Ok::<_, String>((gpt.collect_params(), compute, comm_ns, bytes, loss, state_bytes))
    })
    .map_err(|e| e.to_string())?;
    let dp_s = start.elapsed().as_secs_f64();
    let ranks: Vec<_> = ranks.into_iter().collect::<Result<_, _>>()?;

    let reference = &ranks[0].0;
    let replicas_identical = ranks.iter().all(|r| params_fingerprint(&r.0) == params_fingerprint(reference));
    let bitwise = reference.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
    let (mut max_abs, mut max_rel, mut within) = (0.0f32, 0.0f32, true);
    for (g, w) in reference.iter().zip(&want) {
        let err = (g - w).abs();
        max_abs = max_abs.max(err);
        max_rel = max_rel.max(err / w.abs().max(1e-6));
        within &= err <= 1e-4 * w.abs() + 1e-6;
    }
    for (rank, (_, compute, comm_ns, bytes, _, state_bytes)) in ranks.iter().enumerate() {
        let total = (*compute + *comm_ns).max(1) as f64;
        println!(
            "dp_rank | rank={rank} compute_ms={:.1} comm_ms={:.1} comm_share={:.3} bytes_per_step={} optimizer_state_bytes={state_bytes} unsharded_state_bytes={}",
            *compute as f64 / 1e6,
            *comm_ns as f64 / 1e6,
            *comm_ns as f64 / total,
            bytes / steps as u64,
            8 * n
        );
    }
    let speedup = single_s / dp_s;
    println!(
        "dp_smoke_result | bitwise={bitwise} within_tolerance={within} max_abs_diff={max_abs:.3e} max_rel_diff={max_rel:.3e} replicas_identical={replicas_identical} single_loss={single_loss:.6} dp_loss={:.6} single_s={single_s:.3} dp_s={dp_s:.3} speedup={speedup:.2} scaling_efficiency={:.2}",
        ranks[0].4,
        speedup / world as f64
    );
    if !replicas_identical || !within {
        return Err("dp-smoke: data parallel diverged from single-device".into());
    }
    if accum == world && !bitwise {
        return Err("dp-smoke: one microbatch per rank must be bitwise identical".into());
    }
    Ok(())
}

/// `auralis dist-ckpt inspect DIR` / `auralis dist-ckpt consolidate DIR OUT`.
fn run_dist_ckpt(args: &[String]) -> Result<(), String> {
    use auralis::dist_checkpoint::{consolidate, verify};
    match (args.get(2).map(String::as_str), args.get(3), args.get(4)) {
        (Some("inspect"), Some(dir), None) => {
            let v = verify(Path::new(dir)).map_err(|e| e.to_string())?;
            let m = &v.manifest;
            println!(
                "dist_ckpt | state=complete verified=true world={} total_params={} chunk={} next_step={} adam_step={} tokenizer={} params_fingerprint={:016x}",
                m.world, m.total_params, m.chunk, m.next_step, v.shards[0].state.global_step, m.tokenizer, m.params_fingerprint
            );
            println!(
                "dist_ckpt_meta | architecture={} dataset={} commit={} train_config={}",
                m.meta.architecture, m.meta.dataset_fingerprint, m.meta.commit, m.meta.train_config_fingerprint
            );
            for s in &m.shards {
                println!("dist_ckpt_shard | rank={} file={} range={}..{} checksum={:016x}", s.rank, s.file, s.start, s.end, s.checksum);
            }
            Ok(())
        }
        (Some("consolidate"), Some(dir), Some(out)) => {
            let (gpt, tok, adam, m) = consolidate(Path::new(dir)).map_err(|e| e.to_string())?;
            if Path::new(out).exists() {
                return Err(format!("{out} already exists; not overwriting"));
            }
            checkpoint::save_full(out, &gpt, &tok, Some(&adam)).map_err(|e| e.to_string())?;
            println!("dist_ckpt_consolidated | from_world={} next_step={} out={out} format=AURLIS03", m.world, m.next_step);
            Ok(())
        }
        _ => Err("usage: auralis dist-ckpt inspect DIR | auralis dist-ckpt consolidate DIR OUT".into()),
    }
}

/// `auralis dataset build ...` / `auralis dataset verify MANIFEST`.
fn run_dataset(args: &[String]) -> Result<(), String> {
    use auralis::dataset::{open, DatasetManifest, Preprocess, Transform};
    match args.get(2).map(String::as_str) {
        Some("verify") => {
            let path = args.get(3).ok_or("usage: auralis dataset verify MANIFEST")?;
            if args.len() > 4 {
                return Err("usage: auralis dataset verify MANIFEST".into());
            }
            let v = open(Path::new(path)).map_err(|e| e.to_string())?;
            let m = &v.manifest;
            println!(
                "dataset | verified=true id={} metadata={:016x} entries={} chars={} split={}/{} bpe_merges={}",
                m.id(),
                m.metadata_fingerprint(),
                m.entries.len(),
                m.content_chars,
                m.split.train,
                m.split.validation,
                m.preprocess.bpe_merges
            );
            println!(
                "dataset_split | train_chars={} validation_chars={} test_chars={}",
                v.split.train.chars().count(),
                v.split.validation.chars().count(),
                v.split.test.chars().count()
            );
            Ok(())
        }
        Some("build") => {
            let usage = "usage: auralis dataset build NAME OUT --source TEXT --license TEXT [--transform NAME:DETAIL]... [--split TRAIN,VAL] [--bpe-merges N] [--bpe-fit-chars N] [--tokenizer bpe|bytebpe] FILE...";
            let name = args.get(3).ok_or(usage)?;
            let out = PathBuf::from(args.get(4).ok_or(usage)?);
            let (mut source, mut license) = (None, None);
            let mut transforms = Vec::new();
            let mut split = auralis::experiment::SplitConfig::default();
            let mut merges = RunConfig::default().bpe_merges;
            let mut fit_chars = None;
            let mut byte_level = false;
            let mut files: Vec<String> = Vec::new();
            let mut i = 5;
            while i < args.len() {
                let value = || args.get(i + 1).ok_or_else(|| format!("{} requires a value", args[i]));
                match args[i].as_str() {
                    "--source" => source = Some(value()?.clone()),
                    "--license" => license = Some(value()?.clone()),
                    "--transform" => {
                        let (n, d) = value()?.split_once(':').ok_or("--transform expects NAME:DETAIL")?;
                        transforms.push(Transform { name: n.to_string(), detail: d.to_string() });
                    }
                    "--split" => {
                        let (t, v) = value()?.split_once(',').ok_or("--split expects TRAIN,VAL")?;
                        split = auralis::experiment::SplitConfig {
                            train: t.parse().map_err(|_| "invalid --split train")?,
                            validation: v.parse().map_err(|_| "invalid --split validation")?,
                        };
                    }
                    "--bpe-merges" => merges = value()?.parse().map_err(|_| "invalid --bpe-merges")?,
                    "--tokenizer" => {
                        byte_level = match value()?.as_str() {
                            "bpe" => false,
                            "bytebpe" => true,
                            other => return Err(format!("--tokenizer: bpe o bytebpe, no {other}")),
                        }
                    }
                    "--bpe-fit-chars" => {
                        let n: usize = value()?.parse().map_err(|_| "invalid --bpe-fit-chars")?;
                        fit_chars = Some(n).filter(|&n| n > 0);
                        if fit_chars.is_none() {
                            return Err("--bpe-fit-chars must be positive".into());
                        }
                    }
                    other if other.starts_with("--") => return Err(format!("unknown flag {other}")),
                    other => {
                        files.push(other.to_string());
                        i += 1;
                        continue;
                    }
                }
                i += 2;
            }
            if out.exists() {
                return Err(format!("{} already exists; not overwriting", out.display()));
            }
            let root = out.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
            let paths: Vec<&str> = files.iter().map(String::as_str).collect();
            let m = DatasetManifest::build(
                name,
                &source.ok_or("--source is required")?,
                &license.ok_or("--license is required")?,
                root,
                &paths,
                transforms,
                split,
                Preprocess { bpe_merges: merges, byte_level, fit_chars },
            )
            .map_err(|e| e.to_string())?;
            fs::write(&out, m.encode()).map_err(|e| e.to_string())?;
            println!("dataset | built id={} out={} entries={}", m.id(), out.display(), m.entries.len());
            Ok(())
        }
        _ => Err("usage: auralis dataset build ... | auralis dataset verify MANIFEST".into()),
    }
}

fn usage() {
    eprintln!(
        "Auralis\n  auralis train [steps] [checkpoint] [seed] [batch] [accum] [--config FILE] [--model-config FILE] [--scheduler-config FILE] [--corpus FILE] [--dataset FILE] [--eval-windows N] [--skip-test] [--diagnostics]\n  auralis train-fresh [steps] [checkpoint] [seed] [batch] [accum] [--config FILE] [--model-config FILE] [--scheduler-config FILE] [--corpus FILE] [--dataset FILE] [--eval-windows N] [--skip-test] [--diagnostics]\n  auralis config [FILE]\n  auralis inspect [checkpoint] [--json]\n  auralis release-check [ROOT] [--json] [--manifest FILE] [--blockers FILE] [--c1 FILE] [--benches FILE] [--ci FILE] [--compat FILE] [--tag FILE] [--snapshot-dir DIR]\n  auralis release-manifest [ROOT] [--out FILE] [--verify FILE] [--checkpoint PATH] [--model PATH] [--features LIST]\n  auralis sec-audit [SRC_ROOT]\n  auralis bench list [--json|--csv]\n  auralis bench describe ID [--json|--csv]\n  auralis bench run ID [--warmup N] [--iterations N] [--repeats N] [--json|--csv]\n  auralis numeric [VALUES|--fixture NAME]\n  auralis numeric forward CHECKPOINT --tokens 1,2,3\n  auralis eval [checkpoint]\n  auralis eval-es CKPT [--items FILE] [--limit N]\n  auralis eval-es --write FILE\n  auralis ngram-baseline CKPT --dataset FILE [--order N] [--fit-tokens N] [--tokens-cache FILE]\n  auralis sample CKPT [--seed N] [--tokens N] [--temperature T]... [--prompt TEXT]...\n  auralis chat [checkpoint]\n  auralis sft CKPT DATA.jsonl[,MÁS.jsonl] --out OUT [--steps N] [--batch B] [--lr X] [--seed N] [--eval-fraction F] [--eval-every N] [--eval-max N] [--save-every N] [--device cpu|gpu] [--pack on|off]\n  auralis sft-eval CKPT [--eval data/c3a-eval-v1.jsonl] [--tokens N] [--out FILE.tsv]\n  auralis dp-smoke [steps] [world] [batch] [accum] [--corpus FILE] [--model-config FILE] [--shard] [--save DIR]\n  auralis dataset build NAME OUT --source TEXT --license TEXT [--transform NAME:DETAIL]... [--split TRAIN,VAL] [--bpe-merges N] FILE...\n  auralis dataset verify MANIFEST\n  auralis dist-ckpt inspect DIR\n  auralis dist-ckpt consolidate DIR OUT\n  auralis check\n  auralis bpe\n  auralis bytebpe fit OUT --merges N [--fit-chars N] FILE...\n  auralis bytebpe stats TOK FILE...\n  auralis bytebpe encode TOK TEXTO\n  auralis net keygen FILE | pubkey FILE   (con --features net)\n  auralis dp-net coordinator --listen ADDR --key FILE --authorized FILE [--save CKPT] [--check] [steps] [world] [batch] [--corpus FILE] [--model-config FILE]\n  auralis dp-net join --connect ADDR --rank R --key FILE --coordinator PUBKEY [steps] [world] [batch] [--corpus FILE] [--model-config FILE]\n  auralis diloco coordinator --listen ADDR --key FILE --authorized FILE --world N [--steps N] [--inner H] [--outer-lr X] [--outer-momentum X] [--batch B] [--lr X] [--seed N] [--device cpu|gpu] [--dataset FILE|--corpus FILE] [--model-config FILE] [--save CKPT]\n  auralis diloco join --connect ADDR --rank R --key FILE --coordinator PUBKEY --world N [same options]"
    );
}

/// `auralis net keygen FILE`: a new node key (secret, keep it on the node);
/// prints the public key for the coordinator's authorized list.
#[cfg(feature = "net")]
fn run_net(args: &[String]) -> Result<(), String> {
    use auralis::net::NodeKey;
    match (args.first().map(String::as_str), args.get(1)) {
        (Some("keygen"), Some(path)) => {
            if Path::new(path).exists() {
                return Err(format!("{path} ya existe; no se sobrescribe una clave"));
            }
            let key = NodeKey::generate().map_err(|e| e.to_string())?;
            fs::write(path, key.to_text()).map_err(|e| format!("{path}: {e}"))?;
            println!("net | clave escrita en {path}");
            println!("net | pública {}", key.public_hex());
            Ok(())
        }
        (Some("pubkey"), Some(path)) => {
            let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            println!("{}", NodeKey::from_text(&text).map_err(|e| e.to_string())?.public_hex());
            Ok(())
        }
        _ => Err("uso: auralis net keygen FICHERO | pubkey FICHERO".into()),
    }
}

#[cfg(not(feature = "net"))]
fn run_net(_args: &[String]) -> Result<(), String> {
    Err("esta compilación no trae la red: cargo build --release --features net".into())
}

/// `auralis dp-net`: data-parallel training across machines over the TCP
/// transport (D1, docs/net.md). The coordinator (rank 0) listens; every other
/// rank joins with its key. All ranks must use the same corpus, model config
/// and training arguments: the handshake compares their fingerprint.
///
/// ```text
/// auralis dp-net coordinator --listen ADDR --key FILE --authorized FILE [--save CKPT] [--check] ARGS
/// auralis dp-net join --connect ADDR --rank R --key FILE --coordinator PUBKEY ARGS
/// ARGS: [steps] [world] [batch] [--corpus FILE] [--model-config FILE]
/// ```
///
/// `--authorized`: one line per rank, `RANK PUBKEY` (the coordinator's own
/// key as rank 0). With one microbatch per rank the result is bit for bit
/// that of one machine; `--check` trains that reference too and compares.
#[cfg(feature = "net")]
fn run_dp_net(args: &[String]) -> Result<(), String> {
    use auralis::collectives::Communicator;
    use auralis::data_parallel::{params_fingerprint, train_step_data_parallel};
    use auralis::net::{NetConfig, NodeKey};
    use std::time::Duration;

    let role = args.first().map(String::as_str).ok_or("dp-net: coordinator o join")?;
    let (mut listen, mut connect, mut key_path, mut authorized_path, mut coordinator_pub) = (None, None, None, None, None);
    let (mut rank, mut save, mut check, mut corpus, mut architecture) = (None, None, false, None, None);
    let mut positional = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().ok_or_else(|| format!("{} requiere un valor", args[i]));
        match args[i].as_str() {
            "--listen" => listen = Some(value()?),
            "--connect" => connect = Some(value()?),
            "--key" => key_path = Some(value()?),
            "--authorized" => authorized_path = Some(value()?),
            "--coordinator" => coordinator_pub = Some(value()?),
            "--rank" => rank = Some(value()?.parse::<usize>().map_err(|_| "--rank N")?),
            "--save" => save = Some(PathBuf::from(value()?)),
            "--corpus" => corpus = Some(PathBuf::from(value()?)),
            "--model-config" => architecture = Some(ArchitectureConfig::load(Path::new(&value()?))?),
            "--check" => {
                check = true;
                i += 1;
                continue;
            }
            other if other.starts_with("--") => return Err(format!("dp-net: opción desconocida {other}")),
            other => {
                positional.push(other.parse::<usize>().map_err(|_| format!("dp-net: se esperaba un número, no {other:?}"))?);
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    let steps = *positional.first().unwrap_or(&20) as u64;
    let world = *positional.get(1).unwrap_or(&2);
    let batch = *positional.get(2).unwrap_or(&4);
    let key_path = key_path.ok_or("falta --key")?;
    let key = NodeKey::from_text(&fs::read_to_string(&key_path).map_err(|e| format!("{key_path}: {e}"))?).map_err(|e| e.to_string())?;

    // One microbatch per rank: the bitwise-exact partition.
    let run = RunConfig { batch_size: batch, gradient_accumulation_steps: world, ..RunConfig::default() };
    run.validate()?;
    let text = match corpus.as_deref() {
        Some(path) => load_corpus_file(path)?,
        None => load_corpus(),
    };
    let architecture = architecture.unwrap_or_default();
    let raw_split = split_text(&text, run.split_config()).map_err(|e| e.to_string())?;
    let (gpt0, tok) = new_model(&raw_split.train, &run, architecture, false)?;
    let split = encode_split(&tok, &raw_split);
    let cfg = run.train_config();
    let n = gpt0.collect_params().len();
    let fingerprint = format!(
        "{:016x}",
        fingerprint_bytes(
            format!(
                "{}\n{}\nsteps={steps} world={world} batch={batch} seed={} lr={} clip={}\ncorpus={:016x}\n",
                auralis::manifest::build_revision(),
                architecture.line(),
                run.seed,
                run.learning_rate,
                run.grad_clip_norm,
                fingerprint_bytes(text.as_bytes())
            )
            .as_bytes()
        )
    );
    let net = NetConfig { world, fingerprint: fingerprint.clone(), timeout: Duration::from_secs(600) };
    println!("dp_net | role={role} world={world} steps={steps} batch={batch} params={n} train_tokens={} fingerprint={fingerprint} key={}", split.train.len(), key.public_hex());

    let transport = net_transport(
        "dp_net",
        role,
        NetEndpoint { listen, connect, authorized: authorized_path, coordinator: coordinator_pub, rank },
        &key,
        &net,
    )?;
    let mut comm = Communicator::new(transport, Duration::from_secs(600)).map_err(|e| e.to_string())?;
    let rank = comm.rank();
    let mut gpt = gpt0.clone();
    let mut adam = Adam::new(n, run.learning_rate);
    let mut grads = vec![0.0f32; n];
    let mut ws = TrainWorkspace::with_threads(&gpt, auralis::threads::effective_threads(None));
    let (mut compute, mut comm_ns, mut bytes) = (0u64, 0u64, 0u64);
    let start = Instant::now();
    for step in 0..steps {
        let s = train_step_data_parallel(&mut comm, &mut gpt, &mut adam, &split.train, cfg, step, &mut grads, &mut ws)
            .map_err(|e| e.to_string())?;
        compute += s.compute_nanos;
        comm_ns += s.comm_nanos;
        bytes += s.comm_bytes;
        if step % 10 == 0 || step + 1 == steps {
            println!("dp_net | rank={rank} step={step} loss={:.4}", s.metrics.loss);
        }
    }
    let params = gpt.collect_params();
    println!(
        "dp_net | rank={rank} done params_fingerprint={:016x} seconds={:.1} compute_ms={:.0} comm_ms={:.0} bytes_per_step={}",
        params_fingerprint(&params),
        start.elapsed().as_secs_f64(),
        compute as f64 / 1e6,
        comm_ns as f64 / 1e6,
        bytes / steps.max(1)
    );
    if rank == 0 {
        if let Some(path) = save.as_deref() {
            checkpoint::save(path, &gpt, &tok).map_err(|e| format!("{}: {e}", path.display()))?;
            println!("dp_net | checkpoint {}", path.display());
        }
        if check {
            let mut single = gpt0.clone();
            let mut adam = Adam::new(n, run.learning_rate);
            let mut grads = vec![0.0f32; n];
            let mut ws = TrainWorkspace::with_threads(&single, auralis::threads::effective_threads(None));
            for step in 0..steps {
                train_step_reuse(&mut single, &mut adam, &split.train, cfg, step, &mut grads, &mut ws)?;
            }
            let bitwise = single.collect_params().iter().zip(&params).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("dp_net_result | bitwise={bitwise} single_fingerprint={:016x}", params_fingerprint(&single.collect_params()));
            if !bitwise {
                return Err("dp-net: el resultado no es el de una sola máquina".into());
            }
        }
    }
    Ok(())
}

/// Where a node connects: the coordinator listens and authorizes, the others
/// join with their rank and the coordinator's public key.
#[cfg(feature = "net")]
struct NetEndpoint {
    listen: Option<String>,
    connect: Option<String>,
    authorized: Option<String>,
    coordinator: Option<String>,
    rank: Option<usize>,
}

/// Opens the encrypted star of `auralis dp-net` and `auralis diloco`.
#[cfg(feature = "net")]
fn net_transport(
    tag: &str,
    role: &str,
    end: NetEndpoint,
    key: &auralis::net::NodeKey,
    net: &auralis::net::NetConfig,
) -> Result<auralis::net::TcpTransport, String> {
    use auralis::net::{parse_public, TcpTransport};
    let world = net.world;
    match role {
        "coordinator" => {
            let listen = end.listen.ok_or("falta --listen ADDR (por ejemplo 0.0.0.0:7070)")?;
            let path = end.authorized.ok_or("falta --authorized FICHERO")?;
            let mut authorized = vec![None; world];
            for (ln, line) in fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?.lines().enumerate() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let (r, k) = line.split_once(char::is_whitespace).ok_or(format!("{path}:{}: RANK CLAVE", ln + 1))?;
                let r: usize = r.parse().map_err(|_| format!("{path}:{}: rank no numérico", ln + 1))?;
                let slot = authorized.get_mut(r).ok_or(format!("{path}:{}: rank {r} fuera del mundo", ln + 1))?;
                *slot = Some(parse_public(k.trim()).map_err(|e| format!("{path}:{}: {e}", ln + 1))?);
            }
            authorized[0] = Some(key.public());
            let authorized: Vec<[u8; 32]> = authorized
                .into_iter()
                .enumerate()
                .map(|(r, k)| k.ok_or(format!("{path}: falta la clave del rank {r}")))
                .collect::<Result<_, _>>()?;
            let listener = std::net::TcpListener::bind(&listen).map_err(|e| format!("{listen}: {e}"))?;
            println!("{tag} | escuchando en {listen}, esperando {} nodos", world - 1);
            TcpTransport::coordinator(&listener, key, &authorized, net).map_err(|e| e.to_string())
        }
        "join" => {
            let addr = end.connect.ok_or("falta --connect HOST:PUERTO")?;
            let rank = end.rank.ok_or("falta --rank R")?;
            let coord = parse_public(&end.coordinator.ok_or("falta --coordinator CLAVE")?).map_err(|e| e.to_string())?;
            TcpTransport::participant(addr.as_str(), rank, key, &coord, net).map_err(|e| e.to_string())
        }
        other => Err(format!("{tag}: coordinator o join, no {other}")),
    }
}

/// `auralis diloco`: DiLoCo training across machines (docs/diloco.md). Each
/// rank takes `--inner` steps on its own windows, then the ranks average how
/// far they moved and take one outer Nesterov step: one exchange of the
/// parameters every `--inner` steps instead of a gradient every step.
///
/// auralis diloco coordinator --listen ADDR --key FILE --authorized FILE --world N [OPTIONS]
/// auralis diloco join --connect ADDR --rank R --key FILE --coordinator PUBKEY --world N [OPTIONS]
#[cfg(feature = "net")]
fn run_diloco(args: &[String]) -> Result<(), String> {
    use auralis::collectives::Communicator;
    use auralis::data_parallel::params_fingerprint;
    use auralis::diloco::{DilocoConfig, Inner};
    use auralis::net::{NetConfig, NodeKey};
    use std::time::Duration;

    let role = args.first().map(String::as_str).ok_or("diloco: coordinator o join")?;
    let mut end = NetEndpoint { listen: None, connect: None, authorized: None, coordinator: None, rank: None };
    let (mut key_path, mut save, mut corpus, mut dataset, mut architecture) = (None, None, None, None, None);
    let mut dcfg = DilocoConfig::default();
    let mut run = RunConfig::default();
    let (mut world, mut steps, mut device) = (None, 1000u64, std::env::var("AURALIS_DEVICE").unwrap_or_default());
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        let v = args.get(i + 1).cloned().ok_or_else(|| format!("{flag} requiere un valor"))?;
        let num = |what: &str| format!("{flag}: {what}, no {v:?}");
        match flag {
            "--listen" => end.listen = Some(v),
            "--connect" => end.connect = Some(v),
            "--authorized" => end.authorized = Some(v),
            "--coordinator" => end.coordinator = Some(v),
            "--rank" => end.rank = Some(v.parse().map_err(|_| num("número"))?),
            "--key" => key_path = Some(v),
            "--world" => world = Some(v.parse::<usize>().map_err(|_| num("número"))?),
            "--steps" => steps = v.parse().map_err(|_| num("número"))?,
            "--inner" => dcfg.inner_steps = v.parse().map_err(|_| num("número"))?,
            "--outer-lr" => dcfg.outer_lr = v.parse().map_err(|_| num("número"))?,
            "--outer-momentum" => dcfg.outer_momentum = v.parse().map_err(|_| num("número"))?,
            "--batch" => run.batch_size = v.parse().map_err(|_| num("número"))?,
            "--lr" => run.learning_rate = v.parse().map_err(|_| num("número"))?,
            "--seed" => run.seed = v.parse().map_err(|_| num("número"))?,
            "--device" => device = v,
            "--save" => save = Some(PathBuf::from(v)),
            "--corpus" => corpus = Some(PathBuf::from(v)),
            "--dataset" => dataset = Some(PathBuf::from(v)),
            "--model-config" => architecture = Some(ArchitectureConfig::load(Path::new(&v))?),
            other => return Err(format!("diloco: opción desconocida {other}")),
        }
        i += 2;
    }
    let world = world.ok_or("falta --world N (número total de máquinas)")?;
    dcfg.validate()?;
    run.gradient_accumulation_steps = 1;
    let key_path = key_path.ok_or("falta --key")?;
    let key = NodeKey::from_text(&fs::read_to_string(&key_path).map_err(|e| format!("{key_path}: {e}"))?).map_err(|e| e.to_string())?;

    // Same data and the same model on every rank: the tokenizer fit and the
    // initialization are deterministic, and the driver checks the result.
    let (raw, preprocess) = match (dataset.as_deref(), corpus.as_deref()) {
        (Some(_), Some(_)) => return Err("--dataset y --corpus son excluyentes".into()),
        (Some(path), None) => {
            let v = auralis::dataset::open_streamed(path).map_err(|e| format!("--dataset {}: {e}", path.display()))?;
            run.train_fraction = v.manifest.split.train;
            run.validation_fraction = v.manifest.split.validation;
            run.bpe_merges = v.manifest.preprocess.bpe_merges;
            let p = v.manifest.preprocess;
            (TrainText::Streamed(Box::new(v)), Some(p))
        }
        (None, path) => {
            let text = match path {
                Some(p) => load_corpus_file(p)?,
                None => load_corpus(),
            };
            (TrainText::Inline(split_text(&text, run.split_config()).map_err(|e| e.to_string())?), None)
        }
    };
    run.validate()?;
    let architecture = architecture.unwrap_or_default();
    let fit = raw.fit_text(preprocess)?;
    let (mut gpt, tok) = new_model(&fit, &run, architecture, preprocess.is_some_and(|p| p.byte_level))?;
    drop(fit);
    let cache = save.clone().unwrap_or_else(|| PathBuf::from("diloco.bin"));
    let split = encode_split_cached(&tok, &raw, &cache)?;
    let data_fingerprint = raw.fingerprint();
    drop(raw);
    let n = gpt.collect_params().len();
    let fingerprint = format!(
        "{:016x}",
        fingerprint_bytes(
            format!(
                "diloco\n{}\n{}\nworld={world} steps={steps} batch={} seed={} lr={} clip={} diloco={:016x}\ndata={data_fingerprint:016x} vocab={}\n",
                auralis::manifest::build_revision(),
                architecture.line(),
                run.batch_size,
                run.seed,
                run.learning_rate,
                run.grad_clip_norm,
                dcfg.fingerprint(),
                tok.vocab_size(),
            )
            .as_bytes()
        )
    );
    let net = NetConfig { world, fingerprint: fingerprint.clone(), timeout: Duration::from_secs(3600) };
    println!(
        "diloco | role={role} world={world} steps={steps} inner={} outer_lr={} outer_momentum={} batch={} lr={} params={n} train_tokens={} fingerprint={fingerprint} key={}",
        dcfg.inner_steps,
        dcfg.outer_lr,
        dcfg.outer_momentum,
        run.batch_size,
        run.learning_rate,
        split.train.len(),
        key.public_hex()
    );

    let mut ws = TrainWorkspace::new(&gpt);
    let inner = match device.as_str() {
        "" | "cpu" => Inner::Host,
        "gpu" => {
            #[cfg(feature = "gpu")]
            {
                let info = ws.use_gpu(&gpt)?;
                println!("device | gpu name={:?} backend={} resident=on", info.name, info.backend);
                Inner::Resident
            }
            #[cfg(not(feature = "gpu"))]
            return Err("--device gpu: este binario se compiló sin --features gpu".into());
        }
        other => return Err(format!("--device {other:?}: usa cpu o gpu")),
    };

    let transport = net_transport("diloco", role, end, &key, &net)?;
    // A round can take minutes of compute: the receive timeout covers it.
    let mut comm = Communicator::new(transport, Duration::from_secs(3600)).map_err(|e| e.to_string())?;
    let rank = comm.rank();
    let mut adam = Adam::new(n, run.learning_rate);
    let start = Instant::now();
    let mut save_error = None;
    let outer = auralis::diloco::train(
        &mut comm,
        &mut gpt,
        &mut adam,
        &mut ws,
        &split.train,
        run.train_config(),
        &dcfg,
        steps,
        inner,
        |r| {
            let tokens = r.inner_steps as f64 * (run.batch_size * architecture.block) as f64;
            println!(
                "diloco | rank={rank} round={} steps={}/{steps} loss={:.4} delta_norm={:.4} tok_s={:.0} comm_ms={:.0} comm_mb={:.1} params={:016x}",
                r.stats.round,
                r.steps_done,
                r.mean_loss,
                r.stats.delta_norm,
                tokens / (r.compute_nanos as f64 / 1e9).max(1e-9),
                r.stats.comm_nanos as f64 / 1e6,
                r.stats.comm_bytes as f64 / 1e6,
                r.stats.params_fingerprint,
            );
        },
    )?;
    // The global parameters are in gpt (identical on every rank).
    if rank == 0 {
        if let Some(path) = save.as_deref() {
            if let Err(e) = checkpoint::save(path, &gpt, &tok) {
                save_error = Some(format!("{}: {e}", path.display()));
            } else {
                println!("diloco | checkpoint {}", path.display());
            }
        }
    }
    println!(
        "diloco | rank={rank} done rounds={} params_fingerprint={:016x} seconds={:.1}",
        outer.rounds,
        params_fingerprint(&outer.global),
        start.elapsed().as_secs_f64()
    );
    save_error.map_or(Ok(()), Err)
}

#[cfg(not(feature = "net"))]
fn run_diloco(_args: &[String]) -> Result<(), String> {
    Err("esta compilación no trae la red: cargo build --release --features net".into())
}

#[cfg(not(feature = "net"))]
fn run_dp_net(_args: &[String]) -> Result<(), String> {
    Err("esta compilación no trae la red: cargo build --release --features net".into())
}

/// `auralis sft-eval CKPT [--eval FILE] [--tokens N] [--out FILE.tsv]`: the
/// C3a bar (docs/sft.md). Greedy replies to the fixed instructions of
/// `data/c3a-eval-v1.jsonl`, each scored by its checks; prints the score per
/// category and in total, and with `--out` every reply.
fn run_sft_eval(args: &[String]) -> Result<(), String> {
    use auralis::sft_eval;
    let ckpt = args.first().ok_or("sft-eval: falta CKPT")?;
    let (mut eval_path, mut tokens, mut out) = ("data/c3a-eval-v1.jsonl".to_string(), 160usize, None::<PathBuf>);
    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        let v = args.get(i + 1).ok_or_else(|| format!("{flag} requiere un valor"))?;
        match flag {
            "--eval" => eval_path = v.clone(),
            "--tokens" => tokens = v.parse().map_err(|_| format!("--tokens: número, no {v:?}"))?,
            "--out" => out = Some(PathBuf::from(v)),
            other => return Err(format!("sft-eval: opción desconocida {other}")),
        }
        i += 2;
    }
    let text = fs::read_to_string(&eval_path).map_err(|e| format!("{eval_path}: {e}"))?;
    let items = sft_eval::load(&text).map_err(|e| format!("{eval_path}: {e}"))?;
    let (gpt, tok) = checkpoint::load(ckpt).map_err(|e| format!("{ckpt}: {e}"))?;
    println!(
        "sft_eval | ckpt={ckpt} eval={eval_path} eval_fingerprint={:016x} items={} tokens={tokens} decoding=greedy",
        fingerprint_bytes(text.as_bytes()),
        items.len()
    );
    let t0 = Instant::now();
    let mut outcomes = Vec::with_capacity(items.len());
    let mut scores: Vec<Vec<f64>> = Vec::with_capacity(items.len());
    for item in &items {
        let (o, lp) = if item.answer.is_some() {
            let lp = sft_eval::choice_logprobs(&gpt, &tok, item)?;
            (sft_eval::score_choices(item, &lp), lp)
        } else {
            let reply = sft_eval::item_reply(&gpt, &tok, item, tokens)?;
            (sft_eval::score(item, &reply), Vec::new())
        };
        println!("sft_eval_item | id={} passed={} reply={:?}", o.id, o.passed, o.reply.chars().take(120).collect::<String>());
        outcomes.push(o);
        scores.push(lp);
    }
    let (cats, passed, total) = sft_eval::summary(&outcomes);
    for (c, p, t) in &cats {
        println!("sft_eval_category | {c} {p}/{t} {:.1}%", 100.0 * *p as f64 / *t as f64);
    }
    println!(
        "sft_eval | score={passed}/{total} {:.1}% seconds={:.1}",
        100.0 * passed as f64 / total as f64,
        t0.elapsed().as_secs_f64()
    );
    if let Some(path) = out {
        // choice_logprobs: for closed items, the log-probability of each
        // choice in order (answer = index of the right one), for ECA-2.
        let mut tsv = String::from("id\tcategory\tpassed\tfailed_checks\treply\tanswer\tchoice_logprobs\n");
        for ((o, lp), item) in outcomes.iter().zip(&scores).zip(&items) {
            let failed: Vec<String> = o.failed.iter().map(|i| i.to_string()).collect();
            let lps: Vec<String> = lp.iter().map(|x| format!("{x:.6}")).collect();
            let answer = item.answer.map(|a| a.to_string()).unwrap_or_default();
            tsv.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                o.id,
                o.category,
                o.passed,
                failed.join(","),
                o.reply.replace(['\t', '\n'], " "),
                answer,
                lps.join(",")
            ));
        }
        fs::write(&path, tsv).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("sft_eval | report {}", path.display());
    }
    Ok(())
}

/// Where `auralis sft` takes its steps: the CPU or the resident GPU.
enum SftEngine {
    Cpu(auralis::sft::SftWorkspace),
    #[cfg(feature = "gpu")]
    Gpu(auralis::sft::SftGpu),
}

impl SftEngine {
    fn new(gpt: &Gpt, adam: &Adam, batch: usize, threads: usize, on_gpu: bool) -> Result<Self, String> {
        if !on_gpu {
            return Ok(Self::Cpu(auralis::sft::SftWorkspace::new(gpt, threads)));
        }
        #[cfg(feature = "gpu")]
        {
            let (g, info) = auralis::sft::SftGpu::new(gpt, adam, batch)?;
            println!("device | gpu name={:?} backend={} resident=on", info.name, info.backend);
            Ok(Self::Gpu(g))
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (adam, batch);
            Err("--device gpu: este binario se compiló sin --features gpu".into())
        }
    }

    fn step(&mut self, gpt: &mut Gpt, adam: &mut Adam, train: &[auralis::sft::Sample], cfg: auralis::sft::SftConfig) -> Result<auralis::sft::SftStep, String> {
        match self {
            Self::Cpu(ws) => auralis::sft::step(gpt, adam, train, cfg, ws),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.step(adam, train, cfg),
        }
    }

    fn eval_loss(&self, gpt: &Gpt, eval: &[auralis::sft::Sample]) -> Result<f32, String> {
        match self {
            Self::Cpu(_) => Ok(auralis::sft::eval_loss(gpt, eval)),
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.eval_loss(eval),
        }
    }

    /// The GPU's parameters and moments into `gpt` and `adam` (no-op on the CPU).
    fn sync(&self, gpt: &mut Gpt, adam: &mut Adam) -> Result<(), String> {
        match self {
            Self::Cpu(_) => {
                let _ = (gpt, adam);
                Ok(())
            }
            #[cfg(feature = "gpu")]
            Self::Gpu(g) => g.sync(gpt, adam),
        }
    }
}

/// `auralis sft CKPT DATA.jsonl[,MÁS.jsonl] --out OUT [--steps N] [--batch B] [--lr X]
/// [--seed N] [--eval-fraction F] [--eval-every N] [--save-every N]`:
/// supervised fine-tuning on conversations (C3a, docs/sft.md). The loss
/// counts only the assistant's tokens; the learning rate warms up over the
/// first 5 % of the steps and then follows a cosine down to a tenth.
fn run_sft(args: &[String]) -> Result<(), String> {
    use auralis::sft::{self, SftConfig};
    let ckpt = args.first().ok_or("sft: falta CKPT")?;
    let data_path = args.get(1).ok_or("sft: falta DATA.jsonl")?;
    let (mut out, mut steps, mut batch, mut lr, mut seed) = (None, 1000u64, 8usize, 1e-5f32, 0x5f7u64);
    let (mut eval_fraction, mut eval_every, mut save_every) = (0.05f64, 100u64, 0u64);
    let mut device = std::env::var("AURALIS_DEVICE").unwrap_or_default();
    let mut pack = None;
    let mut eval_max = 500usize;
    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        let v = args.get(i + 1).ok_or_else(|| format!("{flag} requiere un valor"))?;
        let bad = || format!("{flag}: valor no válido {v:?}");
        match flag {
            "--out" => out = Some(PathBuf::from(v)),
            "--steps" => steps = v.parse().map_err(|_| bad())?,
            "--batch" => batch = v.parse().map_err(|_| bad())?,
            "--lr" => lr = v.parse().map_err(|_| bad())?,
            "--seed" => seed = v.parse().map_err(|_| bad())?,
            "--eval-fraction" => eval_fraction = v.parse().map_err(|_| bad())?,
            "--eval-every" => eval_every = v.parse().map_err(|_| bad())?,
            "--save-every" => save_every = v.parse().map_err(|_| bad())?,
            "--device" => device = v.clone(),
            "--pack" => pack = Some(matches!(v.as_str(), "1" | "on" | "si" | "sí" | "true")),
            "--eval-max" => eval_max = v.parse().map_err(|_| bad())?,
            other => return Err(format!("sft: opción desconocida {other}")),
        }
        i += 2;
    }
    let out = out.ok_or("sft: falta --out OUT (no se sobrescribe el checkpoint de partida)")?;
    if out == Path::new(ckpt) {
        return Err("sft: --out tiene que ser otro fichero que el checkpoint de partida".into());
    }
    if !(lr.is_finite() && lr > 0.0) || batch == 0 || steps == 0 || !(0.0..0.5).contains(&eval_fraction) {
        return Err("sft: --lr, --batch y --steps tienen que ser positivos y --eval-fraction estar en [0, 0,5)".into());
    }
    let (mut gpt, tok) = checkpoint::load(ckpt).map_err(|e| format!("{ckpt}: {e}"))?;
    // Several files, separated by commas, are read one after another.
    let mut text = String::new();
    for path in data_path.split(',').filter(|p| !p.is_empty()) {
        let part = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        text.push_str(&part);
        if !part.ends_with('\n') {
            text.push('\n');
        }
    }
    let data = sft::load(&text, &tok, gpt.cfg.block)?;
    let (conversations, truncated, skipped) = (data.conversations, data.truncated, data.skipped);
    let (train, eval) = data.split_eval(eval_fraction);
    if train.is_empty() {
        return Err("sft: no queda ninguna conversación para entrenar".into());
    }
    let assistant_tokens: usize = train.iter().map(|s| s.weights.iter().filter(|w| **w > 0.0).count()).sum();
    println!(
        "sft | ckpt={ckpt} data={data_path} data_fingerprint={:016x} conversations={conversations} train={} eval={} truncated={truncated} skipped={skipped} assistant_tokens={assistant_tokens} block={} params={}",
        fingerprint_bytes(text.as_bytes()),
        train.len(),
        eval.len(),
        gpt.cfg.block,
        gpt.collect_params().len()
    );
    drop(text);
    let on_gpu = match device.as_str() {
        "" | "cpu" => false,
        "gpu" => true,
        other => return Err(format!("--device {other:?}: usa cpu o gpu")),
    };
    // Packed rows by default on the GPU (it needs rows of one length).
    let pack = pack.unwrap_or(on_gpu);
    if on_gpu && !pack {
        return Err("sft: en la GPU las filas van empaquetadas (--pack on)".into());
    }
    let mut eval = eval;
    eval.truncate(eval_max);
    let threads = auralis::threads::effective_threads(None);
    let mut adam = Adam::new(gpt.collect_params().len(), lr);
    let cfg = SftConfig { seed, batch_size: batch, grad_clip_norm: 1.0, pack };
    let mut engine = SftEngine::new(&gpt, &adam, batch, threads, on_gpu)?;
    println!("sft | device={} pack={pack} eval_max={eval_max}", if on_gpu { "gpu" } else { "cpu" });
    let warmup = (steps / 20).max(1);
    let eval_line = |engine: &SftEngine, gpt: &Gpt, step: u64| -> Result<(), String> {
        if !eval.is_empty() {
            println!("sft_eval | step={step} assistant_loss={:.4}", engine.eval_loss(gpt, &eval)?);
        }
        Ok(())
    };
    eval_line(&engine, &gpt, 0)?;
    let t0 = Instant::now();
    let mut done_tokens = 0usize;
    for s in 1..=steps {
        let rate = if s <= warmup {
            lr * s as f32 / warmup as f32
        } else {
            let p = (s - warmup) as f32 / (steps - warmup).max(1) as f32;
            lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
        };
        adam.set_learning_rate(rate).map_err(|e| e.to_string())?;
        let r = engine.step(&mut gpt, &mut adam, &train, cfg)?;
        done_tokens += r.tokens;
        if s == 1 || s % 10 == 0 || s == steps {
            println!(
                "sft | step={s}/{steps} loss={:.4} grad={:.3} lr={rate:.2e} tok_s={:.0}",
                r.loss,
                r.grad_norm,
                done_tokens as f64 / t0.elapsed().as_secs_f64().max(1e-9)
            );
        }
        if eval_every > 0 && s % eval_every == 0 && s != steps {
            eval_line(&engine, &gpt, s)?;
        }
        if save_every > 0 && s % save_every == 0 && s != steps {
            engine.sync(&mut gpt, &mut adam)?;
            checkpoint::save(&out, &gpt, &tok).map_err(|e| format!("{}: {e}", out.display()))?;
        }
    }
    engine.sync(&mut gpt, &mut adam)?;
    eval_line(&engine, &gpt, steps)?;
    checkpoint::save(&out, &gpt, &tok).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("sft | checkpoint {} seconds={:.1}", out.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// `auralis bytebpe fit OUT --merges N [--fit-chars N] FILE...`: learns a
/// byte-level BPE on the first `--fit-chars` characters of the files.
/// `auralis bytebpe stats TOK FILE...`: characters per token of each file.
fn run_bytebpe(args: &[String]) -> Result<(), String> {
    use auralis::byte_bpe::ByteBpe;
    use std::time::Instant;
    let threads = auralis::threads::effective_threads(None);
    match args.first().map(String::as_str) {
        Some("fit") => {
            let out = args.get(1).ok_or("falta OUT")?;
            let (mut merges, mut fit_chars, mut files) = (None, usize::MAX, Vec::new());
            let mut it = args[2..].iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--merges" => merges = it.next().and_then(|v| v.parse().ok()),
                    "--fit-chars" => fit_chars = it.next().and_then(|v| v.parse().ok()).ok_or("--fit-chars N")?,
                    f => files.push(f.to_string()),
                }
            }
            let merges: usize = merges.ok_or("falta --merges N")?;
            if files.is_empty() {
                return Err("falta al menos un fichero de texto".into());
            }
            let start = Instant::now();
            let mut text = String::new();
            let mut chars = 0usize;
            for f in &files {
                if chars >= fit_chars {
                    break;
                }
                let t = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
                let room = fit_chars - chars;
                match t.char_indices().nth(room) {
                    Some((cut, _)) => {
                        text.push_str(&t[..cut]);
                        chars = fit_chars;
                    }
                    None => {
                        chars += t.chars().count();
                        text.push_str(&t);
                    }
                }
            }
            println!("bytebpe | texto {} M caracteres de {} ficheros, {:.1} s", chars / 1_000_000, files.len(), start.elapsed().as_secs_f64());
            let start = Instant::now();
            let counts = auralis::byte_bpe::piece_counts(&text, threads);
            println!("bytebpe | piezas distintas {}, {:.1} s", counts.len(), start.elapsed().as_secs_f64());
            drop(text);
            let start = Instant::now();
            let tok = ByteBpe::fit_counts(counts, merges);
            println!("bytebpe | {} fusiones, vocabulario {}, {:.1} s", tok.merges.len(), tok.vocab_size(), start.elapsed().as_secs_f64());
            std::fs::write(out, tok.to_text()).map_err(|e| format!("{out}: {e}"))?;
            println!("bytebpe | escrito {out}");
            Ok(())
        }
        Some("stats") => {
            let path = args.get(1).ok_or("falta TOK")?;
            let tok = ByteBpe::from_text(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?;
            for f in &args[2..] {
                let t = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
                let start = Instant::now();
                let ids = tok.encode(&t);
                let secs = start.elapsed().as_secs_f64();
                let chars = t.chars().count();
                println!(
                    "bytebpe | {f}: {chars} caracteres, {} bytes, {} tokens, {:.3} caracteres por token, {:.1} M caracteres/s",
                    t.len(),
                    ids.len(),
                    chars as f64 / ids.len().max(1) as f64,
                    chars as f64 / secs / 1e6
                );
                if tok.decode(&ids) != t {
                    return Err(format!("{f}: decodificar no devuelve el texto"));
                }
            }
            Ok(())
        }
        Some("encode") => {
            // TOK: a tokenizer file or a checkpoint with a BPE over bytes.
            let path = args.get(1).ok_or("falta TOK")?;
            let tok = match std::fs::read_to_string(path).ok().map(|t| ByteBpe::from_text(&t)) {
                Some(Ok(tok)) => tok,
                _ => match checkpoint::load_full(Path::new(path)).map_err(|e| format!("{path}: {e}"))?.1 {
                    AnyTok::ByteBpe(tok) => tok,
                    other => return Err(format!("{path}: el tokenizador es {}, no bytebpe", other.kind())),
                },
            };
            let text = args.get(2).ok_or("falta TEXTO")?;
            let ids: Vec<String> = tok.encode(text).iter().map(usize::to_string).collect();
            println!("{}", ids.join(" "));
            Ok(())
        }
        _ => Err("uso: auralis bytebpe fit OUT --merges N [--fit-chars N] FILE... | stats TOK FILE... | encode TOK TEXTO".into()),
    }
}

fn main() {
    match auralis::kernels::KernelMode::from_env() {
        Ok(mode) => auralis::kernels::set_kernel_mode(mode),
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
    let args: Vec<String> = env::args().collect();
    let ckpt_default = Path::new("auralis.bin");
    match args.get(1).map(|s| s.as_str()) {
        Some("train") => match parse_train_args(&args) {
            Ok((steps, ckpt, run, options)) => {
                run_train_or_exit(
                    steps,
                    &ckpt,
                    false,
                    run,
                    options.diagnostics,
                    options.architecture,
                    options.scheduler,
                    options.corpus.as_deref(),
                    options.dataset.as_deref(),
                    options.holdout,
                )
            },
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        },
        Some("train-fresh") => match parse_train_args(&args) {
            Ok((steps, ckpt, run, options)) => {
                run_train_or_exit(
                    steps,
                    &ckpt,
                    true,
                    run,
                    options.diagnostics,
                    options.architecture,
                    options.scheduler,
                    options.corpus.as_deref(),
                    options.dataset.as_deref(),
                    options.holdout,
                )
            },
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        },
        Some("config") => print_config(args.get(2).map(Path::new)),
        Some("inspect") => run_inspect(&args),
        Some("release-check") => run_release_check(&args),
        Some("release-manifest") => run_release_manifest(&args),
        Some("sec-audit") => run_sec_audit(&args),
        Some("bench") => run_bench(&args),
        Some("numeric") => run_numeric(&args),
        Some("chat") => chat(args.get(2).map(Path::new).unwrap_or(ckpt_default)),
        Some("dp-smoke") => {
            if let Err(e) = run_dp_smoke(&args) {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
        Some("dataset") => {
            if let Err(e) = run_dataset(&args) {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
        Some("dist-ckpt") => {
            if let Err(e) = run_dist_ckpt(&args) {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
        Some("check") => run_check(),
        Some("bpe") => run_bpe(),
        Some("sft-eval") => {
            if let Err(e) = run_sft_eval(&args[2..]) {
                eprintln!("sft_eval | error: {e}");
                std::process::exit(2);
            }
        }
        Some("sft") => {
            if let Err(e) = run_sft(&args[2..]) {
                eprintln!("sft | error: {e}");
                std::process::exit(2);
            }
        }
        Some("diloco") => {
            if let Err(e) = run_diloco(&args[2..]) {
                eprintln!("diloco | error: {e}");
                std::process::exit(2);
            }
        }
        Some("dp-net") => {
            if let Err(e) = run_dp_net(&args[2..]) {
                eprintln!("dp_net | error: {e}");
                std::process::exit(2);
            }
        }
        Some("net") => {
            if let Err(e) = run_net(&args[2..]) {
                eprintln!("net | error: {e}");
                std::process::exit(2);
            }
        }
        Some("bytebpe") => {
            if let Err(e) = run_bytebpe(&args[2..]) {
                eprintln!("bytebpe | error: {e}");
                std::process::exit(2);
            }
        }
        Some("eval") => eval_ckpt(args.get(2).map(Path::new).unwrap_or(ckpt_default)),
        Some("eval-es") => {
            if let Err(e) = run_eval_es(&args) {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
        Some("ngram-baseline") => {
            if let Err(e) = run_ngram_baseline(&args) {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
        Some("sample") => match parse_sample_args(&args) {
            Ok(opts) => {
                if let Err(e) = run_sample(&opts) {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        },
        Some("-h" | "--help" | "help") => usage(),
        Some(n) if n.chars().all(|c| c.is_ascii_digit()) => run_train_or_exit(
            n.parse().unwrap(),
            ckpt_default,
            false,
            RunConfig::default(),
            false,
            None,
            None,
            None,
            None,
            HoldoutOptions::default(),
        ),
        None => run_train_or_exit(
            80,
            ckpt_default,
            false,
            RunConfig::default(),
            false,
            None,
            None,
            None,
            None,
            HoldoutOptions::default(),
        ),
        _ => usage(),
    }
}


#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn continuation_logprob_sums_the_continuation_only() {
        use auralis::tokenizer::{AnyTok, CharTokenizer};
        let tok = AnyTok::Char(CharTokenizer::fit("abcde "));
        let cfg = Config { vocab: tok.vocab_size(), n_embd: 8, n_head: 2, n_layer: 1, block: 8, n_ff: 16 };
        let gpt = Gpt::new(cfg, &mut StdRng::seed_from_u64(1));
        let ids = tok.encode("ab cde");
        // Context "a": every later token is part of the continuation.
        let all = continuation_logprob(&gpt, &tok, "a", "b cde");
        let mean = gpt.loss(&ids[..ids.len() - 1], &ids[1..]) as f64;
        assert!((all + mean * 5.0).abs() < 1e-4, "{all} vs {}", -mean * 5.0);
        // A longer context only conditions; splitting the same text adds up.
        let head = continuation_logprob(&gpt, &tok, "a", "b c");
        let tail = continuation_logprob(&gpt, &tok, "ab c", "de");
        assert!((head + tail - all).abs() < 1e-4);
        assert!(all < 0.0);
        // Longer than the block: the context is cut from the left.
        assert!(continuation_logprob(&gpt, &tok, "abcdeabcdeabcde", "ab").is_finite());
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_string()).collect()
    }

    #[test]
    fn diagnostics_flag_is_ephemeral_and_not_positional() {
        let args = strings(&[
            "auralis",
            "train",
            "3",
            "out.bin",
            "11",
            "2",
            "4",
            "--diagnostics",
        ]);
        let (steps, ckpt, run, options) = parse_train_args(&args).unwrap();
        assert_eq!(steps, 3);
        assert_eq!(ckpt, PathBuf::from("out.bin"));
        assert_eq!(run.seed, 11);
        assert_eq!(run.batch_size, 2);
        assert_eq!(run.gradient_accumulation_steps, 4);
        assert!(options.diagnostics);
        assert!(options.architecture.is_none());
        assert!(options.scheduler.is_none());
        assert!(options.corpus.is_none());
        assert!(options.dataset.is_none());
    }

    #[test]
    fn dataset_flag_takes_a_path() {
        let args = strings(&["auralis", "train", "4", "out.bin", "--dataset", "data/quijote-i-x.dataset"]);
        let (_, _, _, options) = parse_train_args(&args).unwrap();
        assert_eq!(options.dataset, Some(PathBuf::from("data/quijote-i-x.dataset")));
        assert!(parse_train_args(&strings(&["auralis", "train", "4", "out.bin", "--dataset"])).is_err());
    }

    #[test]
    fn corpus_flag_takes_a_path_and_is_not_positional() {
        let args = strings(&[
            "auralis",
            "train-fresh",
            "5",
            "out.bin",
            "--corpus",
            "data/quijote-i-x.txt",
            "7",
        ]);
        let (steps, ckpt, run, options) = parse_train_args(&args).unwrap();
        assert_eq!(steps, 5);
        assert_eq!(ckpt, PathBuf::from("out.bin"));
        assert_eq!(run.seed, 7);
        assert_eq!(options.corpus, Some(PathBuf::from("data/quijote-i-x.txt")));
    }

    #[test]
    fn sample_args_have_defaults_and_reject_bad_values() {
        let opts = parse_sample_args(&strings(&["auralis", "sample", "c1.bin"])).unwrap();
        assert_eq!(opts.ckpt, PathBuf::from("c1.bin"));
        assert_eq!((opts.seed, opts.tokens), (0, 60));
        assert_eq!(opts.temperatures, vec![0.7]);
        assert_eq!(opts.prompts.len(), SAMPLE_DEFAULT_PROMPTS.len());
        let opts = parse_sample_args(&strings(&[
            "auralis", "sample", "c1.bin", "--seed", "9", "--tokens", "20", "--temperature", "0.5",
            "--temperature", "1", "--prompt", "Hola", "--prompt", "Adiós",
        ]))
        .unwrap();
        assert_eq!((opts.seed, opts.tokens), (9, 20));
        assert_eq!(opts.temperatures, vec![0.5, 1.0]);
        assert_eq!(opts.prompts, vec!["Hola".to_string(), "Adiós".to_string()]);
        for bad in [
            &["--tokens", "0"][..],
            &["--temperature", "0"],
            &["--temperature", "x"],
            &["--seed"],
            &["--bogus", "1"],
        ] {
            let mut args = strings(&["auralis", "sample", "c1.bin"]);
            args.extend(bad.iter().map(|s| s.to_string()));
            assert!(parse_sample_args(&args).is_err(), "{bad:?}");
        }
        assert!(parse_sample_args(&strings(&["auralis", "sample"])).is_err());
    }

    #[test]
    fn eval_windows_flag_takes_a_positive_count() {
        let args = strings(&["auralis", "train-fresh", "5", "out.bin", "--eval-windows", "256", "7"]);
        let (_, _, run, options) = parse_train_args(&args).unwrap();
        assert_eq!(options.holdout.eval_windows, Some(256));
        assert_eq!(run.seed, 7);
        let none = parse_train_args(&strings(&["auralis", "train", "3", "out.bin"])).unwrap();
        assert_eq!(none.3.holdout, HoldoutOptions::default());
        let skip = parse_train_args(&strings(&["auralis", "train", "3", "out.bin", "--skip-test"])).unwrap();
        assert!(skip.3.holdout.skip_test);
        for bad in [&["--eval-windows"][..], &["--eval-windows", "0"], &["--eval-windows", "x"]] {
            let mut args = strings(&["auralis", "train", "3", "out.bin"]);
            args.extend(bad.iter().map(|s| s.to_string()));
            assert!(parse_train_args(&args).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn corpus_flag_without_path_is_rejected() {
        let args = strings(&["auralis", "train", "3", "out.bin", "--corpus"]);
        assert!(parse_train_args(&args).is_err());
    }

    #[test]
    fn corpus_file_is_used_verbatim_and_empty_fails_closed() {
        let dir = std::env::temp_dir().join(format!("auralis-corpus-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let full = dir.join("c.txt");
        fs::write(&full, "uno dos tres\n").unwrap();
        assert_eq!(load_corpus_file(&full).unwrap(), "uno dos tres\n");
        let empty = dir.join("e.txt");
        fs::write(&empty, "  \n").unwrap();
        assert!(load_corpus_file(&empty).is_err());
        assert!(load_corpus_file(&dir.join("missing.txt")).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn normal_training_cli_keeps_diagnostics_off() {
        let args = strings(&["auralis", "train", "3", "out.bin"]);
        let (_, _, _, options) = parse_train_args(&args).unwrap();
        assert!(!options.diagnostics);
        assert!(options.architecture.is_none());
        assert!(options.scheduler.is_none());
    }

    #[test]
    fn unknown_training_option_is_rejected() {
        let args = strings(&["auralis", "train", "--unknown"]);
        assert!(parse_train_args(&args).is_err());
    }

    #[test]
    fn token_id_parser_is_strict() {
        assert_eq!(parse_token_ids("1, 2,3").unwrap(), vec![1, 2, 3]);
        assert!(parse_token_ids("").is_err());
        assert!(parse_token_ids("1,,3").is_err());
        assert!(parse_token_ids("1,x").is_err());
    }
}
