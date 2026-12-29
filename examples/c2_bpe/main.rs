//! Standalone CPU experiment. No imports from the training or checkpoint paths.
mod fit;
mod model;
#[cfg(test)]
mod tests;

use model::{ByteBpe, MAX_FILE, VOCAB};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;

const MAX_SAMPLE: usize = 32 * 1024 * 1024;
const USAGE: &str = "c2_bpe fit NEW.bbpe TRAIN.txt
c2_bpe audit MODEL.bbpe es=FILE [gl=FILE ...]
c2_bpe encode MODEL.bbpe TEXT";

fn read_limited(path: &str, limit: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|f| f.take(limit as u64 + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("{path}: {e}"))?;
    if bytes.is_empty() || bytes.len() > limit {
        return Err(format!("{path}: expected 1..={limit} bytes"));
    }
    Ok(bytes)
}

fn load(path: &str) -> Result<ByteBpe, String> {
    let model = ByteBpe::from_bytes(&read_limited(path, MAX_FILE)?)?;
    if model.vocab_size() != VOCAB {
        return Err(format!("expected {VOCAB} tokens"));
    }
    Ok(model)
}

fn save_new(path: &str, raw: &[u8]) -> Result<(), String> {
    if Path::new(path).extension().and_then(|s| s.to_str()) != Some("bbpe") {
        return Err("choose a new .bbpe file".into());
    }
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)
        .map_err(|e| format!("{path}: {e}"))?;
    file.write_all(raw).and_then(|_| file.sync_all())
        .map_err(|e| format!("{path}: incomplete output: {e}"))
}

fn audit(model: &ByteBpe, files: &[String]) -> Result<String, String> {
    let mut rows = std::collections::BTreeMap::new();
    let mut total = 0usize;
    for arg in files {
        let (lang, path) = arg.split_once('=').ok_or(USAGE)?;
        if !matches!(lang, "es" | "en" | "pt" | "fr" | "it" | "ca" | "gl")
            || rows.contains_key(lang)
        {
            return Err(format!("unsupported or repeated language: {lang}"));
        }
        let sample = read_limited(path, MAX_SAMPLE)?;
        let text = std::str::from_utf8(&sample).map_err(|e| format!("{path}: {e}"))?;
        let ids = model.encode(&sample);
        if model.decode(&ids)? != sample {
            return Err(format!("{path}: byte roundtrip failed"));
        }
        total += ids.len();
        rows.insert(lang, (sample.len(), text.chars().count(), ids.len()));
    }
    let mut report = String::new();
    for (lang, (bytes, chars, tokens)) in rows {
        let share = 100.0 * tokens as f64 / total as f64;
        report.push_str(&format!(
            "lang={lang} bytes={bytes} chars={chars} tokens={tokens} sample_pct={share:.3} exact=true\n"
        ));
    }
    Ok(report)
}

fn run(args: &[String]) -> Result<String, String> {
    match args {
        [cmd, output, input] if cmd == "fit" => {
            let train = read_limited(input, MAX_SAMPLE)?;
            std::str::from_utf8(&train).map_err(|e| format!("{input}: {e}"))?;
            let model = fit::fit(&train, VOCAB)?;
            let raw = model.to_bytes();
            let reloaded = ByteBpe::from_bytes(&raw)?;
            if reloaded.merges() != model.merges() {
                return Err("serialization mismatch".into());
            }
            save_new(output, &raw)?;
            Ok(format!("vocab={VOCAB} merges={} train_bytes={}\n", model.merges().len(), train.len()))
        }
        [cmd, path, samples @ ..] if cmd == "audit" && !samples.is_empty() => {
            audit(&load(path)?, samples)
        }
        [cmd, path, text] if cmd == "encode" => {
            let model = load(path)?;
            let ids = model.encode(text.as_bytes());
            if model.decode(&ids)? != text.as_bytes() {
                return Err("byte roundtrip failed".into());
            }
            Ok(format!("{ids:?}\n"))
        }
        _ => Err(USAGE.into()),
    }
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let output = run(&args)?;
    io::stdout().write_all(output.as_bytes()).map_err(|e| e.to_string())
}
