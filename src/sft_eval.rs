//! The C3a bar (docs/sft.md): fixed instructions with checks a program can
//! verify, so an assistant is scored the same way on every run.
//!
//! Each JSONL line is one item:
//!
//! ```json
//! {"id": "formato-007", "category": "formato", "system": "…", "history": [...],
//!  "prompt": "Dime tres colores, uno por línea.", "checks": [{"lines": 3}]}
//! ```
//!
//! `system` and `history` (earlier turns, as in `auralis sft`) are optional.
//! An item passes when every one of its checks holds on the reply. Checks:
//! `contains_any`, `contains_all`, `not_contains` (lists of strings, compared
//! without case or accents), `starts_with`, `max_words`, `min_words`,
//! `lines` (exact number of non-empty lines), `max_lines`, `number` (some
//! number in the reply equals it) and `json_keys` (the reply is a JSON object
//! with those keys).

use crate::json::Json;
use crate::model::Gpt;
use crate::sft::{self, Message, Role};
use crate::tokenizer::AnyTok;

#[derive(Clone, Debug, PartialEq)]
pub enum Check {
    ContainsAny(Vec<String>),
    ContainsAll(Vec<String>),
    NotContains(Vec<String>),
    StartsWith(String),
    MaxWords(usize),
    MinWords(usize),
    Lines(usize),
    MaxLines(usize),
    Number(f64),
    JsonKeys(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub id: String,
    pub category: String,
    /// The conversation up to the reply: system, history and the prompt.
    pub turns: Vec<Message>,
    pub checks: Vec<Check>,
    /// ECA-1 context in front of the prompt (`"eca"`, as in `auralis sft`).
    pub eca: Option<sft::EcaContext>,
    /// Closed question (`"choices"` and `"answer"`): instead of generating, each
    /// choice is scored by its log-probability as the start of the reply, and
    /// the item passes when the most likely one is `answer`. The scores are what
    /// ECA-2 calibrates (temperature, then respond / verify / abstain).
    pub choices: Vec<String>,
    pub answer: Option<usize>,
}

/// Lower case without accents (á→a, ü→u, ñ stays ñ), for lenient matching.
pub fn fold(text: &str) -> String {
    text.chars()
        .flat_map(char::to_lowercase)
        .map(|c| match c {
            'á' | 'à' | 'â' | 'ä' | 'ã' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            c => c,
        })
        .collect()
}

fn strings(v: &Json, what: &str) -> Result<Vec<String>, String> {
    let a = v.as_array().ok_or(format!("{what}: se esperaba una lista"))?;
    let out: Vec<String> = a
        .iter()
        .map(|s| s.as_str().map(str::to_string).ok_or(format!("{what}: se esperaban textos")))
        .collect::<Result<_, _>>()?;
    if out.is_empty() || out.iter().any(|s| s.trim().is_empty()) {
        return Err(format!("{what}: lista vacía o con textos vacíos"));
    }
    Ok(out)
}

fn count(v: &Json, what: &str) -> Result<usize, String> {
    match v {
        Json::Number(n) if *n >= 0.0 && n.fract() == 0.0 && *n < 1e6 => Ok(*n as usize),
        _ => Err(format!("{what}: se esperaba un entero no negativo")),
    }
}

fn parse_check(v: &Json) -> Result<Check, String> {
    let Json::Object(m) = v else { return Err("cada check es un objeto".into()) };
    if m.len() != 1 {
        return Err("cada check tiene una sola clave".into());
    }
    let (k, v) = m.iter().next().unwrap();
    Ok(match k.as_str() {
        "contains_any" => Check::ContainsAny(strings(v, k)?),
        "contains_all" => Check::ContainsAll(strings(v, k)?),
        "not_contains" => Check::NotContains(strings(v, k)?),
        "json_keys" => Check::JsonKeys(strings(v, k)?),
        "starts_with" => Check::StartsWith(v.as_str().filter(|s| !s.is_empty()).ok_or("starts_with: texto")?.to_string()),
        "max_words" => Check::MaxWords(count(v, k)?),
        "min_words" => Check::MinWords(count(v, k)?),
        "lines" => Check::Lines(count(v, k)?),
        "max_lines" => Check::MaxLines(count(v, k)?),
        "number" => match v {
            Json::Number(n) => Check::Number(*n),
            _ => return Err("number: se esperaba un número".into()),
        },
        other => return Err(format!("check desconocido {other:?}")),
    })
}

/// Reads the evaluation file. Ids must be unique.
pub fn load(text: &str) -> Result<Vec<Item>, String> {
    let mut items: Vec<Item> = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let at = |e: String| format!("línea {}: {e}", ln + 1);
        let v = Json::parse(line).map_err(at)?;
        let field = |k: &str| v.get(k).and_then(Json::as_str).map(str::to_string);
        let id = field("id").ok_or_else(|| at("falta id".into()))?;
        if items.iter().any(|i| i.id == id) {
            return Err(at(format!("id repetido {id:?}")));
        }
        let category = field("category").ok_or_else(|| at("falta category".into()))?;
        let prompt = field("prompt").filter(|p| !p.trim().is_empty()).ok_or_else(|| at("falta prompt".into()))?;
        let mut turns = Vec::new();
        if let Some(s) = field("system") {
            turns.push(Message { role: Role::System, content: s });
        }
        if let Some(h) = v.get("history") {
            for (i, m) in h.as_array().ok_or_else(|| at("history: lista".into()))?.iter().enumerate() {
                let role = match m.get("role").and_then(Json::as_str) {
                    Some("user") => Role::User,
                    Some("assistant") => Role::Assistant,
                    _ => return Err(at(format!("history {i}: rol user o assistant"))),
                };
                let content = m.get("content").and_then(Json::as_str).ok_or_else(|| at(format!("history {i}: content")))?;
                turns.push(Message { role, content: content.to_string() });
            }
        }
        turns.push(Message { role: Role::User, content: prompt });
        let choices: Vec<String> = match v.get("choices") {
            None => Vec::new(),
            Some(c) => c
                .as_array()
                .ok_or_else(|| at("choices: lista".into()))?
                .iter()
                .map(|x| x.as_str().filter(|t| !t.trim().is_empty()).map(str::to_string))
                .collect::<Option<_>>()
                .ok_or_else(|| at("choices: textos no vacíos".into()))?,
        };
        let answer = match (&choices[..], field("answer")) {
            ([], None) => None,
            ([], Some(_)) => return Err(at("answer sin choices".into())),
            (c, Some(a)) if c.len() >= 2 => {
                let i = c.iter().position(|x| *x == a).ok_or_else(|| at(format!("answer {a:?} no está en choices")))?;
                if c.iter().filter(|x| **x == a).count() > 1 {
                    return Err(at("choices repetidas".into()));
                }
                Some(i)
            }
            _ => return Err(at("choices necesita al menos dos y answer".into())),
        };
        let checks: Vec<Check> = match v.get("checks") {
            None if answer.is_some() => Vec::new(),
            c => c
                .and_then(Json::as_array)
                .ok_or_else(|| at("falta checks".into()))?
                .iter()
                .map(parse_check)
                .collect::<Result<_, _>>()
                .map_err(at)?,
        };
        if checks.is_empty() && answer.is_none() {
            return Err(at("checks vacío".into()));
        }
        let eca = v.get("eca").map(sft::parse_eca).transpose().map_err(at)?;
        items.push(Item { id, category, turns, checks, eca, choices, answer });
    }
    if items.is_empty() {
        return Err("el fichero no tiene ítems".into());
    }
    Ok(items)
}

fn numbers(text: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let flush = |cur: &mut String, out: &mut Vec<f64>| {
        let t = cur.trim_end_matches(['.', ',']).replace(',', ".");
        if let Ok(n) = t.parse::<f64>() {
            out.push(n);
        }
        cur.clear();
    };
    for c in text.chars() {
        if c.is_ascii_digit() || (c == '-' && cur.is_empty()) || ((c == '.' || c == ',') && !cur.is_empty()) {
            cur.push(c);
        } else {
            flush(&mut cur, &mut out);
        }
    }
    flush(&mut cur, &mut out);
    out
}

impl Check {
    pub fn holds(&self, reply: &str) -> bool {
        let folded = fold(reply);
        let words = reply.split_whitespace().count();
        let lines = reply.lines().filter(|l| !l.trim().is_empty()).count();
        match self {
            Check::ContainsAny(s) => s.iter().any(|x| folded.contains(&fold(x))),
            Check::ContainsAll(s) => s.iter().all(|x| folded.contains(&fold(x))),
            Check::NotContains(s) => !s.iter().any(|x| folded.contains(&fold(x))),
            Check::StartsWith(s) => folded.trim_start().starts_with(&fold(s)),
            Check::MaxWords(n) => words > 0 && words <= *n,
            Check::MinWords(n) => words >= *n,
            Check::Lines(n) => lines == *n,
            Check::MaxLines(n) => lines > 0 && lines <= *n,
            Check::Number(x) => numbers(reply).iter().any(|n| (n - x).abs() <= 1e-9 * x.abs().max(1.0)),
            Check::JsonKeys(keys) => {
                let t = reply.trim().trim_start_matches("```json").trim_start_matches("```").trim_end_matches("```").trim();
                matches!(Json::parse(t), Ok(Json::Object(m)) if keys.iter().all(|k| m.contains_key(k)))
            }
        }
    }
}

/// The prompt of an item in the chat format, ending in `Auralis: `.
pub fn prompt(item: &Item) -> String {
    let mut p = String::new();
    for m in &item.turns {
        match m.role {
            Role::System => p.push_str(&format!("{}{}\n", sft::SYSTEM, m.content)),
            Role::User => p.push_str(&format!("{}{}\n", sft::USER, m.content)),
            Role::Assistant => p.push_str(&format!("{}{}{}\n", sft::ASSISTANT, m.content, sft::END)),
        }
    }
    p.push_str(sft::ASSISTANT);
    p
}

/// Greedy reply with the KV cache: the most likely token each time, up to
/// `max_tokens` or the end of the reply. Deterministic.
pub fn greedy_reply(gpt: &Gpt, tok: &AnyTok, prompt: &str, max_tokens: usize) -> Result<String, String> {
    greedy_reply_ids(gpt, tok, tok.encode(prompt), max_tokens)
}

/// The reply to an item: its prompt, after its ECA line if it has one
/// (tokenized apart, as in training).
pub fn item_reply(gpt: &Gpt, tok: &AnyTok, item: &Item, max_tokens: usize) -> Result<String, String> {
    let mut ids = item.eca.as_ref().map(|e| tok.encode(&sft::eca_line(e))).unwrap_or_default();
    ids.extend(tok.encode(&prompt(item)));
    greedy_reply_ids(gpt, tok, ids, max_tokens)
}

/// Log-probability of each choice as the start of the reply to `item` (after
/// its ECA line and prompt), summed over the choice's tokens.
pub fn choice_logprobs(gpt: &Gpt, tok: &AnyTok, item: &Item) -> Result<Vec<f64>, String> {
    let mut prefix = item.eca.as_ref().map(|e| tok.encode(&sft::eca_line(e))).unwrap_or_default();
    prefix.extend(tok.encode(&prompt(item)));
    let v = gpt.cfg.vocab;
    item.choices
        .iter()
        .map(|c| {
            let k = tok.encode(c);
            if k.is_empty() || prefix.len() + k.len() > gpt.cfg.block + 1 {
                return Err(format!("{}: la opción {c:?} no cabe en el contexto", item.id));
            }
            let seq: Vec<usize> = prefix.iter().chain(&k).copied().collect();
            let logits = gpt.logits(&seq[..seq.len() - 1]);
            let mut total = 0.0f64;
            for pos in prefix.len() - 1..seq.len() - 1 {
                let row = &logits[pos * v..(pos + 1) * v];
                let max = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
                let lse = max + row.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
                total += row[seq[pos + 1]] as f64 - lse;
            }
            Ok(total)
        })
        .collect()
}

/// Scores a closed item: the reply is the most likely choice (the first on a tie).
pub fn score_choices(item: &Item, logprobs: &[f64]) -> Outcome {
    let best = logprobs.iter().enumerate().fold(0, |b, (i, &x)| if x > logprobs[b] { i } else { b });
    let passed = Some(best) == item.answer;
    Outcome {
        id: item.id.clone(),
        category: item.category.clone(),
        passed,
        failed: if passed { vec![] } else { vec![0] },
        reply: item.choices[best].clone(),
    }
}

fn greedy_reply_ids(gpt: &Gpt, tok: &AnyTok, mut ids: Vec<usize>, max_tokens: usize) -> Result<String, String> {
    let block = gpt.cfg.block;
    if ids.len() + 1 > block {
        ids.drain(..ids.len() + 1 - block);
    }
    if ids.is_empty() {
        return Err("prompt vacío tras tokenizar".into());
    }
    let mut cache = gpt.new_kv_cache();
    let logits = gpt.prefill_kv_cache(&ids, &mut cache)?;
    let v = gpt.cfg.vocab;
    let mut row = logits[(ids.len() - 1) * v..].to_vec();
    let mut out: Vec<usize> = Vec::new();
    while out.len() < max_tokens && ids.len() + out.len() < block {
        let next = row.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0;
        out.push(next);
        if out.len() % 4 == 0 && tok.decode(&out).contains(sft::END) {
            break;
        }
        row = gpt.decode_kv_cached(next, &mut cache)?;
    }
    Ok(sft::cut_reply(&tok.decode(&out)).to_string())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub id: String,
    pub category: String,
    pub passed: bool,
    /// Indices of the checks that failed.
    pub failed: Vec<usize>,
    pub reply: String,
}

pub fn score(item: &Item, reply: &str) -> Outcome {
    let failed: Vec<usize> = item.checks.iter().enumerate().filter(|(_, c)| !c.holds(reply)).map(|(i, _)| i).collect();
    Outcome { id: item.id.clone(), category: item.category.clone(), passed: failed.is_empty(), failed, reply: reply.to_string() }
}

/// `(category, passed, total)` per category, sorted, plus the total.
pub fn summary(outcomes: &[Outcome]) -> (Vec<(String, usize, usize)>, usize, usize) {
    let mut cats: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
    for o in outcomes {
        let e = cats.entry(&o.category).or_default();
        e.0 += o.passed as usize;
        e.1 += 1;
    }
    let passed = outcomes.iter().filter(|o| o.passed).count();
    (cats.into_iter().map(|(k, (p, t))| (k.to_string(), p, t)).collect(), passed, outcomes.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_hold_on_the_right_replies() {
        let c = |j: &str| parse_check(&Json::parse(j).unwrap()).unwrap();
        assert!(c(r#"{"contains_any": ["Madrid"]}"#).holds("La capital es madrid."));
        assert!(c(r#"{"contains_all": ["rojo", "azul"]}"#).holds("Rojo, verde y AZUL"));
        assert!(!c(r#"{"contains_all": ["rojo", "azul"]}"#).holds("rojo"));
        assert!(c(r#"{"not_contains": ["ChatGPT"]}"#).holds("Soy Auralis."));
        assert!(c(r#"{"contains_any": ["papá"]}"#).holds("Mi papa"));
        assert!(c(r#"{"starts_with": "sí"}"#).holds("  Si, claro."));
        assert!(c(r#"{"max_words": 2}"#).holds("París."));
        assert!(!c(r#"{"max_words": 2}"#).holds(""));
        assert!(c(r#"{"lines": 3}"#).holds("rojo\n\nverde\nazul\n"));
        assert!(!c(r#"{"lines": 3}"#).holds("rojo\nverde"));
        assert!(c(r#"{"number": 56}"#).holds("Siete por ocho son 56."));
        assert!(c(r#"{"number": 2.5}"#).holds("Son 2,5 kilos."));
        assert!(!c(r#"{"number": 56}"#).holds("Son 560."));
        assert!(c(r#"{"json_keys": ["nombre", "edad"]}"#).holds("```json\n{\"nombre\": \"Ana\", \"edad\": 30}\n```"));
        assert!(!c(r#"{"json_keys": ["nombre"]}"#).holds("nombre: Ana"));
    }

    #[test]
    fn closed_items_pick_the_most_likely_choice() {
        let items = load(concat!(
            r#"{"id": "a", "category": "cerrada", "prompt": "¿Sí o no?", "choices": ["Sí", "No"], "answer": "No"}"#,
            "\n",
            r#"{"id": "b", "category": "cerrada", "prompt": "¿Sí o no?", "choices": ["Sí", "No"], "answer": "Sí", "eca": {"c": 3, "b": 10, "t": 64, "e": 2, "o": 2, "r": 2, "h": 1, "i": 7}}"#,
        ))
        .unwrap();
        assert_eq!(items[0].answer, Some(1));
        assert!(items[0].checks.is_empty() && items[1].eca.is_some());
        let o = score_choices(&items[0], &[-3.0, -1.0]);
        assert!(o.passed && o.reply == "No");
        let o = score_choices(&items[1], &[-3.0, -1.0]);
        assert!(!o.passed);
        for bad in [
            r#"{"id": "a", "category": "x", "prompt": "p", "choices": ["Sí", "No"], "answer": "Quizá"}"#,
            r#"{"id": "a", "category": "x", "prompt": "p", "choices": ["Sí"], "answer": "Sí"}"#,
            r#"{"id": "a", "category": "x", "prompt": "p", "choices": ["Sí", "Sí"], "answer": "Sí"}"#,
            r#"{"id": "a", "category": "x", "prompt": "p", "answer": "Sí"}"#,
            r#"{"id": "a", "category": "x", "prompt": "p", "choices": ["Sí", ""], "answer": "Sí"}"#,
        ] {
            assert!(load(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn loads_items_and_refuses_bad_ones() {
        let items = load(concat!(
            "# comentario\n",
            r#"{"id": "a", "category": "hechos", "system": "Sé breve.", "history": [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "hola"}], "prompt": "¿Capital de Francia?", "checks": [{"contains_any": ["París"]}]}"#,
            "\n"
        ))
        .unwrap();
        assert_eq!(items[0].turns.len(), 4);
        assert_eq!(prompt(&items[0]), "Sistema: Sé breve.\nUsuario: hola\nAuralis: hola<|fin|>\nUsuario: ¿Capital de Francia?\nAuralis: ");
        let o = score(&items[0], "Es París.");
        assert!(o.passed);
        assert_eq!(summary(&[o]).1, 1);
        for bad in [
            r#"{"category": "x", "prompt": "p", "checks": [{"lines": 1}]}"#,
            r#"{"id": "a", "category": "x", "prompt": "p", "checks": []}"#,
            r#"{"id": "a", "category": "x", "prompt": "p", "checks": [{"lines": -1}]}"#,
            r#"{"id": "a", "category": "x", "prompt": "p", "checks": [{"parece": "bien"}]}"#,
            r#"{"id": "a", "category": "x", "prompt": "p", "checks": [{"lines": 1, "max_words": 2}]}"#,
        ] {
            assert!(load(bad).is_err(), "{bad}");
        }
        let dup = r#"{"id": "a", "category": "x", "prompt": "p", "checks": [{"lines": 1}]}"#;
        assert!(load(&format!("{dup}\n{dup}\n")).unwrap_err().contains("repetido"));
    }

    #[test]
    fn the_shipped_evaluation_loads() {
        let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/data/c3a-eval-v1.jsonl")).unwrap();
        let items = load(&text).unwrap();
        assert!(items.len() >= 100, "{}", items.len());
        let (cats, _, _) = summary(&items.iter().map(|i| score(i, "")).collect::<Vec<_>>());
        assert!(cats.len() >= 6, "{cats:?}");
    }
}
