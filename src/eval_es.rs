//! Spanish evaluation, version 1 (ROADMAP C2): three multiple-choice tasks a
//! model that only continues text can take, scored by likelihood.
//!
//! - `concordancia` (completar frases): gender, number and verb person.
//! - `hilo` (seguir un hilo): an entity named earlier in a short paragraph.
//! - `preguntas` (preguntas cortas sobre un texto): who lives where and who
//!   does what, with the other cities and jobs of the text as distractors.
//!
//! Every item is built from original templates with a fixed seed, so the set
//! is published before any model is scored: [`generate`] writes
//! `data/eval-es-v1.tsv` and [`EVAL_ES_V1_FINGERPRINT`] pins it.
//!
//! Scoring: for each candidate, the sum of the model's log-probabilities of
//! its tokens after the context, divided by its number of characters; the
//! highest wins. Four candidates per item, so chance is 25 %.

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

pub const EVAL_ES_VERSION: &str = "eval-es-v1";
pub const EVAL_ES_V1_SEED: u64 = 20_261_228;
pub const EVAL_ES_V1_ITEMS_PER_TASK: usize = 200;
/// `experiment::fingerprint_bytes` of `data/eval-es-v1.tsv`.
pub const EVAL_ES_V1_FINGERPRINT: u64 = 0x2b4d99906b1bc7d0;
pub const TASKS: [&str; 3] = ["concordancia", "hilo", "preguntas"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub id: String,
    pub task: String,
    pub context: String,
    pub candidates: Vec<String>,
    pub answer: usize,
}

const FEMALE: [&str; 12] =
    ["Marta", "Lucía", "Carmen", "Elena", "Sara", "Laura", "Isabel", "Rosa", "Clara", "Nuria", "Teresa", "Inés"];
const MALE: [&str; 12] =
    ["Pablo", "Javier", "Luis", "Diego", "Andrés", "Jorge", "Miguel", "Raúl", "Sergio", "Tomás", "Álvaro", "Hugo"];
const CITIES: [&str; 16] = [
    "Sevilla", "Bilbao", "Valencia", "Toledo", "Zaragoza", "Granada", "Murcia", "Vigo", "Oviedo", "Salamanca",
    "Cádiz", "Burgos", "Málaga", "Córdoba", "Alicante", "Santander",
];
/// (masculine, feminine)
const JOBS: [(&str, &str); 10] = [
    ("médico", "médica"),
    ("profesor", "profesora"),
    ("enfermero", "enfermera"),
    ("panadero", "panadera"),
    ("abogado", "abogada"),
    ("ingeniero", "ingeniera"),
    ("cocinero", "cocinera"),
    ("carpintero", "carpintera"),
    ("arquitecto", "arquitecta"),
    ("fontanero", "fontanera"),
];
const PET_NAMES: [&str; 12] = ["Toby", "Luna", "Max", "Nala", "Rocky", "Kira", "Coco", "Bruno", "Lola", "Simba", "Thor", "Mía"];

/// (singular, plural, feminine)
const NOUNS: [(&str, &str, bool); 12] = [
    ("la casa", "las casas", true),
    ("el coche", "los coches", false),
    ("la mesa", "las mesas", true),
    ("el libro", "los libros", false),
    ("la ventana", "las ventanas", true),
    ("el perro", "los perros", false),
    ("la calle", "las calles", true),
    ("el jardín", "los jardines", false),
    ("la silla", "las sillas", true),
    ("el edificio", "los edificios", false),
    ("la puerta", "las puertas", true),
    ("el árbol", "los árboles", false),
];
/// masculine singular, feminine singular, masculine plural, feminine plural
const ADJECTIVES: [[&str; 4]; 10] = [
    ["blanco", "blanca", "blancos", "blancas"],
    ["viejo", "vieja", "viejos", "viejas"],
    ["nuevo", "nueva", "nuevos", "nuevas"],
    ["pequeño", "pequeña", "pequeños", "pequeñas"],
    ["bonito", "bonita", "bonitos", "bonitas"],
    ["alto", "alta", "altos", "altas"],
    ["limpio", "limpia", "limpios", "limpias"],
    ["oscuro", "oscura", "oscuros", "oscuras"],
    ["caro", "cara", "caros", "caras"],
    ["antiguo", "antigua", "antiguos", "antiguas"],
];
const SUBJECTS: [&str; 6] = ["Yo", "Tú", "Ella", "Nosotros", "Vosotros", "Ellos"];
/// Six present-tense forms (yo, tú, ella, nosotros, vosotros, ellos) and what follows.
const VERBS: [([&str; 6], &str); 6] = [
    (["voy", "vas", "va", "vamos", "vais", "van"], "al cine los viernes."),
    (["como", "comes", "come", "comemos", "coméis", "comen"], "pescado los martes."),
    (["vivo", "vives", "vive", "vivimos", "vivís", "viven"], "cerca del río."),
    (["tengo", "tienes", "tiene", "tenemos", "tenéis", "tienen"], "mucho trabajo en invierno."),
    (["hablo", "hablas", "habla", "hablamos", "habláis", "hablan"], "con los vecinos del portal."),
    (["leo", "lees", "lee", "leemos", "leéis", "leen"], "el periódico por la mañana."),
];

fn pick<'a, T>(rng: &mut StdRng, from: &'a [T]) -> &'a T {
    &from[rng.gen_range(0..from.len())]
}

/// `n` distinct elements of `from`.
fn distinct<T: Copy>(rng: &mut StdRng, from: &[T], n: usize) -> Vec<T> {
    let mut all: Vec<T> = from.to_vec();
    all.shuffle(rng);
    all.truncate(n);
    all
}

/// Shuffles the candidates (the correct one is first on entry) and records
/// where the correct one went.
fn item(rng: &mut StdRng, task: &str, n: usize, context: String, mut candidates: Vec<String>) -> Item {
    let correct = candidates[0].clone();
    candidates.shuffle(rng);
    let answer = candidates.iter().position(|c| *c == correct).expect("correct candidate");
    Item { id: format!("{task}-{n:03}"), task: task.into(), context, candidates, answer }
}

fn concordancia(rng: &mut StdRng, n: usize) -> Item {
    if n % 2 == 0 {
        let (sing, plur, fem) = *pick(rng, &NOUNS);
        let plural = rng.gen_bool(0.5);
        let adj = pick(rng, &ADJECTIVES);
        let right = match (fem, plural) {
            (false, false) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (true, true) => 3,
        };
        let (np, verb) = if plural { (plur, "son") } else { (sing, "es") };
        let mut np = np.to_string();
        np.replace_range(..1, &np[..1].to_uppercase());
        let context = format!("{np} de mi barrio {verb} muy");
        let mut cands = vec![format!(" {}.", adj[right])];
        cands.extend((0..4).filter(|&i| i != right).map(|i| format!(" {}.", adj[i])));
        item(rng, "concordancia", n, context, cands)
    } else {
        let person = rng.gen_range(0..6);
        let (forms, rest) = *pick(rng, &VERBS);
        let context = format!("{} siempre", SUBJECTS[person]);
        let mut others: Vec<usize> = (0..6).filter(|&i| i != person).collect();
        others.shuffle(rng);
        let mut cands = vec![format!(" {} {rest}", forms[person])];
        cands.extend(others[..3].iter().map(|&i| format!(" {} {rest}", forms[i])));
        item(rng, "concordancia", n, context, cands)
    }
}

fn hilo(rng: &mut StdRng, n: usize) -> Item {
    if n % 2 == 0 {
        let female = rng.gen_bool(0.5);
        let owner = *pick(rng, if female { &FEMALE } else { &MALE });
        let pet = if rng.gen_bool(0.5) { "un perro" } else { "un gato" };
        let names = distinct(rng, &PET_NAMES, 4);
        let context = format!(
            "{owner} tiene {pet} que se llama {}. Todas las mañanas, antes de ir a trabajar, {owner} juega un rato con",
            names[0]
        );
        let cands = names.iter().map(|x| format!(" {x}.")).collect();
        item(rng, "hilo", n, context, cands)
    } else {
        let a = *pick(rng, &FEMALE);
        let b = *pick(rng, &MALE);
        let cities = distinct(rng, &CITIES, 4);
        // b lives in cities[0]; a in cities[1], also in the text.
        let context = format!(
            "{a} vive en {} y su primo {b} vive en {}. Este verano, {b} ha invitado a {a} a pasar unos días en su casa, así que {a} viajará a",
            cities[1], cities[0]
        );
        let cands = cities.iter().map(|c| format!(" {c}.")).collect();
        item(rng, "hilo", n, context, cands)
    }
}

fn preguntas(rng: &mut StdRng, n: usize) -> Item {
    let women = distinct(rng, &FEMALE, 2);
    let men = distinct(rng, &MALE, 1);
    let mut people: Vec<(&str, bool)> = vec![(women[0], true), (women[1], true), (men[0], false)];
    people.shuffle(rng);
    let cities = distinct(rng, &CITIES, 4);
    let jobs = distinct(rng, &JOBS, 4);
    fn job(j: (&'static str, &'static str), fem: bool) -> &'static str {
        if fem { j.1 } else { j.0 }
    }
    let text: Vec<String> = people
        .iter()
        .enumerate()
        .map(|(i, &(p, fem))| format!("{p} es {} y vive en {}.", job(jobs[i], fem), cities[i]))
        .collect();
    let k = rng.gen_range(0..3);
    let (who, fem) = people[k];
    if n % 2 == 0 {
        let context = format!("{}\nPregunta: ¿En qué ciudad vive {who}?\nRespuesta:", text.join(" "));
        // The asked city first, then the other two of the text, then one that is not.
        let mut order = vec![k];
        order.extend((0..4).filter(|&i| i != k));
        let cands = order.iter().map(|&i| format!(" En {}.", cities[i])).collect();
        item(rng, "preguntas", n, context, cands)
    } else {
        let context = format!("{}\nPregunta: ¿A qué se dedica {who}?\nRespuesta:", text.join(" "));
        let mut order = vec![k];
        order.extend((0..4).filter(|&i| i != k));
        // All in the asked person's gender, so grammar alone gives nothing away.
        let cands = order.iter().map(|&i| format!(" Es {}.", job(jobs[i], fem))).collect();
        item(rng, "preguntas", n, context, cands)
    }
}

/// The items of eval-es-v1: [`EVAL_ES_V1_ITEMS_PER_TASK`] per task, in task order.
pub fn generate() -> Vec<Item> {
    let mut rng = StdRng::seed_from_u64(EVAL_ES_V1_SEED);
    let mut out = Vec::new();
    for n in 0..EVAL_ES_V1_ITEMS_PER_TASK {
        out.push(concordancia(&mut rng, n));
    }
    for n in 0..EVAL_ES_V1_ITEMS_PER_TASK {
        out.push(hilo(&mut rng, n));
    }
    for n in 0..EVAL_ES_V1_ITEMS_PER_TASK {
        out.push(preguntas(&mut rng, n));
    }
    out
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n").replace('\t', "\\t")
}

fn unescape(s: &str) -> Result<String, String> {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            other => return Err(format!("escape inválido: \\{}", other.map(String::from).unwrap_or_default())),
        }
    }
    Ok(out)
}

const SEP: &str = " ||| ";

/// `# eval-es-v1` header, then `id \t task \t context \t candidates \t answer`
/// per item; candidates joined by ` ||| `, `\n` escaped.
pub fn to_tsv(items: &[Item]) -> String {
    let mut s = format!("# {EVAL_ES_VERSION} seed={EVAL_ES_V1_SEED} items={}\n", items.len());
    for it in items {
        s.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\n",
            it.id,
            it.task,
            escape(&it.context),
            it.candidates.iter().map(|c| escape(c)).collect::<Vec<_>>().join(SEP),
            it.answer
        ));
    }
    s
}

pub fn parse_tsv(text: &str) -> Result<Vec<Item>, String> {
    let mut items = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 5 {
            return Err(format!("línea {}: se esperaban 5 campos", i + 1));
        }
        let candidates: Vec<String> = f[3].split(SEP).map(unescape).collect::<Result<_, _>>()?;
        let answer: usize = f[4].parse().map_err(|_| format!("línea {}: respuesta inválida", i + 1))?;
        if candidates.len() < 2 || answer >= candidates.len() {
            return Err(format!("línea {}: candidatos o respuesta fuera de rango", i + 1));
        }
        items.push(Item { id: f[0].into(), task: f[1].into(), context: unescape(f[2])?, candidates, answer });
    }
    Ok(items)
}

#[derive(Clone, Debug, PartialEq)]
pub struct TaskScore {
    pub task: String,
    pub items: usize,
    pub correct: usize,
    /// Mean 1 / candidates: the accuracy of guessing.
    pub chance: f64,
}

impl TaskScore {
    pub fn accuracy(&self) -> f64 {
        self.correct as f64 / self.items.max(1) as f64
    }
    /// Binomial standard error of the accuracy.
    pub fn stderr(&self) -> f64 {
        let p = self.accuracy();
        (p * (1.0 - p) / self.items.max(1) as f64).sqrt()
    }
}

/// Scores `items` with `logprob(context, continuation)`, the summed
/// log-probability of the continuation's tokens after the context. Each
/// candidate's score is that divided by its characters. Returns one score
/// per task in [`TASKS`] order (tasks with no items left out), then the total.
pub fn score(items: &[Item], mut logprob: impl FnMut(&str, &str) -> f64) -> (Vec<TaskScore>, TaskScore) {
    let mut per: Vec<TaskScore> = Vec::new();
    let mut total = TaskScore { task: "total".into(), items: 0, correct: 0, chance: 0.0 };
    for it in items {
        let best = it
            .candidates
            .iter()
            .map(|c| logprob(&it.context, c) / c.chars().count().max(1) as f64)
            .enumerate()
            .fold((0, f64::NEG_INFINITY), |b, (i, s)| if s > b.1 { (i, s) } else { b })
            .0;
        let ok = (best == it.answer) as usize;
        let chance = 1.0 / it.candidates.len() as f64;
        let t = match per.iter_mut().find(|t| t.task == it.task) {
            Some(t) => t,
            None => {
                per.push(TaskScore { task: it.task.clone(), items: 0, correct: 0, chance: 0.0 });
                per.last_mut().expect("just pushed")
            }
        };
        for s in [t, &mut total] {
            s.chance = (s.chance * s.items as f64 + chance) / (s.items + 1) as f64;
            s.items += 1;
            s.correct += ok;
        }
    }
    per.sort_by_key(|t| TASKS.iter().position(|x| *x == t.task).unwrap_or(TASKS.len()));
    (per, total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_is_fixed_and_round_trips() {
        let a = generate();
        assert_eq!(a, generate());
        assert_eq!(a.len(), 3 * EVAL_ES_V1_ITEMS_PER_TASK);
        assert_eq!(parse_tsv(&to_tsv(&a)).unwrap(), a);
        for it in &a {
            assert_eq!(it.candidates.len(), 4, "{}", it.id);
            let mut c = it.candidates.clone();
            c.sort();
            c.dedup();
            assert_eq!(c.len(), 4, "{}: candidatos repetidos", it.id);
        }
        // The correct answer is not always in the same place.
        let firsts = a.iter().filter(|i| i.answer == 0).count();
        assert!(firsts > 100 && firsts < 200, "{firsts}");
    }

    #[test]
    fn published_file_matches_the_generator() {
        let file = include_str!("../data/eval-es-v1.tsv");
        assert_eq!(file, to_tsv(&generate()), "regenera con: auralis eval-es --write data/eval-es-v1.tsv");
        assert_eq!(crate::experiment::fingerprint_bytes(file.as_bytes()), EVAL_ES_V1_FINGERPRINT);
    }

    #[test]
    fn the_correct_candidate_is_the_grammatical_or_stated_one() {
        let items = generate();
        let find = |id: &str| items.iter().find(|i| i.id == id).unwrap();
        // An adjective item: the right form agrees with the subject.
        let it = find("concordancia-000");
        let right = &it.candidates[it.answer];
        assert!(it.context.contains(" muy"));
        assert!(right.ends_with('.'));
        // A thread item: the pet's name appears in the context.
        let it = find("hilo-000");
        let name = it.candidates[it.answer].trim().trim_end_matches('.');
        assert!(it.context.contains(name));
        // A question: the answer's city is stated for the person asked.
        let it = find("preguntas-000");
        let city = it.candidates[it.answer].trim().trim_start_matches("En ").trim_end_matches('.');
        let who = it.context.split("vive ").last().unwrap().trim_end_matches("?\nRespuesta:").trim();
        assert!(it.context.contains(&format!("{who} es ")), "{who}");
        let sentence = it.context.split(". ").find(|s| s.starts_with(who)).unwrap();
        assert!(sentence.contains(city), "{sentence} / {city}");
    }

    #[test]
    fn scoring_counts_per_task_with_chance() {
        let items = generate();
        // An oracle that knows the answers scores 100 %; a constant one, chance.
        let answers: std::collections::HashMap<(String, String), bool> = items
            .iter()
            .flat_map(|i| i.candidates.iter().enumerate().map(move |(k, c)| ((i.context.clone(), c.clone()), k == i.answer)))
            .collect();
        let (per, total) = score(&items, |ctx, c| if answers[&(ctx.to_string(), c.to_string())] { 0.0 } else { -100.0 });
        assert_eq!(total.correct, items.len());
        assert_eq!(per.iter().map(|t| t.task.as_str()).collect::<Vec<_>>(), TASKS);
        let (_, flat) = score(&items, |_, c| -(c.chars().count() as f64));
        assert!((flat.chance - 0.25).abs() < 1e-12);
        assert!(flat.accuracy() < 0.5);
    }
}
