#!/usr/bin/env python3
"""Conversaciones en español para C3a (auralis sft, docs/sft.md).

Descarga conjuntos escritos por personas y publicados con licencia libre,
en una revisión fijada, y escribe en el formato de `auralis sft`
data/sft/c3a-es.jsonl (español) y data/sft/c3a-multi.jsonl (las otras
lenguas de C3):

- OpenAssistant oasst2, subconjunto en español
  (bertin-project/oasst2_es_instruct_hf): Apache 2.0.
- MentorES (projecte-aina/MentorES), instrucciones y respuestas escritas a
  mano: CC BY 4.0. Se usan train y validation; test se deja fuera para
  evaluar.
- OpenAssistant oasst2 original (OpenAssistant/oasst2), solo portugués,
  catalán, gallego, francés, italiano e inglés (este, como mucho 4 000): una
  conversación por árbol, con la respuesta mejor valorada en cada turno.
  Apache 2.0.

Uso:
    python3 scripts/fetch_sft_es.py [--refresh] [--max-chars N]

Requiere Python 3.10+ y pyarrow (`python3 -m pip install pyarrow`).

- La primera ejecución fija la revisión y el sha256 de cada fichero en
  data/sft/c3a-es-sources.tsv. Las siguientes usan esa tabla y fallan si un
  fichero no coincide. Con --refresh se toma la revisión actual.
- La salida es determinista: los mismos ficheros dan el mismo JSONL, byte a
  byte. Su sha256 y el recuento quedan en data/sft/c3a-es.txt.
- Se quitan:
  - las conversaciones repetidas, normalizando espacios y mayúsculas;
  - las que no acaban en una respuesta;
  - las más largas que --max-chars;
  - las que contienen un enunciado de eval-es-v1 o de c3a-eval-v1;
  - aquellas en que el asistente se presenta como otro modelo (Open
    Assistant, ChatGPT…), para que Auralis no aprenda otro nombre.
"""

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_DIR = DATA / "sft"
OUT = OUT_DIR / "c3a-es.jsonl"
OUT_MULTI = OUT_DIR / "c3a-multi.jsonl"
SOURCES_TSV = OUT_DIR / "c3a-es-sources.tsv"
REPORT = OUT_DIR / "c3a-es.txt"
CACHE = DATA / "sft-cache"
EVAL_ES = DATA / "eval-es-v1.tsv"
EVAL_C3A = DATA / "c3a-eval-v1.jsonl"
HF = "https://huggingface.co"

SOURCES = {
    "oasst2": {
        "repo": "bertin-project/oasst2_es_instruct_hf",
        "files": ["data/train-00000-of-00001.parquet"],
        "license": "Apache 2.0 (OpenAssistant oasst2, subconjunto en español de bertin-project)",
    },
    "mentor": {
        "repo": "projecte-aina/MentorES",
        "files": ["train.jsonl", "validation.jsonl"],
        "license": "CC BY 4.0 (MentorES, Projecte AINA)",
    },
    "aya": {
        "repo": "CohereForAI/aya_dataset",
        "files": ["data/train-00000-of-00001.parquet"],
        "license": "Apache 2.0 (Aya Dataset, escrito por personas: español)",
    },
    "dolly-es": {
        "repo": "argilla/databricks-dolly-15k-curated-multilingual",
        "files": ["data/es-00000-of-00001-53219c9a687a3a48.parquet"],
        "license": "CC BY-SA 3.0 (Dolly 15k de Databricks, traducido al español por Argilla)",
    },
    "aya-multi": {
        "repo": "CohereForAI/aya_dataset",
        "files": ["data/train-00000-of-00001.parquet"],
        "license": "Apache 2.0 (Aya Dataset: portugués, catalán, gallego, francés, italiano e inglés)",
        "output": "multi",
    },
    "dolly-fr": {
        "repo": "argilla/databricks-dolly-15k-curated-multilingual",
        "files": ["data/fr-00000-of-00001-e703cd094a648a3e.parquet"],
        "license": "CC BY-SA 3.0 (Dolly 15k de Databricks, traducido al francés por Argilla)",
        "output": "multi",
    },
    # The other languages of C3, from the original release (the Spanish part
    # comes from bertin-project above): one best path per conversation tree.
    "oasst2-multi": {
        "repo": "OpenAssistant/oasst2",
        "files": ["2023-11-05_oasst2_ready.messages.jsonl.gz"],
        "license": "Apache 2.0 (OpenAssistant oasst2: pt, ca, gl, fr, it y en)",
        "output": "multi",
    },
}
# Languages of C3 besides Spanish, as oasst2 tags them; English is capped so
# that it does not outweigh the rest.
MULTI_LANGS = {"pt-BR": "pt", "pt": "pt", "ca": "ca", "gl": "gl", "fr": "fr", "it": "it", "en": "en"}
MULTI_CAP = {"en": 4000}

OTHER_MODEL = re.compile(
    r"open ?assistant|laion|chat ?gpt|openai|gpt-?[34]|\bllama\b|\bbard\b|modelo de lenguaje entrenado por",
    re.I,
)


def log(*parts):
    print("sft |", *parts, flush=True)


def fetch_json(url):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "auralis-sft"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 4:
                raise SystemExit(f"No se pudo leer {url}: {exc}")
            time.sleep(2 ** attempt)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_info(repo, revision, path):
    """Tamaño y sha256 (LFS) de un fichero en una revisión."""
    folder = path.rsplit("/", 1)[0] if "/" in path else ""
    items = fetch_json(f"{HF}/api/datasets/{repo}/tree/{revision}/{folder}".rstrip("/"))
    for i in items:
        if i.get("path") == path:
            return i["size"], i.get("lfs", {}).get("oid", "")
    raise SystemExit(f"{repo}@{revision}: no existe {path}")


def download(repo, revision, path, size, sha):
    dest = CACHE / repo.replace("/", "__") / revision / path
    if dest.exists() and dest.stat().st_size == size and (not sha or sha256_file(dest) == sha):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{HF}/datasets/{repo}/resolve/{revision}/{path}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "auralis-sft"})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read()
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == 5:
                raise SystemExit(f"No se pudo descargar {url}: {exc}")
            log(f"  {path}: corte ({exc}); reintento {attempt + 1}")
            time.sleep(2 ** attempt)
    if len(body) != size:
        raise SystemExit(f"{path}: {len(body)} bytes, se esperaban {size}")
    got = hashlib.sha256(body).hexdigest()
    if sha and got != sha:
        raise SystemExit(f"{path}: sha256 {got} no coincide con {sha}")
    dest.write_bytes(body)
    return dest


def read_pins():
    pins = {}
    if SOURCES_TSV.exists():
        for line in SOURCES_TSV.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("#"):
                continue
            source, repo, revision, path, size, sha = line.split("\t")
            pins.setdefault(source, []).append((repo, revision, path, int(size), sha))
    return pins


def resolve(source, pins, refresh):
    """[(repo, revision, path, size, sha)] de una fuente, fijados o nuevos."""
    spec = SOURCES[source]
    if source in pins and not refresh:
        got = pins[source]
        if [p for _, _, p, _, _ in got] != spec["files"] or any(r != spec["repo"] for r, *_ in got):
            raise SystemExit(f"{SOURCES_TSV}: {source} no coincide con el script; usa --refresh")
        return got
    revision = fetch_json(f"{HF}/api/datasets/{spec['repo']}/revision/main")["sha"]
    return [(spec["repo"], revision, p, *file_info(spec["repo"], revision, p)) for p in spec["files"]]


def clean(text):
    text = unicodedata.normalize("NFC", str(text or ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", text).strip()


def oasst_rows(path):
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["instruction", "lang"])
    for msgs, lang in zip(table.column("instruction").to_pylist(), table.column("lang").to_pylist()):
        if lang not in (None, "es"):
            continue
        out = []
        for m in msgs or []:
            role = m.get("role")
            if role not in ("system", "user", "assistant"):
                out = None
                break
            out.append({"role": role, "content": clean(m.get("content"))})
        if out:
            yield out


def mentor_rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            instruction, context, response = clean(r.get("instruction")), clean(r.get("context")), clean(r.get("response"))
            if not instruction or not response:
                continue
            user = f"{instruction}\n\nContexto: {context}" if context else instruction
            yield [{"role": "user", "content": user}, {"role": "assistant", "content": response}]


def oasst_tree_rows(path):
    """One conversation per message tree of oasst2: from the root, the best
    ranked reply of the assistant and the first follow-up of the user,
    until the tree ends; ends on an assistant reply. Yields (lang, msgs)
    in a fixed order (by tree id hash), capped per language."""
    import gzip

    nodes, children = {}, {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if m.get("deleted") or m.get("review_result") is False:
                continue
            nodes[m["message_id"]] = m
            children.setdefault(m.get("parent_id"), []).append(m)
    order = lambda m: (m.get("rank") if m.get("rank") is not None else 1e9, m.get("created_date") or "", m["message_id"])
    roots = [m for m in children.get(None, []) if m.get("role") == "prompter" and m.get("lang") in MULTI_LANGS]
    roots.sort(key=lambda m: hashlib.sha256(m["message_id"].encode()).hexdigest())
    taken = {}
    for root in roots:
        lang = MULTI_LANGS[root["lang"]]
        if taken.get(lang, 0) >= MULTI_CAP.get(lang, 10 ** 9):
            continue
        msgs, node = [], root
        while node is not None:
            role = "user" if node["role"] == "prompter" else "assistant"
            msgs.append({"role": role, "content": clean(node.get("text"))})
            kids = sorted(children.get(node["message_id"], []), key=order)
            node = kids[0] if kids else None
        while msgs and msgs[-1]["role"] != "assistant":
            msgs.pop()
        if msgs:
            taken[lang] = taken.get(lang, 0) + 1
            yield lang, msgs


AYA_MULTI = {"por": "pt", "cat": "ca", "glg": "gl", "fra": "fr", "ita": "it", "eng": "en"}
AYA_CAP = {"eng": 4000}


def aya_rows(path, langs):
    """Aya: one prompt and its human-written completion."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["inputs", "targets", "language_code"])
    taken = {}
    for q, a, lang in zip(t.column("inputs").to_pylist(), t.column("targets").to_pylist(), t.column("language_code").to_pylist()):
        if lang not in langs:
            continue
        if taken.get(lang, 0) >= AYA_CAP.get(lang, 10 ** 9):
            continue
        taken[lang] = taken.get(lang, 0) + 1
        yield [{"role": "user", "content": clean(q)}, {"role": "assistant", "content": clean(a)}]


def dolly_rows(path):
    """Dolly (translated): instruction, optional context and response."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["instruction", "context", "response"])
    for q, c, a in zip(t.column("instruction").to_pylist(), t.column("context").to_pylist(), t.column("response").to_pylist()):
        q, c, a = clean(q), clean(c), clean(a)
        if not q or not a:
            continue
        yield [{"role": "user", "content": f"{q}\n\nContexto: {c}" if c else q}, {"role": "assistant", "content": a}]


READERS = {"oasst2": oasst_rows, "mentor": mentor_rows,
           "aya": lambda p: aya_rows(p, {"spa"}), "aya-multi": lambda p: aya_rows(p, set(AYA_MULTI)),
           "dolly-es": dolly_rows, "dolly-fr": dolly_rows,
           "oasst2-multi": lambda p: (m for _, m in oasst_tree_rows(p))}


def valid(msgs):
    """El mismo contrato que auralis sft: system solo primero, turnos que
    alternan empezando por el usuario y acaban en el asistente."""
    turns = [m for m in msgs if m["role"] != "system"]
    if any(m["role"] == "system" for m in msgs[1:]) or not turns:
        return False
    if any(not m["content"] for m in msgs):
        return False
    for i, m in enumerate(turns):
        if m["role"] != ("user" if i % 2 == 0 else "assistant"):
            return False
    return turns[-1]["role"] == "assistant"


def key(msgs):
    return " ".join(" ".join(m["content"].lower().split()) for m in msgs)


def eval_prompts():
    prompts = []
    if EVAL_ES.exists():
        for line in EVAL_ES.read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) >= 3 and len(parts[2].strip()) >= 20:
                prompts.append(" ".join(parts[2].lower().split()))
    if EVAL_C3A.exists():
        for line in EVAL_C3A.read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            p = json.loads(line).get("prompt", "")
            if len(p.strip()) >= 20:
                prompts.append(" ".join(p.lower().split()))
    return prompts


def build(args):
    pins = read_pins()
    prompts = eval_prompts()
    seen = {"es": set(), "multi": set()}
    outputs = {"es": [], "multi": []}
    used, stats = [], {}
    for source in SOURCES:
        group = SOURCES[source].get("output", "es")
        rows = outputs[group]
        files = resolve(source, pins, args.refresh)
        s = stats.setdefault(source, {"read": 0, "kept": 0, "invalid": 0, "long": 0, "dup": 0, "eval": 0, "identity": 0})
        for repo, revision, path, size, sha in files:
            log(f"{source}: {repo}@{revision[:12]} {path}")
            local = download(repo, revision, path, size, sha)
            used.append((source, repo, revision, path, size, sha or sha256_file(local)))
            for msgs in READERS[source](local):
                s["read"] += 1
                if not valid(msgs):
                    s["invalid"] += 1
                    continue
                if sum(len(m["content"]) for m in msgs) > args.max_chars:
                    s["long"] += 1
                    continue
                if any(OTHER_MODEL.search(m["content"]) for m in msgs if m["role"] == "assistant"):
                    s["identity"] += 1
                    continue
                k = key(msgs)
                if any(p in k for p in prompts):
                    s["eval"] += 1
                    continue
                if k in seen[group]:
                    s["dup"] += 1
                    continue
                seen[group].add(k)
                s["kept"] += 1
                rows.append(json.dumps({"messages": msgs}, ensure_ascii=False, sort_keys=True))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {"es": OUT, "multi": OUT_MULTI}
    for group, path in files.items():
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(r + "\n" for r in outputs[group]))
    with open(SOURCES_TSV, "w", encoding="utf-8") as f:
        f.write("# source\trepo\trevision\tpath\tbytes\tsha256\n")
        for u in used:
            f.write("\t".join(str(x) for x in u) + "\n")
    lines = [f"{path.name}\tconversations={len(outputs[g])}\tbytes={path.stat().st_size}\tsha256={sha256_file(path)}"
             for g, path in files.items()]
    for source, s in stats.items():
        lines.append(f"{source}\t" + "\t".join(f"{k}={v}" for k, v in s.items()) + f"\tlicense={SOURCES[source]['license']}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines:
        log(line.replace("\t", " "))
    return outputs["es"] + outputs["multi"], stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="tomar la revisión actual de cada fuente")
    ap.add_argument("--max-chars", type=int, default=6000, help="longitud máxima de una conversación")
    args = ap.parse_args()
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise SystemExit("Falta pyarrow: python3 -m pip install pyarrow")
    build(args)


if __name__ == "__main__":
    sys.exit(main())
