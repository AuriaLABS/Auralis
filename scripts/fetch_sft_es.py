#!/usr/bin/env python3
"""Conversaciones en español para C3a (auralis sft, docs/sft.md).

Descarga dos conjuntos escritos por personas y publicados con licencia libre,
en una revisión fijada, y escribe data/sft/c3a-es.jsonl en el formato de
`auralis sft`:

- OpenAssistant oasst2, subconjunto en español
  (bertin-project/oasst2_es_instruct_hf): Apache 2.0.
- MentorES (projecte-aina/MentorES), instrucciones y respuestas escritas a
  mano: CC BY 4.0. Se usan train y validation; test se deja fuera para
  evaluar.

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
}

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


READERS = {"oasst2": oasst_rows, "mentor": mentor_rows}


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
    seen = set()
    rows, used, stats = [], [], {}
    for source in SOURCES:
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
                if k in seen:
                    s["dup"] += 1
                    continue
                seen.add(k)
                s["kept"] += 1
                rows.append(json.dumps({"messages": msgs}, ensure_ascii=False, sort_keys=True))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    with open(SOURCES_TSV, "w", encoding="utf-8") as f:
        f.write("# source\trepo\trevision\tpath\tbytes\tsha256\n")
        for u in used:
            f.write("\t".join(str(x) for x in u) + "\n")
    lines = [f"c3a-es.jsonl\tconversations={len(rows)}\tbytes={OUT.stat().st_size}\tsha256={sha256_file(OUT)}"]
    for source, s in stats.items():
        lines.append(f"{source}\t" + "\t".join(f"{k}={v}" for k, v in s.items()) + f"\tlicense={SOURCES[source]['license']}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines:
        log(line.replace("\t", " "))
    return rows, stats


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
