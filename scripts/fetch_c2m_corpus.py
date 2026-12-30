#!/usr/bin/env python3
"""Corpus multilingüe de C2 (c2-multi): FineWeb-2, FineWeb y Wikipedia.

Español (la mitad o más), inglés, portugués, francés, italiano, catalán y
gallego, de conjuntos publicados para entrenar modelos, en revisiones
fijadas. Reutiliza las piezas de scripts/fetch_c2_corpus.py (descarga con
sha256, limpieza, deduplicación exacta) y escribe aparte, sin tocar c2-es:

    data/c2m/NNNN.txt          shards de texto (no se versionan)
    data/c2m-sources.tsv       revisión, sha256 y documentos leídos por fichero
    data/c2m-shards.tsv        sha256 de cada shard
    data/c2-multi.dataset      manifest (`auralis dataset build`)

Uso:
    python3 scripts/fetch_c2m_corpus.py [--scale F] [--only es,en,...]
        [--bin target/release/auralis] [--keep-parquet] [--refresh] [--dry-run]

--dry-run solo lista las fuentes y los objetivos. --scale multiplica todos los
objetivos (0.1 para una prueba). Requiere Python 3.10+ y pyarrow.

Reproducibilidad: igual que c2-es. La primera ejecución fija revisiones y
sha256 en data/c2m-sources.tsv; las siguientes los exigen. Mismos parquet,
mismos shards, byte a byte.

Código: no entra todavía. Hace falta una fuente que declare la licencia de
cada fichero (docs/c2-sources.md).
"""

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fetch_c2", HERE / "fetch_c2_corpus.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

ROOT = HERE.parent
DATA = ROOT / "data"
OUT = DATA / "c2m"
SOURCES_TSV = DATA / "c2m-sources.tsv"
SHARDS_TSV = DATA / "c2m-shards.tsv"
MANIFEST = DATA / "c2-multi.dataset"
# Misma caché que c2-es: los parquet en español ya descargados se reutilizan.
CACHE = DATA / "c2-parquet"
SHARD_COUNT = 128

WIKI_LICENSE = "CC BY-SA 4.0 y GFDL (Wikipedia, volcado 2023-11-01)"
FW2_LICENSE = "ODC-By 1.0 (FineWeb-2), sujeto a los términos de uso de Common Crawl"
FW_LICENSE = "ODC-By 1.0 (FineWeb), sujeto a los términos de uso de Common Crawl"

# Secciones finales de Wikipedia que no son prosa, por lengua.
WIKI_TAILS = {
    "es": "Referencias|Notas|Bibliografía|Enlaces externos|Véase también|Fuentes",
    "en": "References|Notes|Bibliography|External links|See also|Sources|Further reading",
    "pt": "Referências|Notas|Bibliografia|Ligações externas|Ver também|Fontes",
    "fr": "Notes et références|Références|Notes|Bibliographie|Liens externes|Voir aussi",
    "it": "Note|Bibliografia|Voci correlate|Collegamenti esterni|Altri progetti",
    "ca": "Referències|Notes|Bibliografia|Enllaços externs|Vegeu també",
    "gl": "Notas|Referencias|Bibliografía|Véxase tamén|Ligazóns externas",
}

# Objetivos en caracteres (unos 7 700 M, del orden de 2 000 M de tokens).
# El español queda por encima de la mitad (ROADMAP, C2).
# (lengua, fuente, repositorio, carpeta, licencia, caracteres, ficheros, min_chars, min_language_score)
PLAN = [
    ("es", "wiki", "wikimedia/wikipedia", "20231101.es", WIKI_LICENSE, 800e6, 13, 500, None),
    ("en", "wiki", "wikimedia/wikipedia", "20231101.en", WIKI_LICENSE, 300e6, 8, 500, None),
    ("pt", "wiki", "wikimedia/wikipedia", "20231101.pt", WIKI_LICENSE, 150e6, 4, 500, None),
    ("fr", "wiki", "wikimedia/wikipedia", "20231101.fr", WIKI_LICENSE, 150e6, 4, 500, None),
    ("it", "wiki", "wikimedia/wikipedia", "20231101.it", WIKI_LICENSE, 120e6, 4, 500, None),
    ("ca", "wiki", "wikimedia/wikipedia", "20231101.ca", WIKI_LICENSE, 150e6, 4, 500, None),
    ("gl", "wiki", "wikimedia/wikipedia", "20231101.gl", WIKI_LICENSE, 100e6, 2, 500, None),
    ("es", "web", "HuggingFaceFW/fineweb-2", "data/spa_Latn/train", FW2_LICENSE, 3100e6, 6, 300, 0.9),
    ("en", "web", "HuggingFaceFW/fineweb", "sample/10BT", FW_LICENSE, 1200e6, 4, 300, 0.9),
    ("pt", "web", "HuggingFaceFW/fineweb-2", "data/por_Latn/train", FW2_LICENSE, 450e6, 2, 300, 0.9),
    ("fr", "web", "HuggingFaceFW/fineweb-2", "data/fra_Latn/train", FW2_LICENSE, 450e6, 2, 300, 0.9),
    ("it", "web", "HuggingFaceFW/fineweb-2", "data/ita_Latn/train", FW2_LICENSE, 330e6, 2, 300, 0.9),
    ("ca", "web", "HuggingFaceFW/fineweb-2", "data/cat_Latn/train", FW2_LICENSE, 250e6, 2, 300, 0.9),
    ("gl", "web", "HuggingFaceFW/fineweb-2", "data/glg_Latn/train", FW2_LICENSE, 150e6, 2, 300, 0.9),
]


def log(*parts):
    print("c2m |", *parts, flush=True)


def key(lang, source):
    return f"{source}-{lang}"


def clean(text, lang, source, min_chars):
    """Como c2-es, con las secciones finales de Wikipedia de cada lengua."""
    if source == "wiki":
        tail = re.compile(r"\n(" + WIKI_TAILS[lang] + r")\s*\n.*\Z", re.S)
        text = tail.sub("\n", base.unicodedata.normalize("NFC", text.replace("\r\n", "\n")))
    saved = base.SOURCES
    base.SOURCES = {"doc": {"min_chars": min_chars}}
    try:
        return base.clean(text, "doc")
    finally:
        base.SOURCES = saved


def read_pins():
    pins = {}
    if SOURCES_TSV.exists():
        for line in SOURCES_TSV.read_text(encoding="utf-8").splitlines():
            if line.startswith("# config "):
                name, config = line[len("# config "):].split(" ", 1)
                pins.setdefault(name, {"files": []})["config"] = config
                continue
            if line.startswith("#") or not line.strip():
                continue
            name, repo, revision, path, size, sha, docs = line.split("\t")
            pin = pins.setdefault(name, {"files": []})
            pin.update(repo=repo, revision=revision)
            pin["files"].append((path, int(size), sha, int(docs)))
    return pins


def resolve(name, repo, folder, pins, refresh, revisions):
    if name in pins and pins[name].get("repo") and not refresh:
        pin = pins[name]
        if pin["repo"] != repo:
            raise SystemExit(f"{SOURCES_TSV}: {name} apunta a {pin['repo']}")
        return pin["revision"], [(p, s, h) for p, s, h, _ in pin["files"]], pin["files"]
    # Una sola revisión por repositorio en toda la construcción.
    if repo not in revisions:
        revisions[repo] = base.fetch_json(f"{base.HF}/api/datasets/{repo}/revision/main")["sha"]
    return revisions[repo], base.list_files(repo, folder, revisions[repo]), None


def plan(args):
    only = set(args.only.split(",")) if args.only else None
    rows = [r for r in PLAN if only is None or r[0] in only]
    return [r[:5] + (r[5] * args.scale,) + r[6:] for r in rows]


def process(args):
    base.CACHE = CACHE
    pins = read_pins()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="c2m-", dir=DATA))
    shards = [open(tmp / f"{i:04d}.txt", "w", encoding="utf-8", newline="\n")
              for i in range(SHARD_COUNT)]
    seen, used, configs, stats, revisions = set(), [], {}, {}, {}
    try:
        # Primero todas las Wikipedias: ante duplicados gana la licencia más clara.
        for lang, source, repo, folder, _lic, limit, spread, min_chars, min_score in plan(args):
            name = key(lang, source)
            revision, files, pinned = resolve(name, repo, folder, pins, args.refresh, revisions)
            config = f"chars={limit:.0f} files={spread}"
            if pinned and pins[name].get("config") != config:
                raise SystemExit(
                    f"{SOURCES_TSV.name} es de otra configuración de {name} "
                    f"({pins[name].get('config', 'sin indicar')}, se pide {config}). "
                    "Usa --refresh para construir de nuevo.")
            configs[name] = config
            spread = max(1, min(spread, len(files)))
            per_file = limit / spread
            log(f"{name}: {repo}@{revision[:12]} {folder} · objetivo {limit / 1e6:.0f} M caracteres")
            chars = kept = dropped = dups = 0
            for index, (path, size, sha) in enumerate(files):
                if not pinned and (chars >= limit or index >= spread):
                    break
                start = chars
                quota = pinned[index][3] if pinned else None
                local = base.download(repo, revision, path, size, sha)
                rows = 0
                for text, score in base.documents(local, min_score is not None):
                    if quota is not None and rows >= quota:
                        break
                    if quota is None and (chars >= limit or chars - start >= per_file):
                        break
                    rows += 1
                    if not text or (min_score is not None and (score or 0) < min_score):
                        dropped += 1
                        continue
                    doc = clean(text, lang, source, min_chars)
                    if doc is None:
                        dropped += 1
                        continue
                    k = base.doc_key(doc)
                    if k in seen:
                        dups += 1
                        continue
                    seen.add(k)
                    shards[int.from_bytes(k[:4], "little") % SHARD_COUNT].write(doc + "\n\n")
                    chars += len(doc) + 2
                    kept += 1
                if quota is not None and rows != quota:
                    raise SystemExit(f"{path}: {rows} documentos, la tabla fija {quota}")
                used.append((name, repo, revision, path, size, sha, rows))
                log(f"  {path}: {rows} documentos leídos · total {chars / 1e6:.0f} M caracteres")
                if not args.keep_parquet:
                    local.unlink()
            stats[name] = (chars, kept, dropped, dups)
            log(f"{name}: {kept} documentos, {chars / 1e6:.0f} M caracteres; "
                f"descartados {dropped}, duplicados {dups}")
            if chars < limit and not pinned:
                log(f"{name}: aviso, la fuente se agotó antes del objetivo")
    finally:
        for f in shards:
            f.close()

    for old in OUT.glob("*.txt"):
        old.unlink()
    for i in range(SHARD_COUNT):
        shutil.move(str(tmp / f"{i:04d}.txt"), OUT / f"{i:04d}.txt")
    tmp.rmdir()

    with open(SOURCES_TSV, "w", encoding="utf-8", newline="\n") as f:
        f.write("# source\trepo\trevision\tpath\tbytes\tsha256\tdocuments_read\n")
        for name, config in configs.items():
            f.write(f"# config {name} {config}\n")
        for row in used:
            f.write("\t".join(map(str, row)) + "\n")
    lines = ["# shard\tbytes\tsha256"]
    for i in range(SHARD_COUNT):
        p = OUT / f"{i:04d}.txt"
        lines.append(f"c2m/{p.name}\t{p.stat().st_size}\t{base.sha256_file(p)}")
    expected = None
    if SHARDS_TSV.exists() and not args.refresh:
        expected = SHARDS_TSV.read_text(encoding="utf-8").splitlines()
    SHARDS_TSV.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    if expected is not None and expected != lines:
        raise SystemExit(f"Los shards no coinciden con {SHARDS_TSV} (git diff lo muestra).")
    return stats


def summary(stats):
    total = sum(s[0] for s in stats.values()) or 1
    by_lang = {}
    for name, s in stats.items():
        lang = name.split("-", 1)[1]
        by_lang[lang] = by_lang.get(lang, 0) + s[0]
    for lang, chars in sorted(by_lang.items(), key=lambda x: -x[1]):
        log(f"  {lang}: {chars / 1e6:.0f} M caracteres ({100 * chars / total:.1f} %)")
    if by_lang.get("es", 0) < 0.5 * total:
        log("aviso: el español queda por debajo de la mitad (ROADMAP, C2)")
    return by_lang


def build_manifest(args, by_lang):
    binary = Path(args.bin)
    if not binary.is_file():
        log(f"sin {binary}: no se escribe el manifest. Compílalo y repite con --manifest-only.")
        return
    name = getattr(args, "name", "c2-multi")
    tokenizer = getattr(args, "tokenizer", "bpe")
    manifest = DATA / f"{name}.dataset"
    mix = ", ".join(f"{lang} {chars / 1e6:.0f} M" for lang, chars in by_lang.items())
    if not mix and manifest != MANIFEST and MANIFEST.exists():
        # The same shards as c2-multi: keep its characters per language.
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            if line.startswith("source=") and "caracteres:" in line:
                mix = line.split("caracteres:", 1)[1].strip()
    mix = mix or "data/c2m-sources.tsv"
    if manifest.exists():
        manifest.unlink()
    command = [
        str(binary), "dataset", "build", name, str(manifest),
        "--source", "Wikipedia (wikimedia/wikipedia 20231101: es, en, pt, fr, it, ca, gl), "
                    "FineWeb-2 (spa, por, fra, ita, cat y glg_Latn) y FineWeb (sample/10BT, inglés), "
                    f"en revisiones fijadas: data/c2m-sources.tsv (scripts/fetch_c2m_corpus.py); caracteres: {mix}",
        "--license", f"{WIKI_LICENSE}; {FW2_LICENSE}; {FW_LICENSE}",
        "--transform", "nfc-normalize:Unicode NFC, CRLF, NUL and BOM removed",
        "--transform", "wiki-strip-tail:Wikipedia reference sections at the end dropped, per language",
        "--transform", "one-paragraph-per-line:whitespace collapsed, documents separated by a blank line",
        "--transform", "filter:min chars wiki 500 web 300, letters >= 60%, repeated lines < 30%, "
                       "FineWeb language_score >= 0.9",
        "--transform", "dedup-exact:normalized text across all languages, every Wikipedia first",
        "--transform", f"shard-by-hash:{SHARD_COUNT} shards by document hash, mixing sources",
        "--split", "0.98,0.01",
        "--bpe-merges", str(args.bpe_merges),
        "--bpe-fit-chars", str(args.bpe_fit_chars),
        "--tokenizer", tokenizer,
    ] + [f"c2m/{i:04d}.txt" for i in range(SHARD_COUNT)]
    subprocess.run(command, check=True)
    log(f"manifest {manifest.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scale", type=float, default=1.0, help="multiplica todos los objetivos")
    parser.add_argument("--only", default="", help="solo estas lenguas, separadas por comas")
    parser.add_argument("--bpe-merges", type=int, default=4000)
    parser.add_argument("--bpe-fit-chars", type=int, default=200_000_000)
    parser.add_argument("--tokenizer", choices=["bpe", "bytebpe"], default="bpe",
                        help="bytebpe: BPE sobre bytes (C3); con --manifest-only y --name, sobre los mismos shards")
    parser.add_argument("--name", default="c2-multi", help="nombre del manifest (data/NOMBRE.dataset)")
    parser.add_argument("--bin", default=str(ROOT / "target" / "release" /
                                             ("auralis.exe" if os.name == "nt" else "auralis")))
    parser.add_argument("--keep-parquet", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="solo listar fuentes y objetivos")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        raise SystemExit("Se necesita Python 3.10 o posterior.")
    if args.dry_run:
        rows = plan(args)
        total = sum(r[5] for r in rows) or 1
        for lang, source, repo, folder, _lic, limit, spread, *_ in rows:
            log(f"{key(lang, source):8} {repo} {folder} · {limit / 1e6:.0f} M caracteres en {spread} ficheros")
        es = sum(r[5] for r in rows if r[0] == "es")
        log(f"total {total / 1e6:.0f} M caracteres; español {100 * es / total:.1f} %")
        return
    if args.manifest_only:
        build_manifest(args, {})
        return
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise SystemExit("Falta pyarrow: python3 -m pip install pyarrow")
    stats = process(args)
    build_manifest(args, summary(stats))


if __name__ == "__main__":
    main()
