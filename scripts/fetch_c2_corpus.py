#!/usr/bin/env python3
"""Corpus de C2 en español: FineWeb-2 (spa_Latn) y Wikipedia en español.

Descarga los parquet publicados en Hugging Face en una revisión fijada, filtra
y deduplica los documentos y escribe shards de texto en data/c2/ con el
manifest data/c2-es.dataset (`auralis dataset build`).

Uso:
    python3 scripts/fetch_c2_corpus.py [--chars-wiki N] [--chars-web N]
        [--bin target/release/auralis] [--keep-parquet] [--dry-run]

Requiere Python 3.10+ y pyarrow (`python3 -m pip install pyarrow`).

Reproducibilidad:
- La primera ejecución fija la revisión de cada repositorio y el sha256 de
  cada parquet en data/c2-sources.tsv. Las siguientes usan esa tabla y fallan
  si un fichero no coincide. Pasa --refresh para tomar la revisión actual.
- El orden de lectura, los filtros y el reparto en shards son deterministas:
  los mismos parquet dan los mismos shards, byte a byte. Su sha256 queda en
  data/c2-shards.tsv.

Política de datos (ROADMAP, C2): solo conjuntos publicados para entrenar
modelos con su procedencia documentada. No se rastrea la web.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "c2"
SOURCES_TSV = DATA / "c2-sources.tsv"
SHARDS_TSV = DATA / "c2-shards.tsv"
MANIFEST = DATA / "c2-es.dataset"
CACHE = DATA / "c2-parquet"
HF = "https://huggingface.co"

# Cada fuente: repositorio de Hugging Face, carpeta de los parquet y licencia.
SOURCES = {
    "wiki": {
        "repo": "wikimedia/wikipedia",
        "folder": "20231101.es",
        "license": "CC BY-SA 4.0 y GFDL (Wikipedia en español, volcado 2023-11-01)",
        "min_chars": 500,
    },
    "web": {
        "repo": "HuggingFaceFW/fineweb-2",
        "folder": "data/spa_Latn/train",
        "license": "ODC-By 1.0 (FineWeb-2), sujeto a los términos de uso de Common Crawl",
        "min_chars": 300,
        # FineWeb-2 ya filtra y deduplica por idioma; esto solo endurece.
        "min_language_score": 0.9,
    },
}

SHARD_COUNT = 64
# Wikipedia: las secciones de referencias no son prosa.
WIKI_TAIL = re.compile(
    r"\n(Referencias|Notas|Bibliografía|Enlaces externos|Véase también|Fuentes)\s*\n.*\Z",
    re.S,
)
LETTER = re.compile(r"[^\W\d_]", re.U)


def log(*parts):
    print("c2 |", *parts, flush=True)


def fetch_json(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(
                    url, headers={"User-Agent": "auralis-c2-corpus"}), timeout=60) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == 4:
                raise SystemExit(f"No se pudo leer {url}: {exc}")
            time.sleep(2 ** attempt)


def list_files(repo, folder, revision):
    """Parquet de una carpeta, en orden, con tamaño y sha256 (LFS)."""
    url = f"{HF}/api/datasets/{repo}/tree/{revision}/{folder}"
    items = fetch_json(url)
    files = [i for i in items if i.get("type") == "file" and i["path"].endswith(".parquet")]
    files.sort(key=lambda i: i["path"])
    return [(i["path"], i["size"], i.get("lfs", {}).get("oid", "")) for i in files]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(repo, revision, path, size, sha):
    """Descarga con reanudación y comprueba el sha256."""
    dest = CACHE / repo.replace("/", "__") / path
    if dest.exists() and dest.stat().st_size == size and sha256_file(dest) == sha:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    url = f"{HF}/datasets/{repo}/resolve/{revision}/{path}"
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        req = urllib.request.Request(url, headers={
            "User-Agent": "auralis-c2-corpus", "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:
                    f.truncate(0)
                last = time.monotonic()
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    if time.monotonic() - last > 30:
                        log(f"  {path}: {f.tell() / 1e9:.2f} / {size / 1e9:.2f} GB")
                        last = time.monotonic()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            log(f"  {path}: corte ({exc}); reintento {attempt + 1}")
            time.sleep(min(60, 2 ** attempt))
    if not part.exists() or part.stat().st_size != size:
        raise SystemExit(f"No se pudo descargar {url}")
    got = sha256_file(part)
    if sha and got != sha:
        part.unlink()
        raise SystemExit(f"{path}: sha256 {got} no coincide con {sha}")
    part.replace(dest)
    return dest


def clean(text, source):
    """Normaliza un documento; None si no pasa los filtros."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "").replace("\ufeff", "")
    if source == "wiki":
        text = WIKI_TAIL.sub("\n", text)
    # Un párrafo por línea, sin líneas vacías dentro del documento.
    lines = [" ".join(line.split()) for line in text.split("\n")]
    lines = [line for line in lines if line]
    text = "\n".join(lines)
    if len(text) < SOURCES[source]["min_chars"]:
        return None
    letters = len(LETTER.findall(text))
    if letters < 0.6 * len(text):
        return None
    # Líneas repetidas dentro del documento (menús, plantillas).
    if len(lines) >= 4 and len(set(lines)) < 0.7 * len(lines):
        return None
    return text


def doc_key(text):
    """Huella para deduplicar: minúsculas, solo letras y dígitos."""
    norm = re.sub(r"\W+", " ", text.lower()).strip()
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()


def shard_of(key):
    return int.from_bytes(key[:4], "little") % SHARD_COUNT


def documents(path, scored):
    """(texto, language_score) de un parquet, en orden de filas."""
    import pyarrow.parquet as pq
    columns = ["text"] + (["language_score"] if scored else [])
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=4096):
        texts = batch.column("text").to_pylist()
        scores = batch.column("language_score").to_pylist() if scored else [1.0] * len(texts)
        yield from zip(texts, scores)


def read_pins():
    pins = {}
    if SOURCES_TSV.exists():
        for line in SOURCES_TSV.read_text(encoding="utf-8").splitlines():
            if line.startswith("# config "):
                source, config = line[len("# config "):].split(" ", 1)
                pins.setdefault(source, {"files": []})["config"] = config
                continue
            if line.startswith("#") or not line.strip():
                continue
            source, repo, revision, path, size, sha, docs = line.split("\t")
            pin = pins.setdefault(source, {"files": []})
            pin.update(repo=repo, revision=revision)
            pin["files"].append((path, int(size), sha, int(docs)))
    return pins


def resolve(source, pins, refresh):
    spec = SOURCES[source]
    if source in pins and pins[source].get("repo") and not refresh:
        pin = pins[source]
        if pin["repo"] != spec["repo"]:
            raise SystemExit(f"{SOURCES_TSV}: {source} apunta a {pin['repo']}")
        return pin["revision"], [(p, s, h) for p, s, h, _ in pin["files"]], pin["files"]
    revision = fetch_json(f"{HF}/api/datasets/{spec['repo']}/revision/main")["sha"]
    return revision, list_files(spec["repo"], spec["folder"], revision), None


def process(args):
    pins = read_pins()
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="c2-", dir=DATA))
    shards = [open(tmp / f"{i:04d}.txt", "w", encoding="utf-8", newline="\n")
              for i in range(SHARD_COUNT)]
    seen = set()
    used_rows = []
    configs = {}
    stats = {}
    try:
        # Primero Wikipedia: ante duplicados gana la fuente con licencia más clara.
        for source, limit, spread in (("wiki", args.chars_wiki, args.files_wiki),
                                      ("web", args.chars_web, args.files_web)):
            spec = SOURCES[source]
            revision, files, pinned = resolve(source, pins, args.refresh)
            # Repartir el objetivo entre los primeros `spread` ficheros da más
            # variedad que vaciar el primero (Wikipedia va ordenada por id).
            config = f"chars={limit:.0f} files={spread}"
            if pinned and pins[source].get("config") != config:
                raise SystemExit(
                    f"{SOURCES_TSV.name} es de otra configuración de {source} "
                    f"({pins[source].get('config', 'sin indicar')}, se pide {config}). "
                    "Usa --refresh para construir de nuevo.")
            configs[source] = config
            spread = max(1, min(spread, len(files)))
            per_file = limit / spread
            log(f"{source}: {spec['repo']}@{revision[:12]} · objetivo {limit / 1e6:.0f} M caracteres")
            chars = kept = dropped = dups = 0
            for index, (path, size, sha) in enumerate(files):
                if not pinned and (chars >= limit or index >= spread):
                    break
                start = chars
                # Con la tabla fijada se leen exactamente los mismos documentos.
                quota = pinned[index][3] if pinned else None
                local = download(spec["repo"], revision, path, size, sha)
                rows = 0
                for text, score in documents(local, "min_language_score" in spec):
                    if quota is not None and rows >= quota:
                        break
                    if quota is None and (chars >= limit or chars - start >= per_file):
                        break
                    rows += 1
                    if not text or (score if score is not None else 0) < spec.get("min_language_score", 0):
                        dropped += 1
                        continue
                    doc = clean(text, source)
                    if doc is None:
                        dropped += 1
                        continue
                    key = doc_key(doc)
                    if key in seen:
                        dups += 1
                        continue
                    seen.add(key)
                    shards[shard_of(key)].write(doc + "\n\n")
                    chars += len(doc) + 2
                    kept += 1
                if quota is not None and rows != quota:
                    raise SystemExit(f"{path}: {rows} documentos, la tabla fija {quota}")
                used_rows.append((source, spec["repo"], revision, path, size, sha, rows))
                log(f"  {path}: {rows} documentos leídos · total {chars / 1e6:.0f} M caracteres")
                if not args.keep_parquet:
                    local.unlink()
            stats[source] = (chars, kept, dropped, dups)
            log(f"{source}: {kept} documentos, {chars / 1e6:.0f} M caracteres; "
                f"descartados {dropped}, duplicados {dups}")
            if chars < limit and not pinned:
                log(f"{source}: aviso, la fuente se agotó antes del objetivo")
    finally:
        for f in shards:
            f.close()

    # Sustituir los shards solo al terminar bien.
    for old in OUT.glob("*.txt"):
        old.unlink()
    for i in range(SHARD_COUNT):
        shutil.move(str(tmp / f"{i:04d}.txt"), OUT / f"{i:04d}.txt")
    tmp.rmdir()

    with open(SOURCES_TSV, "w", encoding="utf-8", newline="\n") as f:
        f.write("# source\trepo\trevision\tpath\tbytes\tsha256\tdocuments_read\n")
        for source, config in configs.items():
            f.write(f"# config {source} {config}\n")
        for row in used_rows:
            f.write("\t".join(map(str, row)) + "\n")
    lines = ["# shard\tbytes\tsha256"]
    for i in range(SHARD_COUNT):
        p = OUT / f"{i:04d}.txt"
        lines.append(f"c2/{p.name}\t{p.stat().st_size}\t{sha256_file(p)}")
    expected = None
    if SHARDS_TSV.exists() and not args.refresh:
        expected = SHARDS_TSV.read_text(encoding="utf-8").splitlines()
    SHARDS_TSV.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    if expected is not None and expected != lines:
        raise SystemExit(f"Los shards no coinciden con {SHARDS_TSV} (git diff lo muestra).")
    return stats


def build_manifest(args, stats):
    binary = Path(args.bin)
    if not binary.is_file():
        log(f"sin {binary}: no se escribe el manifest. Compílalo y repite con --manifest-only.")
        return
    name = getattr(args, "name", "c2-es")
    tokenizer = getattr(args, "tokenizer", "bpe")
    manifest = DATA / f"{name}.dataset"
    if manifest.exists():
        manifest.unlink()
    wiki, web = stats.get("wiki", (0,)), stats.get("web", (0,))
    command = [
        str(binary), "dataset", "build", name, str(manifest),
        "--source", "Wikipedia en español (wikimedia/wikipedia 20231101.es) y FineWeb-2 spa_Latn "
                    "(HuggingFaceFW/fineweb-2), en revisiones fijadas: data/c2-sources.tsv "
                    "(scripts/fetch_c2_corpus.py)",
        "--license", SOURCES["wiki"]["license"] + "; " + SOURCES["web"]["license"],
        "--transform", "nfc-normalize:Unicode NFC, CRLF, NUL and BOM removed",
        "--transform", "wiki-strip-tail:Wikipedia reference sections at the end dropped",
        "--transform", "one-paragraph-per-line:whitespace collapsed, documents separated by a blank line",
        "--transform", f"filter:min chars wiki {SOURCES['wiki']['min_chars']} web "
                       f"{SOURCES['web']['min_chars']}, letters >= 60%, repeated lines < 30%, "
                       f"FineWeb-2 language_score >= {SOURCES['web']['min_language_score']}",
        "--transform", "dedup-exact:normalized text, Wikipedia first",
        "--transform", f"shard-by-hash:{SHARD_COUNT} shards by document hash, mixing sources",
        "--split", "0.98,0.01",
        "--bpe-merges", str(args.bpe_merges),
        "--bpe-fit-chars", str(args.bpe_fit_chars),
        "--tokenizer", tokenizer,
    ] + [f"c2/{i:04d}.txt" for i in range(SHARD_COUNT)]
    subprocess.run(command, check=True)
    log(f"manifest {manifest.name} (wiki {wiki[0] / 1e6:.0f} M, web {web[0] / 1e6:.0f} M caracteres)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    # Unos 3 000 M caracteres: lo que cabe con holgura en 16 GB al entrenar.
    parser.add_argument("--chars-wiki", type=float, default=800e6)
    parser.add_argument("--chars-web", type=float, default=2200e6)
    parser.add_argument("--files-wiki", type=int, default=13, help="repartir entre N ficheros")
    parser.add_argument("--files-web", type=int, default=4, help="repartir entre N ficheros")
    parser.add_argument("--bpe-merges", type=int, default=4000)
    # Con 16 GB: el BPE se ajusta sobre los primeros 100 M caracteres de train
    # (los shards ya mezclan las fuentes) y codifica el resto por trozos.
    parser.add_argument("--bpe-fit-chars", type=int, default=100_000_000)
    parser.add_argument("--bin", default=str(ROOT / "target" / "release" /
                                             ("auralis.exe" if os.name == "nt" else "auralis")))
    parser.add_argument("--keep-parquet", action="store_true", help="no borrar los parquet descargados")
    parser.add_argument("--refresh", action="store_true", help="tomar la revisión actual de cada fuente")
    parser.add_argument("--manifest-only", action="store_true", help="solo escribir el manifest")
    parser.add_argument("--tokenizer", choices=["bpe", "bytebpe"], default="bpe",
                        help="bytebpe: BPE sobre bytes (C3); con --manifest-only y --name, sobre los mismos shards")
    parser.add_argument("--name", default="c2-es", help="nombre del manifest (data/NOMBRE.dataset)")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        raise SystemExit("Se necesita Python 3.10 o posterior.")
    if args.manifest_only:
        build_manifest(args, {})
        return
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise SystemExit("Falta pyarrow: python3 -m pip install pyarrow")
    stats = process(args)
    build_manifest(args, stats)


if __name__ == "__main__":
    main()
