#!/usr/bin/env python3
"""c2-multi con el rastreo propio (c2-multi-crawl): c2-multi tal cual, más
las páginas del rastreo de Auralis-Crawl que no están ya en él.

c2-multi no se toca. Se añaden sus 128 shards, alternados con 128 del
rastreo, en un manifest nuevo:

    data/c2m-crawl/NNNN.txt        shards del rastreo (no se versionan)
    data/c2m-crawl-sources.tsv     WARC usados (tamaño y sha256), commit de
                                   Auralis-Crawl y sha256 del modelo de idioma
    data/c2m-crawl-shards.tsv      sha256 de cada shard
    data/c2-multi-crawl.dataset    manifest (`auralis dataset build`)

Pasos (con el ejecutable de Auralis-Crawl):

1. Sitios terminados del rastreo: los que tienen `HOST.fin` con `ok N` y
   N > 0. Los que siguen en marcha no entran: sus WARC aún crecen.
2. `auralis-crawl batch`: contenido principal, noai y TDM, calidad, idioma
   con el modelo propio, datos personales borrados.
3. `auralis-crawl textsig` sobre los shards de c2-multi y `dedup --against`:
   se quita lo que se parece (MinHash) a algo de c2-multi y los duplicados
   dentro del rastreo. c2-multi tiene prioridad.
4. La misma limpieza que la web de c2-multi (NFC, un párrafo por línea,
   300 caracteres, letras >= 60 %, líneas repetidas < 30 %) y reparto en
   128 shards por huella del texto.
5. Manifest con c2m/i y c2m-crawl/i alternados: el principio (con el que se
   ajusta el BPE) y el final (validación y test) mezclan las dos partes en
   proporción.

Reproducibilidad: la primera ejecución fija en data/c2m-crawl-sources.tsv
los WARC y sus sha256; las siguientes usan esos mismos WARC (aunque el
rastreo haya seguido) y fallan si alguno cambió. --refresh toma los sitios
terminados de ahora. Los WARC solo están en la máquina que rastreó: el
repositorio guarda la lista, no el texto (docs/c2-sources.md).

Uso:
    python3 scripts/build_c2m_crawl.py --rastreo D:/crawl/rastreo \\
        --crawl-bin ../crawl-repo/target/release/auralis-crawl \\
        --langid D:/crawl/idioma.alid [--jobs 4] [--refresh] [--manifest-only]
"""

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fetch_c2", HERE / "fetch_c2_corpus.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

ROOT = HERE.parent
DATA = ROOT / "data"
C2M = DATA / "c2m"
C2M_SHARDS_TSV = DATA / "c2m-shards.tsv"
OUT = DATA / "c2m-crawl"
SOURCES_TSV = DATA / "c2m-crawl-sources.tsv"
SHARDS_TSV = DATA / "c2m-crawl-shards.tsv"
MANIFEST = DATA / "c2-multi-crawl.dataset"
SHARD_COUNT = 128
LANGS = "es,en,pt,ca,gl,fr,it"
MIN_CHARS = 300

CRAWL_LICENSE = ("rastreo propio con Auralis-Crawl: cada página con la licencia de su autor, "
                 "respetando robots.txt, TDMRep y noai; el texto no se redistribuye")
WARC_NAME = re.compile(r"^(?P<host>.+)-\d{5}\.warc\.gz$")


def log(*parts):
    print(*parts, flush=True)


def finished_sites(rastreo):
    """Hosts terminados con páginas: `HOST.fin` que empieza por `ok N`, N > 0."""
    hosts = set()
    for fin in rastreo.glob("*.fin"):
        mark = fin.read_text(encoding="utf-8", errors="replace").split()
        if len(mark) >= 2 and mark[0] == "ok" and mark[1].isdigit() and int(mark[1]) > 0:
            hosts.add(fin.name[:-len(".fin")])
    return hosts


def select_warcs(rastreo):
    """WARC de los sitios terminados, ordenados por nombre."""
    hosts = finished_sites(rastreo)
    out = []
    for p in rastreo.glob("*.warc.gz"):
        m = WARC_NAME.match(p.name)
        if m and m.group("host") in hosts:
            out.append(p.name)
    return sorted(out)


def read_pins():
    config, rows = {}, []
    if not SOURCES_TSV.exists():
        return config, rows
    for line in SOURCES_TSV.read_text(encoding="utf-8").splitlines():
        if line.startswith("# config "):
            k, _, v = line[len("# config "):].partition("=")
            config[k] = v
        elif line and not line.startswith("#"):
            name, size, sha = line.split("\t")
            rows.append((name, int(size), sha))
    return config, rows


def write_pins(config, rows):
    with open(SOURCES_TSV, "w", encoding="utf-8", newline="\n") as f:
        f.write("# warc\tbytes\tsha256\n")
        for k, v in config.items():
            f.write(f"# config {k}={v}\n")
        for row in rows:
            f.write("\t".join(map(str, row)) + "\n")


def crawl_commit(binary):
    """Commit del repositorio de Auralis-Crawl del que sale el ejecutable."""
    repo = Path(binary).resolve().parents[2]
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def c2m_shards():
    if not C2M_SHARDS_TSV.exists():
        raise SystemExit(f"Falta {C2M_SHARDS_TSV.name}: construye antes c2-multi "
                         "(scripts/fetch_c2m_corpus.py).")
    names = [line.split("\t")[0] for line in C2M_SHARDS_TSV.read_text(encoding="utf-8").splitlines()
             if line and not line.startswith("#")]
    missing = [n for n in names if not (DATA / n).is_file()]
    if missing or len(names) != SHARD_COUNT:
        raise SystemExit(f"c2-multi incompleto: faltan {len(missing)} de {len(names)} shards")
    return [DATA / n for n in names]


BATCH_SUFFIXES = (".jsonl", ".sig", ".done", ".jsonl.tmp", ".sig.tmp", ".done.tmp")


def batch_stem(name):
    """Nombre del WARC al que pertenece un fichero de batch (NOMBRE.jsonl…)."""
    for suffix in sorted(BATCH_SUFFIXES, key=len, reverse=True):
        if name.endswith(suffix):
            return name[:-len(suffix)] + ".warc.gz"
    return None


def prepare_batch_dir(work, warcs, hashes):
    """Deja en `work` solo los resultados de estos WARC con este contenido:
    lo de WARC que ya no están en la lista o que cambiaron se borra, y batch
    lo repite. dedup lee todo el directorio, así que no puede quedar nada más."""
    work.mkdir(parents=True, exist_ok=True)
    seen_file = work.parent / "batch-warcs.tsv"
    before = {}
    if seen_file.exists():
        for line in seen_file.read_text(encoding="utf-8").splitlines():
            name, sha = line.split("\t")
            before[name] = sha
    for p in work.iterdir():
        warc = batch_stem(p.name)
        if warc is None or warc not in hashes or before.get(warc) != hashes[warc]:
            p.unlink()
    seen_file.write_text("".join(f"{w}\t{hashes[w]}\n" for w in warcs), encoding="utf-8", newline="\n")


def c2m_chars():
    """Caracteres por lengua de c2-multi, de la línea source de su manifest."""
    manifest = DATA / "c2-multi.dataset"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.startswith("source=") and "caracteres:" in line:
            part = line.split("caracteres:", 1)[1]
            return {m.group(1): int(m.group(2)) * 1_000_000
                    for m in re.finditer(r"\b([a-z]{2}) (\d+) M", part)}
    raise SystemExit(f"{manifest.name} no dice los caracteres por lengua")


def raw_chars_by_lang(kept_jsonl):
    """Caracteres por lengua del rastreo antes de la limpieza (para el reparto)."""
    out = {}
    with gzip.open(kept_jsonl, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                lang = d.get("lang") or d.get("lang_declared") or "?"
                out[lang] = out.get(lang, 0) + len(d.get("text") or "")
    return out


def english_keep(c2m, crawl, es_min):
    """Fracción del inglés del rastreo que cabe con el español por encima de
    `es_min` del total (c2-multi más el rastreo). 1.0 si cabe entero."""
    total = sum(c2m.values()) + sum(crawl.values())
    es = c2m.get("es", 0) + crawl.get("es", 0)
    en = crawl.get("en", 0)
    cut = max(0.0, total - es / es_min) if es_min > 0 else 0.0
    if cut == 0 or en == 0:
        return 1.0
    return max(0.0, 1.0 - cut / en)


def keep_doc(key, fraction):
    """Muestra determinista por huella: no depende del orden del rastreo."""
    return fraction >= 1.0 or int.from_bytes(key[4:8], "little") < fraction * 2**32


def write_shards(kept_jsonl, out_dir, keep=None):
    """Limpieza de la web de c2-multi y reparto por huella. `keep` da, por
    lengua, la fracción de documentos que se queda (por huella). Devuelve
    caracteres y documentos por lengua, los descartados por la limpieza y
    los duplicados exactos."""
    keep = keep or {}
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    shards = [open(tmp / f"{i:04d}.txt", "w", encoding="utf-8", newline="\n") for i in range(SHARD_COUNT)]
    saved = base.SOURCES
    base.SOURCES = {"doc": {"min_chars": MIN_CHARS}}
    by_lang, dropped, dups, seen = {}, 0, 0, set()
    try:
        with gzip.open(kept_jsonl, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                doc = base.clean(d.get("text") or "", "doc")
                if doc is None:
                    dropped += 1
                    continue
                k = base.doc_key(doc)
                if k in seen:
                    dups += 1
                    continue
                seen.add(k)
                lang = d.get("lang") or d.get("lang_declared") or "?"
                if not keep_doc(k, keep.get(lang, 1.0)):
                    continue
                shards[int.from_bytes(k[:4], "little") % SHARD_COUNT].write(doc + "\n\n")
                c, n = by_lang.get(lang, (0, 0))
                by_lang[lang] = (c + len(doc) + 2, n + 1)
    finally:
        base.SOURCES = saved
        for s in shards:
            s.close()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return by_lang, dropped, dups


def shard_lines():
    lines = ["# shard\tbytes\tsha256"]
    for i in range(SHARD_COUNT):
        p = OUT / f"{i:04d}.txt"
        lines.append(f"c2m-crawl/{p.name}\t{p.stat().st_size}\t{base.sha256_file(p)}")
    return lines


def interleaved(c2m):
    """c2m/0000, c2m-crawl/0000, c2m/0001, …"""
    files = []
    for i, p in enumerate(c2m):
        files += [p.relative_to(DATA).as_posix(), f"c2m-crawl/{i:04d}.txt"]
    return files


def run(cmd):
    log("$", " ".join(str(c) for c in cmd[:6]), "…" if len(cmd) > 6 else "")
    try:
        subprocess.run([str(c) for c in cmd], check=True)
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"{Path(str(cmd[0])).name} {cmd[1]} terminó con error {e.returncode} (mensaje arriba)")


def build(args):
    rastreo = Path(args.rastreo)
    work = Path(args.work)
    c2m = c2m_shards()
    config, pinned = read_pins()

    if pinned and not args.refresh:
        names = [r[0] for r in pinned]
        log(f"WARC fijados en {SOURCES_TSV.name}: {len(names)}")
    else:
        names = select_warcs(rastreo)
        log(f"sitios terminados: {len(finished_sites(rastreo))}, WARC: {len(names)}")
    if not names:
        raise SystemExit("No hay WARC de sitios terminados en el rastreo.")

    log("sha256 de los WARC…")
    rows, hashes = [], {}
    for name in names:
        p = rastreo / name
        if not p.is_file():
            raise SystemExit(f"Falta {p}. Usa --refresh para tomar los WARC de ahora.")
        size, sha = p.stat().st_size, base.sha256_file(p)
        rows.append((name, size, sha))
        hashes[name] = sha
    if pinned and not args.refresh and rows != pinned:
        changed = [a[0] for a, b in zip(rows, pinned) if a != b]
        raise SystemExit(f"{len(changed)} WARC no coinciden con {SOURCES_TSV.name} "
                         f"(el primero: {changed[0]}). Usa --refresh.")

    langid_sha = base.sha256_file(args.langid)
    new_config = {"crawl": crawl_commit(args.crawl_bin), "langid": langid_sha, "langs": args.langs,
                  "min_chars": str(MIN_CHARS), "es_min": str(args.es_min)}
    if pinned and not args.refresh:
        for k in ("langid", "langs", "min_chars"):
            if config.get(k) != new_config[k]:
                raise SystemExit(f"{SOURCES_TSV.name} es de otra configuración ({k}: "
                                 f"{config.get(k)}, ahora {new_config[k]}). Usa --refresh.")
        if config.get("crawl") != new_config["crawl"]:
            log(f"aviso: otro commit de Auralis-Crawl ({config.get('crawl')} → {new_config['crawl']})")

    batch = work / "batch"
    prepare_batch_dir(batch, names, hashes)
    lista = work / "lista.txt"
    lista.write_text("".join(str((rastreo / n).resolve()) + "\n" for n in names), encoding="utf-8")

    crawl = Path(args.crawl_bin)
    run([crawl, "batch", "--work-dir", batch, "--jobs", args.jobs, "--list", lista,
         "--langid", args.langid, "--lang", args.langs])
    run([crawl, "textsig", "--out-dir", work / "c2m-ref", "--jobs", args.jobs] + c2m)
    kept = work / "kept.jsonl.gz"
    if kept.exists():
        kept.unlink()
    run([crawl, "dedup", "--against", work / "c2m-ref", "--out", kept, batch])

    keep = {}
    if args.es_min > 0:
        c2m_by_lang = c2m_chars()
        frac = english_keep(c2m_by_lang, raw_chars_by_lang(kept), args.es_min)
        if frac < 1.0:
            keep["en"] = frac
            log(f"inglés del rastreo: se queda el {100 * frac:.1f} % (español >= {100 * args.es_min:.0f} %)")
    by_lang, dropped, dups = write_shards(kept, OUT, keep)
    es_share = (c2m_by_lang.get("es", 0) + by_lang.get("es", (0, 0))[0]) / (
        sum(c2m_by_lang.values()) + sum(c for c, _ in by_lang.values())) if args.es_min > 0 else None
    if es_share is not None:
        log(f"español en c2-multi-crawl: {100 * es_share:.1f} %")
        # El reparto se calcula con el texto antes de la limpieza: puede
        # quedar unas décimas por debajo del objetivo.
        if es_share < args.es_min - 0.005:
            log(f"aviso: el español queda por debajo del {100 * args.es_min:.0f} %")
    total = sum(c for c, _ in by_lang.values()) or 1
    for lang, (chars, docs) in sorted(by_lang.items(), key=lambda x: -x[1][0]):
        log(f"  {lang}: {docs} documentos, {chars / 1e6:.1f} M caracteres ({100 * chars / total:.1f} %)")
    log(f"rastreo: {total / 1e6:.0f} M caracteres; descartados por la limpieza {dropped}, "
        f"duplicados exactos {dups}")

    write_pins(new_config, rows)
    lines = shard_lines()
    expected = None
    if SHARDS_TSV.exists() and not args.refresh and config.get("es_min") == new_config["es_min"]:
        expected = SHARDS_TSV.read_text(encoding="utf-8").splitlines()
    SHARDS_TSV.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    if expected is not None and expected != lines:
        raise SystemExit(f"Los shards no coinciden con {SHARDS_TSV.name} (git diff lo muestra).")
    return {lang: chars for lang, (chars, _) in by_lang.items()}


def build_manifest(args, by_lang):
    binary = Path(args.bin)
    if not binary.is_file():
        log(f"sin {binary}: no se escribe el manifest. Compílalo y repite con --manifest-only.")
        return
    config, rows = read_pins()
    if not rows:
        raise SystemExit(f"Falta {SOURCES_TSV.name}: ejecuta antes sin --manifest-only.")
    if MANIFEST.exists():
        MANIFEST.unlink()
    mix = ", ".join(f"{lang} {chars / 1e6:.0f} M" for lang, chars in
                    sorted(by_lang.items(), key=lambda x: -x[1])) or SOURCES_TSV.name
    c2m = c2m_shards()
    command = [
        str(binary), "dataset", "build", "c2-multi-crawl", str(MANIFEST),
        "--source", "c2-multi (data/c2-multi.dataset, sin cambios) más el rastreo propio de "
                    f"Auralis-Crawl {config.get('crawl', '')[:12]}: {len(rows)} WARC en "
                    f"data/c2m-crawl-sources.tsv (scripts/build_c2m_crawl.py); rastreo: {mix}",
        "--license", "Las de c2-multi (Wikipedia CC BY-SA 4.0 y GFDL; FineWeb y FineWeb-2 ODC-By 1.0, "
                     f"con los términos de Common Crawl); {CRAWL_LICENSE}",
        "--transform", "c2-multi:the 128 shards of c2-multi, unchanged",
        "--transform", f"crawl-pipeline:Auralis-Crawl batch, main content, noai and TDM respected, quality "
                       f"rules, own language model sha256 {config.get('langid', '')[:16]} for {config.get('langs', LANGS)}, "
                       "personal data redacted",
        "--transform", "dedup-minhash:crawl against c2-multi (c2-multi first) and within itself, "
                       "16 bands of 8 rows, 5-word shingles",
        "--transform", f"filter:like the web of c2-multi, min chars {MIN_CHARS}, letters >= 60%, "
                       "repeated lines < 30%, NFC, one paragraph per line, exact dedup",
        "--transform", f"sample:crawl English kept by document hash so Spanish stays >= "
                       f"{float(config.get('es_min', '0')):.0%} of the total",
        "--transform", f"shard-by-hash:{SHARD_COUNT} crawl shards by document hash",
        "--transform", "interleave:c2m/i and c2m-crawl/i alternated, so prefix and held-out tail mix both",
        "--split", "0.98,0.01",
        "--bpe-merges", str(args.bpe_merges),
        "--bpe-fit-chars", str(args.bpe_fit_chars),
    ] + interleaved(c2m)
    subprocess.run(command, check=True)
    log(f"manifest {MANIFEST.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rastreo", help="directorio del rastreo (crawl --out-dir)")
    parser.add_argument("--crawl-bin", help="ejecutable de Auralis-Crawl con textsig y dedup --against")
    parser.add_argument("--langid", help="modelo de idioma (.alid) de Auralis-Crawl")
    parser.add_argument("--work", default=str(DATA / "c2m-crawl-work"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--langs", default=LANGS, help="lenguas que se guardan (las de c2-multi)")
    parser.add_argument("--es-min", type=float, default=0.51,
                        help="parte mínima de español en el total; recorta el inglés del rastreo (0 = sin recorte)")
    parser.add_argument("--bpe-merges", type=int, default=4000)
    parser.add_argument("--bpe-fit-chars", type=int, default=200_000_000)
    parser.add_argument("--bin", default=str(ROOT / "target" / "release" /
                                             ("auralis.exe" if os.name == "nt" else "auralis")))
    parser.add_argument("--refresh", action="store_true", help="tomar los sitios terminados de ahora")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    if sys.version_info < (3, 10):
        raise SystemExit("Se necesita Python 3.10 o posterior.")
    if args.manifest_only:
        build_manifest(args, {})
        return
    for flag in ("rastreo", "crawl_bin", "langid"):
        if not getattr(args, flag):
            raise SystemExit(f"Falta --{flag.replace('_', '-')}")
    build_manifest(args, build(args))


if __name__ == "__main__":
    main()
