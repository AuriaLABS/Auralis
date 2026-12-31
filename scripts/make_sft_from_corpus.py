#!/usr/bin/env python3
"""Conversaciones sobre textos del corpus de C2 para C3a (docs/sft.md).

Toma documentos de data/c2/*.txt (Wikipedia en español y FineWeb-2) y
escribe data/sft/c3a-corpus.jsonl. Cada conversación pide una tarea sobre
un texto que va en el propio mensaje, y la respuesta sale del texto, así que
es correcta por construcción. Las tareas:

- apartados: los títulos de sección, uno por línea;
- años: los años que se mencionan, en orden y sin repetir;
- frase-año: copiar la frase que menciona un año dado;
- primera-frase: copiar la primera frase;
- tema: de qué trata, en una frase (solo con definiciones del tipo
  «X es…»);
- párrafos: cuántos párrafos tiene;
- continuar: escribir el párrafo siguiente;
- seguimiento: dos turnos, los años y después cuántos son.

Uso:  python3 scripts/make_sft_from_corpus.py [--max N] [--shards 0-59]

- Sin red. La salida es determinista: los mismos shards dan el mismo
  fichero.
- Solo se usan los shards del principio (por defecto, del 0 al 59 de 64).
  La validación y el test de C2 salen del final del corpus, así que no se
  tocan.
- Licencias: Wikipedia, CC BY-SA 4.0; FineWeb-2, ODC-By. Las conversaciones
  heredan la de su texto.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "c2"
OUT = ROOT / "data" / "sft" / "c3a-corpus.jsonl"
MAX_TEXT = 2400  # chars of text in a message: ~600 tokens with the 32k BPE

YEAR = re.compile(r"(?<![\d.,])(1[0-9]{3}|20[0-2][0-9])(?!\d|[.,]\d)")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡])")
DEFINITION = re.compile(r"^[^.]{3,120}? (es|fue|son|era|eran|fueron) (un|una|el|la|los|las|uno) ")


def h(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def is_heading(line):
    s = line.strip()
    return (2 <= len(s) <= 60 and not s.endswith((".", ":", ";", ",", "?", "!", ")")) and len(s.split()) <= 8
            and s[0].isupper() and not any(c in s for c in ":|()[]{}=-–") and not s.isupper())


def section_titles(lines):
    """Headings followed by a real paragraph (Wikipedia sections), not menu
    or list lines."""
    out = []
    for i, l in enumerate(lines[1:-1], 1):
        if is_heading(l) and len(lines[i + 1]) >= 80 and not is_heading(lines[i + 1]):
            out.append(l.strip())
    return out


def docs(shards):
    for path in shards:
        text = path.read_text(encoding="utf-8", errors="replace")
        for doc in text.split("\n\n"):
            doc = doc.strip()
            # Leftover wiki markup (tables, templates) makes poor tasks.
            if len(doc) >= 400 and "{|" not in doc and "|-" not in doc and "{{" not in doc:
                yield doc


def clip(doc):
    """The first lines of a document that fit in MAX_TEXT, whole lines."""
    out, n = [], 0
    for line in doc.split("\n"):
        if n + len(line) + 1 > MAX_TEXT:
            break
        out.append(line)
        n += len(line) + 1
    return "\n".join(out)


def sentences(paragraph):
    return [s.strip() for s in SENTENCE_END.split(paragraph) if s.strip()]


def years_in(text):
    seen, out = set(), []
    for y in YEAR.findall(text):
        if y not in seen:
            seen.add(y)
            out.append(y)
    return out


def msg(task, text):
    return f"{task}\n\nTexto:\n{text}"


def conv(*turns):
    msgs = []
    for u, a in turns:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return {"messages": msgs}


def task_for(doc, k):
    """One conversation from a document, or None if the chosen task does
    not fit it. `k` picks the task."""
    text = clip(doc)
    if len(text) < 300:
        return None
    lines = text.split("\n")
    paras = [l for l in lines if not is_heading(l) and len(l) >= 80]
    if not paras:
        return None
    kind = ["apartados", "años", "frase-año", "primera-frase", "tema", "párrafos", "continuar", "seguimiento"][k % 8]
    if kind == "apartados":
        heads = section_titles(lines)
        if not 2 <= len(heads) <= 8:
            return None
        return conv((msg("¿Qué apartados tiene este texto? Escribe sus títulos, uno por línea.", text), "\n".join(heads)))
    if kind == "años":
        ys = years_in(text)
        if not 2 <= len(ys) <= 15:
            return None
        return conv((msg("Enumera los años que aparecen en el texto, en orden de aparición, sin repetir y uno por línea.", text), "\n".join(ys)))
    if kind == "frase-año":
        for p in paras:
            for s in sentences(p):
                ys = YEAR.findall(s)
                if len(ys) == 1 and text.count(ys[0]) == 1 and 30 <= len(s) <= 400:
                    return conv((msg(f"Copia, tal cual, la frase del texto que menciona el año {ys[0]}.", text), s))
        return None
    if kind == "primera-frase":
        s = sentences(paras[0])
        if not s or not 20 <= len(s[0]) <= 400:
            return None
        return conv((msg("¿Cuál es la primera frase del texto? Cópiala tal cual.", text), s[0]))
    if kind == "tema":
        s = sentences(paras[0])
        if not s or not DEFINITION.match(s[0]) or len(s[0]) > 300:
            return None
        return conv((msg("¿De qué trata este texto? Responde en una sola frase.", text), s[0]))
    if kind == "párrafos":
        n = len(paras)
        if not 2 <= n <= 12:
            return None
        return conv((msg("¿Cuántos párrafos de texto tiene este fragmento, sin contar los títulos? Responde con el número.", text), str(n)))
    if kind == "continuar":
        all_lines = doc.split("\n")
        shown = text.split("\n")
        if len(all_lines) <= len(shown):
            return None
        nxt = all_lines[len(shown)].strip()
        if is_heading(nxt) or not 80 <= len(nxt) <= 1200:
            return None
        return conv((msg("Continúa este texto con el párrafo siguiente.", text), nxt))
    ys = years_in(text)
    if not 2 <= len(ys) <= 10:
        return None
    return conv(
        (msg("¿Qué años se mencionan en este texto? Escríbelos uno por línea, en orden y sin repetir.", text), "\n".join(ys)),
        ("¿Cuántos años distintos son?", f"Son {len(ys)}."),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max", type=int, default=80000, help="conversaciones como mucho")
    ap.add_argument("--shards", default="0-59", help="rango de shards de data/c2 (por defecto 0-59 de 64)")
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--every", type=int, default=4, help="usa 1 de cada N documentos (por hash)")
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.shards.split("-"))
    shards = [p for p in sorted(Path(args.corpus).glob("*.txt")) if p.stem.isdigit() and lo <= int(p.stem) <= hi]
    if not shards:
        raise SystemExit(f"no hay shards {args.shards} en {args.corpus}: lanza antes preparar_datos_c2")
    counts, rows = {}, 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for doc in docs(shards):
            d = h(doc)
            if d % args.every:
                continue
            c = task_for(doc, d >> 8)
            if c is None:
                continue
            kind = ["apartados", "años", "frase-año", "primera-frase", "tema", "párrafos", "continuar", "seguimiento"][(d >> 8) % 8]
            # The easy tasks fit almost every text: cap them so they do not
            # crowd out the rest.
            if kind in ("primera-frase", "párrafos") and counts.get(kind, 0) >= args.max * 0.12:
                continue
            counts[kind] = counts.get(kind, 0) + 1
            f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
            rows += 1
            if rows >= args.max:
                break
    digest = hashlib.sha256(Path(args.out).read_bytes()).hexdigest()
    print(f"sft | {args.out}: {rows} conversaciones de {len(shards)} shards, sha256={digest}")
    print("sft | " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    sys.exit(main())
