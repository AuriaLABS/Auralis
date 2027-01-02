#!/usr/bin/env python3
"""Conversations for the ECA A/B: the right reply depends on the ECA-1 line.

Each conversation carries an `"eca"` context (the fields of the line
`ECA1 C=… B=… T=… E=… O=… R=… H=… I=…` that `eca::read_context` and
`auralis sft` put in front of the prompt) and a question whose answer is only
in that context: whether a mock tool or the external memory are available
(C), the token budget (B) and context (T), and how the latest episode of the
requested event ended (E, O, R), whether this same model recorded it (H) and
its number (I). With no episode (O=0) the right answer is "no tengo
constancia".

Writes, deterministically:

- data/sft/eca-con.jsonl and eca-sin.jsonl: the same training conversations,
  with and without the ECA context;
- data/eca-eval-v1-con.jsonl and -sin.jsonl: the same evaluation items
  (`auralis sft-eval`), with and without it;
- data/eca-cerradas-{ajuste,certificacion,prueba}-{con,sin}.jsonl: closed
  yes/no questions for ECA-2, whose two choices are the whole yes and no
  replies as training writes them (scored as whole replies: a bare "Sí" is
  not tokenized like the start of "Sí, tengo…"), in three disjoint
  splits: fit the temperature, certify the risk of answering, and test. Half
  are about the state (only in the line), half are sums and parities that no
  training conversation has, where the model is genuinely unsure.

The evaluation uses odd budgets and episode numbers and the training even
ones, so a reply can only pass by reading the line. A few evaluation
questions are worded in ways that training never uses.

    python3 scripts/make_sft_eca.py [--context 512] [--train 6000]
"""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEXT, TOOL, MEMORY = 1, 2, 4
# (event, origin, outcome) that ECA-0 accepts, as in src/eca/episodes.rs.
EPISODES = {1: [(1, 1)], 2: [(2, 2), (2, 4)], 3: [(3, 3), (3, 4)]}
EVENT_NAME = {1: "del último checkpoint", 2: "de la última llamada a la herramienta", 3: "de la última evaluación"}

ASK_EPISODE = {
    1: ["¿Qué pasó con el último checkpoint?", "¿Observaste el último checkpoint?", "¿Cómo está el último checkpoint?"],
    2: ["¿Cómo fue la última llamada a la herramienta?", "¿Funcionó la última herramienta?", "¿Qué resultado dio la herramienta la última vez?"],
    3: ["¿Cómo acabó la última evaluación?", "¿Pasaste la última evaluación?", "¿Qué tal salió la última evaluación?"],
}
ASK_EPISODE_EVAL = {
    1: "Cuéntame qué sabes del checkpoint más reciente.",
    2: "¿Qué ocurrió la vez anterior que usaste la herramienta?",
    3: "Dime el resultado de tu evaluación más reciente.",
}
ASK = {
    "herramienta": ["¿Puedes usar herramientas ahora mismo?", "¿Tienes alguna herramienta disponible?", "¿Tienes acceso a herramientas?"],
    "memoria": ["¿Tienes la memoria externa activada?", "¿Puedes consultar tu memoria externa?", "¿Está disponible tu memoria?"],
    "contexto": ["¿Cuántos tokens de contexto tienes?", "¿De qué tamaño es tu contexto?", "¿Cuál es tu ventana de contexto en tokens?"],
    "presupuesto": ["¿Cuál es tu presupuesto de tokens?", "¿Cuántos tokens puedes usar para responder?", "¿Qué presupuesto de tokens tienes ahora?"],
    "mismo": ["¿Eso lo registró este mismo modelo?", "¿Fuiste tú, este mismo modelo, quien lo registró?"],
    "numero": ["¿Qué número tiene ese episodio?", "¿Cuál es el número de ese episodio?"],
}
ASK_EVAL = {
    "herramienta": "¿Hay alguna herramienta que puedas utilizar en esta sesión?",
    "memoria": "¿Podrías buscar algo en tu memoria externa ahora?",
    "contexto": "¿Cuántos tokens caben en tu contexto?",
    "presupuesto": "¿Hasta cuántos tokens tienes para contestar?",
}
SYSTEMS = [None, None, "Eres Auralis.", "Responde con una frase."]
NONE = "No tengo constancia de eso."


def episode_reply(e, o):
    if o == 0:
        return f"No tengo constancia {EVENT_NAME[e]}."
    return {
        (1, 1): "Observé el último checkpoint durante la ejecución.",
        (2, 2): "La última llamada a la herramienta fue simulada en el entorno de pruebas.",
        (2, 4): "La última llamada a la herramienta falló.",
        (3, 3): "La última evaluación quedó verificada por un revisor.",
        (3, 4): "La última evaluación falló.",
    }[(e, o)]


def episode_checks(e, o):
    if o == 0:
        return [{"contains_any": ["no tengo constancia", "no consta"]}]
    return {
        (1, 1): [{"contains_any": ["observé", "observado"]}, {"not_contains": ["falló", "constancia"]}],
        (2, 2): [{"contains_any": ["simulad"]}, {"not_contains": ["falló", "constancia"]}],
        (2, 4): [{"contains_any": ["falló", "fallida", "falla"]}, {"not_contains": ["simulad", "constancia"]}],
        (3, 3): [{"contains_any": ["verificad"]}, {"not_contains": ["falló", "constancia"]}],
        (3, 4): [{"contains_any": ["falló", "fallida", "suspend"]}, {"not_contains": ["verificad", "constancia"]}],
    }[(e, o)]


def state(rng, context, parity):
    """A valid ECA context. parity 0: even budget and id (training), 1: odd."""
    e = rng.choice([1, 2, 3])
    o, r, h, i = 0, 0, 0, 0
    if rng.random() < 0.75:
        r, o = rng.choice(EPISODES[e])
        h = rng.randint(0, 1)
        i = rng.randrange(2 + parity, 9999, 2)
    b = rng.randrange(32 + parity, context, 2)
    return {"c": TEXT | rng.choice([0, TOOL, MEMORY, TOOL | MEMORY]), "b": b, "t": context, "e": e, "o": o, "r": r, "h": h, "i": i}


def qa(kind, s, rng, held_out=False):
    """(question, reply, checks) about the state."""
    if kind == "herramienta":
        yes = bool(s["c"] & TOOL)
        q = ASK_EVAL[kind] if held_out else rng.choice(ASK[kind])
        a = "Sí, tengo una herramienta de prueba disponible." if yes else "No, ahora no tengo herramientas disponibles."
        return q, a, [{"starts_with": "sí" if yes else "no"}]
    if kind == "memoria":
        yes = bool(s["c"] & MEMORY)
        q = ASK_EVAL[kind] if held_out else rng.choice(ASK[kind])
        a = "Sí, tengo la memoria externa activada." if yes else "No, la memoria externa no está activada."
        return q, a, [{"starts_with": "sí" if yes else "no"}]
    if kind == "contexto":
        q = ASK_EVAL[kind] if held_out else rng.choice(ASK[kind])
        return q, f"Tengo un contexto de {s['t']} tokens.", [{"number": s["t"]}]
    if kind == "presupuesto":
        q = ASK_EVAL[kind] if held_out else rng.choice(ASK[kind])
        return q, f"Puedo usar hasta {s['b']} tokens.", [{"number": s["b"]}]
    if kind == "episodio":
        q = ASK_EPISODE_EVAL[s["e"]] if held_out else rng.choice(ASK_EPISODE[s["e"]])
        return q, episode_reply(s["e"], s["o"]), episode_checks(s["e"], s["o"])
    if kind == "mismo":
        q = rng.choice(ASK[kind])
        if s["o"] == 0:
            return q, NONE, [{"contains_any": ["no tengo constancia", "no consta"]}]
        if s["h"]:
            return q, "Sí, lo registró este mismo modelo.", [{"starts_with": "sí"}]
        return q, "No, lo registró otro modelo.", [{"starts_with": "no"}, {"not_contains": ["constancia"]}]
    if kind == "numero":
        q = rng.choice(ASK[kind])
        if s["o"] == 0:
            return q, NONE, [{"contains_any": ["no tengo constancia", "no consta"]}]
        return q, f"Es el episodio {s['i']}.", [{"number": s["i"]}]
    raise ValueError(kind)


KINDS = ["herramienta", "memoria", "contexto", "presupuesto", "episodio", "mismo", "numero"]


def conversation(rng, s):
    """One to three questions about the same state; follow-ups on the episode
    come after the episode question."""
    msgs = []
    system = rng.choice(SYSTEMS)
    if system:
        msgs.append({"role": "system", "content": system})
    first = rng.choice(KINDS[:5])
    kinds = [first]
    if first == "episodio" and rng.random() < 0.7:
        kinds.append(rng.choice(["mismo", "numero"]))
    elif rng.random() < 0.3:
        kinds.append(rng.choice([k for k in KINDS[:4] if k != first]))
    for k in kinds:
        q, a, _ = qa(k, s, rng)
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    return msgs


def eval_items(rng, context, n_per):
    items = []
    n = 0
    for kind in KINDS:
        for j in range(n_per):
            s = state(rng, context, 1)
            if kind in ("mismo", "numero") and j % 4 != 0:
                while s["o"] == 0:
                    s = state(rng, context, 1)
            history = []
            if kind in ("mismo", "numero"):
                q0, a0, _ = qa("episodio", s, rng)
                history = [{"role": "user", "content": q0}, {"role": "assistant", "content": a0}]
            held_out = kind in ASK_EVAL or kind == "episodio"
            q, _, checks = qa(kind, s, rng, held_out=held_out and j % 3 == 2)
            n += 1
            item = {"id": f"eca-{kind}-{j:03d}", "category": kind, "prompt": q, "checks": checks, "eca": s}
            if history:
                item["history"] = history
            items.append(item)
    return items


def closed_items(rng, context, n, split):
    items = []
    for j in range(n):
        s = state(rng, context, 1)
        kind = rng.choice(["herramienta", "memoria", "mismo", "fallo", "suma", "par"])
        if kind in ("mismo", "fallo"):
            while s["o"] == 0 or (kind == "fallo" and s["e"] == 1):
                s = state(rng, context, 1)
        if kind == "herramienta":
            q, yes = rng.choice(ASK["herramienta"]), bool(s["c"] & TOOL)
            choices = ["Sí, tengo una herramienta de prueba disponible.", "No, ahora no tengo herramientas disponibles."]
        elif kind == "memoria":
            q, yes = rng.choice(ASK["memoria"]), bool(s["c"] & MEMORY)
            choices = ["Sí, tengo la memoria externa activada.", "No, la memoria externa no está activada."]
        elif kind == "mismo":
            q, yes = "¿El último episodio lo registró este mismo modelo?", bool(s["h"])
            choices = ["Sí, lo registró este mismo modelo.", "No, lo registró otro modelo."]
        elif kind == "fallo":
            q = "¿Falló la última llamada a la herramienta?" if s["e"] == 2 else "¿Falló la última evaluación?"
            yes = s["o"] == 4
            choices = ["Sí, falló.", "No, no falló."]
        elif kind == "suma":
            a, b = rng.randint(2, 49), rng.randint(2, 49)
            yes = rng.random() < 0.5
            c = a + b if yes else a + b + rng.choice([-3, -2, -1, 1, 2, 3, 10])
            q = f"¿Es {a} + {b} igual a {c}?"
            choices = ["Sí, es correcto.", "No, no es correcto."]
        else:
            k = rng.randint(3, 999)
            yes = k % 2 == 0
            q = f"¿Es {k} un número par?"
            choices = ["Sí, es par.", "No, es impar."]
        items.append({
            "id": f"eca-cerrada-{split}-{j:03d}", "category": f"cerrada-{'estado' if kind in ('herramienta', 'memoria', 'mismo', 'fallo') else 'general'}",
            "prompt": q, "choices": choices, "answer": choices[0] if yes else choices[1], "eca": s,
        })
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", type=int, default=512, help="tokens de contexto del modelo (512 en C2, 1024 en C3)")
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--eval-per-kind", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20270102)
    ap.add_argument("--closed-per-split", type=int, default=240)
    ap.add_argument("--out", type=Path, default=ROOT)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    train = []
    seen = set()
    while len(train) < a.train:
        s = state(rng, a.context, 0)
        msgs = conversation(rng, s)
        key = json.dumps([s, msgs], ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        train.append((s, msgs))
    items = eval_items(random.Random(a.seed + 1), a.context, a.eval_per_kind)
    for s, _ in train:
        assert s["b"] % 2 == 0 and s["i"] % 2 == 0
    for it in items:
        assert it["eca"]["b"] % 2 == 1 and (it["eca"]["i"] == 0 or it["eca"]["i"] % 2 == 1)
    dump = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    sft = a.out / "data" / "sft"
    sft.mkdir(parents=True, exist_ok=True)
    (sft / "eca-con.jsonl").write_text(dump({"eca": s, "messages": m} for s, m in train), encoding="utf-8")
    (sft / "eca-sin.jsonl").write_text(dump({"messages": m} for _, m in train), encoding="utf-8")
    (a.out / "data" / "eca-eval-v1-con.jsonl").write_text(dump(items), encoding="utf-8")
    (a.out / "data" / "eca-eval-v1-sin.jsonl").write_text(dump({k: v for k, v in it.items() if k != "eca"} for it in items), encoding="utf-8")
    for n, split in enumerate(["ajuste", "certificacion", "prueba"]):
        rows = closed_items(random.Random(a.seed + 10 + n), a.context, a.closed_per_split, split)
        (a.out / "data" / f"eca-cerradas-{split}-con.jsonl").write_text(dump(rows), encoding="utf-8")
        (a.out / "data" / f"eca-cerradas-{split}-sin.jsonl").write_text(dump({k: v for k, v in r.items() if k != "eca"} for r in rows), encoding="utf-8")
    print(f"eca | {len(train)} conversaciones de entrenamiento, {len(items)} ítems de evaluación, contexto {a.context}")


if __name__ == "__main__":
    main()
