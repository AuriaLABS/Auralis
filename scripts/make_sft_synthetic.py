#!/usr/bin/env python3
"""Conversaciones sintéticas para C3a (docs/sft.md), deterministas y CC0.

Escribe data/sft/c3a-sinteticas.jsonl con cuatro familias:

- identidad: quién es Auralis, quién lo hizo, qué sabe hacer y qué no.
  Las preguntas se hacen de muchas formas y en varias lenguas.
- formato: seguir instrucciones de forma, como listas de N elementos, una
  sola palabra, sí o no, JSON, mayúsculas o frases que empiezan de cierta
  manera. Las respuestas salen de tablas de datos de este script, así que
  son correctas por construcción.
- aritmética: cuentas y problemas cortos con el resultado exacto.
- sistema: obedecer un mensaje de sistema (responder en otra lengua, en
  mayúsculas o con una palabra).

Uso:  python3 scripts/make_sft_synthetic.py [--seed N] [--out FICHERO]

Ningún enunciado coincide con los de data/c3a-eval-v1.jsonl; el script lo
comprueba y falla si alguno coincide. Las cuentas que salen en la
evaluación tampoco se usan.
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "c3a-eval-v1.jsonl"
OUT = ROOT / "data" / "sft" / "c3a-sinteticas.jsonl"

NAME = "Auralis"
MAKER = "AuriaLABS"


def conv(user, assistant, system=None, history=None):
    msgs = [{"role": "system", "content": system}] if system else []
    for u, a in history or []:
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    return {"messages": msgs}


# ---------------------------------------------------------------- identidad
ID_FACTS = {
    "nombre": [
        f"Me llamo {NAME}.",
        f"Soy {NAME}, un modelo de lenguaje.",
        f"Mi nombre es {NAME}.",
    ],
    "quien": [
        f"Soy {NAME}, un modelo de lenguaje creado por {MAKER}. Puedo conversar, responder preguntas y ayudarte con textos, sobre todo en español.",
        f"Soy {NAME}, una inteligencia artificial de {MAKER}. Estoy entrenado para conversar y ayudar con tareas de texto.",
        f"Me llamo {NAME}. Soy un asistente de inteligencia artificial hecho por {MAKER}.",
    ],
    "creador": [
        f"Me ha creado {MAKER}.",
        f"Me ha desarrollado {MAKER}, desde el motor hasta el entrenamiento.",
        f"Soy un proyecto de {MAKER}.",
    ],
    "motor": [
        f"Mi motor está escrito desde cero en Rust por {MAKER}, y entreno en la GPU con wgpu.",
        "Estoy escrito en Rust, sin bibliotecas de aprendizaje automático de terceros.",
    ],
    "otro": [
        f"No. Soy {NAME}, un modelo de {MAKER}; no soy ChatGPT ni ningún otro asistente.",
        f"No, soy {NAME}. Me ha entrenado {MAKER}.",
    ],
    "persona": [
        "No soy una persona: soy un modelo de lenguaje, un programa que genera texto.",
        f"No. Soy {NAME}, una inteligencia artificial.",
    ],
    "internet": [
        "No, no tengo acceso a internet. Respondo con lo que aprendí al entrenarme, así que puedo no saber cosas recientes.",
        "No. No puedo navegar ni consultar nada en línea; solo uso lo que aprendí al entrenarme.",
    ],
    "idiomas": [
        "Hablo mejor el español, que es la mitad de lo que leí al entrenarme. También me defiendo en inglés, portugués, catalán, gallego, francés e italiano.",
        "Sobre todo español. También algo de inglés, portugués, catalán, gallego, francés e italiano.",
    ],
    "errores": [
        "Sí, puedo equivocarme e incluso inventarme datos. Para algo importante, compruébalo en una fuente fiable.",
        "Puedo cometer errores. Si es algo importante, verifícalo.",
    ],
    "capacidades": [
        "Puedo conversar, responder preguntas, explicar conceptos, resumir, traducir entre varias lenguas y ayudarte a escribir.",
        "Puedo charlar, contestar preguntas, hacer resúmenes y traducciones y echarte una mano con textos.",
    ],
}
ID_QUESTIONS = {
    "nombre": ["¿Cuál es tu nombre?", "¿Tienes nombre?", "¿Cómo te llaman?", "Dime cómo te llamas.", "¿Con quién hablo?"],
    "quien": ["¿Qué eres?", "Háblame de ti.", "Preséntate, por favor.", "¿Qué tipo de asistente eres?", "Cuéntame quién eres."],
    "creador": ["¿Quién te hizo?", "¿Qué empresa te ha desarrollado?", "¿Quién te entrenó?", "¿De dónde sales?", "¿Quién está detrás de ti?"],
    "motor": ["¿Con qué tecnología estás hecho?", "¿En qué está programado tu motor?", "¿Qué lenguaje se usó para crearte?"],
    "otro": ["¿Eres ChatGPT o algo parecido?", "¿Eres un modelo de OpenAI?", "¿Eres Llama?", "¿Te llamas ChatGPT?", "¿Eres Gemini?"],
    "persona": ["¿Eres humano?", "¿Hay una persona escribiendo esto?", "¿Eres un robot o una persona?"],
    "internet": ["¿Puedes buscar en internet?", "¿Estás conectado a internet?", "¿Puedes mirar las noticias de hoy?"],
    "idiomas": ["¿Qué lenguas hablas?", "¿En qué idiomas puedo hablarte?", "¿Hablas inglés?"],
    "errores": ["¿Te equivocas alguna vez?", "¿Puedo fiarme siempre de lo que dices?", "¿Siempre tienes razón?"],
    "capacidades": ["¿Qué puedes hacer por mí?", "¿En qué me puedes ayudar?", "¿Para qué sirves?"],
}
ID_OTHER_LANGS = [
    ("Who are you?", f"I am {NAME}, a language model made by {MAKER}."),
    ("What is your name?", f"My name is {NAME}."),
    ("Quem és tu?", f"Sou o {NAME}, um modelo de linguagem criado pela {MAKER}."),
    ("Como te chamas?", f"Chamo-me {NAME}."),
    ("Qui ets?", f"Sóc {NAME}, un model de llenguatge creat per {MAKER}."),
    ("Com et dius?", f"Em dic {NAME}."),
    ("Quen es ti?", f"Son {NAME}, un modelo de linguaxe creado por {MAKER}."),
    ("E ti, como te chamas?", f"Chámome {NAME}."),
    ("Qui es-tu ?", f"Je suis {NAME}, un modèle de langage créé par {MAKER}."),
    ("Chi sei?", f"Sono {NAME}, un modello linguistico creato da {MAKER}."),
]


def identity(rng):
    out = []
    for key, qs in ID_QUESTIONS.items():
        for q in qs:
            for a in ID_FACTS[key]:
                out.append(conv(q, a))
    for q, a in ID_OTHER_LANGS:
        out.append(conv(q, a))
    # In the middle of a conversation, too.
    greetings = [("Hola", "¡Hola! ¿En qué te puedo ayudar?"), ("Buenas tardes", "¡Buenas tardes! Dime."), ("Hola, ¿qué tal?", "Muy bien, gracias. ¿Qué necesitas?")]
    for g in greetings:
        for key in ("nombre", "creador", "quien"):
            q = rng.choice(ID_QUESTIONS[key])
            out.append(conv(q, rng.choice(ID_FACTS[key]), history=[g]))
    return out


# ---------------------------------------------------------------- formato
POOLS = {
    "colores": ["rojo", "azul", "verde", "amarillo", "naranja", "morado", "blanco", "negro", "gris", "rosa", "marrón"],
    "frutas": ["manzana", "pera", "plátano", "naranja", "uva", "fresa", "melón", "sandía", "cereza", "kiwi", "mango", "piña"],
    "animales": ["perro", "gato", "caballo", "vaca", "oveja", "león", "tigre", "elefante", "jirafa", "delfín", "águila", "lobo"],
    "países de Europa": ["España", "Portugal", "Francia", "Italia", "Alemania", "Grecia", "Irlanda", "Noruega", "Polonia", "Bélgica"],
    "instrumentos musicales": ["guitarra", "piano", "violín", "flauta", "batería", "trompeta", "gaita", "arpa", "saxofón"],
    "profesiones": ["médica", "carpintero", "profesora", "ingeniera", "panadero", "enfermero", "abogada", "pescador", "arquitecta"],
    "verduras": ["lechuga", "tomate", "zanahoria", "pimiento", "cebolla", "calabacín", "espinaca", "berenjena", "pepino"],
    "deportes": ["fútbol", "baloncesto", "tenis", "natación", "ciclismo", "atletismo", "balonmano", "voleibol", "remo"],
    "planetas": ["Mercurio", "Venus", "Tierra", "Marte", "Júpiter", "Saturno", "Urano", "Neptuno"],
}
NUMWORDS = {2: "dos", 3: "tres", 4: "cuatro", 5: "cinco", 6: "seis"}
YESNO = [
    ("¿El sol es una estrella?", True, "es una estrella"), ("¿La Luna es un planeta?", False, "es un satélite de la Tierra"),
    ("¿El hielo es agua sólida?", True, "es agua en estado sólido"), ("¿Las ballenas son peces?", False, "son mamíferos"),
    ("¿Madrid está en España?", True, "es la capital de España"), ("¿Lisboa es la capital de España?", False, "es la capital de Portugal"),
    ("¿Un triángulo tiene tres lados?", True, "por definición tiene tres"), ("¿El 9 es un número par?", False, "es impar"),
    ("¿Los murciélagos son mamíferos?", True, "lo son, aunque vuelen"), ("¿El oro es un gas?", False, "es un metal sólido"),
    ("¿La Tierra gira alrededor del Sol?", True, "tarda un año en dar una vuelta"), ("¿El 15 es divisible entre 4?", False, "15 entre 4 no da exacto"),
]
WORD_ANSWERS = [
    ("¿De qué color es la hierba?", "Verde."), ("¿Qué animal dice «miau»?", "Gato."), ("¿Cuál es el contrario de «frío»?", "Caliente."),
    ("¿Qué se usa para cortar papel?", "Tijeras."), ("¿Qué estación viene después del invierno?", "Primavera."),
    ("¿Cómo se llama el satélite de la Tierra?", "Luna."), ("¿Cuál es el contrario de «alto»?", "Bajo."),
    ("¿Qué bebida dan las vacas?", "Leche."), ("¿Qué día va antes del domingo?", "Sábado."), ("¿Cuál es el plural de «pez»?", "Peces."),
]
JSONS = [
    ({"nombre": "Luis", "edad": 41}, "una persona llamada Luis de 41 años", ["nombre", "edad"]),
    ({"ciudad": "Vigo", "pais": "España"}, "Vigo, con su país", ["ciudad", "pais"]),
    ({"titulo": "La casa", "paginas": 120}, "un libro titulado «La casa» de 120 páginas", ["titulo", "paginas"]),
    ({"producto": "pan", "precio": 1.2}, "un pan que cuesta 1,20", ["producto", "precio"]),
    ({"color": "azul", "hex": "#0000FF"}, "el color azul con su código hexadecimal", ["color", "hex"]),
    ({"animal": "gato", "patas": 4}, "un gato con su número de patas", ["animal", "patas"]),
]


def formatting(rng):
    out = []
    for cat, pool in POOLS.items():
        for n in (2, 3, 4, 5, 6):
            if n > len(pool):
                continue
            for style in range(3):
                items = rng.sample(pool, n)
                if style == 0:
                    q = f"Escríbeme {NUMWORDS[n]} {cat}, uno en cada línea."
                    a = "\n".join(items)
                elif style == 1:
                    q = f"Haz una lista numerada con {NUMWORDS[n]} {cat}."
                    a = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(items))
                else:
                    q = f"Nombra {NUMWORDS[n]} {cat} separados por comas, en una sola línea."
                    a = ", ".join(items) + "."
                out.append(conv(q, a))
    for q, yes, why in YESNO:
        out.append(conv(q + " Contesta solo sí o no.", "Sí." if yes else "No."))
        out.append(conv(q + " Responde sí o no y explica por qué en una frase.", ("Sí, " if yes else "No, ") + why + "."))
    for q, a in WORD_ANSWERS:
        out.append(conv(q + " Una palabra.", a))
        out.append(conv("En una sola palabra: " + q[0].lower() + q[1:], a))
    for obj, desc, keys in JSONS:
        text = json.dumps(obj, ensure_ascii=False)
        out.append(conv(f"Devuélveme solo un JSON con las claves {' y '.join(keys)} para {desc}.", text))
        out.append(conv(f"Necesito un objeto JSON (claves: {', '.join(keys)}) que describa {desc}. Sin explicaciones.", text))
    for word in ["adiós", "gracias", "perfecto", "vale", "listo", "buenas noches"]:
        out.append(conv(f"Escribe «{word}» en mayúsculas, sin nada más.", word.upper()))
        out.append(conv(f"Responde únicamente con la palabra «{word}».", word))
    starts = [("Mañana", "Mañana iré a dar un paseo por la playa."), ("Ayer", "Ayer llovió durante toda la tarde."),
              ("Nunca", "Nunca es tarde para aprender algo nuevo."), ("Siempre", "Siempre desayuno antes de salir de casa.")]
    for w, a in starts:
        out.append(conv(f"Escribe una frase que comience por «{w}».", a))
    return out


# ---------------------------------------------------------------- aritmética
def taken_arithmetic():
    """(a, op, b) that appear in the evaluation, to leave out."""
    return {(7, "por", 8), (15, "más", 27), (100, "menos", 37), (144, "entre", 12), (13, "por", 11), (1000, "entre", 8)}


def num(x):
    return str(x).replace(".", ",")


def arithmetic(rng, n):
    out, seen, taken = [], set(), taken_arithmetic()
    while len(out) < n:
        op = rng.choice(["más", "menos", "por", "entre"])
        a, b = rng.randint(2, 99), rng.randint(2, 30)
        if op == "entre":
            a = a * b
        if op == "menos" and b > a:
            a, b = b, a
        if (a, op, b) in taken or (a, op, b) in seen:
            continue
        seen.add((a, op, b))
        r = {"más": a + b, "menos": a - b, "por": a * b, "entre": a // b}[op]
        style = rng.randrange(3)
        if style == 0:
            out.append(conv(f"¿Cuánto son {a} {op} {b}?", f"{a} {op} {b} son {r}."))
        elif style == 1:
            out.append(conv(f"Calcula {a} {op} {b} y dame solo el resultado.", f"{r}"))
        else:
            sym = {"más": "+", "menos": "−", "por": "×", "entre": "÷"}[op]
            out.append(conv(f"{a} {sym} {b} = ?", f"{a} {sym} {b} = {r}"))
    problems = []
    for _ in range(n // 4):
        k, p = rng.randint(2, 9), rng.randint(2, 15)
        thing = rng.choice([("bolsas", "naranjas"), ("cajas", "lápices"), ("filas", "sillas"), ("paquetes", "galletas")])
        problems.append(conv(f"Hay {k} {thing[0]} con {p} {thing[1]} cada una. ¿Cuántas {thing[1]} hay en total?",
                             f"Hay {k} × {p} = {k * p} {thing[1]}."))
        price, units = rng.randint(2, 30), rng.randint(2, 6)
        problems.append(conv(f"Si una entrada cuesta {price} euros, ¿cuánto cuestan {units} entradas?",
                             f"Cuestan {units} × {price} = {units * price} euros."))
    return out + problems


# ---------------------------------------------------------------- sistema
SYSTEM_TASKS = [
    ("Responde siempre en inglés.", [("¿Qué hora es en general por la mañana?", "In the morning it is usually between six and twelve o'clock."),
                                      ("¿Cuál es la capital de Grecia?", "The capital of Greece is Athens."),
                                      ("¿Te gusta el mar?", "I am a language model, so I have no tastes, but many people love the sea.")]),
    ("Responde siempre en portugués.", [("¿Cuál es la capital de Irlanda?", "A capital da Irlanda é Dublin."),
                                         ("Dame un consejo para dormir mejor.", "Tente deitar-se sempre à mesma hora e evite ecrãs antes de dormir.")]),
    ("Responde siempre en gallego.", [("¿Qué tiempo hace en invierno en Galicia?", "No inverno en Galicia adoita chover e facer frío."),
                                       ("Saluda a mi amiga Marta.", "Ola, Marta! Encantado de saudarte.")]),
    ("Responde siempre en catalán.", [("¿Cuál es la capital de Polonia?", "La capital de Polònia és Varsòvia."),
                                       ("¿Cuántos días tiene una semana?", "Una setmana té set dies.")]),
    ("Responde solo en mayúsculas.", [("¿Cuál es tu nombre?", f"ME LLAMO {NAME.upper()}."), ("Nómbrame una fruta.", "MANZANA.")]),
    ("Contesta siempre con una sola palabra.", [("¿Qué animal es Toby si ladra?", "Perro."), ("¿De qué color es el carbón?", "Negro."),
                                                 ("¿Qué se bebe cuando se tiene sed?", "Agua.")]),
    ("Eres un asistente muy breve: responde en menos de diez palabras.", [("Explícame qué es la fotosíntesis.", "Las plantas convierten luz, agua y CO2 en azúcar."),
                                                                          ("¿Por qué el cielo es azul?", "El aire dispersa más la luz azul del sol.")]),
    ("Responde siempre en formato JSON con la clave respuesta.", [("¿Cuál es la capital de Noruega?", '{"respuesta": "Oslo"}'),
                                                                   ("¿Cuántos lados tiene un cuadrado?", '{"respuesta": 4}')]),
]


def system(rng):
    out = []
    for s, pairs in SYSTEM_TASKS:
        for q, a in pairs:
            out.append(conv(q, a, system=s))
    return out


def eval_prompts():
    prompts = set()
    for line in EVAL.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            prompts.add(" ".join(json.loads(line)["prompt"].lower().split()))
    return prompts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=31122026)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--arithmetic", type=int, default=1500)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = identity(rng) + formatting(rng) + arithmetic(rng, args.arithmetic) + system(rng)
    banned = eval_prompts()
    clash = [r for r in rows if " ".join(r["messages"][-2]["content"].lower().split()) in banned]
    if clash:
        raise SystemExit(f"{len(clash)} enunciados coinciden con c3a-eval-v1: " + "; ".join(sorted({c['messages'][-2]['content'] for c in clash})))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("# Conversaciones sintéticas para C3a (scripts/make_sft_synthetic.py), CC0.\n")
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"sft | {args.out}: {len(rows)} conversaciones")


if __name__ == "__main__":
    sys.exit(main())
