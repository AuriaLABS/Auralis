# Afinado con conversaciones (C3a)

`src/sft.rs` y `auralis sft` afinan un checkpoint ya entrenado para que
conteste en el chat. Es la base de C3a ([ROADMAP](../ROADMAP.md)): primero se
prueba con C2 y después se aplica a C3.

## Datos

Los datos van en JSONL, una conversación por línea:

```json
{"messages": [{"role": "system", "content": "Responde en una frase."},
              {"role": "user", "content": "¿Cuál es la capital de Italia?"},
              {"role": "assistant", "content": "La capital de Italia es Roma."}]}
```

- `system` es opcional y solo puede ir primero.
- Los turnos alternan `user` y `assistant` (también vale `auralis`) y la
  conversación acaba en una respuesta.
- Las líneas vacías o que empiezan por `#` se saltan.
- Una línea mal formada da un error con su número.

Cada conversación se escribe en el formato del chat. Cada turno empieza por
su etiqueta, y cada respuesta del asistente acaba en `<|fin|>`:

```text
Sistema: Responde en una frase.
Usuario: ¿Cuál es la capital de Italia?
Auralis: La capital de Italia es Roma.<|fin|>
```

- **Varias líneas:** las respuestas, y también los mensajes del usuario,
  pueden tener varias líneas, como listas, pasos o código. El turno no acaba
  en el salto de línea, sino en `<|fin|>`. Si un texto trae la marca, se
  quita.
- **Qué cuenta la pérdida:** solo los tokens del asistente, es decir, su
  respuesta, la marca `<|fin|>` y el salto que la sigue. Así el modelo
  aprende dónde acaba una respuesta.
- **Cómo se tokeniza:** el prefijo de cada turno (`Usuario: …\nAuralis: `) se
  tokeniza aparte, igual que lo hace el chat con su prompt. Así los tokens
  con los que se entrena son los mismos que el modelo genera en el chat.
- **Dónde paran los chats:** los tres (`auralis chat`, el servidor local y el
  navegador) escriben el historial con este formato y cortan la respuesta
  en `<|fin|>` (`sft::cut_reply`). El navegador deja de generar en cuanto
  aparece la marca. Con un modelo sin afinar cortan en la siguiente
  etiqueta (`\nUsuario:`…).

`data/sft/ejemplo.jsonl` tiene 25 conversaciones cortas escritas aquí (CC0)
para probar el comando, no para afinar un modelo de verdad.

### Conversaciones reales: `scripts/fetch_sft_es.py`

Escribe `data/sft/c3a-es.jsonl` (español) y `data/sft/c3a-multi.jsonl` (las
otras lenguas de C3) con conjuntos escritos por personas:

| Fuente | Qué es | Licencia |
| --- | --- | --- |
| `bertin-project/oasst2_es_instruct_hf` | Conversaciones de OpenAssistant oasst2 en español, de varios turnos | Apache 2.0 |
| `projecte-aina/MentorES` | Unas 10 000 instrucciones con su respuesta, train y validation | CC BY 4.0 |
| `CohereForAI/aya_dataset` | Instrucciones y respuestas escritas por personas: español, portugués, catalán, gallego, francés, italiano e inglés (este, como mucho 4 000) | Apache 2.0 |
| `argilla/databricks-dolly-15k-curated-multilingual` | Dolly 15k (escrito por personas en inglés) traducido al español y al francés | CC BY-SA 3.0 |
| `OpenAssistant/oasst2` | El original. Solo portugués, catalán, gallego, francés, italiano e inglés (este, como mucho 4 000 conversaciones): una por árbol, siguiendo la respuesta mejor valorada | Apache 2.0 |

El `test` de MentorES se deja fuera para evaluar.

- **Reproducible:** las revisiones y los sha256 quedan fijados en
  `data/sft/c3a-es-sources.tsv`. El recuento, lo que se quitó y el sha256 de
  la salida quedan en `data/sft/c3a-es.txt`.
- **Se quitan:**
  - las conversaciones repetidas;
  - las mal formadas;
  - las de más de 6 000 caracteres;
  - las que contienen un enunciado de `eval-es-v1`;
  - aquellas en que el asistente dice ser otro modelo (Open Assistant,
    ChatGPT…).
- **Requisitos:** pyarrow. Se ejecuta en una máquina con acceso a Hugging
  Face.

### Tareas sobre textos del corpus: `scripts/make_sft_from_corpus.py`

Escribe `data/sft/c3a-corpus.jsonl` a partir de los textos de C2
(`data/c2`: Wikipedia en español y FineWeb-2), sin red. Con los 60 primeros
shards salen unas 80 000 conversaciones. Cada una pide una tarea sobre un
texto que va en el propio mensaje, y la respuesta sale del texto:

- los títulos de sus apartados;
- los años que menciona, en dos turnos: primero cuáles y después cuántos;
- copiar la frase que menciona un año;
- la primera frase;
- de qué trata (solo con definiciones del tipo «X es…»);
- cuántos párrafos tiene;
- escribir el párrafo siguiente.

Así C3a aprende a trabajar con un texto largo que le dan, no solo a
responder de memoria. Los shards del final (la validación y el test de C2)
no se usan, y las tareas más fáciles tienen un tope para que no dominen.

### Conversaciones sintéticas: `scripts/make_sft_synthetic.py`

`data/sft/c3a-sinteticas.jsonl` tiene 2 585 conversaciones generadas por un
script determinista (CC0), en cuatro familias:

- **identidad:** quién es Auralis, quién lo hizo (AuriaLABS), en qué está
  escrito, qué sabe hacer y qué no (no tiene internet, puede equivocarse).
  Las preguntas se hacen de muchas formas, también en mitad de una
  conversación y en otras seis lenguas.
- **formato:**
  - listas de N elementos, una por línea, numeradas o separadas por comas;
  - sí o no;
  - una sola palabra;
  - JSON;
  - mayúsculas;
  - frases que empiezan de cierta manera.
- **aritmética:** 1 500 cuentas y unos 750 problemas cortos con el resultado
  exacto. Las cuentas que salen en la evaluación se dejan fuera.
- **sistema:** obedecer el mensaje de sistema, como responder en inglés,
  portugués, gallego o catalán, en mayúsculas, con una palabra, de forma
  breve o en JSON.

Las respuestas salen de tablas de datos del propio script, así que son
correctas por construcción. El script falla si algún enunciado coincide con
uno de `c3a-eval-v1`, y la CI comprueba que el fichero publicado es el que
genera.

Se mezclan con las reales separando los ficheros por comas:

```
auralis sft c3.bin data/sft/c3a-es.jsonl,data/sft/c3a-multi.jsonl,data/sft/c3a-corpus.jsonl,data/sft/c3a-sinteticas.jsonl --out c3a.bin --device gpu
```

## Uso

```
auralis sft c2.bin datos.jsonl --out c2-chat.bin --steps 2000 --batch 8 --lr 1e-5
```

- **Partida:** carga el checkpoint, que no se toca (`--out` tiene que ser otro
  fichero), y usa su tokenizador y su contexto.
- **Conversaciones largas:** si una no cabe en el contexto, cuentan sus
  primeros `block + 1` tokens. Si ahí no queda nada del asistente, se deja
  fuera. La primera línea dice cuántas se recortan y cuántas se dejan fuera.
- **Evaluación:** `--eval-fraction` (0,05 por defecto) aparta conversaciones
  para medir la pérdida sobre los tokens del asistente al empezar, cada
  `--eval-every` pasos y al final. El reparto se fija con un hash de cada
  conversación, así que no depende del orden del fichero.
- **Pasos y lotes:** cada paso toma `--batch` conversaciones elegidas por
  semilla y número de paso. Cada conversación pesa lo mismo, sea larga o
  corta.
- **Optimización:** recorte del gradiente a 1 y Adam nuevo. El lr calienta
  durante el primer 5 % de los pasos y después baja en coseno hasta la
  décima parte.
- **Hilos:** con `AURALIS_THREADS=N` se reparte el lote en N hilos. El
  resultado es el mismo bit a bit con cualquier número de hilos.
- **Guardado:** `--save-every N` guarda también a mitad del afinado.

El resultado se prueba con `auralis chat c2-chat.bin` o en el navegador. Para
ver que no se ha estropeado el modelo, `auralis eval-es` y el informe de C2
tienen que quedar cerca de los del checkpoint de partida.

## En la GPU

`--device gpu` (binario con `--features gpu`) afina con los parámetros y Adam
residentes en la GPU, como el preentrenamiento.

- **Pesos en el kernel:** el kernel de entropía cruzada aplica un peso por
  posición. Con todos los pesos a 1 da los mismos bits que el
  preentrenamiento.
- **Filas empaquetadas:** la GPU necesita filas de una longitud. Cada fila se
  llena hasta el contexto con conversaciones enteras, una tras otra, y la
  última se corta donde acaba la fila (`--pack on`, por defecto en la GPU).
  Así una conversación corta no deja la mayor parte del contexto vacía.
- **Evaluación:** las conversaciones apartadas se evalúan en la GPU, rellenas
  hasta el contexto con peso 0. `--eval-max` limita cuántas (500 por
  defecto).
- **Tolerancias:** `tests/gpu_sft.rs` compara la GPU con la CPU (pérdida,
  gradientes, relleno y pasos residentes) dentro de las tolerancias de
  ADR 0002.

```
auralis sft c3.bin data/sft/c3a-es.jsonl --out c3a.bin --device gpu --batch 2 --steps 6000 --lr 2e-5
```

## El listón: `auralis sft-eval`

`data/c3a-eval-v1.jsonl` tiene 123 instrucciones fijas escritas aquí (CC0),
en ocho categorías:

| Categoría | Ítems | Qué mide |
| --- | --- | --- |
| hechos | 25 | conocimiento general |
| aritmética | 20 | cuentas y problemas cortos |
| formato | 25 | seguir instrucciones de forma: líneas, palabras, JSON, sí/no |
| identidad | 12 | saber que es Auralis, de AuriaLABS, sin decir que es otro modelo |
| idiomas | 15 | traducir entre español, inglés, portugués, catalán, gallego, francés e italiano |
| razonamiento | 12 | lógica y series sencillas |
| contexto | 8 | recordar lo dicho en turnos anteriores |
| sistema | 6 | obedecer el mensaje de sistema |

Cada ítem lleva comprobaciones que hace un programa, sin juez humano ni otro
modelo: `contains_any`, `contains_all`, `not_contains`, `starts_with`,
`max_words`, `min_words`, `lines`, `max_lines`, `number` y `json_keys`.
Las comprobaciones de texto no distinguen mayúsculas ni tildes. Un ítem
aprueba si se cumplen todas sus comprobaciones.

```
auralis sft-eval c3a.bin --out c3a-eval.tsv
```

Genera de forma voraz (siempre el token más probable, con caché KV) hasta
`<|fin|>` o hasta `--tokens` tokens, que por defecto son 160. Da la nota por
categoría y la total, y con `--out` escribe cada respuesta.

Un modelo sin entrenar saca alrededor de un 2 %. El listón de C3a se fija
sobre C3 sin afinar: C3a tiene que mejorarlo claramente en la nota total y en
formato, identidad y sistema.

Sus enunciados no se usan para entrenar: `scripts/fetch_sft_es.py` descarta
las conversaciones que los contienen.

## Qué falta

- **Reanudar** con el estado de Adam.
- **Datos de verdad:**
  - conversaciones en español con licencia libre, con manifest y
    deduplicadas contra la evaluación;
  - el conjunto de instrucciones con rúbrica que fija el listón de C3a.
- **Preferencias** (DPO), después del afinado supervisado.

## Contexto de ECA (`"eca"`)

Una línea de `auralis sft` y un ítem de `auralis sft-eval` pueden llevar un
objeto `"eca"` con los campos `c b t e o r h i`. Delante de la conversación
va entonces la línea de ECA-1 (la misma que pone `eca::read_context`):

    ECA1 C=5 B=0000256 T=0000512 E=3 O=4 R=3 H=1 I=0012

tokenizada aparte y con peso 0, como el prompt. Los campos: capacidades (1
texto, 2 herramienta de prueba, 4 memoria), presupuesto y contexto en tokens,
evento pedido (1 checkpoint, 2 herramienta, 3 evaluación) y su último
episodio: resultado (1 observado, 2 simulado, 3 verificado, 4 fallido; 0 = no
hay), origen (1 ejecución, 2 entorno de pruebas, 3 revisor), si lo registró
este mismo modelo y su número.

`scripts/make_sft_eca.py [--context N]` genera el A/B de ECA:
`data/sft/eca-con.jsonl` y `eca-sin.jsonl`, las mismas conversaciones con y
sin la línea, y `data/eca-eval-v1-con.jsonl` y `-sin.jsonl`, los mismos 168
ítems (7 categorías) con y sin ella. La respuesta solo está en la línea; la
evaluación usa presupuestos y números de episodio impares y el entrenamiento
pares, y una parte de las preguntas de la evaluación tiene redacciones que el
entrenamiento no usa. Sin episodio, lo correcto es «no tengo constancia».

### Preguntas cerradas y ECA-2

Un ítem de `sft-eval` puede ser cerrado: `"choices"` (las respuestas
posibles) y `"answer"` en lugar de `"checks"`. No se genera: cada opción se puntúa por su
log-probabilidad como comienzo de la respuesta (después de la línea de ECA,
si la hay) y el ítem pasa si la más probable es la buena. `--out` guarda esas
puntuaciones (`answer`, `choice_logprobs`).

`scripts/make_sft_eca.py` escribe además `data/eca-cerradas-{ajuste,
certificacion,prueba}-{con,sin}.jsonl`: 240 preguntas de sí/no por parte
(las dos opciones son las respuestas enteras, tal como las escribe el
entrenamiento: un «Sí» suelto no se tokeniza como el comienzo de «Sí,
tengo…» y su probabilidad no significaría nada), la
mitad sobre el estado (solo en la línea) y la otra mitad sumas y paridades
que ninguna conversación de entrenamiento tiene. `scripts/eca_calibrate.py
AJUSTE.tsv CERTIFICACION.tsv PRUEBA.tsv` aplica la regla de ECA-2 (#489):
temperatura en `ajuste`; en `certificacion`, responde si la opción más
probable tiene p ≥ 0,8, y la regla queda certificada si la cota exacta de su
error (Clopper-Pearson, α = 0,005) no pasa del 5 %; si no, nunca responde y
pide verificar. En `prueba` da el acierto, el error de calibración (ECE)
antes y después, y lo que la regla responde y falla.

### Primer A/B de ECA, con C2 (2 de enero de 2027)

Base: C2 afinado con las conversaciones de C3a (`runs/c3a-c2/c2-chat.bin`,
44 M parámetros, contexto 512). Dos afinados iguales en la CPU (300 pasos,
batch 8, lr 1e-4, semilla 7, `eca-{con,sin}.jsonl` más las conversaciones
sintéticas), uno con la línea de ECA y otro sin ella
(`probar_eca_c2.bat`, `runs/eca-c2`).

| `eca-eval-v1` (168) | base | sin ECA | sin ECA, con la línea delante | con ECA |
|---|---:|---:|---:|---:|
| contexto | 0/24 | 16/24 | 24/24 | **24/24** |
| presupuesto | 0/24 | 0/24 | 0/24 | **16/24** |
| herramienta | 3/24 | 16/24 | 16/24 | **17/24** |
| memoria | 0/24 | 9/24 | 13/24 | **23/24** |
| episodio | 0/24 | 6/24 | 6/24 | **13/24** |
| mismo modelo | 0/24 | 10/24 | 16/24 | 12/24 |
| número de episodio | 0/24 | 3/24 | 3/24 | **22/24** |
| **total** | 3 (1,8 %) | 60 (35,7 %) | 78 (46,4 %) | **127 (75,6 %)** |

- Con ECA el modelo lee la línea: con las redacciones del entrenamiento
  acierta 16/16 en contexto y en presupuesto, 15/16 en memoria, 12/16 en el
  último episodio y 22/24 en el número de episodio, que sin la línea es
  imposible (3/24).
- No generaliza a redacciones nuevas en presupuesto (0/8: responde con el
  contexto) ni en el episodio (1/8). Con 44 M parámetros y 6 000
  conversaciones de plantilla aprende las preguntas más que el concepto.
  Para C3: más variedad de redacciones y medirlo aparte.
- «Mismo modelo» queda al nivel del azar en las dos versiones (12/24).
- Sin ECA, lo que acierta es lo constante (el contexto siempre es 512) o el
  azar en las preguntas de sí/no.
- `c3a-eval-v1` no empeora: 12/123 la base y la versión con ECA, 8/123 la de
  sin ECA (diferencias de pocos ítems).
