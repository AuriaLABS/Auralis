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

Cada conversación se escribe en el formato del chat, un turno por línea:

```text
Sistema: Responde en una frase.
Usuario: ¿Cuál es la capital de Italia?
Auralis: La capital de Italia es Roma.
```

Los saltos de línea dentro de un turno pasan a espacios, porque el chat corta
la respuesta en el primer `\n`.

La pérdida cuenta **solo los tokens del asistente**: su respuesta y el `\n`
que la cierra, para que el modelo aprenda dónde acabar. El prefijo de cada
turno (`Usuario: …\nAuralis: `) se tokeniza aparte, igual que el chat
tokeniza su prompt. Así los tokens con los que se entrena son los mismos que
el modelo genera en el chat.

`data/sft/ejemplo.jsonl` tiene 25 conversaciones cortas escritas aquí (CC0)
para probar el comando, no para afinar un modelo de verdad.

### Conversaciones reales: `scripts/fetch_sft_es.py`

Escribe `data/sft/c3a-es.jsonl` con dos conjuntos escritos por personas:

| Fuente | Qué es | Licencia |
| --- | --- | --- |
| `bertin-project/oasst2_es_instruct_hf` | Conversaciones de OpenAssistant oasst2 en español, de varios turnos | Apache 2.0 |
| `projecte-aina/MentorES` | Unas 10 000 instrucciones con su respuesta, train y validation | CC BY 4.0 |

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

## Qué falta

- **GPU.** El afinado va en la CPU. Con C2 sirve; para C3 hace falta la
  pérdida con máscara en el entrenador de GPU.
- **Reanudar** con el estado de Adam.
- **Datos de verdad:**
  - conversaciones en español con licencia libre, con manifest y
    deduplicadas contra la evaluación;
  - el conjunto de instrucciones con rúbrica que fija el listón de C3a.
- **Preferencias** (DPO), después del afinado supervisado.
