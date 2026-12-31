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

## Qué falta

- **Reanudar** con el estado de Adam.
- **Datos de verdad:**
  - conversaciones en español con licencia libre, con manifest y
    deduplicadas contra la evaluación;
  - el conjunto de instrucciones con rúbrica que fija el listón de C3a.
- **Preferencias** (DPO), después del afinado supervisado.
