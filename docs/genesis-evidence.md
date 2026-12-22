# Evidencia Genesis — corpus real

Criterio de salida de Genesis (ROADMAP): Auralis aprende un corpus desde pesos
inicializados desde cero, reduce la pérdida, guarda el estado, lo recupera y
vuelve a generar texto sin framework externo.

Este documento registra una ejecución de ese ciclo sobre texto real, no sobre
`data/corpus.txt` (374 bytes, 11 tokens de validación). No es un tag, no es la
RC y no mueve #121/#122.

## Corpus

`data/quijote-i-x.txt`: capítulos I–X de la primera parte de *Don Quijote*
(Cervantes), dominio público. Fuente: Project Gutenberg ebook #2000, espejo
`GITenberg/Don-Quijote_2000`, archivo `2000-8.txt`. Convertido de ISO-8859-1 a
UTF-8, sin cabecera ni licencia de Gutenberg, párrafos unidos en una línea.

| Dato | Valor |
|---|---|
| sha256 | `c120ae01af8f3cd9eed759fd8f2d2981cccee3bc7d67afd0e1faef6a2d908d95` |
| caracteres | 119 984 |
| tokens BPE (64 merges, vocab 139) | 70 495 |
| split train / validation / test | 63 336 / 3 566 / 3 593 tokens |
| dataset fingerprint | `c4dfb0bbdfd8a902` |
| dataset manifest v2 | [`data/quijote-i-x.dataset`](../data/quijote-i-x.dataset), id `quijote-i-x@c4dfb0bbdfd8a902` |

El split es contiguo (`split_text`): validation y test son el final del
capítulo X y el BPE se ajusta solo con train. `--corpus` usa el archivo tal
cual, sin el ancla que `load_corpus()` repite, para no filtrar texto entre
splits.

## Configuración

- Arquitectura: [`examples/architecture-genesis-small.cfg`](../examples/architecture-genesis-small.cfg)
  — 4 capas, `n_embd=64`, 4 cabezas, `block=64`, `n_ff=256`, LayerNorm,
  posición aprendida. 221 067 parámetros.
- Scheduler: [`examples/scheduler-genesis-cosine.cfg`](../examples/scheduler-genesis-cosine.cfg)
  — 100 pasos de warmup, coseno hasta 10 % en 1 900 pasos.
- RunConfig por defecto: Adam, lr 0.003, clipping 1.0, seed 659918.
  Batch 16, accum 1. 2 000 pasos de optimizador (≈32 épocas).

## Cómo reproducir

```bash
scripts/genesis_real_corpus.sh /tmp/auralis-genesis 500
```

El script entrena 500 pasos con `train-fresh`, reanuda tres veces con `train`
y, en paralelo, hace una sola ejecución continua de 2 000 pasos con la misma
semilla y configuración. Sale con error si los dos checkpoints no son
idénticos byte a byte. Al final ejecuta `eval` sobre el checkpoint reanudado.

## Resultado

Medido en `main@fe897d5` + este PR, rustc 1.97.0, x86_64, Intel Xeon
2.30 GHz, 2 núcleos, solo CPU. Unos 5 100 tok/s; ≈100 s por segmento.

| Pasos | validation loss | validation ppl | test loss | test ppl |
|---:|---:|---:|---:|---:|
| 0 (pesos iniciales) | 4.9343 | 138.98 | 4.9344 | 138.99 |
| 500 (`train-fresh`) | 3.1783 | 24.01 | 3.1981 | 24.49 |
| 1 000 (reanuda) | 2.7976 | 16.41 | 2.8659 | 17.57 |
| 1 500 (reanuda) | 2.6703 | 14.44 | 2.7261 | 15.27 |
| 2 000 (reanuda) | 2.6443 | 14.07 | 2.7178 | 15.15 |
| 2 000 (continua) | 2.6443 | 14.07 | 2.7178 | 15.15 |

El paso 0 coincide con ln(139) = 4.934, la pérdida de una distribución
uniforme sobre el vocabulario.

### Baseline n-grama

`train` imprime ahora una línea `ngram_baseline` calculada sobre los mismos
tokens y el mismo split ([`src/ngram.rs`](../src/ngram.rs)): conteos solo de
train, interpolación Jelinek-Mercer con suavizado add-one en el unigrama, pesos
elegidos en validation sobre una rejilla de 0.05 a 0.95 y reportados en test.
Predice los mismos tokens que `evaluate_tokens_reference`.

| Modelo | validation loss | test loss |
|---|---:|---:|
| uniforme | 4.934 | 4.934 |
| unigrama | 4.394 | 4.389 |
| bigrama (λ2 = 0.95) | 3.220 | 3.235 |
| trigrama (λ3 = 0.65) | 2.691 | 2.765 |
| transformer, 2 000 pasos | **2.644** | **2.718** |

El transformer queda 0.047 nats/token por debajo del trigrama en validation y
en test: unos 4.6 % menos de perplejidad. Es una ventaja real pero pequeña.

**Reanudación:** el checkpoint tras 4 × 500 pasos reanudados es idéntico byte a
byte al de 2 000 pasos continuos
(sha256 `d4c1e798d58f9f5162380848b16c83be1a15f146138d8e70be0bde624e93ee2d`).
Pesos, estado de Adam y scheduler sobreviven al ciclo guardar/cargar sin
pérdida.

**Generación** (`auralis eval`, muestreo aleatorio, cambia en cada ejecución):

```text
T=0.3  Auralis espadués de su primero de Montalbán, y con ellos todo el prim
T=0.3  El gato; y, por la venta, por el mi mi me prometió, señor caball
T=0.3  Pregunta. Díjo le dijo el cura y aquel que en el medio el mundo:
```

El modelo produce palabras y nombres del corpus (Rocinante, Montalbán, el cura,
la venta) y puntuación plausible. La sintaxis se rompe a las pocas palabras.

## Texto completo

Con 120 KB el modelo memoriza (train ≈2.2 frente a validation 2.64). Para
separar «aprende» de «memoriza», el mismo modelo se entrena sobre la novela
entera. Ese corpus no se versiona (2 MB):
`scripts/fetch_quijote.sh` lo reconstruye desde el commit fijado de GITenberg
y comprueba su sha256.

| Dato | Valor |
|---|---|
| sha256 | `05d023b02025bbcb97fa653a6c9ae625e0680b7ec4166a733211d574702660bb` |
| caracteres | 2 062 702 |
| tokens BPE (64 merges, vocab 154) | 1 210 472 |
| split train / validation / test | 1 088 585 / 60 906 / 60 981 tokens |
| dataset fingerprint | `4295960c50fc2829` |

```bash
scripts/fetch_quijote.sh
A="--corpus data/quijote-completo.txt --model-config examples/architecture-genesis-small.cfg --scheduler-config examples/scheduler-genesis-cosine-6000.cfg"
./target/release/auralis train-fresh 2000 full.bin 659918 16 1 $A
./target/release/auralis train 2000 full.bin 659918 16 1 $A
./target/release/auralis train 2000 full.bin 659918 16 1 $A
```

Tres tramos de 2 000 pasos con reanudación. 6 000 pasos × 1 024 tokens son
≈5.6 épocas. Unos 7 minutos por tramo con la misma máquina.

| Modelo | validation loss | validation ppl | test loss |
|---|---:|---:|---:|
| uniforme | 5.037 | 154.0 | 5.037 |
| unigrama | 4.416 | 82.8 | 4.421 |
| bigrama (λ2 = 0.95) | 3.259 | 26.0 | 3.254 |
| trigrama (λ3 = 0.90) | 2.537 | 12.6 | 2.524 |
| transformer, 2 000 pasos | 2.624 | 13.79 | 2.634 |
| transformer, 4 000 pasos | 2.418 | 11.22 | 2.420 |
| transformer, 6 000 pasos | **2.348** | **10.46** | **2.356** |

A 2 000 pasos el transformer aún pierde contra el trigrama. A 6 000 pasos
queda 0.19 nats/token por debajo en validation y 0.17 en test (≈17 % menos
de perplejidad), y la pérdida de train (≈2.36) coincide con la de
validation: aprende sin memorizar y sigue limitado por cómputo.

```text
T=0.3  Auralis escribir la mano de su señora Rocinante, y quiero que tengo en
T=0.3  El gatoda la Mancha, y más que dejaron todos los caballeros andantes de más
```

## Límites

- Un solo autor, castellano del siglo XVII. No mide generalización a otro
  dominio.
- Con 120 KB hay sobreajuste: train ≈2.2 frente a validation 2.64, y la
  mejora de validation casi se para entre 1 500 y 2 000 pasos.
- La carrera de 6 000 pasos no se repitió en continuo: la identidad byte a byte
  de la reanudación solo se comprobó con el corpus de 120 KB.
- El trigrama tiene ventaja en los bordes de ventana: el transformer evalúa en
  ventanas de 64 tokens y su primer token solo ve uno de contexto.
- Una semilla y una configuración. No es una comparación de arquitecturas.
- No sustituye al soak de Foundation ni a la tabla de métricas de la RC (#84).
