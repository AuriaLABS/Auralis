# CLI

Fuente de verdad del texto de ayuda: `fn usage()` en `src/main.rs`.
`auralis --help`, `-h` y `help` imprimen ese bloque.

## Verbos

```
auralis train [steps] [checkpoint] [seed] [batch] [accum] [--config FILE] [--model-config FILE] [--scheduler-config FILE] [--corpus FILE] [--dataset FILE] [--eval-windows N] [--skip-test] [--diagnostics]
auralis train-fresh [steps] [checkpoint] [seed] [batch] [accum] [--config FILE] [--model-config FILE] [--scheduler-config FILE] [--corpus FILE] [--dataset FILE] [--eval-windows N] [--skip-test] [--diagnostics]
auralis config [FILE]
auralis inspect [checkpoint] [--json]
auralis release-check [ROOT] [--json] [--manifest FILE] [--blockers FILE] [--c1 FILE] [--benches FILE] [--ci FILE] [--compat FILE] [--tag FILE] [--snapshot-dir DIR]
auralis dp-smoke [steps] [world] [batch] [accum] [--corpus FILE] [--model-config FILE] [--shard] [--save DIR]
auralis dataset build NAME OUT --source TEXT --license TEXT [--transform NAME:DETAIL]... [--split TRAIN,VAL] [--bpe-merges N] FILE...
auralis dataset verify MANIFEST
auralis dist-ckpt inspect DIR
auralis dist-ckpt consolidate DIR OUT
auralis release-manifest [ROOT] [--out FILE] [--verify FILE] [--checkpoint PATH] [--model PATH] [--features LIST]
auralis sec-audit [SRC_ROOT]
auralis bench list [--json|--csv]
auralis bench describe ID [--json|--csv]
auralis eval [checkpoint]
auralis sample CKPT [--seed N] [--tokens N] [--temperature T]... [--prompt TEXT]...
auralis ngram-baseline CKPT --dataset FILE [--order N] [--fit-tokens N] [--tokens-cache FILE]
auralis chat [checkpoint]
auralis check
auralis bpe
```

Binario auxiliar (no está en `fn usage()`): `cargo run --release --bin auralis_numeric`.

## Flags reconocidos

`--config`, `--model-config`, `--scheduler-config`, `--corpus`, `--dataset`, `--eval-windows`, `--skip-test`, `--embedding-lr-scale`, `--output-init`, `--diagnostics`, `--json`, `--csv`, `--out`, `--verify`, `--help`/`-h`/`help`.

`AURALIS_THREADS=N` (1..=8, por defecto 1) reparte los ejemplos de cada
batch entre N threads. El resultado es idéntico bit a bit; con N > 1 `train`
imprime una línea `threads | workers=N`. Diseño y medidas:
[e3-cpu-parallelism.md](e3-cpu-parallelism.md).

`sample` genera muestras reproducibles de un checkpoint, para publicarlas junto a las métricas: cada par (prompt, temperatura) usa su propio generador sembrado con `--seed` y su posición, así que el mismo checkpoint con los mismos argumentos da el mismo texto en el mismo build. Por defecto: semilla 0, 60 tokens, temperatura 0.7 y cuatro aperturas en el registro del corpus C1. `eval` sigue generando muestras no reproducibles para echar un vistazo rápido.

`ngram-baseline` calcula el baseline n-grama interpolado de orden 1 a `--order` (por defecto 5, como pide el listón de C2) sobre los mismos tokens que ve un entrenamiento: el tokenizador del checkpoint y su caché de tokens (`CKPT.tokens`, o `--tokens-cache`) si la clave coincide; si no, vuelve a codificar el dataset y no escribe caché, así que puede ejecutarse junto a un entrenamiento en marcha. Se ajusta sobre los primeros `--fit-tokens` de train (por defecto 100 M, el mismo tope que el trigrama de `train`). Imprime una línea `ngram_n |` con la pérdida de validación y test de cada orden, y otra con los bits por carácter del orden mayor. Detalles en [c2-evaluacion.md](c2-evaluacion.md).

`AURALIS_KERNELS` elige el modo numérico de los kernels ([ADR 0002](adr/0002-kernel-numeric-contract.md)).
Sin definir, `exact` o `reference`: todos los kernels son idénticos bit a bit a su
referencia (el modo por defecto). `fast`: los kernels tolerantes usan su tolerancia
declarada (`tanh` racional en la GELU y, solo en builds con FMA como
`scripts/build_fast.sh`, el tile de matmul con `mul_add`), y `train` imprime una
línea `kernels | mode=fast`. Cualquier otro valor sale con error. Los dos modos son
deterministas.

`--json` y `--csv` son exclusivos en `bench`.

`--approve` y `--create-tag` no son flags de éxito: salen con `approval forbidden` y `tag creation forbidden`. No corta `v1.0.0`.

Config de ejemplo (schema 2): [`examples/tiny.cfg`](../examples/tiny.cfg). Clipping OFF: [`examples/clipping-off.cfg`](../examples/clipping-off.cfg).

Cómo ejecutarlos: [verify.md](verify.md).

Model architecture config (schema 1): [architecture-config.md](architecture-config.md).

Learning-rate scheduler (schema 1): [scheduler.md](scheduler.md).

Gradient clipping policy (RunConfig schema 2): [gradient-clipping.md](gradient-clipping.md).

`auralis dp-smoke` compara el mismo entrenamiento en single-device y en N ranks data parallel simulados; ver [data-parallel.md](data-parallel.md). Con `--shard` reparte el estado de Adam entre los ranks ([sharding.md](sharding.md)). `--save DIR` (solo con `--shard`) guarda al final un checkpoint distribuido; `dist-ckpt inspect` lo verifica y `dist-ckpt consolidate` lo convierte en AURLIS03 ([dist-checkpoint.md](dist-checkpoint.md)).

`--dataset FILE` entrena sobre un dataset manifest v2 verificado; fija splits y merges y es excluyente con `--corpus`. `auralis dataset build` crea el manifest y `auralis dataset verify` lo comprueba contra los ficheros ([dataset.md](dataset.md)).

`--eval-windows N` acota cada evaluación de holdout (validación y test) a N ventanas repartidas uniformemente entre las de la evaluación completa (`floor(j · total / N)`), deterministas e independientes del modelo. La línea de cada split añade `total_windows` y `stderr`, el error estándar de la media de las pérdidas por ventana. Sin la opción, o con N mayor o igual que el total, la evaluación es completa y su salida no cambia. En ambos casos las ventanas se evalúan en `AURALIS_THREADS` threads y se acumulan en orden, así que el resultado no depende del número de threads. El baseline n-grama sigue usando los splits completos.

`--skip-test` evalúa solo validación y no calcula el baseline n-grama (que lee el test): imprime `test | skipped (--skip-test)` y `ngram_baseline | skipped (--skip-test)`, y `run_summary` da `test_loss=skipped test_ppl=skipped`. Sirve para los tramos intermedios de un entrenamiento largo, que así no miran el test hasta el final y se ahorran esa evaluación.

**Caché de tokens.** `train` y `train-fresh` guardan los splits tokenizados
junto al checkpoint (`<checkpoint>.tokens`, [token_cache](../src/token_cache.rs))
y los reutilizan al reanudar: `tokens | cache=hit` en lugar de volver a
codificar el corpus. La clave cubre el tokenizador entero (vocabulario y
merges en orden) y el texto exacto de cada split, y los tokens llevan su
propia huella, así que un tokenizador, corpus o split distinto, o un archivo
dañado, da `cache=miss` y se recodifica. Los tokens de un acierto son los
mismos que los recodificados. `AURALIS_TOKEN_CACHE=0` la desactiva.

**Muestras de texto en el log.** La línea `step` sale cada 20 pasos; la
muestra de texto (`sample=`), solo en el primer y el último paso del tramo y
cada `AURALIS_SAMPLE_EVERY` pasos (500 por defecto, 0 = nunca); en las demás,
`sample=-`. Generarla baja los pesos de la GPU y ejecuta el modelo en CPU: con
44 M de parámetros cada 20 pasos costaba cerca de un tercio del tiempo. No
afecta al entrenamiento: el checkpoint es el mismo con cualquier valor.

**Tiempos.** Cada `train` termina con `timing | prepare_ms tokens_ms setup_ms
train_ms after_train_ms validation_ms save_ms total_ms`: preparar (dataset,
checkpoint o ajuste del tokenizador), tokenizar, montar el modelo y la GPU, el
bucle de entrenamiento, todo lo posterior (validación, test, baseline), la
validación sola y el guardado.

`--embedding-lr-scale X` (experimental) multiplica por X el learning rate del
embedding de tokens. No se guarda: hay que pasarlo en cada reanudación.
`--output-init zero` (experimental, solo `train-fresh`) inicializa a cero una
proyección de salida separada.
