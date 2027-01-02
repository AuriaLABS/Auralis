# GPU single-device contract (#68)

`GPU_SCHEMA_VERSION = 1`

Single-device GPU boundary on top of #67 buffers.

- `GpuRuntime::detect()` is unavailable in CI;
- hardware `kernel_matmul` fails closed;
- `staged_matmul` copies host→gpu then falls back to OptimizedCpu and records transfer cost;
- the product default stays OptimizedCpu;
- Engine `DeviceId` / `BackendId` are not extended in this slice.

Does **not** enable GPU by default and does **not** claim a measured GPU speedup.

## Backend real con wgpu (feature `gpu`)

`src/gpu_wgpu.rs`, detrás de `--features gpu` (wgpu 31: Vulkan, DX12, Metal).
Primer tramo hacia entrenar C1 en GPU:

- `GpuContext::new()` elige el adaptador de alto rendimiento. Una emulación
  por CPU (lavapipe, WARP) se rechaza salvo con `AURALIS_GPU_ALLOW_SOFTWARE=1`,
  que usan los tests.
- `matmul` en las tres formas del modelo (`A·B`, `A·Bᵀ`, `Aᵀ·B`). Cada
  workgroup de 16×16 hilos calcula un tile de 64×64 celdas (4×4 por hilo, en
  registros), con bloques de 16 en `k` en memoria compartida (E4, primer paso).
- **Contrato numérico (ADR 0002): kernel tolerante y determinista.** Cada
  celda la calcula un solo hilo sumando `k = 0..inner` en orden, así que el
  resultado no depende de la GPU ni del reparto en workgroups. El driver puede
  fusionar `a*b + c`, de modo que declara el mismo límite que el tile FMA de
  CPU: `|gpu − exacto| ≤ inner · GPU_MATMUL_REL_BOUND · Σ|a·b|`
  (`GPU_MATMUL_REL_BOUND = FMA_MATMUL_REL_BOUND`). `tests/gpu_matmul.rs` lo
  comprueba en las formas de C1 y en bordes que no dividen el tile.
- `auralis-gpu info` muestra el adaptador; `auralis-gpu bench` comprueba el
  límite y mide GFLOP/s del kernel en las formas de un paso de C1.

```
cargo build --release --features gpu --bin auralis-gpu
target/release/auralis-gpu info
target/release/auralis-gpu bench
```

## Paso de entrenamiento en GPU (`src/gpu_train.rs`)

`GpuTrainer` hace en la GPU el paso completo del modelo de referencia:
embeddings, LayerNorm, atención causal multi-cabeza, GELU, cross-entropy y
todo el backward, con la misma pérdida y el mismo gradiente medio del
minibatch que `batch::backward_batch_into`.

- **Modelo soportado:** LayerNorm, posiciones aprendidas absolutas, atención
  densa (`n_kv_head = n_head`, sin ventana), sin recurrencia ni memoria.
  Cualquier otra configuración se rechaza; no se aproxima.
- **Disposición:** parámetros, gradientes y activaciones en un solo buffer;
  el paso es una lista fija de dispatches (209 en C1) que se graba una vez y
  se repite en una sola submission.
- **Numérica (ADR 0002): tolerante y determinista.** Cada valor lo calcula un
  hilo sumando en orden fijo, así que el mismo lote da los mismos bits. El
  orden de las sumas difiere del de CPU (el lote es una matriz, no secuencia a
  secuencia), así que declara `GPU_TRAIN_LOSS_REL_TOL = 1e-5` en la pérdida y
  `|gpu − cpu| ≤ GPU_TRAIN_GRAD_TOL · (|cpu| + max|cpu|)` con
  `GPU_TRAIN_GRAD_TOL = 1e-4` en cada gradiente. `tests/gpu_train.rs` lo
  comprueba en formas pequeñas e impares; la forma completa de C1 está como
  test `--ignored` (medido: 0,3 % del límite).
- `auralis-gpu train-bench [batch]` compara un paso de C1 con la CPU y mide
  tokens/s del forward+backward con batch 1, 4 y el pedido (16 por defecto).
  Cada paso va en su propio envío: Windows reinicia una GPU cuyo envío dura
  más de unos 2 s (TDR) y wgpu lo da como dispositivo perdido. Medir 20 pasos
  en un solo envío lo provocó en una RTX 3060.
  Con el batch pedido añade un perfil por kernel (`profile |`): tiempo de
  cada kernel en un paso y GFLOP/s de la matmul.

### Primera medición en hardware real

NVIDIA GeForce RTX 3060 (Vulkan, driver 621.47, Windows), modelo de referencia
de C1:

| | batch 1 | batch 4 | batch 16 |
|---|---:|---:|---:|
| ms por paso (mediana de 10) | 28,4 | 57,1 | 254,9 |
| tok/s, forward+backward | 4 499 | 8 974 | 8 033 |

El paso completo de C1 coincide con la CPU dentro de las tolerancias
declaradas. El matmul da 170–520 GFLOP/s en las formas del paso, todas dentro
de `GPU_MATMUL_REL_BOUND`. La CPU del mismo PC (Ryzen 7 2700X, 8 threads,
`x86-64-v3`) entrena C1 a unos 2 350 tok/s, contando Adam.

### E4: kernels del paso (2026-12-25)

Misma GPU y driver. El perfil por kernel (`profile |` de `train-bench`) guió
cada cambio:

| cambio | ms por paso, batch 16 | tok/s |
|---|---:|---:|
| punto de partida | 254,9 | 8 033 |
| matmul con tiles de 64×64 en registros | 187,8 | 10 907 |
| dK/dV, P·V y dQ con un hilo por componente | 93,5 | 21 895 |
| sumas por columna con 16 hilos por columna | 84,7 | 24 166 |
| split-K determinista y puntuaciones de atención por (i, j) | **64,5** | **31 772** |

Batch 1 y 4 quedan en 14,5 y 23,7 ms (8 807 y 21 639 tok/s). En el último
perfil la matmul es el 51 % del paso a 1,6 TFLOP/s en conjunto; le siguen las
puntuaciones de atención (12 %) y P·V (7 %). Cada valor se sigue calculando
en un orden fijo, así que el paso es determinista para una GPU y un driver, y
coincide con la CPU dentro de las mismas tolerancias.

**Paso de entrenamiento completo** (`step |` de `train-bench`, batch 16,
mediana de 10):

| ruta | ms por paso | tok/s |
|---|---:|---:|
| Adam en CPU: subir pesos, GPU, bajar gradientes, clipping y Adam en CPU | 154,0 | 13 295 |
| residente: pesos, clipping y Adam en GPU | 64,7 | 31 640 |
| residente, varios buffers y atención en tiles | 55,6 | 36 860 |
| residente, matmul de 128×128 | **51,7** | **39 589** |

Con Adam en CPU, 116 ms son backward y transferencias, y el clipping y Adam
suman otros 30 ms. Bajar a la CPU pesos y momentos cuesta 123 ms; en un
entrenamiento solo se bajan los pesos cada 20 pasos y todo al final.

### Varios buffers y modelos de tamaño C2

Un buffer de almacenamiento admite como mucho 2 GiB en la RTX 3060, y un paso
de C2 necesita más. El paso se reparte en hasta 7 buffers (`GPU_MAX_BUFFERS`;
con el de enteros son los 8 que wgpu deja enlazar por etapa): los shaders
leen y escriben con `ld`/`st`, que eligen el buffer con los 3 bits altos del
offset. Ningún tensor cruza buffers. Si falta memoria, `GpuTrainer::new`
devuelve un error, no un pánico.

Los parámetros empiezan siempre en el buffer 0. Si parámetros, gradientes y
los dos momentos de Adam caben juntos (16 bytes por parámetro: hasta unos
130 M), van uno tras otro en el buffer 0, como hasta ahora. Si no, los
gradientes y cada momento ocupan un buffer propio desde su primer elemento,
así que el gradiente del parámetro `s` sigue en `s + gp`. Los kernels y su
orden no cambian: `split_state_layout_gives_the_same_bits` exige los mismos
bits en gradientes, pasos de Adam y estado descargado. El límite pasa a ser
que los parámetros quepan en un buffer: unos 500 M en f32.

La atención usa un kernel `bmm`: las seis operaciones (Q·Kᵀ, dO·Vᵀ, P·V,
dS·K, dSᵀ·Q, Pᵀ·dO) como productos por (batch, cabeza) con los tiles de la
matmul. Las entradas enmascaradas suman ceros exactos, así que el resultado es
el de los kernels por fila que sustituye.

`auralis-gpu c2-bench [batch...]`: modelo de 46,1 M parámetros (vocabulario
32 000, 12 × 384, 6 cabezas, contexto 512, ff 1 536), entrenamiento residente:

| batch | memoria | buffers | ms por paso | tok/s |
|---:|---:|---:|---:|---:|
| 4 | 1 960 MiB | 1 | 271 | 7 549 |
| 8 | 3 209 MiB | 2 | 619 | 6 619 |
| 16 | 5 707 MiB | 3 | sin memoria | — |

Las salidas de al menos 8 tiles de 128×128 usan `matmul_big` (8×8 celdas por
hilo, lecturas vec4 de memoria compartida); las demás, el kernel de 64×64.
El umbral salió de un barrido en la 3060 (`c2 | umbral` en `c2-bench`):
matmul de C2 en 207 ms con 96 tiles, 176 ms con 8 y 175 ms con 1. En el perfil
de batch 4 la matmul es ya el 53 % del paso a 2,4 TFLOP/s; la atención, el
12 %, y la entropía cruzada sobre 32 000 clases, el 9 %.

Un tile de 32×32 para salidas pequeñas se probó y se descartó: 932 GFLOP/s
frente a 1 870 del de 64×64. Las salidas pequeñas con `k` largo (gradientes de
pesos) usan split-K: `k` en trozos de al menos 256 que `matmul_reduce` suma en
orden.

### Recomputar activaciones (E5)

Con modelos del tamaño de C3 las activaciones guardadas para el backward son
lo que no cabe: en la RTX 3060, un modelo de 220 M con contexto 1 024 y batch
1 ocupa 6,0 GB y entrena a 1 161 tok/s, pero uno de 369 M pide 9,1 GB y la
GPU lo rechaza (`runs/medir-c3.txt`, 30 de diciembre de 2026).

Con `recompute`, cada capa guarda solo su entrada y un único juego de
buffers sirve a todas las capas para lo demás (normas, Q, K, V, la matriz
de atención, la FFN). Antes del backward de cada capa se repite su forward
sin la salida. Son los mismos kernels sobre las mismas entradas:
`recomputed_activations_give_the_same_bits` exige los mismos bits en
gradientes, pérdidas, pasos de Adam y estado, también con el estado del
optimizador repartido. Cuesta un forward más por paso, del orden de un
tercio del cálculo.

Se activa solo cuando las activaciones de todas las capas pasarían de
`RECOMPUTE_AUTO_BYTES` (2 GiB); `AURALIS_GPU_RECOMPUTE=1` o `=0` lo fuerza.
C1 y C2 no cambian.

### Pasos en varios envíos (límite de Windows)

Windows reinicia la GPU cuando un envío pasa de unos dos segundos (TDR), y
wgpu lo ve como un dispositivo perdido. Con recomputación, un modelo de 369 M
cabe en la RTX 3060 (6,1 GB), pero su paso entero en un solo envío lo
superaba: `Parent device is lost` en `medir_c3` (30 de diciembre de 2026).

El paso se parte en envíos de como mucho `SUBMIT_FLOP` (250 GFLOP
equivalentes, del orden de una décima de segundo en la 3060): los productos
cuentan `2·filas·interior·columnas` y los kernels de atención por fila, diez
veces más lentos por FLOP, cuentan diez veces. La cola mantiene el orden, así
que el resultado no cambia: `split_submissions_give_the_same_bits` lo exige
con un envío por operación. `AURALIS_GPU_SUBMIT_GFLOP` cambia el presupuesto,
y `c2-bench` dice cuántos envíos hace por paso. C1 y C2 caben en uno o dos.

### Softmax de atención por filas

`attn_fwd` (softmax causal) y `attn_bwd_q` (dS a partir de dP) usaban un hilo
por fila de la matriz de atención: hilos vecinos leían filas separadas por
`t` elementos, sin agrupar los accesos, y cada uno recorría su fila en serie.
Con contexto 1 024 se llevaban hasta el 35 % del paso de un modelo de C3
(`runs/medir-c3.txt`). Ahora va un grupo de 64 hilos por fila: el hilo `l`
toma las columnas `l, l + 64, …`, y el máximo y la suma de la fila se
reducen en memoria compartida en un árbol de orden fijo. El resultado es
determinista; cambia el orden de la suma respecto al kernel anterior, dentro
de la tolerancia declarada frente a la CPU (`tests/gpu_train.rs`,
`tests/gpu_train_curve.rs`).

### Lectura anticipada en `matmul_big` (opcional, por medir)

`matmul_big_pf` es `matmul_big` con dos cambios en las lecturas, no en las
cuentas:

- Lee en registros el siguiente bloque de 16 en `k` mientras multiplica el
  actual, para que la espera a la memoria global se solape con el cálculo.
- En los tiles que caen enteros dentro de A y B, lee sin comprobar bordes.

La memoria compartida acaba con los mismos valores y cada celda suma los
mismos productos en el mismo orden, así que da **los mismos bits** que
`matmul_big`. `tests/gpu_train.rs` lo exige en todos los gradientes de un
paso, con tiles enteros y parciales, las tres disposiciones y split-K.

Está apagado por defecto hasta medirlo en hardware real:
`AURALIS_GPU_PREFETCH=1` lo enciende en `train` y en los benches.
`auralis-gpu c2-bench` acaba con una comparación (`c2 | prefetch`): comprueba
los bits y mide, en tres rondas alternas, el tiempo de los productos de
128×128 y del paso con cada kernel. En lavapipe (CPU) solo sirve para ver
que funciona; la medida que decide es la de la RTX 3060, con la GPU libre.

### Lecturas directas en `matmul_big` (`matmul_big_direct`, por defecto)

Todas las lecturas de los kernels pasan por `ld`, que elige entre los siete
buffers con un `switch` en cada elemento, y `matmul_big` además comprueba la
disposición (normal o traspuesta) y los bordes en cada uno.
`matmul_big_direct` lee como `matmul_big_pf` (el siguiente bloque mientras
multiplica el actual), pero en los tiles enteros elige el buffer y la
disposición una vez por tile y lee con pasos fijos directamente del buffer.
La memoria compartida recibe los mismos valores en los mismos sitios y cada
celda suma lo mismo en el mismo orden: **los mismos bits** que `matmul_big`
(`direct_matmul_gives_the_same_bits`, también con los tensores repartidos
en varios buffers). Se puede cambiar a mitad de un entrenamiento sin alterar
nada.

Medido en la RTX 3060 con un paso de C3 (batch 8, 1 de enero de 2027,
`runs/medir-matmul.txt`):

| kernel | productos de 128×128 | paso | tok/s |
|---|---:|---:|---:|
| `matmul_big` | 6 416 ms | 9 434 ms | 868 |
| `matmul_big_pf` | 11 597 ms | 14 617 ms | 560 |
| `matmul_big_direct` | 4 362 ms | 7 381 ms | 1 110 |

Es el kernel por defecto. `matmul_big_pf` sale mucho más lento (se descarta).
`AURALIS_GPU_MATMUL=big` o `=pf` vuelven a los otros.

El mismo perfil (con `matmul_big`) daba la matmul en el 67 % del paso a
3,1 TFLOP/s, los productos de atención (`bmm`) en el 20 % y `ln_fwd` en el
5,7 %: un hilo por fila recorría las 1 024 columnas en serie. `ln_fwd` y
`ln_bwd_x` usan ahora un grupo de 64 hilos por fila, como el softmax de
atención, con las sumas en un árbol de orden fijo (cambia el orden de la
suma, dentro de la tolerancia frente a la CPU).

El adaptador de la 3060 (driver 621.47) ofrece tensor cores por Vulkan:
`cooperative_matrix=16x16x16 F16->F32` (y 16×8×16, 16×8×8). `auralis-gpu matmul-ab [batch]` compara los tres en un
paso del modelo de `AURALIS_C2_SHAPE` (por defecto C3, batch 8), con un solo
entrenador vivo cada vez para que quepa: comprueba los bits y da el tiempo de
los productos de 128×128 y del paso. `auralis-gpu info` dice además si el
adaptador tiene `shader_f16`, subgrupos y qué configuraciones de «cooperative
matrix» (tensor cores) ofrece.

### Productos de atención: `bmm_direct` y elección automática

Los productos de atención por (lote, cabeza) suponían el 20 % del paso de C3
con `matmul_big` (27 % con `matmul_big_direct`). `bmm_direct` hace con ellos
lo mismo que `matmul_big_direct`: en los tiles enteros calcula una vez la
dirección del bloque de cada operando, su paso por fila y el buffer, en vez
de las divisiones de `bm_addr` y el `switch` de `ld` en cada elemento, y lee
el tile siguiente mientras multiplica. Da **los mismos bits** que `bmm`
(`direct_attention_products_give_the_same_bits`).

Como da igual cuál se use, el entrenamiento lo decide midiendo: al crear el
entrenador de la GPU, `GpuTrainer::autotune_bmm` cronometra todos los
productos de atención del paso con los dos kernels (el mejor de tres, dos
rondas) y se queda con `bmm_direct` si es al menos un 2 % más rápido. El log
lo dice (`gpu | atención: bmm … ms, bmm_direct … ms por paso -> …`). Así
entra a mitad de un entrenamiento sin medir aparte ni cambiar los números.
`AURALIS_GPU_BMM=direct|plain` fija uno y se salta la medida.

## Entrenar en GPU: `AURALIS_DEVICE=gpu`

`train` y `train-fresh` calculan el gradiente de cada microbatch en la GPU si
el binario se compiló con `--features gpu` y se pide con `AURALIS_DEVICE=gpu`
(`cpu` es el valor por defecto; otro valor es un error). Sin GPU, o con un
modelo no soportado, `train` falla al arrancar; nunca vuelve a la CPU en
silencio. La salida lo declara con una línea
`device | gpu name=... numeric=tolerant`.

- Las mismas ventanas del corpus, en el mismo orden, que la ruta de CPU.
- **Entrenamiento residente (por defecto en GPU, E4).** Con
  `gradient_accumulation_steps = 1` y sin `--diagnostics`, los parámetros y
  los momentos de Adam viven en la GPU: cada paso sube solo el batch, calcula
  en la GPU la norma global del gradiente (suma f32 en dos etapas de orden
  fijo), el clipping y Adam (la misma fórmula que `Adam::update`, con la tasa
  de aprendizaje del scheduler y las correcciones de sesgo calculadas en CPU),
  y baja solo las pérdidas y la norma. La salida lo declara con
  `device | resident=on`. Los pesos vuelven a la CPU para cada muestra del log
  (cada 20 pasos); pesos y momentos, al final, antes de evaluar y guardar: el
  checkpoint tiene el mismo formato y se reanuda igual. `grad_post` es
  `grad_pre · clip_scale`, no una segunda norma. `AURALIS_GPU_RESIDENT=0`
  devuelve Adam a la CPU (`train_step_reuse`); la acumulación de gradientes y
  `--diagnostics` también usan esa ruta.
- `tests/gpu_train_curve.rs` comprueba la ruta residente contra la CPU: la
  misma curva de pérdida y la misma norma (`≤ 1e-3` relativo), las mismas
  decisiones de clipping, y tras sincronizar, parámetros y momentos dentro de
  `1e-3` del máximo de cada vector.
- Curva de pérdida (ADR 0002, punto 3): `tests/gpu_train_curve.rs` entrena 60
  pasos en CPU y en GPU y exige `|Δ| / pérdida ≤ 1e-3` en cada paso
  (medido: 2,3e-7).
- **Evaluación en GPU.** Validación y test se calculan con el mismo
  entrenador, solo el paso hacia delante (`GpuTrainer::sequence_losses`), de
  `batch` ventanas en `batch` ventanas
  (`eval::evaluate_tokens_batched`): las mismas ventanas, el mismo orden y la
  misma acumulación que en CPU, con la última ventana corta en CPU. La línea
  lo declara con `device=gpu`. Dentro de `GPU_TRAIN_LOSS_REL_TOL` de la CPU
  (`tests/gpu_train.rs`); con un modelo de 2×64 y el Quijote salió igual a 4
  decimales. `AURALIS_GPU_EVAL=0` la deja en CPU; si la GPU falla, se repite
  en CPU y se avisa.
- **Límite de espera.** Cada espera a la GPU dura como mucho
  `AURALIS_GPU_TIMEOUT_S` segundos (300 por defecto); pasado ese tiempo el
  proceso termina con «la GPU no respondió». Sin límite, un reinicio del
  controlador (TDR de Windows, por ejemplo con otra tarea pesada en la misma
  tarjeta) dejaba el entrenamiento esperando para siempre sin error.
  `scripts/train_c2.sh` repite entonces el tramo desde el mismo checkpoint,
  hasta 3 veces.
- Las ejecuciones de GPU no son iguales bit a bit a las de CPU: no mezcles
  dispositivos al reanudar si quieres comparar fingerprints.

Para C1: `AURALIS_DEVICE=gpu scripts/train_c1.sh SEED`, que compila con la
feature y escribe en `runs/c1-gpu/` para no mezclarse con las ejecuciones de
CPU.
