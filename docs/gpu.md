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
- `matmul` en las tres formas del modelo (`A·B`, `A·Bᵀ`, `Aᵀ·B`), con tiles
  de 16×16 en memoria compartida.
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
  tokens/s del forward+backward con el batch de entrenamiento (16).

## Entrenar en GPU: `AURALIS_DEVICE=gpu`

`train` y `train-fresh` calculan el gradiente de cada microbatch en la GPU si
el binario se compiló con `--features gpu` y se pide con `AURALIS_DEVICE=gpu`
(`cpu` es el valor por defecto; otro valor es un error). Sin GPU, o con un
modelo no soportado, `train` falla al arrancar; nunca vuelve a la CPU en
silencio. La salida lo declara con una línea
`device | gpu name=... numeric=tolerant`.

- Las mismas ventanas del corpus, en el mismo orden, que la ruta de CPU.
- Clipping, scheduler, Adam y checkpoints siguen en CPU y no cambian: un
  checkpoint de GPU tiene el mismo formato y se reanuda igual. Adam sobre
  4,8M parámetros es una fracción pequeña del paso; no merece la GPU todavía.
- Curva de pérdida (ADR 0002, punto 3): `tests/gpu_train_curve.rs` entrena 60
  pasos en CPU y en GPU y exige `|Δ| / pérdida ≤ 1e-3` en cada paso
  (medido: 2,3e-7).
- Las ejecuciones de GPU no son iguales bit a bit a las de CPU: no mezcles
  dispositivos al reanudar si quieres comparar fingerprints.

Para C1: `AURALIS_DEVICE=gpu scripts/train_c1.sh SEED`, que compila con la
feature y escribe en `runs/c1-gpu/` para no mezclarse con las ejecuciones de
CPU.
