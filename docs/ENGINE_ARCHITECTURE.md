# Auralis Engine 0.3 — arquitectura actual

Este documento describe **el Engine que existe y está integrado hoy**. No es una lista de aspiraciones del roadmap.

La regla de lectura es simple:

- **reference** significa una ruta deliberadamente sencilla que sirve como oráculo semántico;
- **optimized** significa una ruta promovida solo después de equivalencia + benchmark;
- **experimental** significa que existe código o evidencia, pero no forma parte de la ruta productiva;
- una capacidad futura se nombra como deuda o transición, no como si ya estuviera implementada.

El Engine sigue siendo FP32, CPU-first y sin dependencia de un framework externo de deep learning.

---

## 1. Módulos y responsabilidades

### `model`
Contiene el decoder-only GPT, sus parámetros, forward de entrenamiento, forward de evaluación/inferencia, backward y workspaces específicos del modelo.

Responsabilidades principales:

- configuración estructural del modelo;
- parámetros y escritura/lectura del vector plano;
- forward con caches cuando el backward los necesita;
- forward de evaluación sin materializar caches de backward;
- logits/generación;
- backward explícito;
- diagnóstico forward opt-in por layer/tensor.

### `training`
Orquesta un optimizer step reproducible.

Mantiene dos familias deliberadas:

- `train_step`: referencia Foundation, simple y allocation-heavy;
- `train_step_reuse`: ruta Engine productiva con buffers persistentes.

Además expone rutas opt-in separadas:

- `train_step_reuse_diagnostics`;
- `train_step_reuse_timing` / ruta timed.

La ruta normal no activa esos scans/timers implícitamente.

### `optim`
Implementa Adam y su estado `m/v/t`.

### `arena` / `TrainWorkspace` / `BackwardWorkspace`
Concentran scratch y buffers reutilizables para evitar heap churn dentro del step.

### `kernels`
Contiene kernels CPU de referencia y kernels promovidos. El matmul de referencia permanece accesible como oráculo.

### `backend`
Frontera Phase A integrada para matmul:

- `ScalarCpuBackend`;
- `OptimizedCpuBackend`;
- `MockBackend`;
- `DeviceId`, `BackendId`;
- `MatrixRef` / `MatrixMut` prestados;
- errores explícitos de shape/storage/device.

**Estado actual:** Phase A y Phase B están integradas. `model.rs` ejecuta sus matmul forward a través de la frontera Backend; `OptimizedCpuBackend` es el default productivo fijo y Scalar CPU queda como ruta explícita de verificación.

### `numeric` / `numeric_state`
Escaneo de NaN/Inf, summaries numéricos y contexto de primera corrupción.

### `metrics`
Métricas canónicas y `EngineStepTiming` schema v1.

### `bench` / `bench_runner` / `bench_result`
Registro, ejecución in-process y serialización reproducible de benchmarks.

### `checkpoint` / `manifest` / `run_config`
Persistencia reproducible:

- AURLIS03 puede incluir Adam;
- manifest registra identidad/configuración/estado;
- RunConfig está versionado y tiene fingerprint estable.

---

## 2. Rutas de ejecución

## 2.1 Training reference

La referencia Foundation usa `train_step`.

Propósito:

- conservar una implementación sencilla;
- servir de oráculo contra optimizaciones;
- aceptar mayor coste de allocations/copias a cambio de claridad.

Esquema conceptual:

```text
token stream
  ↓
deterministic batch materialization
  ↓
forward + loss + backward
  ↓
gradient accumulation
  ↓
gradient normalization / clipping
  ↓
collect flat params
  ↓
Adam
  ↓
write params to model
```

No debe eliminarse mientras siga siendo útil como baseline independiente.

## 2.2 Training Engine productivo

La ruta normal usa `train_step_reuse`.

```text
token stream
  ↓
deterministic windows
  ↓
backward_deterministic_batch_from_stream_into
  ↓
persistent micro/sample gradient buffers
  ↓
prepare_grads
  ↓
Adam over persistent flat parameter mirror
  ↓
Gpt::write_params
```

La selección de ejemplos, orden de acumulación, clipping y actualización Adam deben permanecer semánticamente equivalentes a la referencia.

### Buffers persistentes

`TrainWorkspace` posee:

- `micro_grads`;
- `sample_grads`;
- espejo plano de `params`;
- `BackwardWorkspace`.

Estos buffers se crean fuera del step y se reutilizan.

## 2.3 Eval / inference

El Engine separó el forward de evaluación de la ruta que necesita caches de backward.

La ruta eval/inference no debe construir estructuras cuya única finalidad sea el backward.

`Gpt::logits()` es la superficie normal de logits/inferencia y permanece libre de diagnóstico numérico implícito.

### Limitación actual

La generación autoregresiva todavía no dispone de un contrato Engine completo tipo `ExecutionMode` con todas las especializaciones futuras. La separación relevante de caches ya existe, pero el diseño de una ruta autoregresiva más especializada sigue siendo deuda.

## 2.4 Forward debug

`Gpt::forward_diagnostics` es una API separada.

Usa la ruta interna que ya materializa caches y produce summaries compactos en orden determinista:

por layer:

1. `h1`;
2. `q`;
3. `k`;
4. `v`;
5. attention probabilities;
6. attention output;
7. `h2`;
8. `ff_pre`;
9. `ff_act`;

y después:

10. `h_final`;
11. logits.

En el tiny model de dos layers el benchmark actual produce 20 summaries.

La ruta normal `Gpt::logits()` no se convierte en una ruta diagnóstica.

---

## 3. Ownership y memoria

El objetivo de Engine no es solo reducir bytes totales, sino hacer explícita la vida útil de buffers.

### Invariantes

1. El workspace pertenece al caller del training loop, no a un microbatch.
2. Un buffer reusable se limpia/reset antes de reutilizar contenido que semánticamente debe empezar en cero.
3. No se crean alias mutables incompatibles.
4. La arena usa APIs seguras para obtener múltiples slots disjuntos.
5. El Engine mantiene `unsafe` crudo en cero.
6. Un cambio de memoria no puede alterar silenciosamente el orden matemático si declara equivalencia exacta.

### Baseline integrado de scratch

Última evidencia consolidada:

- allocation calls/step: **264 → 136** en la última gran reducción;
- allocation bytes/step: **1,127,616 → 728,256 B**;
- reallocations: **0**;
- frente al E0 histórico:
  - calls aproximadamente **−90.83 %**;
  - bytes solicitados al heap aproximadamente **−83.03 %**.

En el profiler block=32:

- peak RSS: **4,760 → 4,736 KiB**;
- throughput: **31,163 → 31,710 tok/s**.

Los números pertenecen al protocolo/runner de esos benchmarks; no son una promesa universal para cualquier tamaño de modelo.

---

## 4. Invariantes de shapes

Los kernels y workspaces dependen de shapes explícitos.

Principios actuales:

- los tamaños de buffers deben derivarse de la configuración del modelo;
- los workspaces verifican que siguen correspondiendo al modelo/config actual;
- un shape inválido debe fallar antes de ejecutar un kernel cuando existe una frontera de validación;
- las pruebas incluyen shapes regulares e irregulares;
- no se permiten transposes/copias ocultas como mecanismo de “arreglo” de un mismatch.

La nueva frontera `backend` lleva esta regla a una interfaz explícita:

- `MatrixRef` y `MatrixMut` validan storage;
- matmul valida dimensiones internas;
- el output valida rows/cols esperados;
- el device debe coincidir con el backend.

---

## 5. Parámetros, gradientes y Adam

La ruta Engine mantiene un espejo plano persistente de parámetros dentro de `TrainWorkspace`.

Motivo:

- Adam opera sobre un slice plano;
- volver a recolectar/reasignar el vector completo cada step era coste evitable;
- el modelo recibe el resultado mediante `Gpt::write_params`.

### Invariantes

- longitud de grads/params/Adam debe coincidir;
- `adam.t` define el optimizer step reproducible;
- el estado limpio Engine debe coincidir exactamente con la referencia cuando el orden aritmético se conserva;
- diagnósticos numéricos inspeccionan gradients/params/Adam antes y después del optimizer cuando están activados.

---

## 6. Scratch arena

La arena reusable existe para temporales cuya vida puede limitarse a una fase.

Reglas:

- los slots se reutilizan en vez de reasignarse;
- multi-borrow seguro solo se permite entre slots disjuntos;
- tests cubren reuse entre steps y contextos/shapes variables;
- no se introduce `unsafe` para recuperar rendimiento;
- una optimización de scratch declarada debe pasar el workflow de comparación específico.

### Política CI

Un PR normal debe demostrar **no regresión** de scratch.

Solo un HEAD que declare el trailer exacto:

```text
Auralis-Scratch-Optimization: true
```

activa el gate fuerte histórico de mejora material.

Esto evita exigir “mejoras” a un cambio neutral de `model.rs` sin dejar pasar regresiones reales.

---

## 7. Kernels CPU

## 7.1 Scalar reference

`matmul_reference_into` es el oráculo sencillo.

No se elimina aunque una ruta optimizada sea mejor.

## 7.2 RowSlices productivo

`matmul_row_slices_into` es el kernel optimizado promovido para el matmul forward relevante.

Conserva el orden de acumulación y está cubierto por equivalencia exacta.

## 7.3 Blocked32 no promovido

El candidato Blocked32 tuvo resultados históricos favorables contra scalar, pero la revalidación contra el baseline **actual** RowSlices mostró que era más lento en todos los shapes medidos:

- 32×32×32: candidate/reference **1.3184**;
- 32×32×96: **1.2996**;
- 32×96×32: **1.2282**;
- 32×32×100: **1.3758**;
- 9×13×37: **1.6009**.

Por tanto:

- no existe tabla `Auto` para promover Blocked32;
- RowSlices permanece como optimized path;
- el resultado negativo se conserva como evidencia para evitar repetir la misma hipótesis sin nueva información.

## 7.3b Backward en forma axpy (exacto)

Dos kernels del backward calculaban bien pero de la forma más lenta:

- `dY·Bᵀ` como productos escalares con una suma secuencial por celda: el compilador no puede vectorizar esa suma sin reasociarla;
- `Aᵀ·dY` aditivo (`matmul_grad_b_reference`) recorriendo `A` por columnas.

`matmul_b_t_axpy_into`, `matmul_b_t_axpy_add_into` y `matmul_grad_b_rowwise_add` los sustituyen en el modelo. Cada celda sigue empezando en `0.0` y sumando en el mismo orden ascendente que la referencia; solo cambia el anidamiento de bucles, para que el bucle interno recorra celdas independientes y sea vectorizable. Las variantes aditivas construyen la suma en un buffer y la añaden una vez, igual que la referencia. Resultado **idéntico bit a bit**, comprobado con tests contra la referencia y con checkpoints de entrenamiento idénticos byte a byte. Por debajo de `AXPY_MIN_ROWS = 4` filas se usa la forma de producto escalar. Los buffers temporales (Bᵀ transpuesta, sumas) son por thread y se reutilizan.

Microbenchmark, formas de un modelo de 4.8M parámetros (128 filas, d=256, ff=1024), 1 núcleo Xeon 2.30 GHz:

| kernel | antes | ahora |
|---|---:|---:|
| `dY·Bᵀ` QKV 128×768→256 | 3.3 GFLOP/s | 11.6 GFLOP/s |
| `Aᵀ·dY` QKV | 1.2 GFLOP/s | 16.4 GFLOP/s |
| `Aᵀ·dY` FFN down | 1.3 GFLOP/s | 12.1 GFLOP/s |

Entrenamiento completo (`train-fresh`, Quijote I–X), mismo hardware, 2 repeticiones:

| modelo | threads | antes tok/s | ahora tok/s |
|---|---:|---:|---:|
| 6×256, 4.8M params, block 128, batch 4 | 1 | ≈180 | ≈315 (1.75×) |
| 6×256, 4.8M params | 2 | ≈265 | ≈440 (1.65×) |
| 4×64, 221k params, batch 16 | 1 | ≈3 520 | ≈4 880 (1.39×) |

## 7.3c Micro-kernel con tiles en registros (exacto)

`matmul_tiled_into` calcula `A·B` manteniendo un bloque de `TILE_ROWS × TILE_COLS = 2 × 16` celdas en registros mientras recorre `k`. Cada celda sigue empezando en `0.0` y sumando `k` en orden ascendente, igual que la referencia y RowSlices: solo se evita leer y escribir la fila de salida en cada `k`. Los bordes que no llenan un tile usan el bucle de RowSlices.

Lo usan el forward (`OptimizedCpuBackend`; el id `cpu-row-slices` se mantiene porque está en manifests y provenance), `dY·Bᵀ` (sobre Bᵀ transpuesta) y `Aᵀ·dY` (sobre Aᵀ transpuesta). Resultado **idéntico bit a bit**: tests contra la referencia en todos los bordes y checkpoints de entrenamiento idénticos a los de `main`.

Build AVX2 (`scripts/build_fast.sh`, `x86-64-v3`): sin FMA, los mismos bits que el build portable; ver [ADR 0002](adr/0002-kernel-numeric-contract.md).

Entrenamiento, modelo 6×256 (4.8M params), Quijote I–X, Xeon 2.30 GHz de 2 núcleos, 2 repeticiones (máquina ruidosa, ±15 %):

| build | threads | antes (RowSlices) tok/s | tiles tok/s |
|---|---:|---:|---:|
| portable | 1 | ≈296 | ≈326 |
| portable | 2 | ≈480 | ≈545 |
| x86-64-v3 | 1 | ≈307 | ≈361 |
| x86-64-v3 | 2 | ≈606 | ≈648 |

En ese modelo el matmul es ≈68 % del tiempo de un paso; el resto (atención, normas, softmax, asignaciones) es el siguiente objetivo.

**Altura del tile según el build.** `TILE_ROWS` se elige al compilar: 6 con AVX (`x86-64-v3`), 2 sin AVX. Con AVX, 6 × 16 son 12 registros acumuladores, suficientes para ocultar la latencia de la suma; con SSE2, 2 × 16 ya llena los registros y tiles mayores derraman a memoria. Las filas sobrantes usan un tile de 2 filas y luego el bucle por filas. El tile no cambia el orden de suma de ninguna celda, así que el resultado es el mismo en los dos builds: tests contra la referencia en todos los bordes, en build portable y en `x86-64-v3`, y checkpoints de 24 pasos iguales byte a byte entre `main`, el build AVX y el portable, con 1 y 2 threads.

Microbenchmark de `matmul_tiled_into`, build `x86-64-v3`, mejor de 15, Xeon 2.30 GHz:

| forma | 2 × 16 GFLOP/s | 6 × 16 GFLOP/s |
|---|---:|---:|
| 128×256 · 256×768 (QKV) | 24 | 39 |
| 128×256 · 256×1024 (FFN up) | 23 | 31–36 |
| 128×1024 · 1024×256 (FFN down) | 25–27 | 36–42 |
| 128×256 · 256×2048 (logits) | 15 | 17 |

La forma de logits sigue limitada por memoria: la franja de B de cada tile no cabe en caché. Medido en el build portable, 2 × 16 sigue siendo la mejor altura (≈25 GFLOP/s frente a 10–24 con 3, 4 o 6 filas).

## 7.3d Fuera del matmul: GELU y atención (exacto)

Perfil del paso de entrenamiento del modelo 6×256 (1 thread, `x86-64-v3`, 8 pasos en régimen estable, Quijote I–X), instrumentado en una rama aparte que no se fusiona:

| parte | antes ms | ahora ms |
|---|---:|---:|
| matmul (forward + backward) | 5 424 | 5 327 |
| atención forward | 365 | 224 |
| atención backward | 447 | 260 |
| GELU (forward + backward) | ≈814 | ≈433 |
| normalización forward + backward | 69 | 72 |
| limpiar + copiar gradientes | 167 | 174 |
| backward completo (incluye forward) | 7 235 | 6 266 |

Dos cambios, los dos **idénticos bit a bit** (tests contra la referencia y checkpoints de entrenamiento iguales byte a byte a los de `main`, con 1 y 2 threads):

- **GELU**: el forward de entrenamiento calcula la activación y la derivada con una sola evaluación de `tanh` (`gelu_forward_with_derivative`) y guarda la derivada en el buffer de la pre-activación (`ff_deriv`), que la caché solo conservaba para eso. El backward multiplica por ella en lugar de volver a calcular `tanh`. La expresión es la misma, así que el valor también. La caché ocupa lo mismo y el número de asignaciones no cambia (lo comprueba `backward_scratch_comparison`). Los diagnósticos que muestran `ff_pre` la recalculan a partir de `h2` con el mismo backend.
- **Atención** (`attention_forward_row_slices_into`, su variante ALiBi y `attention_backward_row_slices_into`): las puntuaciones `q·k` y los productos `dout·v` se calculaban como un producto escalar por cada `j`, una cadena de sumas dependientes. Ahora K y V de cada cabeza se transponen una vez (`transpose_head_into`) y todas las `j` de una fila se acumulan a la vez (`causal_scores_from_transposed`). El buffer de la transpuesta es por thread y se reutiliza. Cada suma sigue empezando en `0.0` y recorriendo la dimensión de la cabeza en orden ascendente.

Throughput del entrenamiento completo en régimen estable (diferencia entre 12 y 4 pasos, 3 repeticiones alternas, misma máquina ruidosa): 1 thread ≈540 → ≈563 tok/s; 2 threads ≈950 tok/s en ambos, dentro del ruido. El perfil muestra el trabajo eliminado mejor que el reloj de pared.

Lo que queda fuera del matmul es sobre todo `tanh` en el forward de la GELU (≈6 %) y la atención (≈7 %). Una `tanh` más rápida no puede dar los mismos bits que la de la biblioteca estándar, así que llegará como kernel tolerante bajo el [ADR 0002](adr/0002-kernel-numeric-contract.md). El matmul sigue siendo ≈80 % del paso.

## 7.3e Kernels tolerantes (`AURALIS_KERNELS=fast`)

Primeros kernels tolerantes bajo el [ADR 0002](adr/0002-kernel-numeric-contract.md) (enmienda 1). El modo por defecto sigue siendo exacto; `AURALIS_KERNELS=fast` los activa para todo el proceso.

- **`tanh_fast`**: aproximación racional (numerador impar de grado 13, denominador par de grado 6, entrada acotada a ±7.905311), sin ramas y vectorizable. Error absoluto ≤ 1e-6 declarado, ≈4.5e-7 medido. La usan la GELU del forward de entrenamiento y la de evaluación, así que las dos rutas siguen coincidiendo entre sí.
- **Tile de matmul con `mul_add`**: el mismo tile y el mismo orden por celda, con la multiplicación y la suma fusionadas. Solo existe en builds compilados con FMA (`x86-64-v3`); en el build portable, `fast` deja el matmul exacto.

Microbenchmark, build `x86-64-v3`, mejor de 15, Xeon 2.30 GHz:

| kernel | exact | fast |
|---|---:|---:|
| matmul QKV 128×256·256×768 | 38–39 GFLOP/s | 47–48 GFLOP/s |
| matmul FFN up 128×256·256×1024 | 34–37 | 46 |
| matmul FFN down 128×1024·1024×256 | 40–43 | 56 |
| matmul logits 128×256·256×2048 | 19–21 | 26–29 |
| `tanh` de 1M valores | 11.0 ms | 0.75 ms |

En una curva de entrenamiento de 60 pasos (2 capas, d=32) la pérdida de `fast` se separa de la de `exact` como mucho 2.3e-7 en relativo; la tolerancia declarada es 1e-4.

## 7.3f Medir E1 en el runner

`scripts/measure_throughput.sh` mide el throughput en régimen estable del modelo de referencia de C1 ([`examples/architecture-c1-reference.cfg`](../examples/architecture-c1-reference.cfg): 6 × 256, contexto 128, batch 4) en el build portable y en `x86-64-v3`, con `AURALIS_KERNELS=exact` y `fast`, y con 1 y 2 threads. El régimen estable es la diferencia entre una ejecución de 20 pasos y otra de 4, así que el arranque, el BPE y la evaluación se cancelan. Antes de medir comprueba que el modo exacto da el mismo checkpoint en los dos builds y con todos los threads.

El workflow `engine_e1_throughput.yml` lo ejecuta en el runner de GitHub (manual o al tocar el script) y deja una tabla en el resumen del job. Es una medición, no un gate: la única comprobación que falla es la de exactitud.

Primera medición (#397, runner `ubuntu-24.04`, AMD EPYC 7763, 4 núcleos, 3 rondas, mediana; dispersión entre rondas ≤ 4 %):

| build | kernels | 1 thread | 2 threads |
|---|---|---:|---:|
| portable | exact | 522 | 1 004 |
| portable | fast | 549 | 1 049 |
| `x86-64-v3` | exact | 893 | **1 649** |
| `x86-64-v3` | fast | 978 | **1 845** |

E1 (≥ 1 500 tok/s con 2 núcleos) se cumple con el build `x86-64-v3`, también en modo exacto. El checkpoint exacto (`f639b714df6eea97`, 2 pasos) es el mismo en los dos builds, con 1 y 2 threads, y el mismo que en el Xeon donde se desarrolló: la exactitud se mantiene entre CPUs distintas.

## 7.4 Layout audit

El layout CPU canónico actual sigue siendo row-major con RowSlices.

El audit reproducible está en [ENGINE_LAYOUT.md](ENGINE_LAYOUT.md). Se comparó RowSlices con un candidato packed-Bᵀ persistente y con packing dinámico sobre QKV, FFN up/down, logits y short-context.

Tres ejecuciones independientes mantuvieron la misma conclusión: packed-Bᵀ fue materialmente más lento en todos los shapes y nunca alcanzó el umbral de promoción.

Por tanto:

- no se introduce transpose físico dinámico;
- no se mantiene una copia packed-Bᵀ persistente;
- no cambia el orden de parámetros/checkpoint;
- RowSlices permanece como layout/kernel CPU canónico para estos workloads.

---

## 8. Backend boundary

Phase A y Phase B están integradas.

La frontera actual cubre el matmul forward del modelo con views prestadas y no introduce una copia intermedia.

```text
MatrixRef(A) ─┐
              ├─ validate storage / shape / device
MatrixRef(B) ─┤
MatrixMut(O) ─┘
       ↓
     Backend
       ↓
scalar CPU | optimized CPU | mock
       ↓
model forward / training-forward
```

### Backends actuales

- `ScalarCpuBackend` → scalar reference;
- `OptimizedCpuBackend` → RowSlices;
- `MockBackend` → reference math + traza/call count en un device mock.

### Phase A — contrato

Phase A estableció:

- `BackendId` / `DeviceId`;
- `MatrixRef` / `MatrixMut`;
- validación explícita de storage, shape y ownership de device;
- scalar/optimized/mock exactos;
- ninguna transferencia o copia host↔device implícita.

Benchmark 32×32×32, 7 repeticiones × 200 iteraciones:

- RowSlices directo median: **898,490 ns**;
- boundary + validación median: **883,593 ns**;
- candidate/direct: **0.9834**.

La lectura correcta es “no se observó overhead material en ese protocolo”.

### Phase B — integración del modelo

`Gpt::logits()` y el forward usado por training cruzan el contrato Backend para sus matmul forward.

La selección CPU es deliberadamente simple:

- `OptimizedCpuBackend` es el default productivo fijo;
- `CpuBackend::Scalar` existe solo como selección explícita de verificación/benchmark;
- no existe autodetección que cambie silenciosamente la matemática por hardware;
- no se añadió un campo backend a `Gpt`.

El hot path usa dispatch genérico/monomorfizado `B: Backend`, no `dyn Backend`.

Esto importa porque una primera implementación dinámica conservó exactitud pero mostró una muestra corta ruidosa de generación. Tras monomorfizar y endurecer el protocolo a 5 corridas alternadas × 80 iteraciones, la comparación base/head fue:

- loss: **0.9958×** head/base;
- generate_one: **0.9999×** head/base;
- allocation calls/bytes/reallocs: **idénticos**;
- training fingerprint continuous/split en el gate corto: **5d4f1613a12102f7** en base y head.

El soak completo posterior de 300 steps mantuvo:

- exact state: true;
- checkpoint bytes exact: true;
- final loss: **0.006636993**;
- state fingerprint continuous/split: **e94cdec54c3d8c18**;
- RSS bounded: true.

### Persistencia y reproducibilidad

El backend no se persiste todavía en RunConfig/checkpoint.

Esto es intencional en Engine 0.3 porque existe un único default productivo fijo: optimized CPU / RowSlices. Scalar no es una alternativa productiva silenciosa, sino una ruta explícita de verificación.

Si Auralis incorpora más de un backend productivo —por ejemplo GPU— la elección backend/device deberá versionarse como provenance/configuración antes de declarar experimentos o checkpoints comparables entre backends.

### Lo que sigue siendo Scale

La frontera CPU de Engine está integrada, pero #67 permanece abierto para:

- GPU real;
- device storage / allocator / memory pool;
- transferencias host↔device explícitas;
- ownership de buffers fuera de CPU borrowed views;
- provenance backend/device persistente cuando existan múltiples backends productivos.

Estos puntos ya no bloquean el criterio de salida CPU de Engine 0.3.

---

## 9. Diagnósticos numéricos

Los diagnósticos están completos como superficie opt-in.

### CLI

```text
auralis numeric "1 2 3"
auralis numeric --fixture nan-logits
auralis numeric --fixture neg-inf-grad
auralis numeric forward auralis.bin --tokens 1,2,3
auralis train 20 auralis.bin --diagnostics
```

`--diagnostics` es efímero:

- no entra en `RunConfig`;
- no cambia su fingerprint;
- no cambia el schema de checkpoint.

### Training diagnostics

Inspecciona:

- loss;
- gradients;
- parameters;
- Adam m;
- Adam v.

Puede abortar antes del optimizer si la corrupción ya estaba presente.

### Persistencia segura

El gate end-to-end demostró que un Adam corrupto produce error numérico y no sobrescribe checkpoint/manifiesto.

### Overhead

Benchmark final de la superficie CLI:

- OFF wrapper/baseline: **1.0147** (~+1.47 %);
- ON/baseline: **1.3008** (~+30.08 %).

El modo ON es debug; no se activa por defecto.

---

## 10. Observabilidad de rendimiento

## 10.1 Throughput / memoria

Existen métricas de:

- tokens/s;
- tiempo por step;
- allocation calls/bytes;
- peak RSS;
- raw timings de benchmarks.

## 10.2 EngineStepTiming v1

La instrumentación timed es una ruta opt-in separada.

Fases reales actualmente medidas:

- `backward_accum_ns`;
- `grad_process_ns`;
- `optimizer_ns`;
- `writeback_ns`;
- `total_ns`;
- `unattributed_ns`.

Campos no observables en esa frontera se expresan como ausencia explícita:

- `data_ns = null`;
- `checkpoint_ns = null`;
- alloc fields = null si el profiler no está activo.

No se inventan ceros.

### Overhead medido

60 steps × 5 repeticiones:

- OFF/baseline: **1.0011** (~+0.11 %);
- ON/baseline: **1.0129** (~+1.29 %);
- known-phase share mediana: **0.9994**.

---

## 11. Benchmark CLI

El binario empaquetado puede ejecutar los primeros runners sin invocar Cargo:

```text
auralis bench run matmul --warmup 5 --iterations 40 --repeats 5
auralis bench run engine --warmup 3 --iterations 20 --repeats 5
auralis bench run matmul --json
auralis bench run engine --csv
```

Cada `BenchRunRecord` conserva:

- benchmark ID;
- backend;
- hardware;
- toolchain;
- config fingerprint;
- warmup;
- repetitions;
- todos los `raw_ns`;
- resumen mediana/IQR derivado.

La comparación referencia/candidato se calcula sobre records compatibles.

Los bins legacy de matmul y Engine siguen siendo wrappers compatibles porque CI histórico todavía valida sus prefijos de salida.

---

## 12. Checkpoint y reproducibilidad

AURLIS03 puede persistir:

- configuración estructural;
- tokenizer;
- parámetros;
- Adam completo.

El manifest Foundation mantiene identidad reproducible, incluyendo configuración/fingerprint y revision de código.

La reanudación valida el manifest antes de continuar un experimento.

## Soak de resume

Benchmark sostenido actual:

- 300 optimizer steps;
- 38,400 tokens por path;
- continuous vs split/resume al 50 %;
- parámetros + Adam finales exactos;
- bytes finales de checkpoint exactos;
- fingerprint de estado idéntico;
- loss final idéntica: **0.006636993**;
- throughput estable;
- RSS acotado por el gate.

Existe además un protocolo manual-long de 3000 steps con el mismo contrato. Que exista el workflow no implica que ese run largo se haya ejecutado para cada commit.

---

## 13. Política unsafe / SIMD / threads

### Unsafe

La política actual conserva **cero bloques raw unsafe** en el núcleo auditado.

Una mejora no puede rebajar este gate de forma oportunista.

### SIMD

Actualmente no existe SIMD promovido.

No hay intrinsics ni `unsafe`. Los kernels exactos se escriben para que el compilador los vectorice, y `scripts/build_fast.sh` compila para AVX2 con resultados idénticos bit a bit al build portable. El contrato numérico está en [ADR 0002](adr/0002-kernel-numeric-contract.md).

Los prototipos no justificaron romper la política vigente; futuras rutas SIMD necesitan evidencia nueva y un contrato seguro aceptado.

### Multithreading

Existe diseño y evidencia experimental, pero no hay worker pool CPU productivo promovido.

El experimento previo se conserva como resultado negativo/parked.

Por tanto no debe documentarse “multithreaded Engine” como capacidad actual.

Desde #380, `AURALIS_THREADS=N` reparte los ejemplos de cada batch entre threads de `std::thread::scope`, con resultado idéntico bit a bit ([e3-cpu-parallelism.md](e3-cpu-parallelism.md)). No es un worker pool persistente.

---

## 14. Evidencia reproducible

Comandos útiles desde un checkout con Rust:

```bash
cargo test --all-targets
cargo run --release -- check
cargo run --release -- train-fresh 3 /tmp/auralis-engine.bin 659918 2 2
cargo run --release -- eval /tmp/auralis-engine.bin

cargo run --release -- bench run matmul --warmup 5 --iterations 40 --repeats 5
cargo run --release -- bench run engine --warmup 3 --iterations 20 --repeats 5

cargo run --release -- numeric --fixture nan-logits
cargo run --release -- numeric forward /tmp/auralis-engine.bin --tokens 0,1,2

cargo run --release --bin auralis_engine_soak -- 300 50
cargo run --release --bin auralis_engine_step_timing_bench -- 5 60 5
cargo run --release --bin auralis_backend_boundary_bench -- 5 200 7
```

Los hosted runners son ruidosos. Las conclusiones de rendimiento importantes deben apoyarse en protocolos side-by-side y múltiples repeticiones.

`auralis_engine_soak` exige en cada ronda estado exacto entre continuo y partido, checkpoint idéntico, pérdida finita y RSS acotado. El ratio de deriva de throughput (última ventana / primera ≥ 0.85) compara dos ventanas cortas de reloj, así que se repite hasta 3 rondas y pasa si en alguna lo cumple cada modo; el resumen informa el mejor ratio y `ratio_rounds`.

---

## 15. Límites conocidos

Engine 0.3 todavía no es un motor GPU ni un runtime final.

Pendientes relevantes:

- expansión Scale del backend hacia GPU/device storage;
- GPU/device memory real todavía pendiente;
- mixed/low precision promovida;
- pool persistente multihilo todavía pendiente;
- SIMD productivo todavía pendiente;
- energía/tokens por joule;
- timers separados de data/checkpoint a nivel correcto;
- auditoría adicional de layout/strides;
- ruta autoregresiva más especializada;
- documentación/validación de ownership y shapes seguirá evolucionando con Scale y nuevos backends.

Estos puntos son deuda visible, no capacidades implícitas.

---

## 16. Regla para modificar Engine

Antes de integrar un cambio que declara equivalencia o rendimiento:

1. identificar reference y candidate;
2. declarar qué matemática puede o no cambiar;
3. mantener selección de datos/config comparables;
4. ejecutar tests/equivalencia;
5. ejecutar benchmark side-by-side si hay claim de performance;
6. conservar raw evidence;
7. no reducir gates para hacer pasar el candidate;
8. documentar si el resultado es positivo **o negativo**.

Una hipótesis descartada con evidencia también es progreso: evita complejidad sin valor.
