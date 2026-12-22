# ADR 0002 — Contrato numérico de los kernels (E2)

- Status: Accepted
- Date: 2026-12-22
- Decided by: Claude, por delegación expresa del mantenedor (Víctor: «decide tú el mejor»)
- Related: ADR 0001 (unsafe), ROADMAP.md (frente Motor, decisión E2), #390, #109

## Contexto

Hasta ahora todo kernel del motor tenía que ser **bit a bit igual** a una
referencia escalar concreta. Eso dio reproducibilidad total, pero también
cierra las mayores ganancias que quedan en CPU: FMA y reordenar sumas.

Medido el 2026-12-22 en un Xeon de 2 núcleos, con un modelo de 4.8M
parámetros (6×256, contexto 128):

- los kernels de matmul ya rinden 15–17 GFLOP/s por núcleo en el binario
  x86-64 base, cerca del techo de SSE2 sin FMA (≈18 GFLOP/s a 2.3 GHz);
- compilar para `x86-64-v3` (AVX2) sin FMA da **los mismos bits**, porque
  cada multiplicación y cada suma IEEE redondea igual en cualquier anchura de
  vector, y sube el entrenamiento completo un 15–35 %;
- el matmul es ≈68 % del tiempo de un paso de entrenamiento.

La reproducibilidad que importa es otra: que la misma entrada produzca los
mismos bits en cada ejecución, en cada máquina con el mismo build y con
cualquier número de threads. La igualdad con un bucle escalar concreto no
aporta capacidad al modelo.

## Decisión

1. **Determinismo obligatorio.** Con el mismo binario, la misma entrada da
   los mismos bits en cada ejecución y con cualquier `AURALIS_THREADS`.
   Ningún kernel puede depender del scheduling, del número de threads ni de
   la dirección de memoria para decidir el orden de una suma.
2. **Exacto por defecto, tolerante solo si lo declara.** Un kernel nuevo es
   bit a bit igual a su referencia, o declara una tolerancia por elemento
   frente a ella y la prueba con tests. Nunca se cambia la numérica en
   silencio. Las referencias escalares se conservan.
3. **Cuando entre el primer kernel tolerante**, entra con él
   `AURALIS_KERNELS=reference` para forzar la ruta exacta, y un test de
   entrenamiento que compare las curvas de pérdida de ambas rutas dentro de
   la tolerancia declarada.
4. **Build por defecto portable.** Los artefactos de release siguen siendo
   x86-64 base. Para entrenar se puede compilar para `x86-64-v3` con
   `scripts/build_fast.sh`; sin FMA, el resultado es idéntico bit a bit al
   del build base, y así se comprueba.
5. **FMA solo en compilación y como kernel tolerante.** Una ruta con
   `f32::mul_add` existe únicamente bajo `cfg(target_feature = "fma")`,
   elegida al compilar, sin `unsafe` ni dispatch en tiempo de ejecución, y
   cumple el punto 2.
6. **ADR 0001 no cambia:** cero `unsafe` en el código de la librería.

## Consecuencias

- Hoy todos los kernels del modelo siguen siendo exactos: #390 (backward en
  forma axpy) y el micro-kernel con tiles en registros respetan el orden de
  suma de la referencia.
- El siguiente salto (FMA, sumas por bloques en atención y normas) entra como
  kernel tolerante con su tolerancia escrita.
- Comparar resultados entre builds distintos solo es válido si los kernels
  implicados son exactos o si la diferencia cae dentro de la tolerancia
  declarada.
- Sin intrinsics ni `unsafe`, el techo en CPU lo marca lo que el compilador
  vectoriza; para C2 sigue haciendo falta GPU (#68).

## Enmienda 1 — modo por defecto y primeros kernels tolerantes

- Date: 2026-12-22

El punto 3 suponía que la ruta tolerante sería la de por defecto y que
`AURALIS_KERNELS=reference` forzaría la exacta. Al implementarlo, el modo por
defecto queda **exacto** y la ruta tolerante se pide con `AURALIS_KERNELS=fast`
(`exact` y `reference` siguen aceptándose como nombres explícitos de la exacta;
cualquier otro valor es un error). Motivo: varios workflows comparan
fingerprints de estado de entrenamiento entre la base y el PR, y los checkpoints
y la evidencia publicados son de la ruta exacta. Cambiar la numérica por defecto
los invalidaría sin aportar capacidad. El resto del punto 3 se cumple: entra con
los primeros kernels tolerantes un test que compara las curvas de pérdida de
ambos modos.

Primeros kernels tolerantes (`src/kernels.rs`, tests en `tests/kernel_modes.rs`):

| kernel | builds | tolerancia declarada | medido |
|---|---|---|---|
| `tanh_fast` (GELU) | todos | `|Δ| ≤ 1e-6` absoluto (`TANH_FAST_MAX_ABS_ERROR`) | ≈4.5e-7 |
| tile de matmul con `mul_add` | solo con FMA (`cfg(target_feature = "fma")`) | por celda `|Δ| ≤ inner · 2⁻²⁴ · Σ|a·b|` (`FMA_MATMUL_REL_BOUND`) | dentro del límite en todas las formas probadas |
| curva de pérdida, 60 pasos | todos | relativa por paso ≤ 1e-4 | ≈2.3e-7 |

Los dos modos son deterministas: el modo se fija una vez al arrancar el
proceso, el orden de cada suma no depende del número de threads y los tests
comprueban que dos ejecuciones en modo `fast` dan los mismos bits.

