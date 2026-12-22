# Auralis — hoja de ruta hacia v1.0

Este roadmap no tiene fechas. Las fases se ordenan por dependencias y cada
una se cierra con un criterio de salida medible, no con un calendario. Una
fecha que no se cumple no dice nada; un gate que no se pasa dice qué falta.

- **Estado cuantitativo y madurez por fase:** issue #217 (dashboard). Es la
  fuente de verdad; las cifras de este documento son una foto.
- **Prioridad y WIP:** issue #147 (execution board).
- **Qué cuenta como soportado en v1.0:** [docs/profile.md](docs/profile.md).

Auralis no mide su progreso por promesas ni por número de parámetros. Cada
paso entrega software que corre, métricas reproducibles y una mejora
observable sobre la anterior.

## Norte del proyecto

Construir una inteligencia artificial propia desde los fundamentos,
desarrollada de forma iterativa con ayuda de IA, capaz de aprender, razonar,
usar herramientas, mantener memoria, investigar y participar de forma
controlada en la mejora de su propia arquitectura y software.

La aspiración de largo plazo es competir con los sistemas más avanzados por
**capacidad real y eficiencia**, no solo por escala bruta.

---

# Dónde estamos

Foto del 2026-12-22, `main@e6abda5`. Madurez según #217; índice v1:
**58.20 %**.

| Fase | Madurez | Entregado | Falta |
|---|---:|---|---|
| 0.1 Genesis | 95 % | ciclo completo desde cero; evidencia sobre texto real ([genesis-evidence.md](docs/genesis-evidence.md)) | decisión del board para cerrarla |
| 0.2 Foundation | 100 % | batching, splits, ppl, sampling, seeds, formatos versionados | — |
| 0.3 Engine | 100 % | kernels CPU, backend boundary, perfiles; backward paralelo bit a bit ([e3-cpu-parallelism.md](docs/e3-cpu-parallelism.md)) | SIMD (#109), medidas con 4/8 threads (#89) — no bloquean |
| 0.4 Brain | 75 % | arquitectura por config, RoPE/ALiBi, GQA/MQA, KV cache, atención local, MoE, recurrencia, memoria externa | cerrar el umbrella #32 contra evidencia A/B |
| 0.5 Agent | 45 % | protocolo de tools, permisos, planner, ejecutor, sesiones, API local, event stream | cerrar #43: inferencia estable para sesiones largas, evals de agente sobre un modelo real |
| 0.6 Scientist | 45 % | registry, runner, review, proposals, orchestrator, campañas, catálogo | #99 resultados inmutables, #100 validador de scope, cierre de #51 |
| 0.7 Multimodal | 70 % | contrato de modalidad, visión, audio, vídeo, fusión, collator, alineamiento, evals | modelo multimodal entrenado y evaluado |
| 0.8 Scale | 15 % | device/GPU contract; collectives, data parallel, sharding de Adam, checkpoint distribuido y recuperación, todo sobre transporte mock ([collectives.md](docs/collectives.md), [data-parallel.md](docs/data-parallel.md), [sharding.md](docs/sharding.md), [dist-checkpoint.md](docs/dist-checkpoint.md), [recovery.md](docs/recovery.md)) | GPU real (#68), transporte real, tensor/pipeline parallel |
| 0.9 Research Platform | 55 % | Pareto, búsqueda bajo presupuesto, suites de capacidad | #105 artifact store, #106 estadística multi-seed, #119 reportes, #120 bisect |
| 1.0 Release | 30 % | perfil soportado, compat freeze, packaging, provenance, `release-check` y `release-manifest`, checklist RC (#84) | #121, #122 y todo el ciclo freeze → RC → tag |

---

# Qué es v1.0

Una v1.0 no es una "IA final". Es una plataforma de IA propia que se puede
entrenar, evaluar y reproducir de extremo a extremo, con sus límites
escritos.

El perfil soportado ([docs/profile.md](docs/profile.md)) fija el alcance:

- **Core:** entrenamiento y evaluación en CPU, checkpoint v1. Esto bloquea
  la release.
- **Experimental:** kernels GPU y todo lo que no sea Core. Se publica,
  pero no bloquea.
- **Fuera de alcance:** multi-GPU.

Consecuencia: **la mayor parte de Scale no está en el camino crítico de
v1.0.** Data parallel, sharding, checkpoint distribuido y recuperación ya
tienen contrato y tests, pero corren sobre un transporte simulado; siguen
siendo Experimental hasta que haya hardware y transporte reales.

---

# Camino crítico a v1.0

Cinco etapas, en este orden. Cada una tiene su criterio de salida.

## 1. Cerrar Genesis

Ya existe la evidencia: pérdida de validación 4.934 → 2.644 sobre Quijote
I–X, 2.348 sobre la novela completa (por debajo del trigrama, 2.537) y
reanudación idéntica byte a byte.

**Salida:** el board acepta la evidencia y Genesis pasa a 100 % en #217.

## 2. Datos versionados para entrenar en serio

Hoy el entrenamiento lee un archivo de texto entero. Para un modelo de
referencia hace falta un dataset con identidad propia.

- #123 dataset manifest v2 con lineage y validación fuerte;
- #124 iterador sharded determinista con resume exacto;
- #138 cache de tokenización con invalidación por fingerprint (recomendado).

**Salida:** un dataset publicado con manifest, fingerprint y splits fijos,
del que se puede reanudar un entrenamiento sin cambiar qué ejemplos se ven.

## 3. Modelo de referencia v1

Es el hueco más grande. La model card y la tabla de métricas de la RC
necesitan un modelo entrenado de verdad, no las ejecuciones tiny de los
tests.

- entrenar en CPU, perfil Core, sobre el dataset de la etapa 2;
- reportar pérdida y perplejidad frente a la distribución uniforme (ln V) y
  a los baselines unigrama, bigrama y trigrama que ya imprime `train`;
- pasar las suites de razonamiento, código, memoria y agente
  ([capability-suite.md](docs/capability-suite.md));
- #106 varias semillas e intervalos, para que ninguna cifra publicada
  dependa de una sola ejecución.

**Salida:** checkpoint publicado con manifest, métricas por suite con su
dispersión entre semillas, y la model card rellenada con esos números.

## 4. Endurecer el núcleo

Lo que un usuario de v1.0 toca tiene que fallar de forma predecible.

- #146 auditoría de parsers y límites de recursos;
- #92 logging estructurado y códigos de error estables;
- #126 migraciones de checkpoints y manifests, para poder evolucionar los
  formatos después del freeze;
- #132 inspección de checkpoints, manifests y configs efectivas;
- #134 documentación y ejemplos ejecutables en CI;
- #136 matriz de CI de compatibilidad y artefactos.

**Salida:** sin fallos críticos abiertos en el perfil Core, y cada formato
persistente con fixture de compatibilidad.

## 5. Release

Las herramientas existen y fallan cerrado; falta recorrer el proceso con
datos reales ([rc-gate.md](docs/rc-gate.md), [baselines.md](docs/baselines.md)).

1. Cerrar #121 (checklist automático) y #122 (manifest, checksums,
   provenance).
2. Freeze de formatos y de la API pública
   ([api-policy.md](docs/api-policy.md), [compat.md](docs/compat.md)).
3. Commit candidato. Umbrales publicados **antes** de puntuarlo.
4. Soak ([soak.md](docs/soak.md)), benchmarks canónicos y suites sobre el
   candidato, mismo runner y misma configuración.
5. `release-check` con todos los gates en `pass` y manifest verificado.
6. Go/no-go humano ([rc.md](docs/rc.md)). Las herramientas nunca crean el
   tag.
7. Tag `v1.0.0` sobre exactamente ese commit; comprobación post-tag
   ([post-tag.md](docs/post-tag.md)).

**Salida:** `v1.0.0` publicado, con binario reproducible, checksums,
benchmarks, model card y límites conocidos.

---

# En paralelo, sin bloquear v1.0

Trabajo valioso que avanza cuando hay capacidad, sin retrasar el camino
crítico. Entra en v1.0 como Experimental solo si está listo; si no, espera.

**Engine**
- #109 SIMD con fallback portable y equivalencia;
- #89 medidas del backward paralelo con 4 y 8 threads; paralelizar
  evaluación y generación.

**Brain, Agent, Scientist**
- cerrar los umbrellas #32, #43 y #51 contra evidencia, no contra casillas:
  cada variante de arquitectura con su A/B frente al baseline, el agente
  evaluado sobre el modelo de referencia, el ciclo científico con resultados
  inmutables (#99) y validación de scope (#100).

**Inferencia**
- #125 batching con longitudes variables;
- #139 speculative decoding experimental.

**Scale** (Experimental / fuera de alcance según el perfil)
- #68 backend GPU single-device contra la referencia CPU;
- transporte real (multi-proceso y red) bajo el trait `Transport` de #103,
  sustituyendo al mock sin cambiar el contrato numérico;
- conectar data parallel, sharding y checkpoint distribuido a `train`;
- #104 memory pool GPU, #127 mixed precision, #118 tensor parallel,
  #129 pipeline parallel, #145 profiler distribuido.

**Research Platform**
- #105 artifact store, #119 reportes desde run IDs, #120 bisect automático;
- #142 checkpoints delta/comprimidos.

---

# Decisiones abiertas para el board

1. **Genesis a 100 %.** La evidencia está en `main`.
2. **Peso de Scale en el índice.** Scale pesa 18 % del índice v1, pero el
   perfil soportado deja multi-GPU fuera de v1.0 y la GPU como Experimental.
   Con ese peso, el índice puede quedarse bajo aunque v1.0 esté lista, o
   subir sin acercarla. Opciones: bajar el peso de Scale, o medir aparte
   "madurez de fase" y "camino crítico a v1.0".
3. **Issues de Scale con el scope cubierto.** #103 y #70 tienen su
   checklist y criterios en `main`; #71 y #72 también tras #385 y #386.
   Cerrarlos o dejar abierto solo lo que falta (transporte real, ZeRO-2/3).
4. **Data parallel en CPU dentro de un proceso.** Decidir si el perfil lo
   declara Experimental para v1.0 o lo deja fuera.

---

# Fases

Resumen de cada fase con su criterio de salida. El detalle técnico vive en
`docs/` y en los issues de cada fase.

## 0.1 Genesis — primer cerebro funcional

Tensores, BPE, transformer decoder-only, backprop explícito, Adam,
checkpoint con estado del optimizador, reanudación, evaluación, generación y
CLI, sin framework externo de deep learning.

**Salida:** aprende un corpus desde pesos aleatorios, reduce la pérdida,
guarda, recupera y vuelve a generar texto. Evidencia sobre texto real en
[docs/genesis-evidence.md](docs/genesis-evidence.md).

## 0.2 Foundation

Batching, pipeline de datos, train/validation/test, perplexity, sampling
configurable, seeds, serialización versionada, perfiles de memoria y tok/s.

**Salida:** entrenamientos reproducibles con métricas comparables.

## 0.3 Engine — correcto y además rápido

Estado técnico integrado: [docs/ENGINE_ARCHITECTURE.md](docs/ENGINE_ARCHITECTURE.md).
Kernels CPU optimizados con referencia, reducción de asignaciones, backend
boundary, benchmarks automatizados, paralelismo determinista por ejemplo.

**Salida:** mejora medida sobre la referencia, sin regresión numérica.

## 0.4 Brain — arquitectura configurable

Capas y cabezas configurables, posiciones (aprendida, RoPE, ALiBi),
variantes de atención (GQA/MQA, local), KV cache, memoria externa,
razonamiento recurrente, MoE.

**Salida:** cada variante promovida tiene un A/B reproducible frente al
baseline; las que no ganan quedan documentadas como resultado negativo.

## 0.5 Agent — herramientas y ejecución controlada

REPL y sesiones versionadas, protocolo de herramientas, permisos y sandbox,
planificación, API local, trazas y replay.

**Salida:** un agente sobre el modelo de referencia completa tareas de la
suite de agente con permisos explícitos y trazas reproducibles.

## 0.6 Scientist — investigación asistida

```text
hipótesis → propuesta → branch/experimento → tests → entrenamiento
controlado → benchmarks → comparación con baseline → revisión → aceptar o
descartar
```

Ninguna modificación es una mejora porque la IA lo afirme: tiene que superar
criterios definidos antes de ejecutarla.

**Salida:** un ciclo completo hipótesis → decisión ejecutado de punta a
punta, con resultados crudos inmutables y una revisión independiente.

## 0.7 Multimodal

Contrato común de modalidad, encoders propios de imagen, audio y vídeo,
datasets multimodales versionados, fusión, alineamiento y evaluación por
modalidad.

**Salida:** un modelo multimodal entrenado que mejora en las tareas
cross-modal sin empeorar el baseline de texto.

## 0.8 Scale

Contratos y referencia ya en `main`: collectives con transporte mock, data
parallel exacto, sharding del estado de Adam, checkpoint distribuido con
commit en dos fases y recuperación ante fallo de rank. Falta lo que necesita
hardware: GPU, transporte real, tensor y pipeline parallel.

**Salida:** entrenamiento en varios dispositivos reales con el mismo
contrato numérico que la referencia y scaling efficiency publicada. Según el
perfil, no es requisito de v1.0.

## 0.9 Research Platform

Experimentos reproducibles, registro de hipótesis y resultados, comparación
automática con baselines, suites de capacidad, búsqueda de arquitecturas,
frente de Pareto.

**Salida:** cualquier resultado publicado se regenera desde sus run IDs.

## 1.0 Sistema completo y reproducible

Motor de entrenamiento e inferencia estables, documentación técnica,
formatos versionados, benchmarks publicados, model card, límites conocidos,
binarios reproducibles, suite de evaluación y tag `v1.0.0`.

**Salida:** ver la etapa 5 del camino crítico.

---

# Después de v1.0 — Frontier Program

1. **Eficiencia radical.** Más capacidad por FLOP, byte, dato y joule. La
   escala crece solo cuando los experimentos indican que compensa.
2. **Arquitectura propia.** El transformer es el punto de partida, no una
   doctrina: híbridos, memoria diferenciable, recurrencia, sparsity,
   routing, búsqueda y planificación.
3. **Aprendizaje continuo** sin reentrenar todo ni destruir lo aprendido.
4. **Razonamiento y memoria** con evaluaciones de razonamiento largo,
   planificación, memoria episódica y consistencia.
5. **Multimodalidad profunda:** razonar de forma conjunta sobre las
   modalidades, no solo conectarlas.
6. **Investigación asistida por Auralis:** analizar resultados, proponer
   experimentos e implementarlos, con el proceso trazable y criterios
   externos de aceptación.
7. **Mejora controlada del propio sistema:** Auralis produce candidatos y
   una evaluación independiente decide si aportan valor. No hay bucle ciego
   de autoedición.
8. **Capacidades de frontera:** comparar con los sistemas punteros en
   evaluaciones públicas, internas y de eficiencia. Solo se afirma una
   ventaja si los datos reproducibles la respaldan.

---

# Cómo se mantiene este documento

- Cambia cuando una fase cierra su criterio de salida, cuando cambia el
  perfil soportado o cuando el board reordena el camino crítico.
- No se sube una fase por un PR abierto, por documentación sin capacidad ni
  por un benchmark no comparable.
- Las cifras de madurez se actualizan en #217; aquí solo se copia la foto.

# Regla de oro

**Auralis no avanza porque una versión tenga un nombre mayor. Auralis avanza
cuando una capacidad nueva funciona, se mide y supera el baseline.**
