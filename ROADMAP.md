# Auralis — hoja de ruta

Auralis avanza cuando el modelo aprende más, no cuando la plataforma tiene más
módulos. Este roadmap ordena el trabajo por **capacidad medible**: cada hito es
un modelo que baja de un listón concreto, y el resto del trabajo existe para
llegar a ese hito.

No hay fechas. Cada hito se cierra con un criterio de salida que se puede
reproducir. Una fecha que no se cumple no dice nada; un listón que no se pasa
dice qué falta.

- Madurez por fase y snapshot cuantitativo: issue #217.
- Prioridad y WIP: issue #147.
- Qué cuenta como soportado en una release: [docs/profile.md](docs/profile.md).

## Norte

Construir una inteligencia artificial propia desde los fundamentos, capaz de
aprender, razonar, usar herramientas, mantener memoria, investigar y mejorar
de forma controlada su propia arquitectura. A largo plazo, competir con los
sistemas más avanzados por **capacidad real y eficiencia**, no solo por escala.

---

# Diagnóstico (2026-12-22)

**La plataforma es sólida.** Formatos versionados, fallo cerrado, contratos
con tests, determinismo bit a bit, reproducibilidad, resultados negativos
conservados, todo desde cero en Rust.

**La capacidad es mínima.** El modelo más grande entrenado tiene 221k
parámetros y, sobre la novela completa del Quijote, baja de un trigrama
interpolado (pérdida de validación 2.348 frente a 2.537;
[genesis-evidence.md](docs/genesis-evidence.md)). Agentes, ciclo científico,
multimodal, MoE y Scale tienen contratos y tests, pero todavía no hay un
modelo con capacidad suficiente para que funcionen de verdad.

**El techo es el cómputo.** Medido en un runner de 2 núcleos, un modelo de
4.8M parámetros (6 capas, d=256, contexto 128) entrenaba a unos 180 tokens/s
con un núcleo antes de #390 y a unos 315 después; con 2 threads, unos 440.
Entrenar ese modelo con 100M de tokens lleva días; uno de 124M parámetros,
del orden de años. **El siguiente salto depende de la velocidad del motor, no
de más infraestructura.**

---

# Hitos de capacidad

Cada hito fija modelo, datos y listón. Los listones se miden en test, contra
los baselines n-grama que ya imprime `train`, con al menos 3 semillas.

## C0 — Aprende algo (hecho)

221k parámetros, Quijote completo (2 MB). Baja del trigrama: 2.348 frente a
2.537 en validación; reanudación idéntica byte a byte.

## C1 — Escribe frases

- **Modelo:** del orden de 5M parámetros (referencia: 6×256, contexto 128).
- **Datos:** corpus de dominio público en castellano de al menos 20 MB,
  versionado con dataset manifest v2 (#123).
- **Entrenamiento:** del orden de 100M tokens.
- **Listón:** pérdida en test al menos 0.25 nats/token por debajo del
  trigrama interpolado, con la dispersión entre semillas publicada (#106);
  muestras publicadas junto a las métricas.
- **Requiere:** motor ≥ 1 500 tokens/s en el modelo de referencia con 2
  núcleos (hito E1), para que un entrenamiento quepa en horas y no en días.
- **Listón concreto sobre `c1-es`:** el trigrama interpolado da 3,880 nats/token
  en test (2,85 caracteres por token, vocabulario de 1 293), así que C1 exige
  **≤ 3,630**. La evaluación del modelo usa `--eval-windows` con su error
  estándar; el trigrama usa el split completo.
- **Estado: cumplido** ([c1-evidence.md](docs/c1-evidence.md)). Tres semillas,
  una en CPU (exacta) y dos en GPU (RTX 3060, tolerante): test final
  3,318 ± 0,006 entre semillas, entre 0,557 y 0,568 nats/token por debajo del
  trigrama (3,880), frente a los 0,25 exigidos. Todas bajo el listón de 3,630.
- **Cómo lanzarlo:** `scripts/train_c1.sh [SEED]`, una vez por semilla (C1 pide
  al menos tres). 49 000 pasos × batch 16 × contexto 128 ≈ 100 M tokens, con
  500 pasos de warmup y coseno hasta el 10 %
  (`examples/scheduler-c1-cosine-49000.cfg`). Entrena por tramos de 2 000
  pasos que se reanudan exactamente (dos tramos dan el mismo checkpoint, byte
  a byte, que una tirada continua), así que se puede parar y volver a lanzar.
  Tras cada tramo añade la validación, con su error estándar, a
  `runs/c1/seed-N/curve.tsv`. El test y el trigrama solo se calculan en el
  último tramo (`--skip-test` en los anteriores), así que el test se lee una
  sola vez.
- **Evidencia:** `scripts/c1_report.sh > docs/c1-evidence.md` junta las
  semillas. Da el test y la validación finales de cada una con su error
  estándar, la media y la desviación entre semillas, el margen frente al
  trigrama y el veredicto contra el listón. Añade la curva de validación y
  muestras reproducibles (`auralis sample`), con el sha256 de cada checkpoint.

## C2 — Escribe párrafos

- **Modelo:** 25–50M parámetros, contexto 256 o más.
- **Datos:** corpus de al menos 500 MB, multilingüe con el español como lengua
  principal. **Política de datos desde C2:** se aceptan licencias abiertas
  (con atribución o *share-alike*, por ejemplo CC BY-SA) y conjuntos web
  publicados para entrenar modelos que documentan su procedencia, como
  FineWeb-2 en español y Wikipedia en español, además del dominio público.
  Cada fuente va al dataset manifest con su licencia y procedencia; el texto
  en bruto no se sube al repositorio, solo los manifests y los scripts que lo
  reconstruyen; el model card lista las fuentes y sus obligaciones de
  atribución. No se rastrea la web por cuenta propia.
- **Listón:** fijado al cerrar C1, con la misma metodología.
- **Requiere:** backend GPU contra la referencia CPU (#68) o un motor CPU
  mucho más rápido (E2/E3).

## C3 — Modelo de escala útil

100M+ parámetros en GPU. Aquí empiezan a tener sentido de verdad el agente,
el ciclo científico, el multimodal y Scale con hardware real.

---

# Frentes de trabajo, por prioridad

## 1. Motor (prioridad máxima)

Medido siempre en el modelo de referencia (6×256, contexto 128, batch 4) en
el mismo runner; el baseline es el commit anterior a #390.

| Hito | Objetivo | Cómo |
|---|---|---|
| E0 | ≈315 tok/s (1 thread), ≈440 (2) | #390: backward en forma axpy, **bit a bit idéntico** |
| E1 | ≥ 1 500 tok/s con 2 núcleos | **cumplido** en el runner (AMD EPYC 7763, build `x86-64-v3`, 2 threads): 1 649 tok/s exacto, 1 845 con `AURALIS_KERNELS=fast` ([§7.3f](docs/ENGINE_ARCHITECTURE.md)). Exacto: tiles en registros (#392, #395), GELU y atención (#393); tolerante: `tanh` racional y FMA (#396) |
| E2 | decisión sobre el contrato numérico | decidido: [ADR 0002](docs/adr/0002-kernel-numeric-contract.md) y su enmienda 1 (exacto por defecto, `fast` declarado y testeado) |
| E3 | backend GPU (#68) | requisito de C2 |

Regla: un kernel nuevo es exacto respecto a la referencia, o declara su
tolerancia y la decisión E2 lo autoriza. Nunca se cambia la numérica en
silencio.

## 2. Datos

- Dataset manifest v2 (#123, PR #388): identidad verificable del corpus.
- **Corpus C1:** hecho. `c1-es`: 173 libros, 77 M caracteres, dominio público
  también en España y la UE, desde commits fijados
  (`scripts/fetch_c1_corpus.sh`, [dataset.md](docs/dataset.md)).
- BPE incremental, exacto respecto a la definición directa: el corpus
  completo se ajusta en 19 s y se codifica en 15 s.
- Evaluación del holdout acotada y paralela (`--eval-windows N`, #401).
- #124: lectura sharded con reanudación exacta, cuando el corpus deje de
  caber cómodo en memoria.
- #138: cache de tokenización.

## 3. Modelo de referencia

Hecho: C1 entrenado y documentado en [c1-evidence.md](docs/c1-evidence.md)
(métricas por semilla, curvas, muestras reproducibles y sha256 de cada
checkpoint). Falta publicar los checkpoints como adjuntos de la release.

## 4. Release

La release deja de ser un fin en sí misma y pasa a empaquetar un hito:
**v1.0 = plataforma reproducible + modelo C1 publicado**. Las herramientas ya
existen ([rc-gate.md](docs/rc-gate.md), [baselines.md](docs/baselines.md)):
#121, #122, freeze, candidato con umbrales publicados antes de puntuar, soak,
go/no-go humano ([rc.md](docs/rc.md)), tag y post-tag
([post-tag.md](docs/post-tag.md)).

## 5. Endurecer lo que se usa

Solo lo que toca un usuario de C1: #146 auditoría de parsers, #92 errores
estables, #126 migraciones de formatos.

---

# Congelado hasta C1

No se abren módulos ni contratos nuevos en estas áreas; se aceptan arreglos
de bugs y cambios que pida el camino de C1. Se reactivan cuando exista un
modelo sobre el que tengan sentido.

| Área | Estado en `main` | Se reactiva en |
|---|---|---|
| Brain: variantes nuevas | RoPE, ALiBi, GQA/MQA, atención local, MoE, recurrencia, memoria externa | C1, con A/B sobre el modelo de referencia |
| Agent | tools, permisos, planner, sesiones, API local | C2 |
| Scientist | registry, runner, review, campañas | C2 |
| Multimodal | contratos y encoders de visión, audio y vídeo | C2 |
| Scale sobre transporte simulado | collectives, data parallel, sharding, checkpoint distribuido, recuperación ([collectives.md](docs/collectives.md), [recovery.md](docs/recovery.md)) | E3 / C3, con hardware real |
| Research Platform | Pareto, búsqueda, suites | C1, para comparar candidatos |

Lo ya hecho en estas áreas no se pierde: sus contratos y tests siguen en CI.

---

# Proceso

Propuestas para el board; se aplican cuando las acepte.

- **PR por capacidad, no por flag.** Un cambio pequeño y seguro va en un
  solo PR, no partido en uno por opción.
- **CI más ligera.** Unir workflows que solo repiten `cargo test --lib`;
  los gates de rendimiento comparan el mejor de varias rondas (como #389),
  nunca una sola medida.
- **Documentación comprobada por comportamiento.** Menos tests que buscan
  frases exactas en `docs/`; más ejemplos ejecutables (#134).
- **El índice mide capacidad.** Medir aparte «madurez de plataforma» y
  «hito de capacidad alcanzado», para que el avance de contratos no se lea
  como avance del modelo.

---

# Decisiones abiertas para el board

1. ~~**Contrato numérico (E2).**~~ Decidido en el
   [ADR 0002](docs/adr/0002-kernel-numeric-contract.md) (enmienda 1: exacto por
   defecto, kernels tolerantes con `AURALIS_KERNELS=fast`).
2. **Genesis a 100 %**, con la evidencia que ya está en `main`.
3. **Pesos del índice v1** frente a este roadmap: Scale pesa 18 % pero el
   perfil deja multi-GPU fuera de v1.0.
4. **Cerrar los issues de Scale con el scope cubierto** (#103, #70, #71, #72).

---

# Fases de la plataforma

Las fases siguen describiendo la plataforma; su madurez está en #217. Estado
técnico del motor: [docs/ENGINE_ARCHITECTURE.md](docs/ENGINE_ARCHITECTURE.md).

| Fase | Qué es | Estado |
|---|---|---|
| 0.1 Genesis | ciclo completo desde cero | evidencia sobre texto real; pendiente de cierre formal |
| 0.2 Foundation | batching, splits, métricas, sampling, formatos | hecha |
| 0.3 Engine | kernels CPU, backend, perfiles | hecha; el frente 1 la continúa |
| 0.4 Brain | arquitectura configurable y variantes | congelada hasta C1 |
| 0.5 Agent | herramientas y ejecución controlada | congelada hasta C2 |
| 0.6 Scientist | investigación asistida | congelada hasta C2 |
| 0.7 Multimodal | modalidades y fusión | congelada hasta C2 |
| 0.8 Scale | GPU y entrenamiento distribuido | referencia sobre mock hecha; GPU en E3 |
| 0.9 Research Platform | experimentos reproducibles | congelada hasta C1 |
| 1.0 Release | sistema completo y reproducible | empaqueta C1 |

---

# Después de v1.0 — Frontier Program

1. **Eficiencia radical:** más capacidad por FLOP, byte, dato y joule.
2. **Arquitectura propia:** el transformer es el punto de partida, no una
   doctrina.
3. **Aprendizaje continuo** sin destruir lo aprendido.
4. **Razonamiento y memoria** con evaluaciones específicas.
5. **Multimodalidad profunda.**
6. **Investigación asistida por Auralis**, trazable y con criterios externos.
7. **Mejora controlada del propio sistema:** candidatos de Auralis, decisión
   de una evaluación independiente.
8. **Capacidades de frontera,** afirmadas solo con datos reproducibles.

# Regla de oro

**Auralis no avanza porque una versión tenga un nombre mayor. Auralis avanza
cuando una capacidad nueva funciona, se mide y supera el baseline.**
