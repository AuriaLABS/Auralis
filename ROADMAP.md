# Auralis — hoja de ruta

Auralis avanza cuando el modelo aprende más, no cuando la plataforma tiene más
módulos. Este roadmap ordena el trabajo por **capacidad medible**: cada hito es
un modelo que baja de un listón concreto, y el resto del trabajo existe para
llegar a ese hito.

Los hitos no tienen fecha. Cada uno se cierra con un criterio de salida que se
puede reproducir: si no se cumple una fecha, no aprendemos nada; si no se pasa
un listón, sabemos qué falta. Los plazos orientativos de la propuesta se quedan
en la propuesta.

- Madurez por fase y snapshot cuantitativo: issue #217.
- Prioridad y WIP: issue #147.
- Qué cuenta como soportado en una release: [docs/profile.md](docs/profile.md).

## Norte

Construir una inteligencia artificial propia desde los fundamentos: un modelo
**multilingüe con el español como lengua principal**, **multimodal** (texto,
imagen, audio y vídeo) y **entrenado en una red de máquinas distribuidas**.
Debe aprender, razonar, usar herramientas, mantener memoria y mejorar su propia
arquitectura de forma controlada.

No buscamos ganar a los laboratorios grandes en su terreno, que es el cómputo
centralizado. Buscamos ganar donde la escala sola no basta:

1. **Entrenamiento distribuido y verificable.** El determinismo bit a bit
   permite que cualquier nodo compruebe el trabajo de otro: *prueba de
   aprendizaje*.
2. **Expertos repartidos por la red** (MoE): la capacidad crece al añadir
   nodos, no al comprar una máquina mayor.
3. **Memoria y aprendizaje continuo,** sin reentrenar desde cero.
4. **El español primero,** con las demás lenguas y modalidades por etapas.

---

# Diagnóstico (2026-12-25)

**La plataforma es sólida.** Formatos versionados, fallo cerrado, contratos
con tests, determinismo bit a bit, reproducibilidad y resultados negativos
conservados, todo desde cero en Rust.

**C1 está cumplido** ([c1-evidence.md](docs/c1-evidence.md)). Un modelo de 5,4 M
parámetros, entrenado con unos 100 M de tokens de 173 libros en español, deja
el test en 3,318 ± 0,006 con tres semillas, frente a 3,880 del trigrama. Se
entrenó una semilla en CPU y dos en GPU con el mismo resultado. Escribe con la
forma del español pero todavía no tiene coherencia de fondo.

**C2 está cumplido** ([c2-evidence.md](docs/c2-evidence.md)). Un modelo de
44,5 M parámetros y contexto 512, entrenado en una RTX 3060 durante unas 42
horas con 815 M tokens de Wikipedia y FineWeb-2 en español, deja el test en
3,084 nats/token (1,210 bits por carácter), frente a 4,349 del 5-grama. En
eval-es-v1 sube del 27,8 % de C1 al 55,0 % (azar 25 %), con el mayor salto en
seguir el hilo de un párrafo. Escribe español actual gramatical, sin hechos
fiables todavía.

**El techo sigue siendo el cómputo.** El motor ya rinde unos 2 300 tok/s en una
CPU de 8 núcleos y unos 5 800 tok/s en una RTX 3060 (backend wgpu,
[gpu.md](docs/gpu.md)). La matmul en GPU va a 170–520 GFLOP/s, lejos de lo que
da la tarjeta. C2 pide un motor GPU varias veces más rápido y, después, varias
máquinas.

---

# Hitos de capacidad

Cada hito fija modelo, datos y listón. Los listones se miden en test, contra
los baselines n-grama que imprime `train`, con al menos 3 semillas.

## C0 — Aprende algo (hecho)

221k parámetros, Quijote completo (2 MB). Baja del trigrama: 2.348 frente a
2.537 en validación; reanudación idéntica byte a byte.

## C1 — Escribe frases (hecho)

- **Modelo:** 5,4 M parámetros (6×256, contexto 128).
- **Datos:** `c1-es`, 173 libros en español de dominio público, 77 M
  caracteres, con dataset manifest v2 ([dataset.md](docs/dataset.md)).
- **Entrenamiento:** 49 000 pasos × batch 16 × contexto 128 ≈ 100 M tokens,
  en tramos reanudables de forma exacta (`scripts/train_c1.sh`).
- **Listón:** test ≤ 3,630, es decir, el trigrama menos 0,25.
- **Resultado:** 3,318 ± 0,006, con un margen de entre 0,557 y 0,568 en cada
  semilla. Evidencia, curvas, muestras y sha256 en
  [c1-evidence.md](docs/c1-evidence.md), generada con `scripts/c1_report.sh`.

## C2 — Escribe párrafos en español

**Cumplido el 30 de diciembre de 2026** ([c2-evidence.md](docs/c2-evidence.md)).

- **Modelo:** 25–50 M parámetros, contexto 512.
- **Diseño previo:** decidido con un A/B sobre `c1-es` medido en bits por
  carácter: embeddings separados y unos 4k de vocabulario
  ([c2-vocab-experiment.md](docs/c2-vocab-experiment.md)).
- **Alcance (decisión del 29 de diciembre de 2026):** C2 es la ejecución que
  ya está entrenando, con el corpus `c2-es` (Wikipedia y FineWeb-2 en
  español, unos 770 M tokens) y su BPE de unos 4k tokens. El tokenizador
  multilingüe y las demás lenguas, gallego incluido, pasan a C3, para no
  reiniciar el entrenamiento.
- **Política de datos:**
  - Se aceptan dominio público, licencias abiertas (con atribución o
    *share-alike*, por ejemplo CC BY-SA) y conjuntos web publicados para
    entrenar modelos que documentan su procedencia, como FineWeb-2 en español
    y Wikipedia en español.
  - Cada fuente va al dataset manifest con su licencia y procedencia.
  - El texto en bruto no se sube al repositorio: solo los manifests y los
    scripts que lo reconstruyen.
  - El model card lista las fuentes y sus obligaciones de atribución.
  - También se acepta Common Crawl procesado con nuestra herramienta,
    [Auralis-Crawl](https://github.com/AuriaLABS/Auralis-Crawl): respeta las
    exclusiones de IA y de minería de datos (`noai`, TDMRep), borra datos
    personales y deja la procedencia de cada documento (URL, fecha, registro
    WARC). Condiciones en [c2-sources.md](docs/c2-sources.md#common-crawl-con-auralis-crawl).
  - Se puede rastrear la web por cuenta propia (decisión de diciembre de
    2026), solo con el rastreador de Auralis-Crawl y sus reglas, que no se
    pueden desactivar: robots.txt (RFC 9309) y `Crawl-delay`, reservas de
    minería de datos (TDMRep, `noai`) y también las escritas en la página
    (art. 67.3 TRLPI o art. 4 de la Directiva 2019/790 en el aviso legal o
    el pie: el sitio entero queda fuera), nada detrás de registro, muro de
    pago o CAPTCHA, user-agent identificable con contacto para pedir
    exclusiones, y como mínimo 1 s entre peticiones a un mismo sitio. Lo
    rastreado pasa por el mismo pipeline y las mismas condiciones que Common
    Crawl.
  - Se pueden usar modelos preentrenados de terceros (decisión de diciembre
    de 2026), como herramienta para preparar datos (pies de imagen,
    transcripción de voz, filtros de calidad o de idioma) y como punto de
    partida de pesos. Solo con una licencia que permita ese uso, y cada uno
    queda anotado con su nombre, versión, sha256 y licencia en el dataset
    manifest o en el model card. Los resultados que se publiquen dicen qué
    parte viene de un modelo ajeno.
- **Listón:** test por debajo del 5-grama interpolado en cada lengua con peso
  propio (en C2, solo el español), con la misma metodología que C1. Además,
  una evaluación propia en español, que se publica antes de puntuar: completar
  frases, seguir un hilo en un párrafo y responder preguntas cortas sobre un
  texto ([eval-es-v1](docs/eval-es.md), publicada el 2026-12-28). Cómo se
  calcula todo: [c2-evaluacion.md](docs/c2-evaluacion.md).
- **Requiere:** E4 (motor GPU rápido) y lectura de datos por shards (#124).

## C3 — Modelo útil en una red

- **Modelo:** 300 M–1 000 M parámetros, denso o MoE, entrenado en varias
  máquinas con D2.
- **Tokenizador:** BPE sobre bytes, de unos 32k tokens, entrenado con la mezcla
  multilingüe. Así ningún texto queda fuera del vocabulario (viene de C2).
- **Datos:** al menos 2 000 M de tokens. La mitad o más, en español; el resto,
  inglés, portugués, catalán, gallego, francés, italiano y código (viene de
  C2).
- **Listón:** evaluación en español y en dos lenguas más, fijada al cerrar C2.
  Aquí empiezan a tener sentido de verdad el agente, el ciclo científico y la
  memoria.

**En marcha (1 de enero de 2027):** C3 en la RTX 3060, semilla 333112, con
batch 8 y lr 1,5e-4. La primera semilla (333111, con batch 2 y lr 3e-4)
divergió hacia el paso 14 000. Se lanzó con
`scripts/train_c3.sh`: 24 × 1024, unos 369 M de parámetros, contexto 1 024,
una pasada por c2-multi (~1 800 M tokens). Son unas cuatro semanas. C3
pequeño (220 M, solo español) se para en el paso 10 000 y se queda como
referencia.

## C3a — Asistente sobre C3

Sale de C3, sin entrenarlo de cero: el mismo modelo, afinado para conversar y
seguir instrucciones en el chat.

- **Formato de conversación:** el del chat, un turno por línea
  (`Usuario: …`, `Auralis: …`, y `Sistema: …` opcional al principio), así no
  hace falta cambiar el vocabulario de C3. El chat, el navegador y la API usan
  ese mismo formato. `auralis sft` ya lo entrena ([sft.md](docs/sft.md)).
- **Afinado supervisado:** pérdida solo sobre las respuestas del asistente,
  con un lr bajo y pocas pasadas, para no perder lo aprendido en C3.
  Reanudable como el resto.
- **Datos:** conversaciones e instrucciones en español con licencia libre,
  más las que escribamos y revisemos aquí. Llevan manifest y deduplicación
  contra los de evaluación.
- **Listón:** un conjunto fijo de instrucciones en español, puntuado con
  rúbrica, que tiene que mejorar claramente a C3 sin afinar. La pérdida y el
  `eval-es` no pueden empeorar más que un margen fijado antes de empezar.
- **Después:** preferencias (por ejemplo, DPO sobre pares buena/mala
  respuesta), cuando el afinado supervisado esté medido.

**ECA sobre C3 (decisión del 2 de enero de 2027):** dos versiones del
asistente a partir de la misma base C3, una **sin ECA** (C3a) y otra **con
ECA** (C3a-ECA: identidad, memoria episódica y metacognición, PR #489). No
hace falta entrenar C3 dos veces: ECA actúa en la inferencia (el contexto de
estado y episodios va delante del prompt) y en el ajuste. Las dos versiones
se ajustan con las mismas conversaciones, con la misma semilla y los mismos
pasos, y la de ECA añade su contexto y sus ejemplos. Después se comparan:

- `c3a-eval-v1` completa, para ver que ECA no empeora nada de lo que ya se
  mide;
- las pruebas propias de ECA: usar bien el estado y los episodios, y la
  calibración (cuándo responde, cuándo verifica y cuándo se abstiene), con
  sus umbrales fijados antes de ajustar;
- la versión sin ECA con el contexto de ECA delante del prompt, para separar
  lo que aporta el ajuste de lo que aporta el contexto.

Se queda la versión con ECA solo si mejora sus pruebas sin perder nada
medible en `c3a-eval-v1`.

## C3b — C3 con más tokens

C3 sigue entrenando desde su checkpoint, con la misma arquitectura y el mismo
tokenizador y muchos más datos. Es la forma más barata de mejorar un modelo
que ya funciona.

- **Datos:** el objetivo es unos 6 000 M de tokens, tres veces los de C3, con
  la misma mezcla (la mitad o más en español). Salen de partes nuevas de
  FineWeb-2 y Wikipedia, del rastreo propio (Auralis-Crawl) y de código. Todo
  va con manifest, deduplicado contra lo ya visto y contra la evaluación.
- **Entrenamiento:** reanuda C3 con DiLoCo en GPUs alquiladas, con un
  calentamiento corto del lr. Lo justo es repetir pocas veces cada texto:
  una o dos pasadas.
- **Listón:** mejora a C3 en bits por carácter de validación y en la
  evaluación en español y en dos lenguas más, con el mismo conjunto fijado
  al cerrar C2.
- **Después:** C3a se repite sobre C3b con las mismas conversaciones, y así se
  ve cuánto aporta cada token más al asistente.

## C4 — Multimodal

Por etapas, cada una con su listón:

1. **Imagen → texto:** describir y responder sobre imágenes, con un encoder de
   parches entrenado aquí.
2. **Audio → texto:** transcripción y comprensión de voz en español.
3. **Vídeo:** fotogramas y audio, sobre los dos anteriores.
4. **Generación:** de imagen y de voz, cuando las anteriores estén medidas.

Los contratos de multimodal que ya están en `main` son el punto de partida.
Los datos se preparan ya, en paralelo con C2 (decisión de diciembre de 2026):
pares imagen-texto con Auralis-Crawl, Wikimedia Commons y audio libre
([c4-sources.md](docs/c4-sources.md)). El entrenamiento de C4 sigue después de
C2.

## C5 — Aprende mientras se usa (provisional)

Propuesta aprobada como dirección el 2026-12-28; se fija cuando C3 y C4 estén
medidos, porque depende de ellos.

- **Aprendizaje continuo:** ajustes pequeños y frecuentes con datos nuevos,
  cada uno medido contra el olvido de lo anterior (frente 4).
- **Memoria externa como parte del modelo:** los hechos en un almacén que el
  modelo consulta y cita; los pesos guardan las habilidades.
- **Entrenamiento que no para:** la red de C3 sigue mejorando el modelo y
  publica cada versión con sus métricas y su procedencia.
- **Ciclo científico:** el sistema propone cambios (arquitectura, datos,
  receta), los prueba con un A/B como el de
  [vocabulario](docs/c2-vocab-experiment.md) y se queda con lo que mejora,
  con aprobación del mantenedor en las decisiones grandes.
- **Listón (borrador):** tras un mes de datos nuevos, responde bien sobre
  ellos sin perder nada medible en la evaluación de C3, y al menos un cambio
  propuesto por el sistema mejora sus métricas.

## Horizonte C6–C10 (provisional)

Dirección, no compromiso: cada hito se concreta cuando el anterior está
medido, y su tamaño lo marca el cómputo alquilado disponible más que el
código. Desde C6, ninguno se publica sin pasar antes sus evaluaciones de
seguridad (frente 7).

| Hito | Qué añade | Listón (borrador) | Requiere |
|---|---|---|---|
| **C6 — Agente fiable** | Tareas de varios pasos con herramientas (leer documentos, ejecutar código, buscar en la memoria), comprobando su propio trabajo antes de responder | Las suites de agente y de código del repo, con el modelo propio en lugar de oráculos, por encima de un modelo abierto de tamaño similar | C3 con ajuste a instrucciones; C5 (memoria) |
| **C7 — Razona y verifica** | Matemáticas, lógica y ciencia con pasos comprobables: el modelo escribe código o comprobaciones y solo da por bueno lo que pasa | Problemas con respuesta verificable en español, fijados antes de puntuar; ninguna respuesta «verificada» falsa | C6; más cómputo de inferencia |
| **C8 — Conversa en tiempo real y en local** | Voz y visión juntas, con latencia de conversación, en un equipo doméstico sin internet (cuantizado) | Conversación hablada en español con menos de 1 s de respuesta en una GPU de consumo; misma calidad medida que la versión completa, dentro de un margen declarado | C4 completo; inferencia int8/int4 |
| **C9 — Escala abierta** | Un modelo grande entrenado en la red de confianza ampliada, con datos, pasos y procedencia publicados | Comparable a los mejores modelos abiertos de su tamaño en evaluaciones públicas, y el primero en español | Presupuesto de cómputo alquilado grande; D2–D5 maduros |
| **C10 — Investiga y se mejora, con control** | El ciclo científico de C5 a escala: propone, entrena y evalúa sus propios sucesores, con aprobación humana en cada salto y auditoría completa | Un sucesor propuesto por el sistema supera al anterior en sus listones sin empeorar ninguna evaluación de seguridad | C5–C9; frente 7 maduro |

## Equipo por fase (estimación, enero de 2027)

Cálculo con 6 × parámetros × tokens de FLOPs de entrenamiento (más un tercio
por recompute), y con lo medido en la RTX 3060: C3 (369 M) a ~1 070 tok/s,
unos 2,4 TFLOP/s útiles. Para GPU alquiladas se supone el motor con tensor
cores (aún por hacer): ~25 TFLOP/s útiles en una L4, ~125 en una A100 y
~400 en una H100. Los precios son orientativos y cambian: se revisan antes de
alquilar. Cada fila se recalcula cuando el hito anterior está medido.

| Fase | Modelo y datos | Equipo | Tiempo | Coste de alquiler |
|---|---|---|---|---|
| **C3** | 369 M, 1,9 B tokens | RTX 3060 (12 GB), 16 GB de RAM, ~10 GB de disco para tokens | ~21 días | 0 |
| **C3a** | ajuste de C3 con ~137 000 conversaciones | RTX 3060 | 1–2 días | 0 |
| **C3b** | 369 M, ~6 B tokens | RTX 3060 (~2 meses; ~1 con tensor cores) o 1 L4 alquilada | ~8 días en 1 L4 | ~150 € |
| **C4** imagen | ViT de ~90 M + C3, millones de pares imagen–texto | 1–2 GPU de 24 GB alquiladas (L4 o A10), 1–3 TB de disco para imágenes | 2–4 semanas | ~500–1 500 € |
| **C4** voz | codificador de ~100 M, miles de horas de audio | igual que imagen, ~1 TB de audio | 2–4 semanas | ~500–1 500 € |
| **C4** vídeo y generación | sobre lo anterior | 4–8 A100 en la red DiLoCo | semanas | miles de € |
| **C5** | ajustes continuos del modelo vigente y memoria externa | RTX 3060 para los ajustes; un servidor siempre encendido (CPU, 32 GB de RAM, 1 TB) para la memoria y la evaluación | continuo | ~20–50 €/mes de servidor |
| **C6** | ~3 B (mínimo para un agente útil), ~60 B tokens | 8 A100 de 80 GB con parámetros repartidos entre GPU (sharding) | ~2 semanas | ~5 000–8 000 € |
| **C7** | C6 más ajuste con respuestas verificables | 8 A100; mucha inferencia para generar y comprobar soluciones | 2–3 semanas | ~5 000–10 000 € |
| **C8** | voz y visión en tiempo real, cuantizado | entrenar: 8 A100; usar: una GPU de consumo como la 3060 (int8/int4) | ~3 semanas | ~5 000–10 000 € |
| **C9** | 7–13 B, ~1 billón de tokens | 64 H100 en la red de confianza ampliada | ~1 mes | ~150 000–250 000 € |
| **C10** | varios sucesores candidatos de C9 | lo de C9 varias veces, más el ciclo de evaluación | meses | múltiplos de C9 |

Lo que más cambia estas cifras: el motor con tensor cores (multiplica por 2–5
lo que da cada GPU), la eficiencia real de DiLoCo en máquinas alquiladas, y
cuántos datos buenos haya para cada fase.

## Eva 1.0 — Después de C10 (provisional)

**Eva 1.0** es el nombre del primer modelo de Auralis pensado para usarse,
no solo para medirse: reúne en una versión estable y publicada lo que C1–C10
hayan demostrado.

- **Qué es:** un asistente multilingüe con el español primero y multimodal
  (texto, imagen, voz y vídeo). Usa herramientas, razona con verificación,
  recuerda y sigue aprendiendo, y funciona en local y en la red.
- **Qué exige:**
  - cada capacidad que anuncie tiene su listón de C1–C10 superado y publicado;
  - pasa todas las evaluaciones de seguridad del frente 7;
  - pesos, datos y procedencia publicados, con licencia decidida (decisión 6);
  - una versión cuantizada que funcione en un equipo doméstico.
- **Qué no es:** un nombre para la próxima versión que salga. Eva 1.0 sale
  cuando todo lo anterior está medido, no en una fecha.

---

# Frentes de trabajo, por prioridad

## 1. Motor GPU (prioridad máxima)

| Hito | Objetivo | Cómo |
|---|---|---|
| E0 | ≈315 tok/s (1 thread), ≈440 (2) | #390: backward en forma axpy, **bit a bit idéntico** |
| E1 | ≥ 1 500 tok/s con 2 núcleos | **cumplido**: 1 649 tok/s exacto, 1 845 con `AURALIS_KERNELS=fast` ([§7.3f](docs/ENGINE_ARCHITECTURE.md)) |
| E2 | decisión sobre el contrato numérico | decidido: [ADR 0002](docs/adr/0002-kernel-numeric-contract.md) y su enmienda 1 (exacto por defecto, `fast` declarado y testeado) |
| E3 | backend GPU (#68) | **cumplido**: wgpu, `--features gpu`, C1 entrenado en GPU ([gpu.md](docs/gpu.md)) |
| E4 | ≥ 4 TFLOP/s en matmul y ≥ 30 000 tok/s en el modelo de referencia, en una RTX 3060 | en curso: entrenamiento residente a **39 589 tok/s** en C1; el paso se reparte en hasta 4 buffers de 2 GiB y un modelo de tamaño C2 (46 M, contexto 512) entrena a 7 549 tok/s; matmul a 2,4 TFLOP/s ([gpu.md](docs/gpu.md)). Falta: matmul más rápida y precisión mixta declarada |
| E5 | modelos de 300 M+ en una GPU de 12 GB | recomputación de activaciones, optimizador por shards, fp16/bf16 con pérdida escalada |

Regla: un kernel nuevo es exacto respecto a la referencia, o declara su
tolerancia y la decisión E2 lo autoriza. Nunca se cambia la numérica en
silencio.

## 2. Red distribuida (eje principal desde C2)

El transporte simulado, los collectives y el checkpoint distribuido ya están
en `main` ([collectives.md](docs/collectives.md),
[dist-checkpoint.md](docs/dist-checkpoint.md), [recovery.md](docs/recovery.md)).
Ahora tienen que funcionar con máquinas reales.

| Hito | Objetivo |
|---|---|
| D1 | Transporte real en LAN (TCP), con claves autorizadas y mensajes firmados desde el principio, con los mismos contratos que el simulado. Entrenamiento con datos en paralelo en 2–4 máquinas, con el mismo checkpoint que en una sola máquina, byte a byte, en modo exacto. |
| D2 | Entrenamiento con poca comunicación (estilo DiLoCo): cada nodo da cientos de pasos locales y solo se sincroniza de vez en cuando. Permite combinar máquinas de proveedores distintos y la propia por internet, perdiendo poco frente a D1. |
| D3 | Nodos que entran y salen, se caen y se recuperan sin parar el entrenamiento. Imprescindible con instancias alquiladas interrumpibles (*spot*), las más baratas. |
| D4 | Prueba de aprendizaje: otro nodo reproduce un tramo y comprueba su resultado. Así se puede aceptar trabajo de máquinas de las que no nos fiamos. Opcional con la red de confianza; requisito si algún día se abre ([ADR 0003](docs/adr/0003-trusted-network.md)). |
| D5 | Expertos (MoE) alojados en nodos distintos, con enrutado y tolerancia a fallos. |

## 3. Datos

- Dataset manifest v2 (#123, PR #388): identidad verificable del corpus.
- **Corpus C1:** hecho. `c1-es`: 173 libros de dominio público, 77 M
  caracteres (`scripts/fetch_c1_corpus.sh`).
- **Corpus C2:** `c2-es` con Wikipedia y FineWeb-2 en español, 3 000 M
  caracteres en 64 shards; entrenamiento con `scripts/train_c2.sh` (12 × 512,
  contexto 512, una pasada) (`scripts/fetch_c2_corpus.py`,
  [dataset.md](docs/dataset.md#corpus-c2-c2-es)). Faltan las demás lenguas:
  fuentes candidatas y descartadas en [c2-sources.md](docs/c2-sources.md).
- **Datos de C4:** pares imagen-texto (`auralis-crawl pairs`), Wikimedia
  Commons y audio libre; candidatas en [c4-sources.md](docs/c4-sources.md).
- BPE incremental y exacto, en versión sobre bytes, para el tokenizador de C2.
- Evaluación acotada y paralela (`--eval-windows N`, #401).
- #124: lectura fichero a fichero y tokens de 2 bytes, hecho (cabe `c2-multi` en 16 GB). Falta el iterador por ranks con reanudación exacta.
- #138: caché de tokenización.

## 4. Memoria y aprendizaje continuo

Desde C2: memoria externa consultable (ya hay contrato), y ajuste continuo que
se mide contra el olvido de lo aprendido antes.

## 5. Release

**v1.0 = plataforma reproducible + modelo C1 evaluado**. Los pesos son privados
(decisión de diciembre de 2026, [LICENSING.md](LICENSING.md)): la release publica
la evidencia y el hash del checkpoint elegido, no el fichero. Las herramientas ya existen ([rc-gate.md](docs/rc-gate.md),
[baselines.md](docs/baselines.md)): #121, #122, freeze, candidato con umbrales
publicados antes de puntuar, soak, go/no-go humano ([rc.md](docs/rc.md)), tag
y post-tag ([post-tag.md](docs/post-tag.md)).

## 6. Endurecer lo que se usa

#146 auditoría de parsers, #92 errores estables, #126 migraciones de formatos.

## 7. Seguridad y control (desde C6)

Antes de que el modelo actúe con herramientas o se mejore a sí mismo:
evaluaciones de seguridad propias que se fijan antes de entrenar, permisos
explícitos para cada herramienta (ya hay contrato de permisos del agente),
registro auditable de lo que hace, y la regla de que ningún hito se publica si
empeora una evaluación de seguridad.

---

# Qué se reactiva y cuándo

Las áreas congeladas hasta C1 se reactivan por orden, cuando haya un modelo
sobre el que tengan sentido. Lo ya hecho sigue con sus contratos y tests en CI.

| Área | Estado en `main` | Se reactiva en |
|---|---|---|
| Brain: variantes | RoPE, ALiBi, GQA/MQA, atención local, MoE, recurrencia, memoria externa | ahora, con A/B sobre el modelo de C1 antes de fijar la arquitectura de C2 |
| Scale sobre transporte simulado | collectives, data parallel, sharding, checkpoint distribuido, recuperación | ahora, como base de D1 |
| Research Platform | Pareto, búsqueda, suites | ahora, para comparar los candidatos de C2 |
| Multimodal | contratos y encoders de visión, audio y vídeo | C4, etapa 1 tras C2 |
| Agent | tools, permisos, planner, sesiones, API local | C3 |
| Scientist | registry, runner, review, campañas | C3 |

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
   [ADR 0002](docs/adr/0002-kernel-numeric-contract.md).
2. **Adoptar esta visión:** red distribuida como eje, español primero,
   multimodal por etapas.
3. ~~**Red abierta o de confianza.**~~ Decidido: red de confianza (claves
   autorizadas), en el [ADR 0003](docs/adr/0003-trusted-network.md).
4. ~~**Incentivos.**~~ Decidido (2026-12-28): no hay incentivos. El cómputo
   de la red son máquinas propias y **máquinas alquiladas** (GPU en la nube),
   bajo nuestro control.
5. **Cuándo abrir a colaboradores** de datos.
6. **Licencia de los pesos,** compatible con datos CC BY-SA.
7. **Pesos del índice v1** frente a este roadmap.
8. **Cerrar los issues de Scale con el scope cubierto** (#103, #70, #71, #72).

---

# Fases de la plataforma

Las fases siguen describiendo la plataforma; su madurez está en #217. Estado
técnico del motor: [docs/ENGINE_ARCHITECTURE.md](docs/ENGINE_ARCHITECTURE.md).

| Fase | Qué es | Estado |
|---|---|---|
| 0.1 Genesis | ciclo completo desde cero | hecha |
| 0.2 Foundation | batching, splits, métricas, sampling, formatos | hecha |
| 0.3 Engine | kernels CPU y GPU, backend, perfiles | hecha; el frente 1 la continúa |
| 0.4 Brain | arquitectura configurable y variantes | se reactiva para C2 |
| 0.5 Agent | herramientas y ejecución controlada | congelada hasta C3 |
| 0.6 Scientist | investigación asistida | congelada hasta C3 |
| 0.7 Multimodal | modalidades y fusión | congelada hasta C4 |
| 0.8 Scale | GPU y entrenamiento distribuido | GPU hecha; red real en el frente 2 |
| 0.9 Research Platform | experimentos reproducibles | se reactiva para C2 |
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
