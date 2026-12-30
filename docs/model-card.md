# Model card — Auralis 0.1.0 Genesis

Esto no es un modelo de frontera. Es la tarjeta de un experimento reproducible.
Si una sección falta, `docs_check` falla.

## Intended use

Entrenar e inferir un transformer decoder-only mínimo escrito en Rust,
con checkpoints, manifiesto Foundation y CLI local. Uso de investigación.

## Out of scope

- asistente de producción
- multimodal
- GPU / distribuido
- afirmar SOTA o capacidades no medidas

## Architecture

Decoder-only GPT-like (`src/model.rs`). Tokenizador BPE por defecto (`bpe_merges=64`).
Optimizador Adam. Entrenamiento con `TrainWorkspace` y `train_step_reuse`.

## Training data

Corpus local `data/corpus.txt` más ancla repetida en el binario.
Dataset versionado: [`data/quijote-i-x.dataset`](../data/quijote-i-x.dataset) (manifest v2, [dataset.md](dataset.md)); su `content_fingerprint` es el `dataset_fingerprint` del manifiesto v4.

Modelo de referencia C1: dataset `c1-es` (173 libros en español de dominio
público, 77 M caracteres; [dataset.md](dataset.md)), modelo 6×256 con contexto
128 y 5,4 M parámetros, unos 100 M tokens de entrenamiento.

`--corpus data/quijote-i-x.txt` entrena sobre los capítulos I–X del Quijote
(dominio público, 120 KB). Modelo de referencia C2: `c2-es`, 3 000 M
caracteres de Wikipedia en español (CC BY-SA 4.0 y GFDL) y FineWeb-2
`spa_Latn` (ODC-By 1.0, con los términos de uso de Common Crawl), en
revisiones fijadas ([c2-sources.md](c2-sources.md)). Ejecución y límites: [genesis-evidence.md](genesis-evidence.md).

## Evaluation

Comandos medibles: [verify.md](verify.md).
Modelo de referencia C1 ([c1-evidence.md](c1-evidence.md)): pérdida en test
3,318 ± 0,006 nats/token entre tres semillas (una en CPU y dos en GPU), frente a
3,880 del trigrama interpolado. Escribe prosa con la forma del español del
siglo XIX (diálogo, puntuación, vocabulario) pero sin coherencia de fondo, lo
esperable a 5 M parámetros. No hay human-eval publicada.
Modelo de referencia C2 ([c2-evidence.md](c2-evidence.md)): 44,5 M parámetros,
contexto 512, `c2-es` (Wikipedia y FineWeb-2 en español). Test 3,084 ± 0,012
nats/token (1,210 bits por carácter) frente a 4,349 del 5-grama interpolado;
eval-es-v1 55,0 % ± 2,0 (concordancia 66,5 %, hilo 65,5 %, preguntas 33,0 %;
azar 25 %). Español actual gramatical, sin hechos fiables: inventa lugares y
datos.
Un `train-fresh` corto **no** es el soak de Foundation.

## Metrics

Cualquier número que no salga de un manifiesto + `docs/verify.md` es anecdótico.
Este archivo no inventa baselines.

Tabla RC anclada a contratos versionados — [rc-metrics.md](rc-metrics.md):

| Contrato | Schema | Dato publicado |
|---|---|---|
| soak resume | `SOAK_SCHEMA_VERSION = 1` | fingerprint estable; `MAX_RETRIES = 0` |
| format freeze | `COMPAT_SCHEMA_VERSION = 1` | checkpoint/manifest/session v1 fail-closed |
| Pareto | `PARETO_SCHEMA_VERSION = 1` | no hay score único de release |
| GPU kernels | `GPU_SCHEMA_VERSION = 1` | unavailable en CI; no hay speedup medido |

No hay ppl/human-eval de un tag RC. Esa fila permanece vacía a propósito.

## Limitations

- contexto tiny; generación todavía débil fuera del corpus
- sin GPU; CPU only
- `unsafe` de librería debe ser 0 ([sec-unsafe.md](sec-unsafe.md))
- `forward_eval` sin cache de backward sigue en #27; no afirmar ahorro de memoria hasta merge

## Ethics / risks

Modelo pequeño de texto. Puede alucinar y no debe usarse como fuente de verdad.
No hay filtro de contenido en el sampling.

## Versioning

[versions.md](versions.md). Crate `0.1.0`. Manifest experiment `4`. Run-config schema `1`.
Tag `v1.0.0` solo con gate [rc-gate.md](rc-gate.md) y aprobación humana (#84).

## Supported vs experimental

Soportado = verbo en `fn usage()` y ejecutable hoy con [cli.md](cli.md).
Experimental = existe como dirección o prototipo; no es contrato de release.

### Supported

- `auralis train`
- `auralis train-fresh`
- `auralis config`
- `auralis inspect`
- `auralis release-check`
- `auralis release-manifest`
- `auralis sec-audit`
- `auralis bench list`
- `auralis bench describe`
- `auralis eval`
- `auralis chat`
- `auralis check`
- `auralis bpe`
- CPU tiny decoder-only + BPE + Adam + checkpoint/manifiesto v4

### Experimental

- GPU / SIMD / matmul candidato como hot path (#30)
- `forward_eval` sin `ForwardCache` (#27)
- `cargo run --bin auralis_numeric` (fixtures NaN/Inf; no cableado al engine)
- agente con herramientas / memoria larga
- multimodal, Scientist, self-improvement
- tag `v1.0.0` y model card con métricas RC
- asistente de producción
