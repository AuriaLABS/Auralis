# Versiones vigentes

Si este archivo miente, `docs_check` falla.
Subir un número aquí **no** es un release; el tag `v1.0.0` sigue el gate #84.

| Contrato | Valor ahora |
| --- | --- |
| crate (`Cargo.toml`) | `0.1.0` |
| Rust edition | `2021` |
| run config schema | `RUN_CONFIG_SCHEMA_VERSION = 2` |
| architecture config schema | `ARCHITECTURE_CONFIG_SCHEMA_VERSION = 5` |
| scheduler config schema | `SCHEDULER_CONFIG_SCHEMA_VERSION = 1` |
| optimizer config schema | `OPTIMIZER_CONFIG_SCHEMA_VERSION = 1` |
| optimizer state schema | `OPTIMIZER_STATE_SCHEMA_VERSION = 1` |
| AdamW state schema | `ADAMW_STATE_SCHEMA_VERSION = 1` |
| Lion state schema | `LION_STATE_SCHEMA_VERSION = 1` |
| brain A/B schema | `BRAIN_AB_SCHEMA_VERSION = 4` |
| attention-head A/B schema | `ATTENTION_HEAD_AB_SCHEMA_VERSION = 1` |
| attention-window A/B schema | `ATTENTION_WINDOW_AB_SCHEMA_VERSION = 1` |
| external memory schema | `EXTERNAL_MEMORY_SCHEMA_VERSION = 1` |
| memory integration schema | `MEMORY_INTEGRATION_SCHEMA_VERSION = 1` |
| recurrent config schema | `RECURRENT_CONFIG_SCHEMA_VERSION = 1` |
| KV cache session schema | `KV_CACHE_SCHEMA_VERSION = 3` |
| MoE router schema | `MOE_ROUTER_SCHEMA_VERSION = 1` |
| evaluation registry schema | `EVALUATION_REGISTRY_SCHEMA_VERSION = 1` |
| reasoning suite schema | `REASONING_SUITE_SCHEMA_VERSION = 1` |
| memory suite schema | `MEMORY_SUITE_SCHEMA_VERSION = 1` |
| code suite schema | `CODE_SUITE_SCHEMA_VERSION = 1` |
| capability suite schema | `CAPABILITY_SUITE_SCHEMA_VERSION = 2` |
| agent eval schema | `AGENT_EVAL_SCHEMA_VERSION = 1` |
| tool protocol schema | `TOOL_PROTOCOL_SCHEMA_VERSION = 1` |
| agent permission policy schema | `PERMISSION_POLICY_SCHEMA_VERSION = 1` |
| tool registry schema | `TOOL_REGISTRY_SCHEMA_VERSION = 1` |
| planner schema | `PLAN_SCHEMA_VERSION = 1` |
| plan executor schema | `EXECUTOR_SCHEMA_VERSION = 1` |
| session schema | `SESSION_SCHEMA_VERSION = 1` |
| local API schema | `LOCAL_API_SCHEMA_VERSION = 1` |
| event stream schema | `EVENT_STREAM_SCHEMA_VERSION = 1` |
| session memory schema | `SESSION_MEMORY_SCHEMA_VERSION = 1` |
| tool provider schema | `TOOL_PROVIDER_SCHEMA_VERSION = 1` |
| adversarial suite schema | `ADVERSARIAL_SUITE_SCHEMA_VERSION = 1` |
| lab registry schema | `LAB_REGISTRY_SCHEMA_VERSION = 1` |
| lab runner schema | `LAB_RUNNER_SCHEMA_VERSION = 1` |
| lab review schema | `LAB_REVIEW_SCHEMA_VERSION = 1` |
| lab proposal schema | `LAB_PROPOSAL_SCHEMA_VERSION = 1` |
| lab orchestrator schema | `LAB_ORCHESTRATOR_SCHEMA_VERSION = 1` |
| campaign schema | `CAMPAIGN_SCHEMA_VERSION = 1` |
| campaign scheduler schema | `CAMPAIGN_SCHEDULER_SCHEMA_VERSION = 1` |
| lab branch schema | `LAB_BRANCH_SCHEMA_VERSION = 1` |
| lab catalog schema | `LAB_CATALOG_SCHEMA_VERSION = 1` |
| modality schema | `MODALITY_SCHEMA_VERSION = 1` |
| multimodal dataset schema | `MM_DATASET_SCHEMA_VERSION = 1` |
| vision schema | `VISION_SCHEMA_VERSION = 1` |
| fusion schema | `FUSION_SCHEMA_VERSION = 1` |
| audio schema | `AUDIO_SCHEMA_VERSION = 1` |
| multimodal eval schema | `MM_EVAL_SCHEMA_VERSION = 1` |
| image preprocess schema | `IMAGE_PREPROCESS_SCHEMA_VERSION = 1` |
| audio preprocess schema | `AUDIO_PREPROCESS_SCHEMA_VERSION = 1` |
| multimodal collator schema | `MM_COLLATOR_SCHEMA_VERSION = 1` |
| multimodal align schema | `MM_ALIGN_SCHEMA_VERSION = 1` |
| video schema | `VIDEO_SCHEMA_VERSION = 1` |
| pareto schema | `PARETO_SCHEMA_VERSION = 1` |
| gpu schema | `GPU_SCHEMA_VERSION = 1` |
| search schema | `SEARCH_SCHEMA_VERSION = 1` |
| compat schema | `COMPAT_SCHEMA_VERSION = 1` |
| soak schema | `SOAK_SCHEMA_VERSION = 1` |
| provenance schema | `PROVENANCE_SCHEMA_VERSION = 1` |
| card schema | `CARD_SCHEMA_VERSION = 1` |
| rc schema | `RC_SCHEMA_VERSION = 1` |
| pool schema | `POOL_SCHEMA_VERSION = 1` |
| generate schema | `GENERATE_SCHEMA_VERSION = 1` |
| profile schema | `PROFILE_SCHEMA_VERSION = 1` |
| cli v1 schema | `CLI_V1_SCHEMA_VERSION = 1` |
| api policy schema | `API_POLICY_SCHEMA_VERSION = 1` |
| device schema | `DEVICE_SCHEMA_VERSION = 1` |
| collectives schema | `COLLECTIVES_SCHEMA_VERSION = 1` |
| data parallel schema | `DATA_PARALLEL_SCHEMA_VERSION = 1` |
| sharding schema | `SHARDING_SCHEMA_VERSION = 1` |
| dist checkpoint schema | `DIST_CHECKPOINT_SCHEMA_VERSION = 1` |
| recovery schema | `RECOVERY_SCHEMA_VERSION = 1` |
| dataset schema | `DATASET_SCHEMA_VERSION = 2` |
| experiment manifest | `MANIFEST_VERSION = 4` |
| release manifest | `RELEASE_MANIFEST_VERSION = 1` |
| packaging schema | `PACKAGING_SCHEMA_VERSION = 1` |
| baselines schema | `BASELINES_SCHEMA_VERSION = 1` |
| post-tag schema | `POST_TAG_SCHEMA_VERSION = 1` |

`auralis_run_config=1` migra explícitamente a schema 2 con `grad_clip_enabled=true`; schemas de run config distintos de 1/2 se rechazan. Un manifiesto v3 se rechaza. `auralis_architecture=1` migra a LayerNorm + learned-absolute + MHA; schema 2 conserva normalización y migra a learned-absolute + MHA; schema 3 conserva normalización/posición y migra a MHA (`n_kv_head=n_head`); schema 4 registra `n_kv_head` y migra a atención dense; schema 5 registra también `attention_window`. Otros schemas se rechazan (fail-closed). El contrato MoE router schema 1 es experimental e independiente del formato de checkpoint/modelo; dense permanece default. El evaluation registry schema 1 versiona suites/tareas/métricas/baselines y rechaza drift de definición sin bump explícito. La reasoning suite schema 1 fija generación determinista, splits de dificultad/longitud y scoring estructurado objetivo. La memory suite schema 1 fija el perfil de evaluación de memoria externa, latest-record-wins para historias de una clave y capacity policy reject-new/no-eviction. La code suite schema 1 fija fixtures Rust ejecutables, patch de una expresión, rustc --test, timeouts y taxonomía de compile/test. La capability suite schema 2 compone reasoning/code/memory/agent con reporte por capacidad y regresiones aisladas; el promedio descriptivo no es gate. El agent eval schema 1 fija trazas versionadas, replay mock-only, redacción de secretos, taxonomía objetiva tool/reasoning/permission y el baseline común `agent-common-baseline-1` que pinna los schemas de protocol/permissions/planner/executor/registry/session/API. El tool registry schema 1 fija discovery determinista por nombre/versión y herramientas reference locales; registrar una definición no concede autoridad y #45 sigue siendo el único gate de permisos para ejecución. El planner schema 1 fija planes inspectables y un runner mínimo. El plan executor schema 1 añade la máquina de estados, abort, rollback lógico y denegación de replay mutativo. El session schema 1 versiona el REPL local: reset/save/load/export, rechazo de schema incompatible y separación del checkpoint del modelo. El local API schema 1 expone las mismas sesiones por handle in-process y loopback 127.0.0.1. El event stream schema 1 fija envelope versionado, sequence IDs, buffer acotado con backpressure y cancelación que bloquea eventos mutativos. El session memory schema 1 fija un store opcional de sesión, evict-oldest y memory-off sin tocar pesos. El tool provider schema 1 fija list/describe/invoke/negotiate detrás de #45. El adversarial suite schema 1 fija fixtures fail-closed para tools/permisos/resultados malformados. El lab registry schema 1 fija hipótesis/experimentos/resultados/decisiones y exige baseline + criterio antes de Running. El lab runner schema 1 ejecuta solo fixtures allowlisted y trata timeout/artefacto corrupto como fallo cerrado. El lab review schema 1 aplica el criterio original y separa revisor de implementer. El lab proposal schema 1 exige hipótesis, baseline, presupuesto y falsación antes de crear un experimento. El lab orchestrator schema 1 coordina agentes con scopes exclusivos y handoffs explícitos. El campaign schema 1 ejecuta candidatos×suites×seeds con presupuesto global y resume sin repetir runs. El campaign scheduler schema 1 persiste la cola local y detiene el scheduling si el presupuesto se agota. El lab branch schema 1 abre PRs experimentales en draft desde un baseline registrado y nunca escribe `main`. El lab catalog schema 1 indexa evidencia previa y mantiene positivos, negativos e inconclusos separados. El modality schema 1 fija la frontera común texto/off sin tocar el baseline textual. El multimodal dataset schema 1 versiona manifests, fingerprints y splits deterministas. El vision schema 1 proyecta parches de imagen al contrato común sin un encoder externo. El fusion schema 1 concatena secuencias, conserva text-only y falla si falta una modalidad requerida. El audio schema 1 proyecta frames temporales con máscaras y sample rate explícito. El multimodal eval schema 1 reporta tracks unimodales y cross-modal por separado y no usa un agregado como gate. El image preprocess schema 1 versiona resize/normalize y rechaza inputs corruptos u oversized antes del encoder. El audio preprocess schema 1 versiona normalización PCM y rechaza rate/duración inválidos antes del encoder. El multimodal collator schema 1 rellena batches con máscaras deterministas y estima OOM antes de materializar. El multimodal align schema 1 mide retrieval bidireccional y colapso sin sustituir baselines unimodales. El video schema 1 muestrea frames con el encoder visual #62 y no añade una arquitectura de video pesada. El pareto schema 1 compara calidad/coste/memoria/latencia sin score único y marca cobertura incompleta como incomparable. El gpu schema 1 declara un runtime single-device que en CI está unavailable y cae a CPU; no es el default del producto. El search schema 1 enumera un grid determinista con presupuesto y registra descartes; no hace NAS abierto. El compat schema 1 congela checkpoint/manifest/session v1 y rechaza versiones desconocidas sin migración silenciosa. El soak schema 1 exige fingerprint de resume y RSS acotado, sin retries para ocultar flakes. El provenance schema 1 firma artefactos con commit/target/features y checksum; no afirma igualdad cross-OS. El card schema 1 fija la tabla RC a contratos versionados y no inventa ppl. El rc schema 1 es go/no-go con aprobación humana y no crea el tag v1.0.0. El pool schema 1 asigna trabajo a agentes fungibles con WIP 2 y no llama independiente a una self-review. El generate schema 1 fija greedy determinista y overflow fail-closed; no promociona sampling. El profile schema 1 declara Core/Experimental/OutOfScope y no promociona GPU a requisito de release. El cli v1 schema 1 fija exit codes 0/2/3/4 y marca numeric como experimental. El api policy schema 1 clasifica Public/Internal/Experimental, niega estabilidad por visibilidad y reserva el major a roturas Public. El device schema 1 versiona buffers propios y copias host↔device explícitas; no implementa kernels GPU. El collectives schema 1 reduce en orden de rank (bit a bit reproducible), detecta mismatches por número de secuencia, acota toda espera con timeout y envenena el communicator tras un fallo; solo hay transporte mock en memoria. El data parallel schema 1 reparte microbatches contiguos por rank, es bit a bit idéntico al single-device con un microbatch por rank, no aplica paso de optimizador si falla una reducción y comprueba réplicas idénticas tras cada paso. El sharding schema 1 reparte el estado de Adam en trozos contiguos con un owner por parámetro, es bit a bit idéntico al data parallel no-sharded y rechaza cargar un trozo con otro reparto. El dist checkpoint schema 1 publica un MANIFEST solo cuando todos los shards están escritos y verificados, trata un directorio sin MANIFEST como incompleto, verifica checksums antes de construir estado y solo cambia de world consolidando a AURLIS03. El recovery schema 1 descarta el intento entero si falla cualquier rank, vuelve al último checkpoint completo y verificado, aborta sin reintentar ante fallos deterministas y registra cada incidente con intento, rank, paso y causa. El dataset schema 2 da a cada corpus de texto un ID derivado de su contenido, registra procedencia, linaje, entradas, splits y preprocesado, exige forma canónica y falla ante cualquier diferencia de huella; el schema 1 implícito (huella en el manifest de experimento v4) solo se migra si el fichero conserva esa huella. El packaging schema 1 exige LICENSE AGPL-3.0-only, checksums y manifesto en el artefacto, y el smoke no corre sobre el checkout de desarrollo. El baselines schema 1 fija umbrales predeclarados, same-runner/same-config, pass/fail/inconclusive y no usa GPU como gate de release. El post-tag schema 1 exige que tag/source/binary/checksum/manifest converjan al mismo SHA, trata cualquier mismatch como incidente y prohíbe mutar artefactos ya etiquetados; no crea el tag.
Gate local: [rc-gate.md](rc-gate.md).
