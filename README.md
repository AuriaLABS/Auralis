# Auralis

**Auralis es un proyecto de inteligencia artificial construido desde sus fundamentos, desarrollado de forma iterativa con ayuda de IA y orientado a alcanzar capacidades de frontera mediante arquitectura propia, eficiencia y experimentación verificable.**

> Auralis no pretende ser un wrapper de otro modelo. Auralis pretende ser el modelo.

## Estado actual — Genesis

Auralis está en una fase experimental temprana. El núcleo actual está escrito en Rust e incluye un transformer decoder-only, tokenización, backpropagation explícito, Adam, checkpoints y herramientas de entrenamiento/evaluación.

La ambición a largo plazo es muy alta: evolucionar desde un modelo mínimo que aprende desde cero hacia un sistema general, multimodal, eficiente, capaz de usar herramientas, mantener memoria, investigar y participar en la mejora de su propio código y arquitectura bajo un proceso controlado y medible.

Ser “la IA más potente” no se considera una promesa ni un eslogan verificable hoy. Se considera una **dirección de investigación**: acercarse progresivamente al estado del arte y superarlo allí donde los resultados medidos lo demuestren.

## Principios del proyecto

1. **Desde los fundamentos.** El núcleo del modelo debe ser nuestro: entrenamiento, inferencia, optimización y arquitectura.
2. **Rust como base.** Seguridad, rendimiento, control de memoria y capacidad de evolucionar hacia CPU/GPU/distribuido.
3. **IA desarrollando IA.** La IA puede diseñar, programar, revisar y proponer experimentos para Auralis.
4. **Nada se acepta por intuición.** Una mejora debe demostrar valor mediante tests, benchmarks o evaluaciones reproducibles.
5. **Eficiencia antes que tamaño.** No perseguir parámetros por sí mismos; maximizar capacidad por unidad de cómputo, memoria, energía y datos.
6. **Arquitectura evolutiva.** El transformer actual es el punto de partida, no una restricción permanente.
7. **Mejora controlada.** Las modificaciones propuestas por IA pasan por código, tests, benchmarks, revisión y una decisión explícita antes de integrarse.
8. **Capacidad real antes que marketing.** Cada versión debe ejecutar algo nuevo y medible.

## Objetivo inmediato — Auralis 0.1.0 Genesis

La primera versión base se considera completa cuando Auralis pueda realizar de forma reproducible este ciclo completo:

```text
texto
  ↓
tokenizador Auralis
  ↓
modelo Auralis
  ↓
forward
  ↓
loss
  ↓
backprop
  ↓
Adam
  ↓
actualización de pesos
  ↓
checkpoint
  ↓
carga del checkpoint
  ↓
inferencia
  ↓
generación de texto
```

Además, `cargo test` deberá validar los componentes críticos y el entrenamiento deberá poder reanudarse desde checkpoint sin perder el estado del optimizador.

## Ejecución actual

```bash
cargo test
cargo run --release -- check
cargo run --release -- train 80 auralis.bin
cargo run --release -- eval auralis.bin
cargo run --release -- chat auralis.bin
```

`train` reanuda checkpoint AURLIS03 (pesos + Adam).
`train-fresh` parte de cero.

Cómo probar cada pieza: [docs/verify.md](docs/verify.md).
Verbos CLI: [docs/cli.md](docs/cli.md).

## Dirección a largo plazo

Auralis evolucionará por capas:

**Core → Engine → Brain → Agent → Scientist → Multimodal → Scale → Research → Controlled Self-Improvement → Frontier**

El objetivo no es copiar indefinidamente arquitecturas existentes. Primero construiremos una base correcta y medible; después Auralis deberá convertirse en una plataforma donde sea posible investigar arquitecturas, memoria, razonamiento, entrenamiento y sistemas de agentes propios.

## Documentación

- [VISION.md](VISION.md) — misión, identidad y principios de largo plazo.
- [ROADMAP.md](ROADMAP.md) — hitos técnicos y evolución del proyecto.
- [docs/verify.md](docs/verify.md) — comandos de prueba sin red.
- [docs/cli.md](docs/cli.md) — verbos y flags.
- [docs/versions.md](docs/versions.md) — crate y schemas vigentes.
- [docs/ci-pruebas.md](docs/ci-pruebas.md) — matriz CI.
- [docs/sec-unsafe.md](docs/sec-unsafe.md) — unsafe y límites.
- [docs/bench-registry.md](docs/bench-registry.md) — catálogo de benches.
- [docs/brain-ab.md](docs/brain-ab.md) — harness A/B reproducible para experimentos Brain.
- [docs/alibi-experiment.md](docs/alibi-experiment.md) — contrato, A/B y benchmark por contexto del experimento ALiBi.
- [docs/external-memory.md](docs/external-memory.md) — contrato versionado y backend reference de memoria externa experimental.
- [docs/memory-model-integration.md](docs/memory-model-integration.md) — integración opt-in retrieval/fusion de memoria en el modelo.
- [docs/recurrent-reasoning.md](docs/recurrent-reasoning.md) — experimento de cómputo recurrente con pesos compartidos y presupuesto normalizado.
- [docs/kv-cache.md](docs/kv-cache.md) — KV cache autoregresiva por sesión, equivalencia y benchmark de decode.
- [docs/gqa-mqa.md](docs/gqa-mqa.md) — variantes experimentales MHA/GQA/MQA con K/V compactos, A/B y costes de cache.
- [docs/local-attention.md](docs/local-attention.md) — atención causal local/window experimental, A/B, scaling y memoria de probabilidades.
- [docs/eval-registry.md](docs/eval-registry.md) — registro versionado de suites, tareas, métricas y baselines canónicos.
- [docs/reasoning-suite.md](docs/reasoning-suite.md) — suite sintética determinista de razonamiento con scoring objetivo y splits de generalización.
- [docs/memory-suite.md](docs/memory-suite.md) — suite objetiva de memoria externa: retrieval, temporalidad, conflicto, stale data, capacidad y memory-off.
- [docs/code-suite.md](docs/code-suite.md) — suite ejecutable de código Rust con patch estructurado, compilación, tests y taxonomía objetiva de fallos.
- [docs/capability-suite.md](docs/capability-suite.md) — batería modular #75 de razonamiento/código/memoria/agente con regresiones aisladas.
- [docs/agent-eval.md](docs/agent-eval.md) — trazas agenticas versionadas, replay mock-only, redacción y evaluación objetiva #47.
- [docs/tool-protocol.md](docs/tool-protocol.md) — protocolo tipado/versionado de tools, validación previa y runtime mock #44.
- [docs/agent-permissions.md](docs/agent-permissions.md) — autorización deny-by-default, budgets y auditoría de tool calls #45.
- [docs/tool-registry.md](docs/tool-registry.md) — registry versionado, discovery y tools reference locales/deterministas #49.
- [docs/agent-planner.md](docs/agent-planner.md) — planner explícito versionado, budgets y replanificación controlada #46.
- [docs/session.md](docs/session.md) — sesiones versionadas, reset/save/load/export y REPL sin acoplar pesos #48.
- [docs/local-api.md](docs/local-api.md) — API local in-process/loopback que comparte SessionRepl #50.
- [docs/event-stream.md](docs/event-stream.md) — stream de eventos versionado con backpressure y cancelación #97.
- [docs/session-memory.md](docs/session-memory.md) — memoria de sesión opcional, evict-oldest y memory-off #98.
- [docs/tool-provider.md](docs/tool-provider.md) — frontera de proveedores de tools y contract tests #113.
- [docs/adversarial.md](docs/adversarial.md) — suite adversarial fail-closed de tools y permisos #144.
- [docs/lab-registry.md](docs/lab-registry.md) — registro versionado de hipótesis, experimentos y resultados negativos #52.
- [docs/lab-runner.md](docs/lab-runner.md) — runner controlado de experimentos con fixtures allowlisted #53.
- [docs/lab-review.md](docs/lab-review.md) — revisor independiente de resultados y gates de aceptación #54.
- [docs/lab-proposal.md](docs/lab-proposal.md) — propuestas estructuradas con hipótesis y criterios predeclarados #55.
- [docs/lab-orchestrator.md](docs/lab-orchestrator.md) — orquestador multi-IA con scopes exclusivos y handoffs #56.
- [docs/campaign.md](docs/campaign.md) — campaign runner de candidatos/suites/seeds con presupuesto y resume #76.
- [docs/campaign-scheduler.md](docs/campaign-scheduler.md) — scheduler local persistente de campañas #115.
- [docs/lab-branch.md](docs/lab-branch.md) — ramas y PRs experimentales en draft bajo política #57.
- [docs/lab-catalog.md](docs/lab-catalog.md) — catálogo consultable de evidencia experimental #58.
- [docs/modality.md](docs/modality.md) — contrato común de representaciones por modalidad #60.
- [docs/mm-dataset.md](docs/mm-dataset.md) — pipeline de datasets multimodales versionados #61.
- [docs/vision.md](docs/vision.md) — encoder visual reference y tokenización de imagen #62.
- [docs/fusion.md](docs/fusion.md) — fusión multimodal experimental y máscaras cross-modal #64.
- [docs/audio.md](docs/audio.md) — encoder de audio reference y representación temporal #63.
- [docs/mm-eval.md](docs/mm-eval.md) — suite de evaluación unimodal y cross-modal #65.
- [docs/image-preprocess.md](docs/image-preprocess.md) — preprocesado de imagen robusto y determinista #101.
- [docs/audio-preprocess.md](docs/audio-preprocess.md) — preprocesado de audio robusto y determinista #116.
- [docs/mm-collator.md](docs/mm-collator.md) — collator multimodal con padding/masks deterministas #102.
- [docs/mm-align.md](docs/mm-align.md) — alineamiento cross-modal y retrieval bidireccional #117.
- [docs/video.md](docs/video.md) — boundary de video sobre secuencias de frames #143.
- [docs/device.md](docs/device.md) — frontera de device storage y copias host↔device #67.
- [docs/pareto.md](docs/pareto.md) — comparación multiobjetivo y frente de Pareto #77.
- [docs/gpu.md](docs/gpu.md) — contrato GPU single-device y fallback CPU #68.
- [docs/collectives.md](docs/collectives.md) — collectives y transporte mockeable para data parallel #103.
- [docs/data-parallel.md](docs/data-parallel.md) — data parallel determinista sobre collectives y `dp-smoke` #69.
- [docs/sharding.md](docs/sharding.md) — sharding del estado de Adam, exacto frente a data parallel #70.
- [docs/dist-checkpoint.md](docs/dist-checkpoint.md) — checkpoint distribuido con manifest, commit en dos fases y reanudación exacta #71.
- [docs/recovery.md](docs/recovery.md) — recuperación ante fallo de rank con rollback al último checkpoint completo #72.
- [docs/dataset.md](docs/dataset.md) — dataset manifest v2: ID estable, linaje, splits y huellas verificadas #123.
- [docs/search.md](docs/search.md) — búsqueda arquitectónica bajo presupuesto #78.
- [docs/compat.md](docs/compat.md) — freeze v1 de formatos y compatibilidad fail-closed #80.
- [docs/soak.md](docs/soak.md) — soak de release, resume y cota de RSS #82.
- [docs/provenance.md](docs/provenance.md) — checksum y provenance de artefactos de release #81.
- [docs/rc-metrics.md](docs/rc-metrics.md) — tabla RC anclada a contratos versionados #83.
- [docs/rc.md](docs/rc.md) — checklist go/no-go de RC; no crea el tag #84.
- [docs/pool.md](docs/pool.md) — pool dinámico de agentes y WIP 2 #85.
- [docs/generate.md](docs/generate.md) — contrato greedy de inferencia v1 #300.
- [docs/profile.md](docs/profile.md) — perfil soportado v1 Core/Experimental #299.
- [docs/cli-v1.md](docs/cli-v1.md) — contrato CLI v1 y exit codes #301.
- [docs/api-policy.md](docs/api-policy.md) — política de API pública, semver y compatibilidad #302.
- [docs/packaging.md](docs/packaging.md) — packaging, LICENSE y smoke de instalación #303.
- [docs/baselines.md](docs/baselines.md) — baselines y gates de rendimiento de release #304.
- [docs/post-tag.md](docs/post-tag.md) — verificación post-tag, SHA converge e inmutabilidad #305.
- [docs/moe-router.md](docs/moe-router.md) — routing MoE determinista, capacidad, fallback, dispatch/gather y métricas de balance.
- [docs/optimizer-boundary.md](docs/optimizer-boundary.md) — boundary de optimizer y estado Adam versionado.
- [docs/optimizer-variants.md](docs/optimizer-variants.md) — AdamW/Lion experimentales bajo el mismo contrato.
- [docs/gradient-clipping.md](docs/gradient-clipping.md) — clipping global-norm ON/OFF, métricas y migración RunConfig.
- [docs/ENGINE_ARCHITECTURE.md](docs/ENGINE_ARCHITECTURE.md) — arquitectura, invariantes y evidencia actual de Engine 0.3.

## Licencia

Desde el 28 de diciembre de 2026, el código es **AGPL-3.0-only**, con licencia comercial aparte para quien no quiera cumplir la AGPL. Las versiones anteriores siguen bajo MIT. Los pesos de los modelos no se publican. Todo el detalle está en [LICENSING.md](LICENSING.md).
