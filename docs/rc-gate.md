# Gate local de release candidate

Herramienta: `auralis release-check` y `auralis release-manifest`.
Fuente de artefactos: `DEFAULT_RELEASE_ARTIFACTS` en `src/release.rs`.
Schema del manifiesto de release: `RELEASE_MANIFEST_VERSION = 1`.
Schema de compatibilidad: `COMPAT_SCHEMA_VERSION = 1`.

Esta herramienta **nunca crea tags** ni registra `human_approval`.
`automated_pass` solo mira archivos locales.
Does **not** cut `v1.0.0`.

## Artefactos que deben existir

- `Cargo.toml`
- `README.md`
- `VISION.md`
- `ROADMAP.md`
- `.github/workflows/genesis.yml`
- `.github/workflows/pruebas.yml`
- `docs/ci-pruebas.md`
- `LICENSE`
- `docs/api-policy.md`
- `docs/packaging.md`
- `docs/baselines.md`
- `docs/post-tag.md`

También presente: [`docs/model-card.md`](model-card.md) (contenido Genesis, no RC). El gate exige el fichero y las secciones; no inventa métricas RC.

## Gate `rc_tag`

- sin candidato → pending;
- `--tag FILE` aplica ese candidato; ausente sigue pending; nunca crea el tag;
- `v1.0.0` con tag SHA = source SHA → pass;
- mismatch o nombre distinto → fail-closed;
- `create_tag` está prohibido.

## Gate `live_ci`

- sin snapshot → pending; live GitHub check-run status is not queried locally;
- `--ci FILE` aplica ese snapshot; ausente sigue pending; no consulta GitHub;
- `job=benches` es fail-closed; `benches` no bloquea;
- snapshot con `required_pr_jobs` en `success` → pass;
- job requerido ausente o conclusion distinta de `success` → fail-closed;
- `benches` no bloquea.

## Gate `artifacts_checksums`

- sin manifiesto almacenado → pending; use auralis release-manifest to emit/verify checksums;
- texto `RELEASE_MANIFEST_VERSION = 1` que decodifica y `verify` → pass;
- `bench_run_ids` y `eval_run_ids` vacíos no inventan runs;
- un id de run no vacío es fail-closed; no inventa runs;
- `--features` registra solo nombres `a-z0-9_-` ordenados; no inventa features;
- `checkpoint_id` y `model_id` vacíos por defecto; no inventa checkpoint_id;
- una ruta relativa existente se verifica; `..` o ausente → fail-closed;
- `cargo_lock` es el checksum de `Cargo.lock` o `unrecorded`; no inventa versiones de dependencias;
- `rustc` es `unrecorded` salvo `RUSTC_VERSION`; no usa la versión del paquete;
- `limitations=docs/model-card.md` es una referencia, no una métrica RC;
- orden determinista: campos fijos y artefactos por path;
- `code_revision` es `unknown` o un SHA de 40 hex; no inventa el SHA;
- `verify` rechaza un placeholder de `code_revision` antes de cualquier tag;
- dos SHA de 40 hex distintos → fail-closed; `unknown` no inventa un match;
- el report copia `code_revision`, `rustc`, `target`, `features` y `cargo_lock`; `bench_run_ids` vacío no inventa runs; `eval_run_ids` vacío no inventa runs;
- decode inválido o checksum mismatch → fail-closed;
- el CLI no inventa el manifiesto;
- `--manifest FILE` aplica ese texto; ausente sigue pending;
- `check_release_full` aplica checksums y fixtures al report; el CLI sigue sin inventarlos.

## Gate `compatibility_fixtures`

- sin fixture → pending; migrate never rewrites;
- `--compat FILE` aplica ese fixture; ausente sigue pending; no inventa versiones;
- checkpoint/manifest/session v1 que `accept` → pass;
- version 0 o desconocida → fail-closed;
- `check_release_full` aplica el fixture; ausente sigue pending.

## Gate `c1_evidence`

v1.0 es la plataforma reproducible más el modelo C1 publicado (ROADMAP,
Release), así que el gate de capacidad de la v1 es la evidencia de C1.

- sin snapshot → pending; release-check does not invent scores;
- `--c1 FILE` aplica ese snapshot; ausente sigue pending; no entrena ni evalúa;
- línea `seed=N test=F bar=F checkpoint=<16 hex> [published=true|false]`, copiada de [c1-evidence.md](c1-evidence.md);
- al menos 3 semillas distintas (`C1_MIN_SEEDS`), un solo listón y todas con test ≤ listón → pass;
- exactamente un checkpoint publicado: el que identifica la release por su hash. Los pesos son privados y no se adjuntan ([LICENSING.md](../LICENSING.md));
- menos semillas, listones distintos, una semilla por encima o 0/varios publicados → fail-closed;
- `C1_RELEASE_SCHEMA_VERSION = 1`; la snapshot de la v1.0 está en `release/v1.0/c1` y un test comprueba que coincide con `docs/c1-evidence.md`.

Las suites reasoning/code/memory/agent (`release_suites`, `--suites` ya no
existe) pertenecen a C3 y no son gate de la v1. El módulo se conserva y sigue
sin inventar scores.

## Gate `benchmarks`

- sin snapshot → pending; release-check does not invent numbers;
- `--benches FILE` aplica ese snapshot; ausente sigue pending; no inventa números;
- `bench=gpu` es fail-closed; GPU is not a release gate;
- `BASELINES_SCHEMA_VERSION = 1`; matmul/forward comparable y sin regresión bloqueante → pass;
- bench requerido ausente, Inconclusive o regresión bloqueante → fail-closed;
- GPU is not a release gate.

## Gate `model_card`

- `docs/model-card.md` ausente o sin sección requerida → fail-closed;
- secciones presentes y `no inventa baselines` → pass;
- `CARD_SCHEMA_VERSION = 1`; does not invent RC metrics;
- contenido Genesis no es una tabla RC.

## Gate `declared_blockers`

- sin snapshot → pending; release-check does not query GitHub;
- `--blockers FILE` aplica ese snapshot; ausente sigue pending; no consulta GitHub;
- issue abierto marcado release gate → fail-closed;
- #68 is not a v1 release gate.

## Gates pendientes (no locales)

- `rc_tag` — pending si no hay candidato; nunca crea el tag
- `live_ci` — pending si no hay snapshot; no hay red
- `artifacts_checksums` — pending si no hay manifiesto almacenado
- `compatibility_fixtures` — pending si no hay fixture
- `c1_evidence` — pending si no hay snapshot; no inventa scores
- `benchmarks` — pending si no hay snapshot; no inventa números
- `declared_blockers` — pending si no hay snapshot; no consulta GitHub; #68 is not a v1 release gate
- `human_approval` — revisión humana (#84)

## Report

- `RELEASE_REPORT_SCHEMA_VERSION = 1`;
- JSON incluye `schema`, `automated_pass`, `human_approval` y `creates_tags: false`;
- `pass_count`, `fail_count` y `pending_count` salen de los gates; no aprueban ni crean el tag;
- `pending_ids` nombra los gates pending, incluido `human_approval`; no es una RC;
- la salida humana lista `pending | ids=`; no aprueba ni crea el tag;
- la salida humana copia `code_revision`, `rustc`, `target`, `features` y `cargo_lock`; `unknown` no inventa el SHA;
- la salida humana deja `bench_run_ids` y `eval_run_ids` vacíos; no inventa runs;
- el report copia `limitations` como ruta; no inventa el texto de la ficha;
- `checkpoint_id` y `model_id` vacíos no inventan pesos;
- si hay `--manifest`, el report copia esos ids del manifiesto; no inventa pesos;
- `provenance_source` es `manifest`, `capture` o `unrecorded`; no inventa el origen;
- `--snapshot-dir DIR` lee `manifest`, `blockers`, `c1`, `benches`, `ci`, `compat` y `tag` si existen; un fichero ausente sigue pending;
- el checklist nombra los ítems de issue 121; `human approval` sigue pending; no cierra la issue;
- `--approve` es fail-closed en `release-check` y `release-manifest`; approval forbidden;
- `--create-tag` es fail-closed en ambos; tag creation forbidden;
- la herramienta no aprueba ni crea el tag.

Cómo lanzarlo: [verify.md](verify.md).
