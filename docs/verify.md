# Cómo probar Auralis

Nada de esta página vale si `cargo test --lib docs_check` falla.
Los comandos de abajo no usan red.

## Gates de merge (deben estar verdes)

| Qué | Comando |
| --- | --- |
| unidad | `cargo test --lib` |
| integración | `cargo test --test genesis --test properties --test engine_equivalence --test engine_state_equivalence` |
| parsers | `cargo test --test fuzz_parsers` |
| gradcheck CLI | `cargo run --release -- check` |
| BPE | `cargo run --release -- bpe` |
| eval profile | `cargo run --release --bin auralis_eval_profile -- 4` |

`benches` no bloquea PRs. Ver `docs/ci-pruebas.md` y `ci_matrix::JOBS`.

Verbos y flags: [cli.md](cli.md).
Versiones: [versions.md](versions.md).
RC local: [rc-gate.md](rc-gate.md).
Model card: [model-card.md](model-card.md).
Evidencia Genesis con corpus real: [genesis-evidence.md](genesis-evidence.md).
Tabla RC: [rc-metrics.md](rc-metrics.md).
Go/no-go: [rc.md](rc.md).
Pool: [pool.md](pool.md).
Generate: [generate.md](generate.md).
Perfil: [profile.md](profile.md).
CLI v1: [cli-v1.md](cli-v1.md).
API policy: [api-policy.md](api-policy.md).
Packaging: [packaging.md](packaging.md).
Baselines: [baselines.md](baselines.md).
Post-tag: [post-tag.md](post-tag.md).
Log limpio: [clean-env.md](clean-env.md).

## Ciclo Genesis (README)

```bash
cargo test
cargo run --release -- check
cargo run --release -- config examples/tiny.cfg
cargo run --release -- train-fresh 2 /tmp/auralis-verify.bin 659918 2 1
cargo run --release -- inspect /tmp/auralis-verify.bin
cargo run --release -- bench list --json
cargo run --release -- sec-audit src
cargo run --release -- release-check --json
```

`train-fresh` corto deja checkpoint + manifiesto. No sustituye al soak de Foundation.
`release-check` no crea tags.
`release-check --approve` y `release-manifest --approve` salen con `approval forbidden`.
`release-check --create-tag` y `release-manifest --create-tag` salen con `tag creation forbidden`.
No corta `v1.0.0`.

## Snippet compilable (API pública)

Este bloque vive en `docs/verify.md` y se ejecuta en `docs_check`.
Si cambia la API, el test falla.

```rust
assert!(!auralis::ci_matrix::required_pr_jobs().is_empty());
assert_eq!(auralis::sec::EXPECTED_UNSAFE_BLOCKS, 0);
assert!(!auralis::bench::list_json().is_empty());
```

## Contratos que ya tienen test de docs

| Doc | Qué se comprueba |
| --- | --- |
| `docs/ci-pruebas.md` | cada id de `ci_matrix::JOBS` |
| `docs/bench-registry.md` | verbos `bench list/describe` y flags |
| `docs/sec-unsafe.md` | límites y `EXPECTED_UNSAFE_BLOCKS == 0` |
| `docs/cli.md` | verbos presentes en `fn usage()` |
| `docs/versions.md` | crate 0.1.0, schema 1, manifiesto 4 |
| `docs/rc-gate.md` | `DEFAULT_RELEASE_ARTIFACTS` |
| `docs/model-card.md` | secciones obligatorias |
| `docs/rc-metrics.md` | tabla RC anclada a schemas |
| `docs/rc.md` | go/no-go RC; no crea tag |
| `docs/pool.md` | pool de agentes; WIP 2 |
| `docs/generate.md` | greedy determinista; overflow fail-closed |
| `docs/profile.md` | perfil soportado Core/Experimental |
| `docs/cli-v1.md` | exit codes 0/2/3/4 |
| `docs/api-policy.md` | Public/Internal/Experimental; visibilidad ≠ estabilidad |
| `docs/packaging.md` | LICENSE AGPL-3.0-only; smoke no usa el checkout |
| `docs/baselines.md` | umbrales predeclarados; same-runner; GPU no es gate |
| `docs/post-tag.md` | SHA converge; mismatch es incidente; no muta el tag |
| `docs/clean-env.md` | comandos del job `cli smoke` |
| `examples/tiny.cfg` | `RunConfig::load` + schema 1 |
| `README.md` | comandos del ciclo documentado |
| esta página | gates, snippet Rust y comandos |

## Fuera de este slice

Links externos, hardware GPU, tag `v1.0.0`.
