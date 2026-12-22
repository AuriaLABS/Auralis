# Sharding del estado del optimizador (#70)

`SHARDING_SCHEMA_VERSION = 1`

Reparto del estado de Adam entre ranks, al estilo ZeRO-1, sobre el data
parallel de #69 ([data-parallel.md](data-parallel.md)) y los collectives de
#103 ([collectives.md](collectives.md)). Código:
[`src/sharding.rs`](../src/sharding.rs).

## Ownership

`ShardLayout::new(total, world)` reparte los parámetros en `world` trozos
contiguos de `chunk = ceil(total / world)`. El último puede ser más corto o
vacío. Cada índice tiene **exactamente un owner** (`owner(i) = i / chunk`);
los tests lo comprueban para varios `total` y `world`, incluido `world` que
no divide a `total`.

Qué se reparte y qué no:

| | por rank |
|---|---|
| estado de Adam (`m`, `v`) | solo su trozo |
| parámetros | completos (necesarios para el forward) |
| gradiente local | completo (lo produce el backward) |

## Paso

1. Acuerdo de `global_step` y configuración (como #69).
2. Gradiente de los microbatches propios.
3. `reduce_scatter(Sum)`: cada rank recibe la suma, en orden de rank, de su
   trozo.
4. Norma global **encadenada**: cada rank continúa la suma `f64` de
   cuadrados del anterior, que viaja como `u64` exacto. Es el mismo pliegue
   que `global_l2_norm` sobre el vector completo.
5. Clipping y Adam sobre el trozo.
6. `all_gather` de los trozos de parámetros y comprobación de réplicas.

Si falla un collective antes de Adam **no hay paso de optimizador**.

## Contrato numérico

**Idéntico bit a bit al data parallel no-sharded** de #69, con y sin
clipping: parámetros, métricas del paso (pérdida, normas, escala de clip) y
estado de Adam reconstruido. Por tanto, con un microbatch por rank, también
al single-device. No hace falta tolerancia nueva:

- `reduce_scatter` suma cada elemento igual que `all_reduce`;
- Adam actualiza elemento a elemento, con el mismo `t` en todos los ranks;
- la norma se pliega en el mismo orden.

## Reconstrucción y checkpoints

- `gather_adam_state` reconstruye el `AdamState` completo; el test lo
  compara bit a bit con el del data parallel no-sharded.
- `ShardedAdamState` guarda `world`, `rank` y `total`. `into_adam` con otro
  reparto **falla explícitamente** (`Disagreement`).
- La única migración soportada entre `world`s es pasar por el estado
  completo: `gather_adam_state` y después `ShardedAdamState::from_full` con
  el nuevo reparto.

El checkpoint distribuido en disco está en [dist-checkpoint.md](dist-checkpoint.md) (#71).

## Memoria y comunicación

`auralis dp-smoke ... --shard` imprime por rank `optimizer_state_bytes`
frente a `unsharded_state_bytes = 8 × params`.

| Caso | world | estado Adam por rank | bytes por paso y rank |
|---|---:|---:|---:|
| 4×64, Quijote I–X, batch 8, sin shard | 2 | 1 768 536 | 1 769 088 |
| 4×64, Quijote I–X, batch 8, `--shard` | 2 | 884 272 (½) | 2 653 708 (1.5×) |
| tiny, batch 2, `--shard` | 4 | 57 160 (¼) | 287 108 (861 324 el coordinador) |

En las tres ejecuciones el resultado es idéntico bit a bit. La memoria del
optimizador baja como `1/world`; la comunicación sube porque, además del
gradiente, viajan los parámetros (`all_gather`) y la norma encadenada (`world`
broadcasts pequeños). El protocolo en estrella de #103 concentra el tráfico
en el rank 0: no es un ring.

## Límites

Does **not** shard parameters or gradients (ZeRO-2/3): solo el estado del
optimizador. No hay checkpoint distribuido (#71), recuperación de ranks
(#72), offload ni transporte real: los ranks son threads con el transporte
mock. Solo Adam; AdamW y otros optimizadores no tienen ruta sharded.
