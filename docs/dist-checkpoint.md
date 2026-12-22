# Checkpoint distribuido (#71)

`DIST_CHECKPOINT_SCHEMA_VERSION = 1`

Checkpoint de un entrenamiento con el estado de Adam repartido
([sharding.md](sharding.md)). Código:
[`src/dist_checkpoint.rs`](../src/dist_checkpoint.rs).

## Formato

Un directorio por checkpoint:

| Fichero | Contenido | Lo escribe |
|---|---|---|
| `model.bin` | AURLIS02: config + tokenizer + parámetros (formato de siempre) | rank 0 |
| `shard-R-of-W.txt` | cabecera (`world`, `rank`, `total`, rango, `next_step`) + estado de Adam canónico del trozo | rank R |
| `MANIFEST` | world, reparto, `next_step`, checksum de cada fichero, fingerprint de parámetros, tokenizer, arquitectura, dataset, commit y configuración | rank 0, el último |

Checksums: FNV-1a de 64 bits, el mismo `fingerprint_bytes` del resto del
repo. Detectan corrupción accidental; no protegen contra manipulación.

## Commit protocol

1. Todos los ranks acuerdan `next_step`.
2. Cada rank escribe su shard (fichero temporal, `fsync`, `rename`); el
   rank 0, también `model.bin`.
3. Todos comunican si lo lograron. Si alguno falló, **todos** devuelven
   `RankFailed` y no se escribe el manifest.
4. El rank 0 relee cada fichero, lo verifica contra el manifest que va a
   publicar y escribe `MANIFEST` (temporal + `fsync` + `rename`).
5. Todos comunican el resultado; solo entonces devuelven el manifest.

**Un directorio sin `MANIFEST` es un checkpoint incompleto y nunca es
reanudable.** Guardar en un directorio que ya tiene `MANIFEST` falla
(`AlreadyComplete`): no se sobrescribe un checkpoint completo. Se asume un
sistema de ficheros compartido por todos los ranks.

## Carga

`verify(dir)` comprueba, **antes de construir ningún estado**:

- que existe `MANIFEST`, con schema conocido y `state=complete`;
- que el reparto del manifest cubre todos los parámetros sin huecos ni
  solapes, un shard por rank;
- el checksum de `model.bin` y de cada shard;
- que la cabecera de cada shard coincide con el manifest (rank, rango,
  `next_step`) y que todos los shards tienen el mismo `global_step` y la
  misma configuración de Adam;
- que los parámetros y el tokenizer de `model.bin` coinciden con el manifest.

`load_rank(dir, world, rank)` devuelve modelo, tokenizer, Adam del trozo y
`next_step`. Con otro `world` falla con `WorldMismatch`.

## Reanudación

Reanudar desde un checkpoint distribuido es **idéntico bit a bit** a no
haberse parado: el test entrena 4 pasos seguidos y 2 + guardar + cargar + 2,
y compara parámetros y estado de Adam. La selección de datos depende solo de
`next_step`, que viaja en el manifest.

## Migración

- `consolidate(dir)` junta los shards en un Adam completo; `auralis dist-ckpt
  consolidate DIR OUT` lo guarda como AURLIS03, el checkpoint no distribuido
  de siempre.
- De AURLIS03 a shards: `ShardedAdamState::from_full` con el reparto nuevo.

Es la única forma de cambiar de `world`.

## CLI

```bash
auralis dp-smoke 20 2 4 2 --shard --save DIR
auralis dist-ckpt inspect DIR
auralis dist-ckpt consolidate DIR OUT
```

`inspect` verifica el checkpoint entero e imprime manifest y shards;
`consolidate` no sobrescribe `OUT` si ya existe.

## Límites

Does **not** store checkpoints remotely or resume after a world-size change
without consolidating. El estado se guarda en texto (8 hex por `f32`): es
simple y auditable, no compacto. No conecta `train` ni gestiona varios
checkpoints (rotación, último válido); la recuperación de un rank caído está en
[recovery.md](recovery.md) (#72). Solo el transporte mock.
