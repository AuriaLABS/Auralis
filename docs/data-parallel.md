# Data parallel determinista (#69)

`DATA_PARALLEL_SCHEMA_VERSION = 1`

Entrenamiento data parallel sobre los collectives de #103
([collectives.md](collectives.md)). Código:
[`src/data_parallel.rs`](../src/data_parallel.rs). Prueba de humo:
`auralis dp-smoke`.

## Partición

- El batch efectivo es `batch_size × gradient_accumulation_steps`, igual que
  en single-device. `world` no cambia qué ejemplos se usan.
- Cada rank se queda con un bloque contiguo de `accum / world` microbatches
  del paso, con los mismos streams que `train_step`. `accum` debe ser
  múltiplo de `world`; si no, error `Partition` antes de calcular nada.

## Paso

1. Todos los ranks acuerdan `global_step` y la configuración
   (semilla, batch, accum, clip, nº de parámetros, world). Si no coinciden:
   `Disagreement`, sin actualizar nada.
2. Cada rank suma los gradientes de sus microbatches.
3. `all_reduce(Sum)` de gradientes y pérdida, en orden de rank.
4. Cada rank aplica el mismo clipping y el mismo paso de Adam sobre el mismo
   gradiente.
5. Los ranks comparan un fingerprint de sus parámetros. Si difieren:
   `ReplicaDivergence`.

Si falla una reducción **no hay paso de optimizador**: modelo y optimizador
quedan como estaban, y el communicator queda envenenado.

## Contrato numérico

- **Un microbatch por rank (`accum == world`): idéntico bit a bit** a
  `train_step` en single-device, en pérdida, gradientes y parámetros. La suma
  en orden de rank empezando en `0.0` es la misma que la acumulación serie.
- **Varios microbatches por rank:** cambia la asociación de los `f32`.
  Tolerancia declarada sobre los parámetros tras el entrenamiento:
  **1e-4 relativo + 1e-6 absoluto**. Entre ejecuciones y entre ranks el
  resultado sigue siendo idéntico bit a bit, llegue antes quien llegue.
- Las réplicas son idénticas bit a bit tras cada paso; se comprueba siempre.

## `auralis dp-smoke`

```bash
auralis dp-smoke [steps] [world] [batch] [accum] [--corpus FILE] [--model-config FILE] [--shard]
```

Por defecto `20 2 4 world`. Entrena los mismos pasos en single-device y en
`world` ranks simulados (threads con el transporte mock) desde los mismos
pesos, y compara. Imprime por rank el tiempo de cómputo, el de comunicación
y los bytes por paso, y al final `bitwise`, `within_tolerance`,
`replicas_identical`, speedup y `scaling_efficiency = speedup / world`. Sale
con error si las réplicas divergen, si se sale de la tolerancia, o si con
`accum == world` no es bit a bit.

El tiempo de comunicación incluye la espera a ranks más lentos (stragglers):
con más ranks que núcleos crece por eso, no por ancho de banda.

## Medida

`dp-smoke`, Intel Xeon 2.30 GHz, 2 núcleos, transporte mock en memoria.

| Caso | world | accum | bit a bit | speedup | eficiencia | comm share |
|---|---:|---:|---|---:|---:|---:|
| 4×64, Quijote I–X, batch 8, 20 pasos | 2 | 2 | sí | 1.85× | 0.92 | ≈ 8 % |
| 4×64, Quijote I–X, batch 8, 20 pasos | 2 | 4 | no (máx. rel. 5e-3 en un parámetro ≈ 0) | 1.65× | 0.83 | 2–13 % |
| tiny, `data/corpus.txt`, batch 4, 30 pasos | 2 | 2 | sí | 1.28× | 0.64 | 10–21 % |
| tiny, `data/corpus.txt`, batch 4, 30 pasos | 4 | 4 | sí | 1.40× | 0.35 | ≈ 45 % |

Con 4 ranks en 2 núcleos la comunicación es casi la mitad del tiempo: son
ranks esperando núcleo, no red. No son medidas de GPU ni de red.

## Límites

Does **not** implement multi-GPU or multi-process training: los ranks son
threads de un proceso y el transporte es el mock de #103. No está conectado a
`train`/`train-fresh`: no guarda checkpoints data parallel (#71), no reparte
parámetros ni estado del optimizador (#70) y no se recupera de un rank caído
(#72). Scaling efficiency para 4 devices reales queda pendiente de hardware.
