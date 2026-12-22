# Collectives y transporte mockeable (#103)

`COLLECTIVES_SCHEMA_VERSION = 1`

Capa de comunicación de Scale para #69 (data parallel) y #70 (sharding).
Código: [`src/collectives.rs`](../src/collectives.rs). Se prueba sin hardware
distribuido: el transporte mock corre cada rank como un thread del mismo
proceso.

## Operaciones

| Operación | Entrada | Resultado |
|---|---|---|
| `broadcast(buf, root)` | `buf` de `root` | `buf` de `root` en todos los ranks |
| `reduce(buf, op, root)` | `buf` de cada rank | reducción en `buf` de `root`; el resto conserva el suyo |
| `all_reduce(buf, op)` | `buf` de cada rank | reducción en todos los ranks |
| `all_gather(input)` | `input` de cada rank | concatenación en orden de rank |
| `reduce_scatter(input, op)` | `input` de cada rank, longitud múltiplo de world | trozo `rank` de la reducción |
| `barrier()` | — | vuelve cuando todos han entrado |

`ReduceOp`: `Sum`, `Max`, `Min`. Solo `f32`. Todos los ranks deben llamar a
la misma operación con la misma longitud, root y `ReduceOp`.

## Protocolo

Estrella a través del rank 0 (coordinador). Cada operación lleva un número de
secuencia que todos los ranks avanzan una vez por llamada.

1. Cada rank envía `Contribute { header, data }` al coordinador. El header es
   `(op, root, reduce, len)`. En `broadcast` solo `root` envía datos; en
   `barrier` nadie.
2. El coordinador compara cada header con el suyo. Una diferencia es
   `Mismatch` con el rank culpable.
3. El coordinador reduce y envía a cada rank su `Result`, o un `Error` a todos.

Coste: 2 × (world − 1) mensajes por operación, todos a través del rank 0. Es
un protocolo de referencia para corrección, no un ring all-reduce.

## Contrato numérico

- La reducción va **en orden de rank** 0..world: `Sum` empieza en `0.0` y suma
  rank 0, 1, …; `Max`/`Min` empiezan en el valor del rank 0. El resultado no
  depende del orden de llegada ni del scheduling: es **reproducible bit a
  bit**, y todos los ranks reciben los mismos bits.
- Si cada rank aporta el gradiente de un solo ejemplo, el all-reduce
  reproduce exactamente la suma serie de `backward_batch_into`: data parallel
  con un ejemplo por rank es **idéntico bit a bit** al single-device.
- Con varios ejemplos por rank las sumas parciales cambian la asociación de
  los `f32`. Tolerancia declarada contra single-device: **1e-5 relativo,
  1e-9 absoluto** por parámetro, y reproducible bit a bit entre ejecuciones.
  Ver `tests/collectives_data_parallel.rs`.
- Un valor no finito en una reducción es `NonFinite` con el rank que lo
  aportó: falla cerrado, no se propaga un NaN.

## Errores

- Validación: world fuera de 1..=64, rank o root fuera de world, timeout cero,
  longitud de `reduce_scatter` no múltiplo de world.
- `Mismatch`, `NonFinite`, `Timeout { waiting_for }`, `Remote { origin }`,
  `Disconnected`, `Protocol`, `Injected`.
- Cualquier fallo se propaga a todos los ranks alcanzables: el coordinador
  envía `Error` con el rank de origen, y los demás devuelven `Remote`.
- Después de un fallo el communicator queda envenenado: todas las llamadas
  siguientes devuelven `Poisoned`. Hay que reconstruirlo. Así no hay un paso
  de optimizador parcial sobre un gradiente que algún rank no recibió.

## Timeouts

No hay esperas sin límite. El coordinador espera hasta el timeout del
communicator y, si falta alguien, devuelve `Timeout` con los ranks que
faltan. Los participantes esperan hasta el doble para recibir ese veredicto:
el coordinador, y no una carrera entre plazos, decide a quién se culpa.

## Instrumentación

`CommStats` por rank: operaciones, fallidas, mensajes y bytes enviados y
recibidos (cabecera fija de `HEADER_BYTES = 40` + 4 bytes por `f32`), tiempo
bloqueado esperando mensajes, tiempo total dentro de collectives y bytes por
segundo. El tiempo de comunicación se reporta aparte, no se esconde dentro de
un tok/s agregado.

## Inyección de fallos

`MockTransport` acepta `Fault`s por rank y número de secuencia:

- `Drop`: se pierden los mensajes de ese rank → `Timeout` en el coordinador;
- `Delay`: el rank tarda en enviar → mismo resultado, otro orden de llegada;
- `Fail`: el rank falla localmente y aborta → `Injected` en él, `Remote` en
  los demás.

Los tests cubren orden de llegada, secuencias largas mezcladas con jitter,
mismatch de longitud/operación/root, NaN, mensajes perdidos, un rank que
nunca llega y un coordinador que nunca responde, siempre sin deadlock.

## Límites

Does **not** implement a network, process or GPU transport. Solo hay un
transporte en memoria; `Transport` es el trait que implementará uno real.
Tampoco implementa data parallel en el CLI (#69), sharding (#70), elasticidad
ni recuperación de un rank caído (#72): un fallo envenena el communicator.
