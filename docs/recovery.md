# Recuperación ante fallo de rank (#72)

`RECOVERY_SCHEMA_VERSION = 1`

Qué hace Auralis cuando un rank falla durante un entrenamiento distribuido.
Se apoya en el sharding de #70 ([sharding.md](sharding.md)) y en el
checkpoint distribuido de #71 ([dist-checkpoint.md](dist-checkpoint.md)).
Código: [`src/recovery.rs`](../src/recovery.rs).

## Política

`train_with_recovery(root, plan, ...)` entrena por intentos:

1. Busca el último checkpoint **completo y verificado** bajo `root`
   (`step-NNNNNNNN`, de mayor a menor). Los incompletos o corruptos se saltan
   y quedan registrados en `skipped_checkpoints`.
2. Todos los ranks cargan ese checkpoint (o los pesos iniciales si no hay
   ninguno) y entrenan, guardando un checkpoint cada `checkpoint_every` pasos
   y al final.
3. Si **cualquier** rank falla, el intento entero se descarta: el estado en
   memoria de todos los ranks se tira. Cada fallo queda como `Incident`.
4. Si todos los fallos son recuperables, se vuelve al paso 1. Si alguno no
   lo es, se aborta (`Aborted`). Como mucho `max_attempts` intentos
   (`Exhausted`).

Nunca se continúa desde un estado sincronizado a medias: la única forma de
seguir es un checkpoint completo.

## Fallos soportados y no soportados

| Fallo | Se detecta como | Política |
|---|---|---|
| Rank muerto antes o durante un paso | `Killed` en ese rank; `Timeout`/`Remote`/`Disconnected` en los demás | rollback y reintento |
| Rank muerto mientras se guarda un checkpoint | igual; el directorio queda sin `MANIFEST` | se salta; rollback al anterior completo |
| Mensaje perdido, timeout, desconexión, fallo inyectado en un collective | `Collective` recuperable | rollback y reintento |
| Un rank no puede escribir su shard, error de E/S | `Checkpoint` recuperable | rollback y reintento |
| Checkpoint corrupto en disco | `verify` falla al buscar el último | se salta y se registra |
| Desacuerdo de paso o de configuración, réplicas divergentes, reparto inválido | `Training`, no recuperable | aborta |
| Valor no finito, mismatch o error de protocolo en un collective | `Collective`, no recuperable | aborta |
| Checkpoint que verifica pero no carga para este world | `Checkpoint`, no recuperable | aborta |

Los fallos no recuperables son deterministas: reintentar daría lo mismo.
No está soportado: reemplazar un rank en caliente, cambiar `world` durante la
recuperación (hay que consolidar, ver #71), ni continuar sin checkpoint.

## Invariantes

- **Nunca se publica un checkpoint parcial como válido.** Un rank que muere
  al guardar deja el directorio sin `MANIFEST`; el test que encadena varios
  fallos comprueba que todo directorio con `MANIFEST` verifica y que los
  demás no.
- **`global_step` no avanza si un paso no se completó en todos los ranks:**
  el intento fallido se descarta y se reanuda desde el `next_step` del
  checkpoint.
- **La recuperación parte de un estado completo verificable** (`verify`).
- **Cada fallo queda trazado** con intento, rank, paso, tipo y causa:
  `incident | attempt=1 rank=2 step=3 kind=killed recoverable=true cause=...`.

## Resultado

Con el mismo plan, un entrenamiento que se recupera de uno o varios fallos
termina **idéntico bit a bit** al que no falló (parámetros y estado de Adam):
cada paso es determinista dado parámetros, Adam y `next_step`, y eso es lo
que guarda el checkpoint. Los tests lo comprueban con un rank muerto antes de
un paso, uno muerto al guardar, un checkpoint corrupto y tres fallos
seguidos en intentos distintos.

## Límites

Does **not** implement elastic training or hot replacement of ranks. Los
ranks son threads con el transporte mock de #103 y la inyección de fallos es
en puntos controlados (antes de un paso, al guardar); no hay kill de procesos
reales ni detección de dispositivos. No está conectado a `train`. Se reintenta
sin espera entre intentos.
