# Red: transporte TCP (D1)

`src/net.rs`, con `--features net`. Implementa el `Transport` de los
collectives ([collectives.md](collectives.md)) sobre TCP, con los mismos
contratos que el simulado: la misma estrella alrededor del rank 0, los mismos
números de secuencia, tiempos de espera y fallos cerrados. Las operaciones dan
**los mismos bits** que con `MockTransport` (`tests/net.rs`, 4 nodos, todos los
collectives, un buffer de 300 000 valores en varios trozos cifrados).

## Seguridad (ADR 0003)

- **Claves de nodo.** Cada nodo tiene una clave estática X25519:
  `auralis net keygen FICHERO` la crea (no sobrescribe una existente) y da la
  pública; `auralis net pubkey FICHERO` la vuelve a mostrar. El fichero es
  secreto y se queda en su máquina.
- **Lista de autorizadas.** El coordinador recibe una clave pública por rank;
  cada nodo, la pública del coordinador. Revocar una máquina es quitar su
  clave. Una instancia alquilada recibe su clave al arrancar y se quita al
  liberarla.
- **Cifrado y autenticación.** Cada enlace es Noise
  `XX_25519_ChaChaPoly_BLAKE2s` (crate [`snow`](https://crates.io/crates/snow),
  sobre las primitivas de RustCrypto y dalek): autenticación mutua por las
  claves estáticas y cifrado autenticado de cada mensaje. Un byte alterado o un
  mensaje de otra clave no se descifra y corta el enlace; un nodo que hable
  en nombre de otro rank también.
- **Misma ejecución.** En el saludo van la versión del protocolo
  (`NET_SCHEMA_VERSION`), el tamaño del mundo, el rank y la huella de la
  ejecución (código, configuración, manifest). Si algo no coincide, el
  coordinador rechaza al nodo con el motivo y sigue esperando a los demás.
- El coordinador espera a todos los ranks hasta el tiempo de espera y, si
  falta alguno, dice cuáles.

## Formato

- Saludo: tres mensajes de Noise XX, cada uno con su longitud en 2 bytes; el
  segundo lleva el saludo del coordinador y el tercero el del nodo. Después,
  el coordinador manda `ok` o `no: motivo`, ya cifrado.
- Mensajes: el sobre (`encode_envelope`, little endian) se cifra en trozos de
  como mucho 65 519 bytes; el primero empieza por la longitud total en 8
  bytes. Como mucho 4 GiB por mensaje. El decodificador rechaza tipos
  desconocidos, longitudes que salen del sobre y bytes sobrantes.

## Entrenar en varias máquinas: `auralis dp-net`

Datos en paralelo ([data-parallel.md](data-parallel.md)) sobre este
transporte, con un microbatch por rank: el resultado es **bit a bit** el de una
sola máquina (`data_parallel_training_over_tcp_is_bitwise_identical_to_one_machine`,
3 nodos). Todas las máquinas usan el mismo corpus, la misma configuración y
los mismos argumentos; si no, la huella del saludo no coincide y el nodo se
rechaza.

```sh
# En cada máquina, una vez:
cargo build --release --features net
target/release/auralis net keygen nodo.key        # da su clave pública

# En el coordinador: autorizadas.txt con «RANK CLAVE_PÚBLICA» por línea (1..N-1)
target/release/auralis dp-net coordinator --listen 0.0.0.0:7070 --key nodo.key \
    --authorized autorizadas.txt --save dp.bin --check 100 3 4

# En cada nodo:
target/release/auralis dp-net join --connect IP_DEL_COORDINADOR:7070 --rank 1 \
    --key nodo.key --coordinator CLAVE_PÚBLICA_DEL_COORDINADOR 100 3 4
```

`--check` entrena también en el coordinador la referencia de una sola máquina
y compara (`dp_net_result | bitwise=true`). El puerto tiene que estar abierto
en el coordinador. Por internet el enlace va cifrado, pero conviene no dejar
el puerto abierto más de lo necesario.

Probado con tres procesos en una máquina (30 de diciembre de 2026):
`bitwise=true`.

## Qué falta para cerrar D1

- Probarlo en 2–4 máquinas reales (LAN) con el modelo de referencia y medir el
  ancho de banda.
- `dp-net` con datasets por manifest y en GPU: hoy entrena en CPU con
  `--corpus`.
