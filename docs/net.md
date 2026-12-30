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

## Qué falta para cerrar D1

- Entrenamiento con datos en paralelo entre máquinas sobre este transporte,
  con el checkpoint byte a byte igual que en una sola máquina en modo exacto
  (hoy `dp-smoke` lo comprueba con el transporte simulado).
- Medir el ancho de banda en LAN y por internet.
