# DiLoCo: entrenar entre máquinas con poca red

`src/diloco.rs` y `auralis diloco` (con `--features net`; `--features net,gpu`
para entrenar en la GPU). Es la palanca 2 del plan de C3: varias GPUs
alquiladas que no comparten una red rápida.

## Qué hace

Con `dp-net` las máquinas intercambian el gradiente en **cada** paso. Eso da
los mismos bits que una sola máquina, pero un modelo de 220 M mueve unos
880 MB por paso, y a través de internet la red pasa a mandar.

DiLoCo (Douillard et al., 2023) cambia eso por rondas:

1. Cada rank da `--inner` pasos (H, 500 por defecto) con su propio Adam y sus
   propias ventanas del corpus (`rank_seed`: el rank 0 usa la semilla del
   run, los demás una derivada).
2. Al final de la ronda los ranks promedian cuánto se han movido
   (`Δ = global − local`, con un `all_reduce`).
3. Un paso externo de SGD con momento de Nesterov (`--outer-lr` 0,7,
   `--outer-momentum` 0,9) sobre `Δ` da los parámetros globales nuevos, que
   son idénticos en todos los ranks. Cada rank sigue desde ellos, y los
   momentos de su Adam se quedan locales.

La red solo trabaja una vez cada H pasos: con H = 500 son unas 500 veces
menos bytes que con `dp-net`.

## Garantías

- Antes de empezar, los ranks comprueban que parten de los mismos parámetros.
  La tokenización y la inicialización son deterministas y vienen de los
  mismos datos y la misma semilla.
- En cada ronda se comprueba que todos los ranks están en la misma ronda y
  con la misma configuración externa. Al final se comprueba la huella de los
  parámetros globales: si una réplica diverge, se para con error.
- El saludo de la red lleva la huella del run: código, arquitectura, mundo,
  pasos, lote, semilla, lr, configuración de DiLoCo, huella del dataset y
  vocabulario. Un nodo con otros datos u otra configuración es rechazado.
- La seguridad es la de [net.md](net.md): Noise XX y una lista de claves
  autorizadas.

DiLoCo **no** da los bits de una sola máquina (con un rank, lr 1 y momento 0
sí: es el caso de prueba). Es otro optimizador: hay que juzgarlo
por la pérdida de validación del checkpoint final con `auralis eval`,
`eval-es` y el informe de C2.

## Uso

En cada máquina, una vez: `auralis net keygen nodo.key`. El coordinador
apunta `RANK CLAVE_PÚBLICA` de cada otra máquina en `autorizadas.txt`.

```
# rank 0 (coordinador)
auralis diloco coordinator --listen 0.0.0.0:7070 --key nodo.key \
  --authorized autorizadas.txt --world 4 --steps 40000 --inner 500 \
  --dataset data/c2-es-32k.dataset --model-config c3s.model \
  --batch 2 --device gpu --save c3s-diloco.bin

# ranks 1..3
auralis diloco join --connect IP_COORDINADOR:7070 --rank 1 --key nodo.key \
  --coordinator CLAVE_PÚBLICA_DEL_COORDINADOR --world 4 --steps 40000 \
  --inner 500 --dataset data/c2-es-32k.dataset --model-config c3s.model \
  --batch 2 --device gpu
```

`--steps` cuenta los pasos internos **de cada rank**, así que con 4 ranks se
ven unos 4 × steps × batch × block tokens. La última ronda puede ser más
corta. Cada ronda escribe una línea con la pérdida media del rank, la norma
de `Δ`, tok/s, tiempo y megabytes de red y la huella de los parámetros, que
tiene que ser igual en todos los ranks. El rank 0 guarda el checkpoint al
final con `--save`.

`scripts/diloco_smoke.sh` lanza dos nodos en localhost y comprueba que las
réplicas acaban iguales, que la pérdida baja y que el checkpoint se lee. La
CI de red lo corre en cada cambio.

## Qué falta

- **Reanudar.** Si cae una máquina, la ronda en curso falla en todos los
  ranks (fallo cerrado) y hay que empezar de nuevo. Lo siguiente es guardar
  el estado externo (global, momento, rondas) y el Adam de cada rank en cada
  ronda.
- **Calendario de lr interno.** El lr interno es constante. El artículo usa
  calentamiento y coseno.
- **Validación por ronda.** De momento se evalúa el checkpoint final.
- **Comprimir `Δ`.** Con H = 500 no hace falta para 220 M; para C4 se puede
  enviar en f16 o int8.
