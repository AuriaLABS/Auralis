# C2: vocabulario y embeddings compartidos

Experimento de diseño antes de fijar el modelo de C2: tamaño del vocabulario BPE
(4 000, 8 000 o 16 000 merges) × embeddings separados o compartidos
(`embeddings=tied`, [architecture-config.md](architecture-config.md)), sobre
`c1-es`.

## Por qué bits por carácter

La pérdida por token no compara vocabularios distintos: con más merges, cada
token cubre más texto y su pérdida sube aunque el modelo sea igual de bueno.
`validation |` y `test |` terminan con `bits_per_char`: la pérdida media por
token por los tokens por carácter del split, en bits. Gana el modelo que mejor
comprime el mismo texto.

## Protocolo

- **Modelo:** 6 capas × 384, 6 cabezas, contexto 256, ff 1 536, LayerNorm,
  posiciones aprendidas.
- **Presupuesto:** el mismo número de **caracteres** de entrenamiento por
  variante (`CHARS`, 200 M por defecto, unas 2,7 pasadas por los 74 M de
  train). Una ejecución corta de un paso ajusta el tokenizador y mide los
  caracteres por token, y de ahí salen los pasos:
  `CHARS / (batch × contexto × caracteres por token)`.
- **Optimización:** batch 16, LR máxima 1e-3, 500 pasos de calentamiento y
  coseno hasta el 10 %, clipping a 1, la misma semilla.
- **Datos:** cada número de merges tiene su manifest
  (`data/c1-es-mN.dataset`, generado por el script): los mismos archivos,
  transformaciones y split que `c1-es`, y la misma huella de contenido.
- **Evaluación:** 1 024 ventanas de validación en cada tramo y de test al final.

```
AURALIS_DEVICE=gpu scripts/ab_vocab.sh [SEED] [OUT_DIR] [VARIANTE...]
scripts/ab_vocab_report.sh [OUT_DIR]
```

Las variantes son `m4000-untied`, `m4000-tied`, `m8000-untied`, `m8000-tied`,
`m16000-untied` y `m16000-tied`; por defecto, las seis. Cada una entrena por
tramos que se reanudan de forma exacta, y una variante terminada se salta.

## Verificación de nuevas tandas (#106)

El informe sin opciones describe todas las ejecuciones terminadas, por
variante. Una semilla da una media y deja la desviación sin estimar (—).
La desviación muestral entre semillas se distingue del error estándar entre
ventanas (±), que solo aparece en evaluaciones acotadas. La velocidad se
calcula dividiendo los tokens procesados entre la suma de los segundos de
entrenamiento. Los caracteres/s se estiman con la relación del corpus.

Para comparar las recetas con la referencia, fija de antemano las mismas
semillas y variantes. Por ejemplo, si se usaron las semillas 1 y 2, ejecuta

```bash
SEEDS=1,2 scripts/ab_vocab_report.sh runs/ab-vocab \
  m4000-untied m8000-untied+zeroinit m8000-tied+scaled m8000-tied+emblr01
```

La comparación exige todas las ejecuciones indicadas, la misma huella del
corpus, partición, tasa base y cobertura de validación, y presupuestos de
caracteres compatibles con el redondeo a pasos. Usa los registros originales
de todos los tramos, `total_steps`, `progress` y `finished`. Si falta una
métrica obligatoria o los pasos no cuadran, el comando falla antes de imprimir
la tabla. Al reanudar, si el checkpoint y su manifiesto no coinciden con el
progreso, hay que revisar el último tramo antes de continuar.

La tabla ordena las medias por **validación**. Dos semillas sirven para
explorar. Para confirmar una mejora, repetir con al menos tres semillas
comunes y mantener el margen de 0,01 bits/carácter. El test de la primera
tanda ya intervino en la selección y se muestra como dato descriptivo.
Reservar texto nuevo para la confirmación independiente. El informe no
elige la configuración ni modifica los entrenamientos.

Pruebas locales con datos simulados mediante `bash scripts/test_ab_vocab.sh`.
En Linux, `cargo test --test ab_vocab` añade un entrenamiento corto con
reanudación utilizando el binario real.

## Decisión de la primera tanda

Primero una semilla por variante. Las dos mejores en test se repiten con tres
semillas. Se elige la variante más barata (menos parámetros y más caracteres
por segundo) que quede a menos de 0,01 bits/carácter de la mejor. Si los
embeddings compartidos no pierden, C2 los adopta.

## Resultados (RTX 3060, 2026-12-25 a 27)

Test en bits por carácter; tres semillas (659918, 1, 2) en las tres primeras
filas y una en las demás:

| variante | semillas | test medio | desviación entre semillas | parámetros |
|---|---:|---:|---:|---:|
| 4k, separados | 3 | **1,666** | **0,008** | 14,0 M |
| 4k, compartidos | 3 | 1,719 | 0,070 | 12,4 M |
| 8k, compartidos | 3 | 1,726 | 0,041 | 13,9 M |
| 16k, compartidos | 1 | 1,795 | — | 17,0 M |
| 8k, separados | 1 | 2,110 | — | 17,1 M |
| 16k, separados | 1 | 2,133 | — | 23,2 M |

- **4k separados** gana y es estable (de 1,657 a 1,672). Por la regla, es la
  elección si nada cambia.
- **Compartidos:** son inestables entre semillas. Con 4k, una semilla da
  1,658 y otra 1,795: va bien hasta el paso 2 000 y se descuelga entre el
  2 000 y el 4 000.
- **Separados con 8k y 16k:** se atascan desde el principio (pérdida plana
  entre los pasos 100 y 300) y aprenden despacio todo el entrenamiento.
- **No es un fallo de la GPU:** `auralis-gpu check-train` compara 6 pasos en
  CPU y GPU desde los mismos pesos, al tamaño real, y coinciden (pérdida
  ≤ 9·10⁻⁷ relativo, pesos ≤ 1·10⁻⁴).

Conclusión: la receta de entrenamiento de la capa de embeddings y salida
falla con vocabularios grandes o embeddings compartidos, que es justo lo que
necesita un C2 multilingüe.

## Segunda tanda: recetas para la capa de salida

Con 8k, donde se ve el fallo, y dos semillas cada una:

- `m8000-untied+zeroinit`: la salida separada empieza a cero
  (`train-fresh --output-init zero`).
- `m8000-tied+scaled`: la salida compartida escalada por `1/√n_embd`
  (`output_scale=inv_sqrt_d` en la arquitectura, esquema 6).
- `m8000-tied+emblr01`: el embedding a 0,1 × el learning rate
  (`--embedding-lr-scale 0.1`, experimental: no se guarda, el script lo pasa
  en cada tramo).

## Resultados de la segunda tanda (semilla 659918)

| Variante | Validación | Test (bits/carácter) |
|---|---:|---:|
| m4000-untied (media de 3 semillas, referencia) | 1,5815 | 1,666 ± 0,008 |
| m8000-tied (media de 3 semillas) | — | 1,726 |
| m8000-untied+zeroinit | 1,8167 | 1,899 |
| m8000-tied+scaled | 1,8659 | 1,946 |
| m8000-tied+emblr01 | 2,0422 | 2,118 |

La semilla 1 no se ejecutó: con diferencias de 0,2–0,4 bits por carácter
frente a una desviación entre semillas de 0,008 no cambiaría el orden.

## Decisión para C2

- **Embeddings separados, vocabulario de unos 4k** (4 000 merges). Ninguna
  receta para la capa de salida recupera los vocabularios de 8k; la mejor
  (salida a cero) queda 0,23 bits por carácter por detrás.
- Bajar la tasa de aprendizaje de los embeddings es lo peor: apenas aprenden.
- **Alcance:** medido con 14 M parámetros y 77 M caracteres. C2 tiene unos
  46 M parámetros y 20 veces más texto, así que un vocabulario mayor podría
  rendir mejor allí. Se volverá a medir con un tramo corto de 8k sobre
  `c2-es` antes de fijar el tokenizador de C3.
