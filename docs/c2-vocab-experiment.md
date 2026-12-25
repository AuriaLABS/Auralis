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

## Decisión

Primero una semilla por variante. Las dos mejores en test se repiten con tres
semillas. Se elige la variante más barata (menos parámetros y más caracteres
por segundo) que quede a menos de 0,01 bits/carácter de la mejor. Si los
embeddings compartidos no pierden, C2 los adopta.
