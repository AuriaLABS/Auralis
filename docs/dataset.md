# Dataset manifest v2 (#123)

`DATASET_SCHEMA_VERSION = 2`

Identidad explícita y auditable de un corpus de texto. Código:
[`src/dataset.rs`](../src/dataset.rs).

El "v1" es lo que había antes de este schema: un fichero de texto cuya huella
`fingerprint_bytes` queda como `dataset_fingerprint` en el manifest de
experimento v4. El v2 conserva esa huella como `content_fingerprint` y añade
todo lo necesario para reconstruir exactamente qué datos usó un run.

## Formato

Texto `clave=valor`, una línea por campo, en orden fijo
(ejemplo real: [`data/quijote-i-x.dataset`](../data/quijote-i-x.dataset)):

| Campo | Contenido |
|---|---|
| `id` | `nombre@huella-de-contenido`: el mismo texto da siempre el mismo ID |
| `name`, `source`, `license` | nombre `a-z0-9_-`; procedencia y licencia en una línea |
| `transform=N nombre detalle` | linaje en orden; declarativo, el manifest no lo ejecuta |
| `entry=ruta bytes huella` | ficheros relativos al manifest, confinados (`sec_path::confine`) |
| `concat=bytes` | el texto es la concatenación de las entradas en ese orden |
| `split=contiguous_chars …` | ratios de train y validation como bits de `f32` |
| `split_fingerprints` | huella de cada split |
| `preprocess=bpe merges=N fit_on=train` | tokenizer que ajusta el entrenamiento, solo sobre train |
| `content_chars`, `content_fingerprint` | tamaño y huella del texto completo |
| `metadata_fingerprint` | huella del propio manifest, salvo esta línea |

`decode` exige forma canónica: rechaza campos desconocidos, duplicados o
ausentes, transformaciones fuera de orden y cualquier edición que no
recalcule `metadata_fingerprint`.

Huellas: FNV-1a de 64 bits, como el resto del repo. Detectan cambios
accidentales, no manipulación.

## Verificación

Al cargar (`dataset::open`, `auralis dataset verify`, `train --dataset`) se
comprueba, antes de devolver texto:

1. manifest canónico y `metadata_fingerprint`;
2. cada entrada: existe, mismo tamaño, misma huella;
3. huella y longitud del texto completo;
4. huella de cada split.

**Cualquier diferencia falla explícitamente** con el campo y las dos huellas.

## Uso

```bash
auralis dataset build quijote-i-x data/quijote-i-x.dataset \
  --source "..." --license "public domain" \
  --transform "unwrap-paragraphs:one paragraph per line" \
  quijote-i-x.txt
auralis dataset verify data/quijote-i-x.dataset
auralis train-fresh 2000 out.bin 659918 16 1 --dataset data/quijote-i-x.dataset
```

Las rutas de `build` son relativas al directorio del manifest de salida.
`build` no sobrescribe un manifest existente. `--split TRAIN,VAL` y
`--bpe-merges N` fijan splits y preprocesado (por defecto, los del
`RunConfig`).

Con `--dataset`, `train` usa los splits y los merges del manifest, que así
quedan registrados en el manifest de experimento, imprime una línea
`dataset | id=…` y vuelve a comprobar las huellas de los splits.
`--dataset` y `--corpus` son excluyentes. Con el manifest del Quijote I–X el
checkpoint es idéntico byte a byte al de `--corpus data/quijote-i-x.txt`.

## Migración desde v1

`dataset::migrate_v1` construye un v2 a partir del fichero y de la
`dataset_fingerprint` de un manifest de experimento v4. Si el fichero ya no
tiene esa huella, falla: no se migra un dataset distinto del que se usó.
La transformación `migrated-from-v1` deja constancia de la huella original.

## Límites

Does **not** shard or stream the corpus: el texto se carga entero en memoria
(el iterador por ranks con reanudación exacta es #124). Solo texto; los
datasets multimodales tienen su propio manifest
([mm-dataset.md](mm-dataset.md)). El linaje es declarativo: registra qué se
hizo, no lo vuelve a ejecutar.
