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

## Corpus C1 (`c1-es`)

El corpus del frente de datos de C1 ([ROADMAP](../ROADMAP.md)): **173 libros en
español de Project Gutenberg, 77,2 M caracteres (79 MB)**, con el manifest
[`data/c1-es.dataset`](../data/c1-es.dataset) (`c1-es@2d9fea16d2cfd6ad`).

- **Procedencia fijada:** [`data/c1-sources.tsv`](../data/c1-sources.tsv) da, para
  cada libro, el repositorio de GITenberg, el commit, el fichero, el autor, su año
  de muerte y el sha256 del texto extraído.
- **Regla de selección:** metadatos `language: es` y autor muerto en 1945 o antes,
  así que la obra es de dominio público en España y la UE (vida + 80 años), no
  solo en EE. UU. Se excluyen traducciones, colecciones anónimas y ediciones con
  aparato en inglés (Pío Baroja y Jacinto Benavente quedan fuera por fecha). El
  script vuelve a comprobar la fecha de corte.
- **Reconstrucción:** `scripts/fetch_c1_corpus.sh` descarga cada libro en su
  commit, lo pasa a UTF-8, se queda con el cuerpo entre las marcas de Gutenberg,
  deja un párrafo por línea y comprueba el sha256. Los textos van a `data/c1/`,
  que no se versiona; el workflow `data_c1_corpus.yml` repite todo y verifica el
  manifest.
- **Splits:** contiguos en orden de número de Gutenberg, 96 % / 2 % / 2 %
  (validación y test ≈ 1,5 M caracteres cada uno, de los últimos libros del orden).
- **Tokenizer:** BPE con 1 024 merges ajustado sobre train.

Autores con más texto: Pérez Galdós (13,1 MB), Blasco Ibáñez (12,2), Palacio
Valdés (11,3), Pereda (7,7), Valera (6,4), Pardo Bazán (6,1), Cervantes (4,1).

**BPE a esta escala.** `BpeTokenizer::fit` y `encode` (`src/bpe.rs`) llevan los
tokens en una lista enlazada con cadenas internadas y cuentan los pares de forma
incremental, así que cada merge cuesta las apariciones que fusiona y no una pasada
por el texto. Dan exactamente los mismos merges, vocabulario y tokens que la
definición directa (recontar y reescribir la secuencia en cada merge), que se
conserva como referencia en los tests, y el checkpoint de entrenamiento con
`data/quijote-i-x.dataset` es idéntico byte a byte. Con el corpus completo
(77 M caracteres, 1 024 merges): ajuste 19 s, codificación 15 s, 1,8 GB de pico,
2,85 caracteres por token y vocabulario de 1 299.

**Entrenar con él.** Con `--eval-windows N` (#401) la evaluación del holdout usa
N ventanas repartidas por el split. De punta a punta sobre el corpus completo
(modelo de referencia, build `x86-64-v3`, 2 threads, 20 pasos,
`--eval-windows 256`): 80 s y 2,1 GB de pico; 27,0 M tokens; trigrama
interpolado en test 3,880 nats/token (validación 3,822).

## Corpus C2 (`c2-es`)

Español para C2 ([ROADMAP](../ROADMAP.md)), de dos conjuntos publicados para
entrenar modelos, con su procedencia documentada:

| Fuente | Repositorio (Hugging Face) | Licencia | Objetivo |
|---|---|---|---|
| Wikipedia en español | `wikimedia/wikipedia`, `20231101.es` | CC BY-SA 4.0 y GFDL | 800 M caracteres, de los 13 parquet |
| FineWeb-2 español | `HuggingFaceFW/fineweb-2`, `data/spa_Latn/train` | ODC-By 1.0, más los términos de Common Crawl | 2 200 M caracteres, de los 4 primeros parquet |

`scripts/fetch_c2_corpus.py` (Python 3.10+ y `pyarrow`) lo reconstruye:

1. Fija la revisión de cada repositorio y el sha256 de cada parquet en
   `data/c2-sources.tsv`, con cuántos documentos se leyeron de cada uno. Con la
   tabla presente, las siguientes ejecuciones leen exactamente lo mismo
   (`--refresh` toma la revisión actual).
2. Reparte el objetivo de cada fuente a partes iguales entre sus primeros
   ficheros (`--files-wiki`, `--files-web`): Wikipedia va ordenada por id y
   leer solo el primero sesga hacia los artículos más antiguos.
   Descarga con reanudación y comprueba el sha256. Borra cada parquet tras
   leerlo, salvo con `--keep-parquet`.
3. Normaliza (NFC, saltos de línea, NUL y BOM), quita las secciones finales de
   referencias de Wikipedia y deja un párrafo por línea, con los documentos
   separados por una línea vacía.
4. Filtra: longitud mínima (500 caracteres en Wikipedia, 300 en la web), al
   menos un 60 % de letras, menos de un 30 % de líneas repetidas, y
   `language_score` ≥ 0,9 en FineWeb-2, que ya viene filtrado y deduplicado.
5. Deduplica por texto normalizado entre las dos fuentes; Wikipedia va primero.
6. Reparte los documentos en 64 shards por su huella, así las dos fuentes
   quedan mezcladas en todos los splits. Los sha256 de los shards van a
   `data/c2-shards.tsv`; si una reconstrucción no coincide, falla.
7. Escribe `data/c2-es.dataset` con `auralis dataset build`: splits 98 / 1 / 1
   y BPE de 4 000 merges ([decisión de vocabulario](c2-vocab-experiment.md))
   ajustado sobre los primeros 100 M caracteres de train
   (`--bpe-fit-chars`, `fit_on=train_prefix:100000000`).

Los textos (`data/c2/`) no se versionan; las tablas y el manifest sí.

Fuentes revisadas para ampliarlo y para las demás lenguas: [c2-sources.md](c2-sources.md).

**Construcción (2026-12-28):** `c2-es@58c1ff68f18ebab1`, 3 000 M caracteres
(3,06 GB) en 64 shards: 304 442 artículos de Wikipedia de sus 13 parquet y
530 921 documentos de los 4 primeros de FineWeb-2. Una primera construcción
de 1 500 M, solo con el primer parquet de cada fuente, se sustituyó por esta
el mismo día.

**Atribución.** CC BY-SA y ODC-By obligan a citar las fuentes; el model card
de C2 las lista con estas tablas.

**Memoria.** Con `--dataset` el texto nunca está entero en memoria (#124):
`dataset build`, `dataset verify` y `train` leen las entradas fichero a fichero
(huellas, caracteres y splits en una pasada; `StreamedDataset`). El BPE se
ajusta solo sobre el prefijo de train, y la codificación va en tramos de 32 MB
cortados donde no cambia el resultado (`StreamEncoder`), con los mismos tokens
que de una vez. Los tokens de los tres splits se guardan en 2 bytes (`u16`,
vocabularios de hasta 65 536), no en 8. La caché `<checkpoint>.tokens` tiene
el mismo formato y la misma clave que antes: las de runs anteriores se
reutilizan. Medido con 300 M caracteres sintéticos y 50 merges (186 M
tokens): pico de 857 MB al entrenar frente a 3 066 MB antes, y de 40 MB al
construir el manifest frente a 674 MB, con el manifest, los tokens, el
checkpoint y los logs idénticos byte a byte. Para `c2-es` (unos 800 M tokens)
los tokens ocupan unos 1,6 GB.

## Corpus C2 multilingüe (`c2-multi`)

El listón de C2 pide al menos 2 000 M de tokens, con el español por encima de la
mitad ([ROADMAP](../ROADMAP.md)). `scripts/fetch_c2m_corpus.py` construye
`c2-multi` con las mismas reglas que `c2-es` (revisiones y sha256 fijados,
filtros, deduplicación exacta, shards por huella) y en ficheros aparte, así no
toca `c2-es` ni un entrenamiento que lo esté usando: `data/c2m/`,
`data/c2m-sources.tsv`, `data/c2m-shards.tsv` y `data/c2-multi.dataset`. Los
parquet en español comparten la caché `data/c2-parquet/`.

| Lengua | Wikipedia (`20231101.xx`) | Web | Caracteres |
|---|---|---|---|
| Español | 800 M | FineWeb-2 `spa_Latn`, 3 100 M | 3 900 M (50,6 %) |
| Inglés | 300 M | FineWeb `sample/10BT`, 1 200 M | 1 500 M |
| Portugués | 150 M | FineWeb-2 `por_Latn`, 450 M | 600 M |
| Francés | 150 M | FineWeb-2 `fra_Latn`, 450 M | 600 M |
| Italiano | 120 M | FineWeb-2 `ita_Latn`, 330 M | 450 M |
| Catalán | 150 M | FineWeb-2 `cat_Latn`, 250 M | 400 M |
| Gallego | 100 M | FineWeb-2 `glg_Latn`, 150 M | 250 M |
| **Total** | | | **7 700 M**, del orden de 2 000 M de tokens |

Licencias: CC BY-SA 4.0 y GFDL (Wikipedia) y ODC-By 1.0 (FineWeb y FineWeb-2),
más los términos de uso de Common Crawl. Las secciones finales de referencias
de Wikipedia se quitan con los títulos de cada lengua. Todas las Wikipedias van
antes que la web al deduplicar. 128 shards. Si una fuente se agota antes de su
objetivo (puede pasar con el gallego), el script lo avisa y sigue.

```sh
python3 scripts/fetch_c2m_corpus.py --dry-run      # fuentes y objetivos
python3 scripts/fetch_c2m_corpus.py --scale 0.01   # prueba de unos 77 M caracteres
python3 scripts/fetch_c2m_corpus.py                # construcción completa
```

`--only gl,ca` limita las lenguas; cambiar `--scale` o `--only` es otra
configuración y pide `--refresh`. Se descargan del orden de 50–80 GB de parquet, que se
borran tras leerlos. Quedan unos 7,7 GB de shards.

El código no entra todavía: hace falta una fuente que declare la licencia de
cada fichero ([c2-sources.md](c2-sources.md)). Common Crawl procesado con
Auralis-Crawl puede sumarse después como otra fuente.

### Con el rastreo propio (`c2-multi-crawl`)

`scripts/build_c2m_crawl.py` añade a `c2-multi`, sin tocarlo, las páginas del
rastreo propio de [Auralis-Crawl](https://github.com/AuriaLABS/Auralis-Crawl)
que no estén ya en él:

1. Entran solo los sitios terminados con páginas (`HOST.fin` con `ok N`,
   N > 0): los que siguen en marcha aún escriben sus WARC.
2. `auralis-crawl batch` aplica el pipeline (contenido principal, noai y TDM,
   calidad, idioma con el modelo propio, datos personales).
3. `auralis-crawl textsig` firma los shards de `c2-multi` y `dedup --against`
   quita del rastreo lo que se les parece (MinHash, 16 × 8) y sus duplicados
   internos. `c2-multi` tiene prioridad.
4. La misma limpieza que la web de `c2-multi` y 128 shards por huella en
   `data/c2m-crawl/`. El rastreo tiene mucho inglés: para que el español
   siga por encima de la mitad del total (listón de C2), se queda solo la
   parte del inglés del rastreo que cabe con el español en `--es-min` (51 %
   por defecto), elegida por huella del documento y no por orden de sitios.
5. El manifest `data/c2-multi-crawl.dataset` alterna `c2m/i` y `c2m-crawl/i`:
   el principio (ajuste del BPE) y el final (validación y test) mezclan las
   dos partes en proporción. Por eso su validación no es la de `c2-multi` y
   las cifras de una y otra no se comparan directamente.

`data/c2m-crawl-sources.tsv` guarda la lista de WARC con su tamaño y sha256,
el commit de Auralis-Crawl y el sha256 del modelo de idioma; los shards van
en `data/c2m-crawl-shards.tsv`. Las ejecuciones siguientes usan los mismos
WARC aunque el rastreo haya avanzado; `--refresh` toma los sitios terminados
de ese momento. El texto no se versiona ni se redistribuye, y los WARC solo
están en la máquina que rastreó.

```sh
python3 scripts/build_c2m_crawl.py --rastreo D:/crawl/rastreo \
    --crawl-bin ../crawl-repo/target/release/auralis-crawl --langid D:/crawl/idioma.alid
```

Primera construcción (29 de diciembre de 2026, 1 920 WARC, sin recorte):
2 268 M de caracteres tras quitar lo que ya estaba en `c2-multi` (inglés
1 064 M, español 786 M, catalán 125 M, francés 98 M, gallego 81 M, italiano
62 M, portugués 52 M). Con todo el inglés, el español quedaba en el 47 %;
con `--es-min 0.51` entra un 27 % del inglés del rastreo, unos 284 M.

**Memoria.** Con la lectura fichero a fichero y los tokens de 2 bytes (#124),
`c2-multi` cabe en 16 GB: unos 2 000 M tokens son unos 4 GB, más los tramos que
se codifican y el modelo. Antes habría necesitado del orden de 30 GB.

## Migración desde v1

`dataset::migrate_v1` construye un v2 a partir del fichero y de la
`dataset_fingerprint` de un manifest de experimento v4. Si el fichero ya no
tiene esa huella, falla: no se migra un dataset distinto del que se usó.
La transformación `migrated-from-v1` deja constancia de la huella original.

## Límites

Con `--dataset` el texto se lee fichero a fichero y los tokens van en 2 bytes
(ver **Memoria** en `c2-es`); con `--corpus`, el texto se carga entero.
Does **not** shard the corpus across ranks: el iterador por ranks con
reanudación exacta sigue pendiente (#124). Solo texto; los
datasets multimodales tienen su propio manifest
([mm-dataset.md](mm-dataset.md)). El linaje es declarativo: registra qué se
hizo, no lo vuelve a ejecutar.

## Tokenizador de C3: BPE sobre bytes

`dataset build --tokenizer bytebpe` escribe `preprocess=bytebpe merges=N
fit_on=…`: el entrenamiento ajusta entonces un BPE sobre bytes
([`src/byte_bpe.rs`](../src/byte_bpe.rs)) en vez del BPE sobre caracteres de
C1 y C2. Sin la opción, el manifest y su id no cambian.

- Base de 256 bytes: cualquier texto se codifica, en cualquier lengua, sin
  `<|unk|>`. El id `b < 256` es el byte `b`; el `256 + i`, la fusión `i`.
- El texto se parte en piezas (saltos de línea; espacios, con el último unido
  a lo que sigue; letras; un dígito; otros símbolos) y las fusiones no las
  cruzan. Así se entrena sobre la tabla de piezas distintas: 32 000 fusiones
  sobre 200 M de caracteres en unos 10 s con dos núcleos.
- Entrenamiento determinista (empates por bytes menores), igual con
  cualquier número de hilos; codificación en paralelo con los mismos ids.
- El checkpoint guarda las fusiones (tipo de tokenizador 2), y el chat del
  navegador (`web/dist/auralis-worker.js`) parte y fusiona igual que Rust
  (`test_browser_matches_native_byte_bpe`).

Para medir un tokenizador sin entrenar: `auralis bytebpe fit OUT --merges N
[--fit-chars N] FICHERO...`, `auralis bytebpe stats TOK FICHERO...`
(caracteres por token por fichero) y `auralis bytebpe encode TOK TEXTO`.

