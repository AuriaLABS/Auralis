# Fuentes candidatas para el corpus de C2

`c2-es` ya existe, con Wikipedia y FineWeb-2 en español
([dataset.md](dataset.md#corpus-c2-c2-es)). Esta página reúne las fuentes
revisadas para ampliarlo y para cubrir las demás lenguas de C2 (inglés,
portugués, catalán, francés, italiano y código), con su licencia y si entran
o no según la política de datos del [ROADMAP](../ROADMAP.md#c2--escribe-párrafos-en-español-y-otras-lenguas).

Es una lista de candidatas, no un manifest: cada fuente que entre pasa a
`data/c2-sources.tsv` con su revisión y sus sha256 fijados, como las actuales.
Las cifras son las que publica cada fuente (revisadas en diciembre de 2026) y
se vuelven a comprobar al fijar la revisión.

## Español: ampliación

| Fuente | Español | Licencia | Notas |
|---|---|---|---|
| FinePDFs (`HuggingFaceFW/finepdfs`, `spa_Latn`) | 25,6 M documentos, 217 000 M tokens, 250 GB | ODC-By 1.0, más los términos de Common Crawl | Texto largo de PDF (manuales, artículos, documentos oficiales), que escasea en la web normal |
| HPLT 3.0 (`spa_Latn`) | 725,6 M documentos, 659 000 M tokens, 1,2 TB | CC0 para el empaquetado; HPLT no es dueño de los textos | Parte del Internet Archive, que Common Crawl no tiene. Descarga por `https://data.hplt-project.org/three/sorted/spa_Latn.map` (por confirmar) |
| Common Corpus (`PleIAs/common_corpus`) | más de 10 000 M tokens (no publica la cifra exacta) | Dominio público o licencias libres, filtrable por licencia | La parte con derechos más claros: libros, prensa antigua, textos públicos y científicos |
| API de datos abiertos del BOE | legislación consolidada y sumarios | Condiciones de reutilización del BOE, **por leer** | API REST oficial, en XML, HTML y PDF |

## Demás lenguas de C2

| Lengua | Fuente propuesta | Licencia | Estado |
|---|---|---|---|
| Portugués, catalán, francés, italiano | FineWeb-2 (`por_Latn`, `cat_Latn`, `fra_Latn`, `ita_Latn`) | ODC-By 1.0, más los términos de Common Crawl | Mismo repositorio y mismos filtros que el español; tamaños por medir |
| Inglés | FineWeb (`HuggingFaceFW/fineweb`) | ODC-By 1.0, más los términos de Common Crawl | Por verificar al fijar la revisión |
| Las cinco | Wikipedia (`wikimedia/wikipedia`) | CC BY-SA 4.0 y GFDL | Igual que el español |
| Catalán, además | HPLT 3.0 y el corpus CATalog de ALIA (BSC) | por revisar | CATalog: 17 450 M palabras |
| Código | sin decidir | — | Las licencias van por fichero: hace falta una fuente que las declare una a una |

## Descartadas

| Fuente | Motivo |
|---|---|
| CulturaX | Sale de mC4 y OSCAR (Common Crawl), que ya cubre FineWeb-2; acceso con condiciones |
| MADLAD-400 | Licencia ambigua: los metadatos dicen ODC-By y el texto, CC BY 4.0 |
| Nemotron-ClimbMix | CC BY-NC 4.0, no comercial, y solo inglés |
| Nemotron-CC v2 y v2.1 | Solo inglés (v2.1 traduce al inglés lo demás), casi todo sintético, licencia propia con acceso restringido, y los modelos entrenados pueden quedar sujetos a las licencias de Qwen y DeepSeek |
| Nemotron-SFT-Multilingual y Post-Training v2 (español) | Instrucciones traducidas o generadas por Qwen y DeepSeek: es destilación de modelos de terceros, contra la decisión de entrenar desde cero. Además no son de preentrenamiento |

## Deduplicación entre fuentes

FineWeb-2, FinePDFs y, en parte, HPLT salen de Common Crawl. Al mezclarlos no
basta la deduplicación de cada uno: hace falta una entre fuentes, con un
orden de prioridad fijo. `fetch_c2_corpus.py` ya deduplica por texto exacto
entre Wikipedia y FineWeb-2; la deduplicación aproximada (MinHash) está en
[Auralis-Crawl](https://github.com/AuriaLABS/Auralis-Crawl).

## Audio (C4)

Para cuando empiece C4, sin que cuente para C2:

| Fuente | Español | Licencia | Notas |
|---|---|---|---|
| Common Voice 25.0 (`es`) | 2 275 h, 593 h validadas, 26 896 hablantes | CC0 | Las condiciones prohíben volver a alojar o compartir el conjunto e intentar identificar a los hablantes |
| Multilingual LibriSpeech (`spanish`) | 228 000 filas | CC BY 4.0 | Audiolibros de LibriVox |
