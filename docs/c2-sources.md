# Fuentes candidatas para el corpus de C2

`c2-es` ya existe, con Wikipedia y FineWeb-2 en español
([dataset.md](dataset.md#corpus-c2-c2-es)). Esta página reúne las fuentes
revisadas para ampliarlo y para cubrir las demás lenguas (inglés,
portugués, catalán, gallego, francés, italiano y código), que entran en C3
(decisión del 29 de diciembre de 2026: C2 sigue solo en español), con su licencia y si entran
o no según la política de datos del [ROADMAP](../ROADMAP.md#c2--escribe-párrafos-en-español).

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

## Common Crawl con Auralis-Crawl

Aceptada para C2 (decisión de diciembre de 2026). El rastreo propio con
Auralis-Crawl también está permitido, con las mismas condiciones. Los WARC de Common Crawl
se procesan con [Auralis-Crawl](https://github.com/AuriaLABS/Auralis-Crawl),
que los lee en streaming sin guardarlos y:

- descarta las páginas con `X-Robots-Tag`/`<meta name="robots">` `noai` o
  reserva TDM (`tdm-reservation`);
- se queda con el contenido principal, sin menús, pies ni avisos de cookies;
- aplica reglas de calidad tipo Gopher/C4 y descarta el texto de relleno;
- detecta la lengua con un modelo propio de 23 lenguas entrenado con
  Wikipedia (99,6 % en párrafos) y deja solo las de C2;
- borra correos, teléfonos, DNI/NIE e IBAN;
- deduplica con MinHash entre todos los WARC;
- guarda por documento la URL, la fecha y el registro WARC de origen.

**Condiciones para entrar en un manifest:**

1. Se usan los términos de uso de Common Crawl; la licencia de cada página
   es la de su autor y no se redistribuye el texto: el repositorio guarda
   solo la lista de WARC, el commit de Auralis-Crawl, el sha256 del modelo
   de idioma y el de cada shard.
2. Al mezclar, la deduplicación entre fuentes da prioridad, por este orden,
   a Wikipedia, FineWeb-2 y Common Crawl: entre dos copias se queda la de la
   fuente con la licencia más clara.
3. Mismo volcado y mismas opciones de Auralis-Crawl para todo el corpus, para
   que se pueda reconstruir.

El rastreo propio entra así en `c2-multi-crawl`
([dataset.md](dataset.md#con-el-rastreo-propio-c2-multi-crawl)): deduplicado
contra `c2-multi`, que tiene prioridad, y con la lista de WARC y sus sha256
en `data/c2m-crawl-sources.tsv`.

**Medida** (CC-MAIN-2026-30, 8 WARC, en el PC de Víctor con 4 hilos,
4 min 49 s): 516 374 registros; 49 016 documentos en las lenguas de C2 y
46 785 tras deduplicar (4,6 % de duplicados entre WARC); 179,7 M de
caracteres.

| Lengua | Documentos | Caracteres |
|---|---|---|
| Inglés | 32 858 | 129,6 M |
| Francés | 4 540 | 17,9 M |
| Español | 4 534 | 15,9 M |
| Portugués | 2 370 | 7,8 M |
| Italiano | 2 283 | 7,7 M |
| Catalán | 200 | 0,7 M |

Unos 2 M de caracteres de español por WARC: los 3 000 M de `c2-es` se
doblarían con unos 1 500 WARC (≈ 15 h en ese PC, limitado por la descarga).
El catalán sale muy poco: para C2 hay que sacarlo de Wikipedia y CATalog.
Falta medir el solape con FineWeb-2, que sale de los mismos rastreos.

## Demás lenguas de C2

| Lengua | Fuente propuesta | Licencia | Estado |
|---|---|---|---|
| Portugués, catalán, francés, italiano | FineWeb-2 (`por_Latn`, `cat_Latn`, `fra_Latn`, `ita_Latn`) | ODC-By 1.0, más los términos de Common Crawl | En `c2-multi` ([dataset.md](dataset.md#corpus-c2-multilingüe-c2-multi)) |
| Inglés | FineWeb (`HuggingFaceFW/fineweb`, `sample/10BT`) | ODC-By 1.0, más los términos de Common Crawl | En `c2-multi`; la revisión se fija en la primera construcción |
| Las cinco | Wikipedia (`wikimedia/wikipedia`) | CC BY-SA 4.0 y GFDL | Igual que el español |
| Gallego | FineWeb-2 (`glg_Latn`), Wikipedia (`glwiki`) y el rastreo propio (14 sitios gallegos en la lista de Auralis-Crawl: RAG, Consello da Cultura Galega, CRTVG, Nós Diario, Praza, Xunta, universidades, Biblioteca Virtual Galega…) | ODC-By 1.0 y CC BY-SA 4.0; el rastreo, con sus reglas | Añadido en diciembre de 2026. El detector de 23 lenguas acierta el 99,4 % en párrafos gallegos. Corpus del Proxecto Nós: por revisar |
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
[Auralis-Crawl](https://github.com/AuriaLABS/Auralis-Crawl) (`dedup`, con
prioridad por el orden de los directorios).

## Audio (C4)

Las fuentes de audio, y las de imagen y texto, están en
[c4-sources.md](c4-sources.md). No cuentan para C2.
