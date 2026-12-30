# C2 — evaluación (generada por `scripts/c2_report.sh`)

- Ejecución: `../runs/c2/seed-659918`, paso 397956 de 397956.
- Dataset: `c2-es@58c1ff68f18ebab1`; modelo de 44,5 M parámetros.
- 5-grama interpolado (Jelinek-Mercer, pesos elegidos en validación), ajustado sobre 100000000 tokens de train (de 815106778; vocabulario de 6292): validación 4.281205, test **4.348771** (bits por carácter: 1.7257 y 1.7063). Trigrama con el mismo ajuste: test 4.482631.
- Listón ([ROADMAP](../ROADMAP.md)): pérdida de test final por debajo de la del 5-grama. C2 se entrena solo en español (decisión del 29 de diciembre de 2026), así que es la única lengua con peso propio.

| | pérdida de test | bits por carácter |
|---|---:|---:|
| C2 | 3.0840 ± 0.0115 | 1.2101 |
| 5-grama | 4.348771 | 1.7063 |

- **Veredicto: cumple** (test − 5-grama = -1.2648).
- Comprobación: el trigrama del último tramo del entrenamiento da 4.482631, y el de `ngram-baseline`, 4.482631; tienen que coincidir.

## Curva de validación

| pasos | pérdida | bits por carácter | tok/s |
|---:|---:|---:|---:|
| 10000 | 4.4658 | 1.8001 | 5623 |
| 20000 | 3.8658 | 1.5582 | 5413 |
| 30000 | 3.6639 | 1.4769 | 5963 |
| 40000 | 3.5598 | 1.4349 | 5679 |
| 50000 | 3.4819 | 1.4035 | 4963 |
| 60000 | 3.4211 | 1.3790 | 5614 |
| 70000 | 3.3767 | 1.3611 | 5874 |
| 80000 | 3.3387 | 1.3458 | 5476 |
| 90000 | 3.3028 | 1.3313 | 5963 |
| 100000 | 3.2756 | 1.3204 | 5982 |
| 110000 | 3.2532 | 1.3113 | 5978 |
| 120000 | 3.2294 | 1.3017 | 5983 |
| 130000 | 3.2098 | 1.2938 | 5982 |
| 140000 | 3.1883 | 1.2851 | 5977 |
| 150000 | 3.1724 | 1.2787 | 5989 |
| 160000 | 3.1530 | 1.2709 | 5978 |
| 170000 | 3.1393 | 1.2654 | 5989 |
| 180000 | 3.1245 | 1.2594 | 5976 |
| 190000 | 3.1083 | 1.2529 | 5985 |
| 200000 | 3.0972 | 1.2484 | 5902 |
| 210000 | 3.0846 | 1.2434 | 5901 |
| 220000 | 3.0742 | 1.2392 | 5938 |
| 230000 | 3.0607 | 1.2337 | 5880 |
| 240000 | 3.0499 | 1.2294 | 5951 |
| 250000 | 3.0403 | 1.2255 | 5970 |
| 260000 | 3.0298 | 1.2213 | 5749 |
| 270000 | 3.0228 | 1.2184 | 5701 |
| 280000 | 3.0130 | 1.2145 | 5366 |
| 290000 | 3.0051 | 1.2113 | 5495 |
| 300000 | 2.9971 | 1.2081 | 5251 |
| 310000 | 2.9898 | 1.2051 | 5197 |
| 320000 | 2.9843 | 1.2029 | 5420 |
| 330000 | 2.9781 | 1.2004 | 5839 |
| 340000 | 2.9731 | 1.1984 | 5916 |
| 350000 | 2.9684 | 1.1965 | 5950 |
| 360000 | 2.9648 | 1.1951 | 5962 |
| 370000 | 2.9621 | 1.1940 | 5958 |
| 380000 | 2.9587 | 1.1926 | 5960 |
| 390000 | 2.9561 | 1.1915 | 5954 |
| 397956 | 2.9549 | 1.1911 | 5955 |

## eval-es-v1 ([docs/eval-es.md](eval-es.md))

Opción múltiple con cuatro candidatos: el azar es el 25 %.

| modelo | concordancia | hilo | preguntas | total |
|---|---:|---:|---:|---:|
| C1 (referencia) | 38,5 % ± 3,4 | 26,0 % ± 3,1 | 19,0 % ± 2,8 | 27,8 % ± 1,8 |
| `m4000-untied` (referencia) | 58,5 % ± 3,5 | 25,5 % ± 3,1 | 16,5 % ± 2,6 | 33,5 % ± 1,9 |
| C2, paso 397956 | 66,5 % ± 3,3 | 65,5 % ± 3,4 | 33,0 % ± 3,3 | 55,0 % ± 2,0 |

## Muestras (paso 397956, reproducibles con `auralis sample`)

Para valorarlas a mano con la rúbrica de [docs/c2-evaluacion.md](c2-evaluacion.md#rúbrica-de-coherencia).

```
sample | ckpt=eval/step-397956/model.bin seed=0 tokens=120 temperatures=0.7,1 prompts=6
-- prompt="Galicia es una comunidad autónoma" temperature=0.7 --
Galicia es una comunidad autónoma. Esta localidad se ubica en la provincia de Comarca (España), la comunidad autónoma de Villafranca; tiene una población de 41.6 habitantes (según el censo de 2020).
Historia
Durante la época romana se llamó por el nombre de "la villa de Comarca" porque era una comunidad alicantina que pertenecía al llamado Toribí. Uno de sus primeros habitantes era el Salto Ducado de Villafranca, en la comuna de Poyón, perteneciente al municipio de Poyón. Su casco centr
-- prompt="Galicia es una comunidad autónoma" temperature=1 --
Galicia es una comunidad autónoma. Es miembro de la Federación Internacional de Profesores de Definitivos de la Titiro. En la coordinación anual de este año, los licenciados (España) enviaron el listado a una libreta de alumnos para el curso 2011-2013, fecha que posteriormente fue realizada en junio de 2013, cuando se realizara Tercer Congreso Internacional funcional subsidiario. También visitaron Rafael Aguirre Poyanura, José Antonio Kaltorbán y José Martí de Vis del Guaraldo Riaceño.
Fue miembr
-- prompt="El sistema solar está formado por" temperature=0.7 --
El sistema solar está formado por: el núcleo de la Tierra más pequeño que no hay una latitud total, la latitud del planeta más grande y la latitud más grande de cualquier enorme hábitat.
Sus orígenes se denominan así por su nombre, el sistema solar formado por las galaxias del Océano Atlántico y de otros nombres similares a los que se les conoce como subdistractores.
El sistema solar es uno de los más prominentes y complejos sistemas de movimiento. Todas las estaciones 
-- prompt="El sistema solar está formado por" temperature=1 --
El sistema solar está formado por: Delphi al sur del mismo nombre, Chernanii y Chie gina su escudo Tábago Cal
Descripción
Podía jugar 4 semiconductores, cada una rellena que se explayaría por primera vez a partir de éste su escudo al azar. Como mencionábamos anteriormente, era adriano, el juego definitivo y que
Me triunfó primera plantilla, empezando el salto, puedo cotejar medio volumen de la actual OTB, el postal de la investigación que llevamos adelant
-- prompt="Para preparar una buena tortilla de patatas," temperature=0.7 --
Para preparar una buena tortilla de patatas,,quisiera saber si hace un buen truco para hacerla a prueba de chocolate,,como puedo hacerlo en casa,,,si puedo hacer algo para el juego,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,
-- prompt="Para preparar una buena tortilla de patatas," temperature=1 --
Para preparar una buena tortilla de patatas,debes desmoldarla,te arran!
quisiera que te unas que pueden hacerlo sin problemas,como 2 kg de kodoo me quedaran.aún asi no puedo hacer una tortilla de patatas de patata a la plancha.
quisiera saber si hay hechtocavos
Mostrar m indica bram de leche en color cinl con medidas de lo más mínima cantidad alcanza esta esencia de sin ningun catition y orgitosis
-------------------------------------------
hola, quisi
-- prompt="Ayer por la tarde, María fue al mercado y" temperature=0.7 --
Ayer por la tarde, María fue al mercado ya a punto de detener la primera parte de lo que sería el desafío de desplazarse hasta las instalaciones. La primera protesta fue formalizada en mayo de 1972 y posteriormente transmitida en octubre, por fiscalías estatales y federales a cambio de su participación. En julio de 1973, el entonces Gobernador del Estado de Chihuahua ordenó una remodelación de la plaza con la construcción de dos nuevas estaciones existentes que podrían ser demolidas. En mayo de 1973 se produjo el levantamiento del parque rural Las Palm
-- prompt="Ayer por la tarde, María fue al mercado y" temperature=1 --
Ayer por la tarde, María fue al mercado ya los Ayuntamientos, para que marchaban con sus seis hijos sin procesionor.
España regresó corriendo en la plaza Bolívar y quedó bajo ella, en el Paseo de Espronceda y en la iglesia de San Antonio. Participaron también Juan de Porres y Niño García... La Máscara obtuvo el rango de diputados al año siguiente, siendo el 4º mayor votado por las mayoras parlamentarias.
En respuesta, el 22 de abril del mismo año, Juan de Porres y Niño de Par
-- prompt="La fotosíntesis es el proceso" temperature=0.7 --
La fotosíntesis es el proceso. Esta fotosíntesis está influenciada por la fotosíntesis. La fotosíntesis es producida en nuevos tejidos corporales sintetizados por el organismo. Algunos estudios sugieren que la fotosíntesis puede provocar diversas reacciones químicas a lo largo de la vida del organismo.
Aplicaciones biológicas
La fotofisiología ha demostrado que la fotosíntesis es un proceso global de transferencia (es decir, se produce mediante la fotosíntesis de la 
-- prompt="La fotosíntesis es el proceso" temperature=1 --
La fotosíntesis es el procesod con el cual Euskadi, su ministro polaco cuenta con la aparición de varios simpáticos.
-Dibujos y cuadernos Urbanos. Así, es posterior a la guerra de la Revolución al alto Reino de Francia y las Misiones francesas poseen monedas.
-Dibujo veneciano. - Artista inglés. - Tomó el himno a un joven ingeniero, un gran palacete, en un escritorio donde su mujer se encuentra, al lado de la muchacha vylskayj
-- prompt="En el siglo XIX, la ciudad" temperature=0.7 --
En el siglo XIX, la ciudad y el estado trabajaban conjuntamente con 25,000 habitantes, lo que les ha llevado a ser responsables de un movimiento de protestantismo o estalinismo, tanto a nivel nacional como internacional, siendo la etapa más alto de Sudamérica donde los ciudadanos se convertirán en ciudadanos.
El movimiento popular
El movimiento popular, cuya música se había convertido en música tradicional, fue creado en 1939 para la banda sonora de la película. Este movimiento tuvo su efecto en el movimiento de la capital chilena, como lo fue el movimiento de protest
-- prompt="En el siglo XIX, la ciudad" temperature=1 --
En el siglo XIX, la ciudad-estado era de grandes ciudades y vías de acceso a diferentes funciones del vecino país y por medio de un sistema para encarar las prioridades del gobierno sigue en América Latina y en el Rastreo de Tratados de Función.
La colección de cultura popular se divide en cuatro etapas: de trabajadores y maestros interinos: unos, jóvenes, series y público, y de calleros y plazas, los cuales se presentarán conjuntamente para fines de estudio a la sociedad civil. Si queremos mantener un trabajo profesional donde la evaluación de calidad detalla la 
```

Plataforma: MINGW64_NT-10.0-26300 x86_64; binario `target/release/auralis.exe`.

## Cómo se obtuvo

Sección añadida a mano; lo de arriba es la salida de `scripts/c2_report.sh`.

- **Corpus:** `c2-es@58c1ff68f18ebab1`, 3 000 M caracteres en español: Wikipedia (`wikimedia/wikipedia` 20231101.es, 304 442 artículos) y FineWeb-2 `spa_Latn` (530 921 documentos), en revisiones fijadas en `data/c2-sources.tsv`. Reconstruible con `scripts/fetch_c2_corpus.py` ([dataset.md](dataset.md), [c2-sources.md](c2-sources.md)). BPE de 4 000 merges (vocabulario de 6 292), ajustado sobre un prefijo de train.
- **Modelo:** 12 capas × 512, 8 cabezas, FFN 2 048, contexto 512, LayerNorm, posiciones absolutas aprendidas, embeddings separados: 44 516 500 parámetros (`architecture.cfg` de la ejecución). El diseño viene del A/B de [c2-vocab-experiment.md](c2-vocab-experiment.md).
- **Entrenamiento:** `scripts/train_c2.sh`, semilla 659918, batch 4 × contexto 512, Adam con lr 6e-4, coseno con 2 000 pasos de calentamiento hasta el 10 %, clipping a 1. 397 956 pasos, una pasada por los 815 M tokens de train, en tramos de 10 000 pasos que se reanudan de forma exacta. El test se leyó una sola vez, en el último tramo; el checkpoint final es el del último paso, no se eligió por test.
- **Máquina:** una NVIDIA GeForce RTX 3060 (Vulkan, entrenamiento residente en GPU de [gpu.md](gpu.md)) con un Ryzen 7 2700X y 16 GB. Del 28 de diciembre de 2026 a las 12:21 al 30 a las 06:33 (hora de Madrid): unas 42 horas, a unos 5 950 tok/s una vez quitada la muestra periódica del log. Hubo dos relanzamientos (un cuelgue de la GPU de unos 30 minutos durante una prueba de rendimiento, que llevó al timeout y los reintentos de `AURALIS_GPU_TIMEOUT_S`, y otro de unos 20 minutos); cada uno reanudó desde el último checkpoint, así que repitió trabajo pero no cambió el resultado.
- **Código:** el binario se sustituyó una vez durante el entrenamiento, al tramo siguiente, por `445afe2` (log sin muestra periódica; el entrenamiento es idéntico bit a bit). El checkpoint final queda en la carpeta de la ejecución; su sha256 empieza por `c855611770df61cb`.
- **Evaluación:** 5-grama, eval-es-v1 y muestras en CPU sobre una copia del checkpoint final, con `main` en `1bb8b8c` (claves de 128 bits en el 5-grama, #458).

**Lectura:**

- El test queda **1,26 nats/token por debajo del 5-grama** (3,084 frente a 4,349), en bits por carácter 1,210 frente a 1,706. El listón pide solo quedar por debajo.
- En eval-es-v1 sube del 27,8 % de C1 al **55,0 %**, con el azar en el 25 %. Lo que más cambia es el **hilo**: del 26 % al 65,5 %, el primer modelo que reconoce con claridad qué continuación sigue el tema de un párrafo. Las **preguntas** (33 %) quedan por encima del azar pero lejos de resolverse; la **concordancia** (66,5 %) mejora menos de lo esperado.
- Las muestras escriben con la forma del español actual de enciclopedia y de foros (secciones, fechas, cifras, nombres propios), con frases casi siempre gramaticales, pero sin hechos fiables: inventan lugares y datos, y a veces repiten (la de la tortilla acaba en un bucle de comas, que viene de los foros de FineWeb-2).
- Una sola semilla: el listón de C2 no pide varias. La variación entre semillas de C1 fue de 0,006 en test, frente a un margen aquí de 1,26.
