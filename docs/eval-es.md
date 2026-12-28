# Evaluación en español (eval-es-v1)

La evaluación propia en español del listón de C2 ([ROADMAP](../ROADMAP.md)):
600 preguntas de opción múltiple que puede responder un modelo que solo
continúa texto, publicadas antes de puntuar C2.

| Tarea | Qué mide | Ítems | Ejemplo (respuesta en negrita) |
|---|---|---:|---|
| `concordancia` | Completar frases: género, número y persona verbal | 200 | «Las casas de mi barrio son muy …» **blancas** / blanca / blanco / blancos |
| `hilo` | Seguir un hilo: una entidad nombrada antes en el párrafo | 200 | «Laura tiene un perro que se llama Rocky. […] Laura juega un rato con …» **Rocky** / Luna / Mía / Max |
| `preguntas` | Preguntas cortas sobre un texto: quién vive dónde y a qué se dedica | 200 | Tres personas con ciudad y oficio; «¿En qué ciudad vive Álvaro?» **En Valencia** / En Murcia / En Santander / En Salamanca |

- **Ítems:** salen de plantillas originales con semilla fija
  (`src/eval_es.rs`) y están publicados en
  [`data/eval-es-v1.tsv`](../data/eval-es-v1.tsv) con su huella
  `2b4d99906b1bc7d0`. Una prueba comprueba que el archivo es el que da el
  generador. No vienen de ningún corpus, así que ningún entrenamiento los ha
  visto.
- **Distractores:** en `preguntas`, dos de los tres falsos son las ciudades u
  oficios de las otras personas del texto, y todos los oficios van en el
  género de la persona preguntada, así que ni la gramática ni recordar
  «alguna ciudad del texto» bastan. En `hilo`, la mitad lleva en el texto otra
  ciudad que no es la respuesta.
- **Puntuación:** para cada candidato, la suma de las log-probabilidades de
  sus tokens tras el contexto, dividida por sus caracteres; gana la más alta.
  Contexto y candidato se tokenizan por separado y se unen. Con cuatro
  candidatos, el azar es el 25 %. Cada tarea da su acierto con el error
  estándar binomial.
- **Uso:** `auralis eval-es CHECKPOINT`. La línea de cabecera dice
  `official=true` solo con los ítems publicados enteros (sin `--items` ni
  `--limit`). En CPU; con el modelo de C2 tarda unos minutos.

## Referencias antes de C2

| Modelo | concordancia | hilo | preguntas | total |
|---|---:|---:|---:|---:|
| C1 (5,4 M, `c1-es`, 128 de contexto) | 38,5 % ± 3,4 | 26,0 % ± 3,1 | 19,0 % ± 2,8 | 27,8 % ± 1,8 |
| A/B de vocabulario, `m4000-untied` semilla 1 (14 M, `c1-es`) | 58,5 % ± 3,5 | 25,5 % ± 3,1 | 16,5 % ± 2,6 | 33,5 % ± 1,9 |

La concordancia mejora con el tamaño; seguir un hilo y leer un texto siguen
al nivel del azar, o por debajo: los modelos pequeños prefieren una ciudad u
oficio que el texto no nombra, o el más cercano. Es lo que C2 tiene que
empezar a cambiar.
