# C5 · Aprendizaje por rondas, repaso y correcciones

El piloto compara dos secuencias de cuatro actualizaciones con el
[ajuste supervisado](sft.md) real de Auralis en CPU. Genera sus propios
ejemplos y pesos en una carpeta nueva. No acepta datos externos ni abre
sesiones de chat, directorios de entrenamiento o checkpoints de C3.

## Protocolo

Cada semilla (7, 19 y 41) inicializa un transformer de una capa, dimensión
32 y contexto 32. El BPE por bytes aprende el formato y los nombres del
ejercicio sin ver las asociaciones ni las preguntas reservadas.

| Ronda | Lecciones ficticias | Respuestas vigentes al terminar |
| --- | --- | ---: |
| 0 · Base común | Luma → R, Naro → G | 2 |
| 1 | Vela → T, Siro → J | 4 |
| 2 | Mira → D, Duna → K | 6 |
| 3 | Luma pasa de R a Z, Eira → P | 7 |
| 4 | Runa → B | 8 |

A partir del mismo modelo base se mantienen dos trayectorias. Cada una
parte del resultado de su propia ronda anterior, incluso si ha perdido
aciertos. Así se observa el olvido acumulado sin seleccionar los mejores
resultados. Ningún modelo se activa automáticamente.

- `new_only` ajusta los pesos usando solo las lecciones de esa ronda.
- `replay` mezcla esas lecciones con todas las asociaciones que siguen
  vigentes. Todos los nombres aportan cuatro ejemplos. El presupuesto de
  pasos es el mismo y la exposición a datos nuevos es menor con repaso.

En la ronda 4 también se prueba una tercera variante, `withheld`. Sale
del mismo checkpoint de la ronda 3 que `replay` y recibe los mismos ejemplos
salvo los de Luma. Se la sigue evaluando sobre los ocho nombres. Así se
comprueba si recuerda la corrección después de un ajuste sin reforzarla.
La comparación abarca un único intervalo y retirar un nombre cambia las
frecuencias de muestreo de los demás.

Cada ajuste usa Adam nuevo, 140 pasos, lote 4, tasa máxima 0,004 y un hilo.
Tras cada ajuste se comprueba que el fichero de partida conserva sus bytes.
Las preguntas de entrenamiento usan las tarjetas 1 a 4. La tarjeta 5 se
reserva para comparar antes y después. Se mide el acierto exacto de la
generación voraz y la pérdida del token de respuesta sin la marca de fin.

## Memoria local y correcciones

El registro de cada semilla guarda una ronda por fichero en `memory/`.
Se vuelve a leer antes de generar los ejemplos. Cada corrección debe indicar
el valor anterior y coincidir con el vigente. El registro conserva la
versión original, pero desde la ronda 3 se excluye Luma → R del repaso.
Los nombres duplicados, los cambios implícitos y los ficheros incompletos
o con errores de formato se rechazan. La suma FNV-1a detecta daños fortuitos.
No hay recuperación automática tras un corte de escritura.

El modelo responde a partir de sus pesos. El registro aporta las lecciones
y los objetivos que se comparan con la respuesta, sin darle pistas al
generar. La corrección es ficticia y se declara en el código. Ninguna
conversación real se captura para entrenamiento.

## Cómo reproducirlo

Ejecutar en una copia de pruebas, desde la raíz y con Rust estable.

```sh
cargo test --locked --release --test c5_continual -- --nocapture
```

La prueba lanza el binario que compila Cargo y elimina sus archivos temporales
al terminar. Para conservar las mediciones y los checkpoints en un directorio
nuevo, fuera del repositorio y de cualquier entrenamiento en curso, usar

```sh
cargo build --locked --release --bin auralis
cargo run --locked --release --example c5_continual -- target/release/auralis ../c5-piloto
```

En Windows el ejecutable termina en `.exe`. El piloto rechaza cualquier
directorio de salida existente, aunque esté vacío. En caso de fallo puede
quedar una carpeta incompleta. Solo se crea `report.txt` al completar todas
las semillas. Cada subcarpeta contiene las lecciones, los modelos, los
registros de ajuste y `scores.tsv` con los resultados por pregunta.

## Cómo leer el informe

- `old` cuenta aciertos en asociaciones anteriores que siguen vigentes.
  `update` cuenta las altas y correcciones de esta ronda. `total` incluye
  ambos grupos. `lost` y `gained` comparan por identificador, no por posición.
- `luma_r` indica si se respondió R antes y después. `luma_current` comprueba
  la respuesta vigente después del ajuste. La tercera ronda distingue una
  sustitución aprendida de un modelo que ya había olvidado la R. La cuarta
  mide si conserva la Z mientras aprende otra asociación.
- `review=true` requiere que cada ronda conserve los aciertos anteriores,
  añada al menos un acierto y reduzca la pérdida media en la actualización.
  También exige acertar todas las asociaciones anteriores al entrar en
  cada ronda y todas las vigentes al salir, además de demostrar la
  sustitución R → Z. Una ronda fallida impide aprobar toda la secuencia,
  aunque el rendimiento se recupere posteriormente.
- La CI comprueba la validez de la medición. Los resultados negativos
  se registran igualmente. El informe no autoriza el uso de los pesos.

Esta prueba usa ocho asociaciones ficticias con pequeñas variaciones en
las preguntas. Las semillas comparten los mismos datos. La comparación
mide memoria asociativa en este ejercicio. No demuestra comprensión general
ni que el [hito C5](../ROADMAP.md) esté completo.
