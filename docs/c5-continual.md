# C5 · Aprender asociaciones nuevas y medir el olvido

Este experimento comprueba si el repaso ayuda a un modelo pequeño de Auralis
a aprender una segunda tarea sin perder aciertos de la primera. Usa el
ejecutable real de [ajuste supervisado](sft.md) en CPU. El experimento genera
sus propios datos y pesos. No acepta una sesión de chat ni un checkpoint
externo como entrada. No consulta la red ni instala ningún modelo.

## Protocolo

1. Repetir con semillas 7, 19 y 41. Inicializar un transformer de una capa,
   dimensión 32 y contexto 32, con BPE por bytes entrenado solo sobre el
   formato y las palabras del ejercicio, sin las respuestas.
2. Enseñar dos sellos ficticios, Luma → R y Naro → G. Guardar la base.
3. Partir dos veces de esa misma base. En la primera rama se enseñan solo
   Vela → T y Siro → J. En la segunda se mezclan los dos grupos de ejemplos
   en partes iguales antes del muestreo. Ambas ramas usan el mismo presupuesto
   de pasos y lotes. La rama con repaso dedica parte de ese presupuesto a
   ejemplos anteriores, así que las exposiciones al material nuevo difieren.
4. Cada llamada a `auralis sft` arranca un Adam nuevo y conserva los pesos
   de partida en otro fichero. Son 140 pasos, lote 4, tasa máxima 0,004 y
   un hilo. Tras el ajuste se comprueba que el fichero original sigue idéntico
   byte a byte. Se recargan los pesos para medir.
5. Cada nombre aparece en las tarjetas 1 a 4 durante el ajuste. Se reserva
   la pregunta de la tarjeta 5 para la evaluación. Se pide la letra exacta
   por generación voraz y se mide la pérdida logarítmica solo en el token
   de la respuesta. Aprender la marca de fin de turno no mejora esa pérdida.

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

## Cómo interpretar las mediciones

- `old` y `new` dan aciertos antes y después, sobre dos casos por grupo.
  `lost` cuenta aciertos antiguos perdidos y `gained` cuenta aciertos nuevos.
- `review=true` señala una candidata para revisión en esa semilla. Requiere
  al menos un acierto previo en la tarea antigua, conservar **cada** acierto
  previo de ambos grupos, ganar al menos uno en la tarea nueva y reducir
  su pérdida media. Se rechazan identificadores duplicados o cambiados,
  grupos solapados o vacíos y pérdidas inválidas.
- Un resultado negativo se conserva. La CI comprueba que la medición funciona.
  La decisión de usar unos pesos nunca se automatiza aquí.

Se miden cuatro asociaciones ensayadas con una variación pequeña del enunciado.
Las tres semillas usan los mismos hechos. No demuestran comprensión general,
aprendizaje en vivo ni retención en C3. Para avanzar hacia el
[hito C5](../ROADMAP.md) faltan varias rondas de actualización, ejemplos
independientes y evaluaciones de regresión en español y en los demás idiomas.
