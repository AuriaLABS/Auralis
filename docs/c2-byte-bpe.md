# C2 · Piloto del tokenizador multilingüe por bytes

El [ejemplo Rust](../examples/c2_bpe/main.rs) entrena y evalúa un vocabulario
de **32 000 entradas** en CPU. Es independiente del entrenamiento de pesos.
El objetivo de [C2](../ROADMAP.md) sigue pendiente de validación con datos reales.

## Prueba sin corpus ni GPU

Desde la raíz de una copia independiente del repositorio, con Rust estable,

```sh
cargo test --locked --example c2_bpe
```

La CI ejecuta estas pruebas mediante `cargo test --all-targets`. La prueba
sintética de 35 000 tripletas repetidas contrasta la huella y 147 780 IDs
de salida con un cálculo independiente. Las pruebas pequeñas comparan las
fusiones con un recuento completo. Las pruebas de ida y vuelta cubren las
siete lenguas, bytes arbitrarios, texto nunca visto y cortes dentro de UTF-8.

## Piloto con datos locales

En una máquina de pruebas, prepara fuera del repositorio una muestra UTF-8
mezclada exclusivamente con documentos del **split de entrenamiento**.
Conserva por separado la revisión de las fuentes, las huellas de los ficheros
y el método de muestreo. Respeta las proporciones de la mezcla y guarda
muestras independientes por lengua para medir. Los shards de `c2-multi`
mezclan idiomas y no conservan una etiqueta por documento. Para obtener
medidas por idioma hay que conservar esa procedencia antes de mezclar.

Los siguientes comandos suponen que esos ficheros ya existen en el
directorio privado `../piloto-c2`. Cada entrada admite como máximo 32 MiB.
Usa un directorio de compilación independiente del entrenamiento activo.

```sh
export CARGO_TARGET_DIR="$PWD/../piloto-c2/target"
cargo build --locked --release --example c2_bpe
bin="$CARGO_TARGET_DIR/release/examples/c2_bpe"
d=../piloto-c2
"$bin" fit "$d/c2.bbpe" "$d/train-mix.txt"
"$bin" encode "$d/c2.bbpe" 'Bos días, Ourense. ¡Buenos días! 🌍'
"$bin" audit "$d/c2.bbpe" es="$d/es.txt" en="$d/en.txt" pt="$d/pt.txt" \
    fr="$d/fr.txt" it="$d/it.txt" ca="$d/ca.txt" gl="$d/gl.txt"
```

- `fit` crea exclusivamente un fichero nuevo con extensión `.bbpe`. Rechaza
  una muestra vacía, más de un millón de piezas distintas o pares repetidos
  insuficientes para alcanzar el objetivo. Un error de escritura puede dejar
  un fichero parcial que el lector rechazará. Conserva los artefactos en privado.
- `encode` devuelve los IDs del texto y verifica que puede recuperar sus bytes.
- `audit` acepta un fichero por idioma, comprueba la reconstrucción exacta
  y muestra bytes, caracteres Unicode, tokens y porcentaje de los tokens
  de las muestras proporcionadas. Ese porcentaje depende del muestreo.
  El umbral del 50 % en español requiere medir la mezcla completa.

## Convenciones de la versión experimental

Los IDs 0–255 representan sus bytes directamente. Los 31 744 siguientes
representan fusiones en orden de aprendizaje. No hay normalización, token
desconocido ni IDs reservados. Para recuperar texto se concatenan los bytes
antes de interpretar UTF-8. Un token aislado puede representar parte de un carácter.

Los precortes agrupan bytes consecutivos de la misma clase, hasta 64 bytes.
Las clases son letras ASCII junto a bytes 128–255, dígitos ASCII, espacio
y bytes 9–13, y los demás bytes. No hay fusiones entre piezas. El entrenador
cuenta pares adyacentes, incluidos solapamientos, ponderados por frecuencia
de la pieza. Elige la frecuencia máxima de al menos dos y desempata por
el par de IDs menor. Aplica la regla de izquierda a derecha sin solapar.

El formato `AURBBP01` consta de ocho bytes de firma, el tamaño del
vocabulario en u16, dos u16 por fusión y un control FNV-1a de 64 bits
sobre los bytes anteriores. Todos los enteros se guardan en little endian.
El control detecta daños accidentales. El lector comprueba los límites,
las referencias anteriores y la posibilidad de reproducir cada regla.

## Antes de conectar el modelo

La herramienta deja intactos `train_c2.sh`, `c2-es`, el BPE de caracteres,
las cachés, los manifiestos y los checkpoints. No se debe reanudar una
ejecución anterior con otro vocabulario. Antes de entrenar nuevos pesos
hacen falta pruebas sobre la mezcla real, medición de memoria y velocidad,
codificación por fragmentos equivalente a la entrada completa e identidad
versionada del tokenizador en los formatos de entrenamiento y reanudación.

Conviene recalcular el tamaño de C2. Con dimensión 512, dos matrices
independientes de 32 000 × 512 ya suman 32 768 000 parámetros antes de
las capas del transformer. La arquitectura debe revisarse frente al objetivo
de 25–50 millones.
