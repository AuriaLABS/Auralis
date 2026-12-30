# Evaluación de C2

Cómo se puntúa C2 ([ROADMAP](../ROADMAP.md)), con una ejecución de
[`scripts/train_c2.sh`](../scripts/train_c2.sh) terminada o en marcha.

## Alcance

C2 se entrena con el corpus `c2-es` (Wikipedia y FineWeb-2 en español) y su
tokenizador BPE de unos 4k tokens, con los que se lanzó la ejecución
(decisión del 29 de diciembre de 2026). El tokenizador multilingüe de 32k y
las demás lenguas, gallego incluido, pasan a C3. Por eso el listón por lengua
de C2 solo tiene una: el español.

## Un comando

```
scripts/c2_report.sh runs/c2/seed-659918 > docs/c2-evidence.md
```

Compila `target/release/auralis` (solo CPU) y, sobre una **copia** del último
checkpoint terminado (`RUN/eval/step-N/`), calcula:

1. **El baseline 5-grama**, una vez por ejecución (`RUN/eval/ngram5.log`):
   `auralis ngram-baseline` con los tokens de la propia ejecución.
2. **eval-es-v1** ([eval-es.md](eval-es.md)) del checkpoint copiado.
3. **Muestras** fijas: seis aperturas en español actual, semilla 0,
   temperaturas 0,7 y 1,0, 120 tokens.

Cada resultado se guarda y no se repite: ejecutarlo de nuevo solo evalúa los
checkpoints nuevos, y la tabla de eval-es-v1 muestra la evolución de todos los
que se han copiado. El entrenamiento no se toca: el checkpoint se copia solo
si no ha cambiado durante la copia y su manifest coincide con el progreso; si
acaba de terminar un tramo, el script lo dice y basta con volver a ejecutarlo.

Junto a un entrenamiento en la GPU funciona, pero usa CPU y memoria:

- **5-grama:** unos minutos y unos 6–7 GB de RAM (los tokens de train y las
  tablas de un 5-grama sobre 100 M tokens). Con 16 GB y C2 entrenando, mejor
  sin otros programas pesados abiertos.
- **eval-es-v1:** unos minutos de CPU.

## El listón

La pérdida de test final, que el último tramo de `train_c2.sh` mide en 1024
ventanas con su error estándar, tiene que quedar **por debajo de la del
5-grama interpolado**.

El 5-grama ([`src/ngram_n.rs`](../src/ngram_n.rs)) es la extensión del
trigrama de C1, con la misma metodología:

- Interpolación de Jelinek-Mercer, con suavizado add-one en el unigrama.
- Un peso por orden, elegido en validación de menor a mayor orden con la
  rejilla `0,05 … 0,95`, e informado en test.
- Ajuste sobre los primeros 100 M tokens de train, el mismo tope que el
  trigrama de `train`. Los 770 M enteros no caben en 16 GB.

Con orden 3 da exactamente el trigrama del entrenamiento, y el informe
comprueba que coinciden.

Para caber en memoria, cada orden se guarda como un array ordenado de
claves empaquetadas (los `n` tokens en un `u64`) en vez de una tabla hash.
Cuando no caben en 64 bits, ese orden usa claves de 128 bits: es el caso del
5-grama de C2, con 6292 tokens (13 bits por token), y del de C3 con 32k (15
bits). Esas tablas ocupan el doble: con C2, del orden de 1–2 GB más.

El test no se mira hasta el último tramo: hasta entonces, el informe dice
«en curso» y se sigue la curva de validación.

## Rúbrica de coherencia

Las muestras no forman parte del listón: sirven para ver qué ha aprendido el
modelo. Si se valoran, cada muestra se puntúa de 0 a 2 en cuatro criterios,
antes de mirar las métricas:

| Criterio | 0 | 1 | 2 |
|---|---|---|---|
| **Gramática** | Palabras sueltas o inventadas | Frases con errores de concordancia frecuentes | Frases correctas casi siempre |
| **Hilo** | Cada frase va por su lado | Sigue el tema de la apertura un rato | Mantiene sujeto y tema hasta el final |
| **Hechos** | Contradice la apertura o a sí mismo | Inventa sin contradecirse | Lo que dice es plausible |
| **Repetición** | Bucles de la misma frase | Alguna repetición | Sin repeticiones |

Se anota la media de cada criterio por temperatura. Con seis muestras por
temperatura es una impresión, no una medida; las medidas son la pérdida de
test y eval-es-v1.
