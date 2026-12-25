# C1 — evidencia

Generada con `scripts/c1_report.sh` a partir de las tres semillas; la sección «Cómo se obtuvo» se añadió a mano.

- Dataset: `c1-es@2d9fea16d2cfd6ad`; modelo de `examples/architecture-c1-reference.cfg` (5429005 parámetros).
- Baseline (trigrama interpolado, splits completos): validación 3.822251, test 3.880196.
- Listón: test ≤ **3.6302** (trigrama − 0.25) en cada semilla terminada.
- Evaluación del modelo: `--eval-windows` con su error estándar (±). Las semillas en GPU usan la numérica tolerante declarada en `docs/gpu.md`; la evaluación es siempre en CPU.

| semilla | dispositivo | pasos | validación | test | test − trigrama | tok/s medio | checkpoint (sha256) | estado |
|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | GPU, NVIDIA GeForce RTX 3060 (tolerante) | 49000 | 3.2351 ± 0.0081 | 3.3235 ± 0.0096 | -0.5567 | 5701 | `84a2e33c473b84a7` | cumple |
| 2 | GPU, NVIDIA GeForce RTX 3060 (tolerante) | 49000 | 3.2227 ± 0.0082 | 3.3118 ± 0.0096 | -0.5684 | 5873 | `50669aaae70e6f41` | cumple |
| 659918 | CPU (exacto) | 49000 | 3.2380 ± 0.0081 | 3.3200 ± 0.0096 | -0.5602 | 2297 | `6fbc330d50df3650` | cumple |

- Test final: 3.3184 ± 0.0060 (desviación entre 3 semillas).
- Validación final: 3.2319 ± 0.0081 (desviación entre 3 semillas).
- **Veredicto: cumple** el listón en las 3 semillas.

## Curva de validación

| pasos | 1 | 2 | 659918 |
|---:|---:|---:|---:|
| 2000 | 4.4443 | 4.4686 | 4.4062 |
| 4000 | 3.9537 | 3.9432 | 3.9446 |
| 6000 | 3.7902 | 3.7909 | 3.7837 |
| 8000 | 3.6994 | 3.6783 | 3.6931 |
| 10000 | 3.6333 | 3.6122 | 3.6285 |
| 12000 | 3.5722 | 3.5655 | 3.5739 |
| 14000 | 3.5338 | 3.5159 | 3.5335 |
| 16000 | 3.4989 | 3.4818 | 3.4956 |
| 18000 | 3.4540 | 3.4476 | 3.4636 |
| 20000 | 3.4366 | 3.4173 | 3.4309 |
| 22000 | 3.4124 | 3.3932 | 3.4078 |
| 24000 | 3.3813 | 3.3686 | 3.3891 |
| 26000 | 3.3630 | 3.3548 | 3.3661 |
| 28000 | 3.3402 | 3.3330 | 3.3531 |
| 30000 | 3.3251 | 3.3130 | 3.3265 |
| 32000 | 3.3099 | 3.3032 | 3.3093 |
| 34000 | 3.2924 | 3.2860 | 3.2970 |
| 36000 | 3.2788 | 3.2733 | 3.2854 |
| 38000 | 3.2676 | 3.2597 | 3.2719 |
| 40000 | 3.2607 | 3.2493 | 3.2627 |
| 42000 | 3.2481 | 3.2434 | 3.2541 |
| 44000 | 3.2410 | 3.2374 | 3.2459 |
| 46000 | 3.2382 | 3.2303 | 3.2416 |
| 48000 | 3.2358 | 3.2292 | 3.2392 |
| 49000 | 3.2351 | 3.2227 | 3.2380 |

## Muestras (semilla 1, reproducibles con `auralis sample`)

```
sample | ckpt=seed-1/c1.bin seed=0 tokens=80 temperatures=0.7,1 prompts=4
-- prompt="En un lugar de" temperature=0.7 --
En un lugar determinado que realmente se refiere, cosa por su pecador y virtud, convirtiendo algunas palabras en el consejo.
--¡Hombre! exclamó Elvira mirándole con sencillez, sin vacilar á nadie. Todos los años después se han introducido 
-- prompt="En un lugar de" temperature=1 --
En un lugar decorativo y curso era.
--Para segura, Cristina. ¡Hola! Anda, mala no poder, Anarda el efecto del crepúsculo que puede obedecer.
Ninguna razón de razas relativamente se conceptuaba en su alma y en varones religioso 
-- prompt="La señora" temperature=0.7 --
La señora?
MENDOZA.
¿Qué haces?
INÉS.
Sí hace Don Juan, porque yo á mi gusto. ¿Qué se dice? Pues no tiene más remedio que esconderme y confícil.
D.ª CLAR.
Ya no me abstudia.
D. GUT.
Yo 
-- prompt="La señora" temperature=1 --
La señora:
Redencionábase, pues, por aquí iba subiendo, por sí sola al trasero, al 21 de Miquer, 26 de 741 á 22 dones que lo abrilímite el nombre, descendió libremente, lo besaron sobre la cara, y siempre 
-- prompt="Dijo el cura" temperature=0.7 --
Dijo el cura!».
El que había sido el primero magnate, la cual se vistió a estallar y a privarle bulla. «¡Ay!» le dijo en voz baja del aire un acento entero:
--¡Oh! ¡qué mujer! Puede usted no ser el mozo de las monedas, que está 
-- prompt="Dijo el cura" temperature=1 --
Dijo el cura,_ JUAN.
Aguárdateis: averuelas por esos repetidas De Amor de América: reparad por encubierto Pando, á pesar de la previsión Puesta de breves y rasgos chistosos, Y cuya obscuridad ali hacia el mun
-- prompt="Cuando llegó la noche" temperature=0.7 --
Cuando llegó la noche--le dijo--, yo he visto a China tener un muerto a quien no necesita más que se le ocurra... Ni uno tiene a Neluco, ni con pan y con luces a la boca, a quien parece un magnate para recibir el valle más a quien volver; para 
-- prompt="Cuando llegó la noche" temperature=1 --
Cuando llegó la noche:
--Alas hizo señas Alejandro poniendo un águila para que no pudiera contestar ahora, y á Maripepa hicieron confianza en todas sus necesidades, otros muy amigos, que porque ya, siempre avezado á murmurar, le dieron su santísima filosofía exact
```

## Cómo se obtuvo

- **Corpus:** `c1-es`, 173 libros en español de dominio público, 77 M caracteres, reconstruible con `scripts/fetch_c1_corpus.sh` ([dataset.md](dataset.md)).
- **Entrenamiento:** `scripts/train_c1.sh`, 49 000 pasos × batch 16 × contexto 128 ≈ 100 M tokens (unas cuatro pasadas por los 26 M tokens de train), en tramos de 2 000 pasos que se reanudan de forma exacta.
- **Semilla 659918:** CPU, Ryzen 7 2700X, 8 threads, build `x86-64-v3`, kernels exactos; unas 13,5 horas. Se entrenó antes de `--skip-test`, así que sus tramos intermedios imprimieron también el test; el checkpoint final es el del paso 49 000, no se eligió por test.
- **Semillas 1 y 2:** GPU, NVIDIA GeForce RTX 3060 (Vulkan), `AURALIS_DEVICE=gpu` con la numérica tolerante de [gpu.md](gpu.md); unas 6 horas cada una. Adam, el clipping y la evaluación, en CPU. El test se leyó una sola vez, en el último tramo.
- **Muestras:** generadas desde el checkpoint de la semilla 1 en Linux; `auralis sample` con los mismos argumentos da el mismo texto en el mismo build.

**Lectura:** las tres semillas quedan entre 0,557 y 0,568 nats/token por debajo del trigrama, más del doble del margen exigido (0,25). La desviación entre semillas (0,006 en test) es menor que el error estándar de cada evaluación, y no hay diferencia apreciable entre la semilla de CPU y las de GPU.

Plataforma de las muestras: Linux x86_64; binario `./target/release/auralis`.
