# Auralis Chat

Una interfaz en español con conversaciones guardadas en el navegador, búsqueda,
chats temporales, exportación a Markdown, tema oscuro y adjuntos de texto. El
dictado es opcional y el navegador puede procesarlo con un servicio externo.

## Probar la interfaz sin instalar Auralis

Ejecuta desde la raíz del proyecto y abre [el chat local](http://127.0.0.1:8080/).

```bash
python3 -m http.server 8080 --bind 127.0.0.1 --directory web/dist
```

En Windows sustituye `python3` por `py -3`. La demostración ofrece ejemplos
preparados y un resumen por extracción. La opción **Cargar un checkpoint en
el navegador** lee un [checkpoint compatible](C1.md) en la memoria del navegador. Los pesos
no se incluyen en el repositorio. El modo de demostración no envía mensajes
al modelo. La conversación temporal se descarta al salir de ella.

Para usar un checkpoint de otra arquitectura, sigue las instrucciones de
la sección siguiente. El navegador y el servidor de Rust son alternativas.
El historial se almacena por dirección y navegador. Usa un perfil de
confianza y activa el modo temporal antes de incluir datos privados.

## Auralis web con un checkpoint local

Esta modalidad usa el ejecutable de [Auralis](https://github.com/AuriaLABS/Auralis)
en tu equipo. El servidor escucha en [127.0.0.1:8765](http://127.0.0.1:8765/)
y entrega la interfaz de `web/dist/` y las respuestas del modelo en el mismo
origen. No requiere claves de API.

Necesitas Python 3.10 o posterior, un navegador y un binario de Auralis
con el comando `sample`. Para compilar el binario desde el repositorio
también necesitas Rust estable con Cargo. El servidor usa la biblioteca
estándar de Python.

## Arranque en Windows

Abre PowerShell en la raíz del repositorio. Si recibiste la interfaz en un ZIP,
coloca la carpeta `web` junto a `Cargo.toml`. Cambia la ruta de ejemplo por el
checkpoint que quieras usar.

```powershell
cargo build --release --bin auralis
py -3 web\server.py --bin .\target\release\auralis.exe --checkpoint "C:\Modelos\auralis.bin"
```

## Arranque en Linux

Desde la raíz del repositorio, indica la ruta de tu checkpoint.

```bash
cargo build --release --bin auralis
python3 web/server.py --bin ./target/release/auralis --checkpoint "$HOME/modelos/auralis.bin"
```

Si ya tienes el binario, omite la compilación y apunta `--bin` a su ruta.
Puedes repetir `--checkpoint` para ofrecer varios modelos.
Mantén el archivo `.architecture` junto al checkpoint si el entrenamiento lo creó.
Por ejemplo, `auralis.bin` y `auralis.bin.architecture` van juntos.
Conserva el checkpoint fuera de `web/dist/`.

El servidor prueba una generación de un token con cada `--checkpoint` antes de
anunciar la dirección. Abre **[http://127.0.0.1:8765/](http://127.0.0.1:8765/)**
en el mismo equipo. Para detenerlo, pulsa Ctrl+C en la terminal. Añade
`--port 8766` si el puerto está ocupado.

## Probar los modelos de cada entrenamiento

Con `--runs` el servidor recorre una carpeta de entrenamientos y ofrece cada
checkpoint `.bin` que tenga su `.architecture` al lado. Omite las carpetas
`dry/` de `scripts/ab_vocab.sh`. La carpeta se vuelve a recorrer en cada
consulta, así que los modelos nuevos aparecen sin reiniciar.

```bash
python3 web/server.py --bin ./target/release/auralis --runs runs
```

- El selector de modelo muestra el nombre relativo (`ab-vocab/m8000-tied/seed-1`
  para `runs/ab-vocab/m8000-tied/seed-1/model.bin`), los parámetros, la forma,
  el vocabulario, si los embeddings son compartidos, los bits por carácter de
  la última validación de `curve.tsv` y si el entrenamiento terminó.
- El botón ⇆ marca otros modelos para comparar. Cada mensaje se envía al modelo
  elegido y después a los marcados, y cada respuesta lleva su nombre y su tiempo.
  Cada modelo ve solo sus propias respuestas anteriores.
- El modo **Completar texto** (en Herramientas o en Ajustes) envía tu texto tal
  cual, sin las etiquetas `Usuario:` y `Auralis:`. Es la forma justa de probar
  modelos que solo han aprendido a continuar texto.
- Cuando el entrenamiento guarda un checkpoint nuevo, el servidor lo vuelve a
  leer. Si el archivo cambió hace menos de 3 segundos responde 503 y pide
  esperar, porque puede estar a medio escribir.
- Las generaciones usan la CPU, una cada vez. Pueden ralentizar un poco un
  entrenamiento que esté en marcha en el mismo equipo.

## Prueba sin pesos entrenados

Para verificar la conexión puedes crear un checkpoint diminuto en un directorio
nuevo. El entrenamiento con cuatro pasos sirve solo para comprobar el circuito.
Usa una ruta nueva porque `train-fresh` sobrescribe su destino.

```bash
cargo run --release --bin auralis -- train-fresh 4 prueba-web.bin 7 1 1
```

En la orden de arranque cambia el valor de `--checkpoint` por `prueba-web.bin`.
El resultado generado tendrá calidad experimental. Un modelo entrenado para
continuar texto puede imitar el diálogo y aun así perder el hilo o fallar al
seguir instrucciones.

## Comportamiento del servidor

- `GET /api/status` informa de la disponibilidad y el nombre del modelo
  predeterminado: el primer `--checkpoint`, o el guardado más reciente.
- `GET /api/models` lista los modelos con su ficha y el predeterminado.
- `POST /api/chat` requiere JSON y un encabezado `Origin` del mismo origen.
  Acepta hasta 40 mensajes con los roles `user` y `assistant`. El último debe
  ser del usuario. Admite 16 000 caracteres por mensaje y 256 KiB por petición.
- `model` elige el modelo por su nombre de `/api/models`; sin él se usa el
  predeterminado. Un nombre desconocido devuelve 404.
- Como `src/agent.rs`, toma el final del diálogo con sus etiquetas y añade
  `Auralis: `: 400 caracteres con contexto de 128 tokens y 3 caracteres por
  token en modelos mayores, hasta 4000. El modelo aplica además su ventana.
- Con `"mode": "complete"` el campo `prompt` sustituye a `messages` y se envía
  sin etiquetas. La continuación conserva su espacio inicial.
  El historial visible puede ser mucho más largo que el contexto efectivo.
- `max_tokens` admite 1–512, con 96 por defecto. `temperature` admite 0–2,
  con 0,7 por defecto. Cero solicita selección determinista mediante el umbral
  de `sample_logits`.
- El servidor llama a `auralis sample` por cada turno y devuelve la continuación
  completa. Elimina el prefijo que el tokenizador reproduce y comprueba el
  formato de la salida. Se aceptan AURLIS02 y AURLIS03. Se rechazan
  vocabularios con entradas superiores a 16 KiB o cabeceras de más de 16 MiB.
- Solo procesa una generación simultánea. Si el navegador cancela la espera,
  el proceso en curso puede seguir hasta terminar o agotar el límite.
  El tiempo predeterminado es 120 segundos. Puedes aumentarlo hasta 600
  con `--timeout 300`, por ejemplo, o pedir menos tokens.

La petición de ejemplo

```json
{"messages":[{"role":"user","content":"Escribe una frase sobre la lluvia."}],"max_tokens":96,"temperature":0.7}
```

recibe un objeto con los campos `text`, `model` y `ms`. Los errores devuelven un estado HTTP
4xx o 5xx y el campo `error`.

## Privacidad y pruebas

El servidor es para uso individual en el equipo local. Utiliza únicamente
binarios y pesos de confianza. Mantén el servicio en loopback y evita exponerlo
mediante un proxy público. El servidor no escribe conversaciones en disco.
El texto reciente se pasa al ejecutable como argumento y puede ser visible en
la lista de procesos del equipo.

Desde la raíz del repositorio, las pruebas del servidor funcionan con un
ejecutable simulado y sin descargar pesos.

```bash
python3 -B -m unittest discover -s web -p "test_server.py" -v
```

En Windows sustituye `python3` por `py -3`.

El comando `cargo test --test web_chat` en Linux requiere Python 3.10+ y
verifica además un paso de entrenamiento, la carga y la respuesta HTTP
con el ejecutable real. Si Node 20+ está disponible también compara una
continuación determinista de C1 con el mismo ejemplo sintético en Rust y JS.

Las fuentes DM Sans se sirven localmente bajo la [licencia OFL](dist/OFL.txt).
