# Fuentes candidatas para C4 (multimodal)

Los datos de C4 se preparan ya, en paralelo con C2 (decisión de diciembre de
2026). No cuentan para C2 ni cambian su listón. Es una lista de candidatas,
no un manifest. Cada fuente que entre irá a un manifest multimodal
([mm-dataset.md](mm-dataset.md)) con su licencia, su procedencia y sus sha256.
Las cifras son las que publica cada fuente, revisadas en diciembre de 2026.

La política es la de C2 ([ROADMAP](../ROADMAP.md#c2--escribe-párrafos-en-español-y-otras-lenguas)),
que también permite usar modelos preentrenados con licencia que lo permita, con
tres reglas más para imagen y voz:

- **Exclusiones de IA también para imágenes:** `noimageai`, además de `noai`,
  `notrain`, `noml` y las reservas TDM. La página entera queda fuera.
- **Licencia por imagen cuando exista:** la de la página no basta si la
  imagen declara otra (Commons, metadatos IPTC/XMP). Se comprueba al
  descargarla, no al sacar el par.
- **Personas:** no se intenta identificar a nadie (Common Voice lo prohíbe en
  sus condiciones) y en las descripciones se borran correos, teléfonos, DNI e
  IBAN, como en el texto.

## Imagen y texto

| Fuente | Tamaño | Licencia | Notas |
|---|---|---|---|
| Pares propios de Auralis-Crawl (`pairs`) | 1 172 pares de 1 895 páginas en la primera prueba (1 048 en español, 93 en catalán) | La de cada página; solo 8 de los 1 172 vienen de páginas que la declaran | Texto escrito por personas (`alt`, `<figcaption>`), en las lenguas de C2. Respeta `noimageai`. Se pueden sacar también de Common Crawl |
| Wikimedia Commons | Por medir | Por fichero: dominio público, CC0, CC BY, CC BY-SA | Descripciones y pies multilingües escritos por personas, con la licencia de cada imagen en sus metadatos. La fuente con los derechos más claros para imágenes con texto en español |
| PD12M (`Spawning/PD12M`) | 12,4 M pares | Imágenes en dominio público o CC0; metadatos CDLA-Permissive-2.0 | Viene de Commons, de instituciones culturales y de iNaturalist. Los pies están en inglés y los ha generado un modelo: valen, porque se pueden usar modelos preentrenados (decisión de diciembre de 2026). Al fijarlo en un manifest hay que anotar qué modelo los generó y su licencia |

## Audio

| Fuente | Español | Licencia | Notas |
|---|---|---|---|
| Common Voice Scripted Speech 25.0 (`es`) | 2 275 h, 593 h validadas, 26 896 hablantes | CC0 | Voz leída. Hay más lenguas de C2 (el catalán es de las que más horas validadas tiene) y gallego (400 h). Las condiciones de descarga prohíben volver a alojar el conjunto e intentar identificar a los hablantes |
| Multilingual LibriSpeech (`spanish`) | Parte de unas 6 000 h en 7 lenguas distintas del inglés | CC BY 4.0 | Audiolibros de LibriVox, con español, portugués, francés e italiano |
| VoxPopuli (`es`) | 166 h transcritas | **Por confirmar**: la ficha de Hugging Face dice CC0 y otro trabajo la cita como CC BY-NC 4.0 | Intervenciones en el Parlamento Europeo. No entra hasta aclarar la licencia en el repositorio original |

## Vídeo

Después de imagen y audio, como dice el ROADMAP. Las candidatas se revisarán
entonces.

## Siguientes pasos

1. **Descarga de imágenes** con Auralis-Crawl, con las reglas del rastreo
   (robots.txt del host de la imagen, ritmo por sitio, TDM) y la licencia de
   cada imagen cuando la declare. Las imágenes se guardan reducidas.
2. **Pares de Commons**: medir cuántas imágenes tienen descripción en
   español y en las otras lenguas de C2, y con qué licencias.
3. **Manifest de audio** con Common Voice y MLS en español, con sus sha256.
4. Con modelos preentrenados permitidos: pies en español para imágenes que no
   lo tengan (PD12M, Commons) y transcripción automática de voz sin
   transcribir, anotando el modelo y su licencia.
