# Licencias de Auralis

Resumen práctico. El texto que vale es el de [LICENSE](LICENSE) y, para la
licencia comercial, el contrato que se firme.

## Código

- **Desde el 28 de diciembre de 2026: AGPL-3.0-only.** Puedes usar, estudiar,
  modificar y redistribuir el código. Si lo distribuyes modificado, o lo ofreces
  a otros como servicio por red, tienes que publicar tu código bajo la AGPL.
- **Licencia comercial.** Quien quiera integrar Auralis en un producto o
  servicio cerrado sin cumplir la AGPL puede pedir una licencia comercial a
  AuriaLABS (contacto: [@kalekoi](https://github.com/kalekoi) en GitHub).
- **Versiones anteriores.** Lo publicado hasta el commit `c31da60` incluido se
  publicó bajo MIT y sigue bajo MIT para quien lo obtuvo.
- **Titular.** Copyright (C) 2026 Víctor Hermida Prada (kalekói, AuriaLABS). Todo el código lo ha
  escrito el mantenedor o se ha generado a petición suya.
- **Dependencias.** Las dependencias de Rust son MIT, Apache-2.0 o BSD,
  compatibles con la AGPL. La fuente de `web/dist` va bajo SIL OFL
  ([OFL.txt](web/dist/OFL.txt)).

## Contribuciones

Para poder ofrecer la licencia comercial, AuriaLABS necesita los derechos de
todo el código. Solo se aceptan contribuciones externas si su autor cede o
licencia a AuriaLABS sus derechos, también para usos comerciales y bajo otras
licencias. Sin ese acuerdo por escrito, no se fusiona el PR.

## Pesos de los modelos

Los checkpoints de C1 y de los modelos siguientes son **privados**: no se
publican ni se adjuntan a las releases. Una release publica la evidencia de
evaluación y el hash del checkpoint elegido. Su uso por terceros, si lo hay, se
pacta por contrato.

## Datos

Los datos no forman parte del repositorio. Cada manifest de `data/` declara la
fuente y la licencia de su corpus (dominio público en C1; CC BY-SA, GFDL y
ODC-By en C2). Las fuentes candidatas y las descartadas, con su motivo, están en
[docs/c2-sources.md](docs/c2-sources.md) y [docs/c4-sources.md](docs/c4-sources.md).
