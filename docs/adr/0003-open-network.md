# ADR 0003 — Red abierta

- Status: Accepted
- Date: 2026-12-27
- Decided by: Víctor (mantenedor): «red abierta»
- Related: ROADMAP.md (frente Red distribuida D1–D5, decisiones abiertas 3 y 4),
  ADR 0002 (contrato numérico)

## Contexto

El roadmap dejaba abierto si el entrenamiento distribuido (D2, D3) sería solo
con máquinas propias y de colaboradores conocidos, o abierto a cualquier nodo
una vez exista la prueba de aprendizaje (D4).

## Decisión

**La red de Auralis será abierta:** cualquier máquina podrá aportar cómputo,
sin necesidad de conocer ni de fiarse de su dueño.

Abrir exige poder comprobar el trabajo, así que el orden es técnico, no
de política:

1. D1–D3 se prueban con máquinas propias, que es lo que hay hoy.
2. Ningún nodo desconocido entra hasta que D4 funcione. D4 pasa de ser un
   hito más a ser **requisito de apertura**.
3. Todo lo que se diseñe desde D1 asume que el otro extremo puede mentir.

## Consecuencias para el diseño

- **Protocolo autenticado desde D1.** Cada nodo tiene una clave; todo mensaje
  va firmado y versionado (código, configuración y manifest del dataset por
  huella). En LAN también, para no rehacer el transporte al abrir.
- **El coordinador asigna los datos.** Los nodos no eligen qué entrenan:
  reciben shards del corpus público identificados por su huella en el
  manifest. Así se acota el envenenamiento de datos y se puede reproducir
  cualquier contribución.
- **Prueba de aprendizaje (D4) por recomputación por muestreo.** Un verificador
  repite al azar algunos tramos de una contribución y compara.
  - En CPU el resultado es bit a bit reproducible con el mismo build
    (ADR 0002), así que la comparación es exacta.
  - En GPU la numérica es tolerante (ADR 0002). Hará falta un criterio con
    tolerancia, o recomputar en el camino canónico de CPU los tramos
    muestreados. Se decide al diseñar D4, con medidas.
- **Agregación robusta en D2.** Las pseudo-gradientes de cada nodo se acotan
  y se descartan las anómalas antes de combinarlas, para que un nodo no pueda
  desviar el modelo aunque pase una verificación por muestreo.
- **Resistencia a identidades falsas (sybil).** Una red abierta necesita que
  crear identidades tenga coste: depósito, reputación o ambos. Esto conecta
  con la decisión abierta 4 (incentivos y PulseDAG), que sigue abierta.
- **Builds reproducibles.** Para comparar bits entre máquinas, el binario debe
  identificarse por su huella (`code_revision` en el manifest de cada run).
- **Solo datos públicos.** No se entrena con datos privados en la red abierta.

## Fuera de esta decisión

- Si los nodos reciben algo a cambio y si pasa por PulseDAG (decisión 4).
- Cuándo se abre en la práctica (decisión 5): no antes de D4.
- La licencia de los pesos (decisión 6).
