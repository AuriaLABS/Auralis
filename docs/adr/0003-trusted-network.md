# ADR 0003 — Red de confianza

- Status: Accepted
- Date: 2026-12-27
- Decided by: Víctor (mantenedor): «ok confianza»
- Related: ROADMAP.md (frente Red distribuida D1–D5, decisiones abiertas 3 y 4),
  ADR 0002 (contrato numérico)

## Contexto

El roadmap dejaba abierto si el entrenamiento distribuido (D2, D3) sería solo
con máquinas propias y de colaboradores conocidos, o abierto a cualquier nodo
una vez exista la prueba de aprendizaje (D4).

Hoy hay una sola máquina. Con unas pocas máquinas propias o de gente conocida
se puede probar todo lo que importa: LAN (D1), internet doméstico (D2) y nodos
que entran y salen (D3). Una red abierta exigiría antes verificar el trabajo
de cada nodo, resistir identidades falsas y agregar de forma robusta frente a
nodos maliciosos: meses de trabajo que protegen la red pero no mejoran el
modelo.

## Decisión

**La red de Auralis es de confianza:** solo entran nodos cuya clave ha
autorizado el mantenedor: máquinas propias y máquinas alquiladas (GPU en la
nube) bajo nuestro control.

## Consecuencias para el diseño

- **Lista de claves autorizadas.** Cada nodo tiene una clave; el coordinador
  solo acepta nodos de la lista. Revocar es quitar la clave.
- **Mensajes autenticados y firmados desde D1**, también en LAN, versionados
  por huella (código, configuración, manifest del dataset). Cuesta poco y evita
  rehacer el transporte si algún día se abre la red.
- **El coordinador asigna los datos** por huella del manifest. No es una
  defensa contra nodos maliciosos sino reproducibilidad: cualquier
  contribución se puede repetir.
- **Sin agregación robusta ni resistencia sybil** por ahora. Un nodo de la
  lista se considera honesto; los fallos se tratan como fallos, no como
  ataques (D3).
- **Máquinas alquiladas.** Cada instancia recibe su clave al arrancar y se
  revoca al liberarla. Las instancias interrumpibles (*spot*) hacen de D3
  (entrar, salir y recuperarse) un requisito práctico, no un extra.
- **D4 (prueba de aprendizaje) pasa a opcional.** Sigue siendo útil para
  detectar nodos con hardware o builds defectuosos, pero no bloquea D2 ni D3.

## Revisión futura

Sin incentivos (decisión 4 del roadmap, 2026-12-28). Si algún día se abre la red, D4, la agregación robusta y la
resistencia sybil serán requisitos previos.
