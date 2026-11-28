# Prompts de inteligencia artificial utilizados

Documento exigido por la plantilla del curso y por el art. 19 del Reglamento para el Uso Responsable de
Herramientas Basadas en Inteligencia Artificial de la Universidad de Lima.

## Etapa 2: alternativas sugeridas en la asesoría (28/11/2026)

- **Herramienta:** Claude Code (Anthropic), modelo Claude Opus 5.5.
- **Archivos:** `codigo/mejora_asesor_20261128/experimento.py` y `codigo/mejora_asesor_20261128/analisis_complementario.py`
  (marcados con `[ASISTENCIA DE IA]`).
- **Uso:** diseño y ejecución del experimento comparativo con el mismo protocolo temporal de la clasificación vigente,
  análisis complementarios (bootstrap, descomposición de variables e importancia por bloques) y redacción de los
  apartados nuevos del artículo.

Prompts de los autores, en el orden en que se dieron:

1. Recomendaciones de la asesoría transmitidas a la herramienta: «Outliers», «Variantes de Random Forest», «SVM»,
   «Twin SVM (gemelos)», «Bosque de aislamiento», «One-class SVM».
2. «¿Los resultados no son muy bajos?»
3. «Sí, haz lo que sea necesario mientras sea válido que pueda mejorar los resultados.»
4. «¿Crees que puedas ir modificando el documento para ser enviado? Resalta los últimos cambios que hagas.»
   Elección del enfoque: mantener el estudio XGBoost y añadir la clasificación binaria con Random Forest como etapa nueva.
5. «¿Puedes hacer todo eso, lo que falta?» (completar pendientes y publicar el código en este repositorio).

Restricciones aplicadas a la herramienta: no usar información del desenlace del año como predictor, fijar la selección,
la calibración y el umbral con 2021–2022 antes de calcular 2023, no eliminar casos ni modificar etiquetas para mejorar
métricas y conservar sin cambios los resultados anteriores.

## Etapa 1 y código anterior

PENDIENTE DE LOS AUTORES: indicar la herramienta, la versión y los prompts utilizados en los cuadernos y programas
anteriores (`codigo/notebooks_originales/`, `codigo/implementaciones_originales/`, `codigo/clasificacion_secundaria_eba/`,
`codigo/mejora_clasificacion_20261127/`).
