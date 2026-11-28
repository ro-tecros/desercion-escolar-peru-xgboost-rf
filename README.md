# Evaluación retrospectiva de la deserción interanual en servicios educativos del Perú mediante XGBoost y Random Forest

Código y resultados resumidos del trabajo de investigación para optar el Título Profesional de Ingeniero de Sistemas
(Universidad de Lima, Facultad de Ingeniería, Carrera de Ingeniería de Sistemas, 2026).

Autores: Luis Felipe Escobar Leaño y Rodrigo Alonso Tello Vera. Asesora: Lourdes Ramirez Cerna.

## Contenido

| Carpeta | Qué contiene |
|---|---|
| `codigo/notebooks_originales/` | Cuadernos de la etapa 1 (Seminario 2): `Preprocesamiento S2.ipynb` y `modelamiento S2.ipynb` (XGBoost: regresión, clases derivadas y clasificación directa), además de los cuadernos de exploración posteriores. |
| `codigo/flujo_principal/` | Preparación de bases, entrenamiento, predicción y evaluación portables. |
| `codigo/clasificacion_secundaria_eba/` | Etapa 2: clasificación binaria por grupo (al menos un desertor), Secundaria y EBA avanzado por separado. |
| `codigo/mejora_clasificacion_20261127/` | Calibración, umbral, correlaciones e importancia por permutación. |
| `codigo/mejora_asesor_20261128/` | Comparación de las alternativas sugeridas en la asesoría (variantes de Random Forest, Extra Trees, LightGBM, SVM, Twin SVM, Isolation Forest, One-Class SVM) y variables de edad y contexto geográfico. |
| `codigo/implementaciones_originales/` | Programas históricos de la investigación, conservados como trazabilidad. |
| `resultados/` | Tablas de métricas, selecciones fijadas antes de evaluar 2023, intervalos bootstrap, importancias e informes. No incluye predicciones por fila ni modelos entrenados. |

## Datos

Los datos no se incluyen por su tamaño (más de 300 MB). Son registros administrativos **públicos** y agregados por
servicio educativo, grado y año; no contienen información de estudiantes individuales:

- Ministerio de Educación del Perú, ESCALE: matrícula, repetición y deserción por servicio educativo; Censo Educativo
  (módulo Local Educativo y matrícula por edad). https://escale.minedu.gob.pe/
- Ministerio de Educación del Perú, datos abiertos del SIAGIE.
- Instituto Nacional de Estadística e Informática (INEI): pobreza monetaria, PBI y población.

## Ejecución

```bash
python -m pip install -r codigo/requirements_clasificacion.txt
python -B codigo/mejora_asesor_20261128/experimento.py --poblacion ambas
python -B codigo/mejora_asesor_20261128/analisis_complementario.py
```

Los programas esperan la estructura de carpetas de la entrega (`02_bases_procesadas/`, `04_resultados/`) con los datos
descargados de las fuentes indicadas. Versiones usadas en la etapa 2: Python 3.13, scikit-learn 1.9.1, LightGBM 4.7.0,
NumPy 2.5.4, pandas 3.1.1.

## Protocolo de evaluación

Validación temporal: cada modelo se entrena solo con años anteriores y se valida en 2021 y 2022; la selección (mayor AP
media), la calibración y el umbral se fijan antes de calcular 2023, que se usa como comparación retrospectiva.
Los intervalos de 95 % se obtienen con 1,000 remuestreos por servicio (cod_mod + anexo).

## Uso de inteligencia artificial

Las partes del código desarrolladas con asistencia de inteligencia artificial se señalan con un comentario
`[ASISTENCIA DE IA]` al inicio del archivo. Los prompts utilizados se documentan en [PROMPTS_IA.md](PROMPTS_IA.md).
