# Deserción interanual en servicios educativos del Perú: XGBoost y Random Forest

Código y resultados del trabajo de investigación "Evaluación retrospectiva de la deserción interanual en servicios
educativos del Perú mediante XGBoost y Random Forest". Universidad de Lima, Facultad de Ingeniería, Carrera de
Ingeniería de Sistemas, 2026.

Autores: Luis Felipe Escobar Leaño y Rodrigo Alonso Tello Vera.
Asesora: Lourdes Ramirez Cerna.

## Estructura

```
codigo/
  notebooks_originales/            Etapa 1: preprocesamiento y modelamiento con XGBoost
  flujo_principal/                 Preparación de bases, entrenamiento, predicción y evaluación
  clasificacion_secundaria_eba/    Etapa 2: clasificación binaria por grupo (Secundaria y EBA)
  mejora_clasificacion_20261127/   Calibración, umbral, correlaciones e importancia de variables
  mejora_asesor_20261128/          Comparación de modelos alternativos y variables de edad y contexto
  implementaciones_originales/     Programas de versiones anteriores
resultados/                        Métricas, selecciones, intervalos bootstrap e informes
```

No se incluyen datos, predicciones por fila ni modelos entrenados.

## Datos

Registros administrativos públicos, agregados por servicio educativo, grado y año:

- Ministerio de Educación del Perú, ESCALE: matrícula, repetición, deserción y Censo Educativo. https://escale.minedu.gob.pe/
- Plataforma Nacional de Datos Abiertos: datos del SIAGIE. https://www.datosabiertos.gob.pe/
- Instituto Nacional de Estadística e Informática: pobreza monetaria, PBI y población. https://www.inei.gob.pe/

## Requisitos

Python 3.13, scikit-learn 1.9.1, LightGBM 4.7.0, NumPy 2.5.4 y pandas 3.1.1.

```
python -m pip install -r codigo/requirements_clasificacion.txt
```

## Ejecución

```
python -B codigo/mejora_asesor_20261128/experimento.py --poblacion ambas
python -B codigo/mejora_asesor_20261128/analisis_complementario.py
```

Los programas usan la estructura de carpetas del proyecto (02_bases_procesadas y 04_resultados) con los datos de las
fuentes indicadas.

## Evaluación

Cada modelo se entrena con los años anteriores y se valida en 2021 y 2022. La selección, la calibración y el umbral se
fijan antes de evaluar 2023. Los intervalos de confianza de 95 % se calculan con 1,000 remuestreos por servicio.

## Uso de inteligencia artificial

Los archivos desarrollados con asistencia de inteligencia artificial llevan una línea de aviso al inicio. Los prompts
utilizados están en PROMPTS_IA.md.
