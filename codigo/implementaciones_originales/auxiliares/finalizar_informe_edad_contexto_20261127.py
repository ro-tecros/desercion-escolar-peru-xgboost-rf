from pathlib import Path
import json
import hashlib
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resultados_modelamiento_s2/prueba_edad_contexto_20261127'
SRC=ROOT/'ampliacion_fuentes_20261127'
protocol=json.loads((OUT/'protocolo_antes_ajustes.json').read_text(encoding='utf-8'))
s=json.loads((OUT/'resumen_resultados_usuario.json').read_text(encoding='utf-8'))
audit=json.loads((SRC/'validacion_desercion_cohorte2023/resumen_concordancia_oficial_2023.json').read_text(encoding='utf-8'))
m=pd.read_csv(OUT/'metricas_anuales_y_conjuntas.csv',sep=';')
body=f'''APORTE DE EDAD Y CONTEXTO HISTÓRICO. EVALUACIÓN 2021–2023

RESULTADO
El mayor R² conjunto de esta comparación es {s['R2_mayor']:.6f}, de C78. Sigue siendo bajo. El error total disminuye ligeramente, pero aumenta el error en los ceros. Ninguna variante cumple el criterio fijado de menor RMSE, MAE no mayor y RMSE en ceros no mayor en cada uno de los tres años. No se sustituyó automáticamente la referencia C55.
Se conservaron las 219.950 filas de evaluación por receta y todas las respuestas. Se entrenaron nueve modelos nuevos y se reprodujeron tres controles anuales guardados. No se entrenó ni evaluó una cohorte 2024.

MÉTRICAS
Errores en puntos porcentuales. R² sin unidad. Cada año se predice con un modelo ajustado con 2015 hasta el año anterior.
{m[['modelo','periodo','n','R2','RMSE_pp','MAE_pp','RMSE_ceros_pp','SD_pred_ceros_pp','RMSE_positivos_pp']].to_string(index=False)}

DATOS INCORPORADOS
1. Censos educativos oficiales de 2015–2023. Se conservaron los archivos ZIP, sus diccionarios, esquemas, URL y SHA256. En Secundaria, C201 de 2022–2023 describe turnos, no edades: no se interpretaron los códigos 01/02/03 como años de edad.
2. SIAGIE 2021–2023, con diccionario y metadatos de la edición 2025. Su matrícula agregada coincide exactamente con la base en todos los servicios de los tres años evaluados. No incluye grado ni identificador longitudinal individual.
3. Edad del servicio: proporciones de edades ≤12, ≥16, ≥18 y ≥20, y proporción con edad conocida. Se usan Censo 2015–2020 y SIAGIE 2021–2023. El solapamiento 2021 presenta diferencias entre cortes: la diferencia absoluta mediana de matrícula es dos alumnos y el percentil 95 es 26. No se forzó su igualdad ni se ajustó un puente usando respuestas de prueba.
4. Historia por grado: última composición de edad observada estrictamente antes del año predicho en Censo 2015–2021. Se calcula la proporción con al menos uno y dos años por encima de la edad normativa 12–16. El umbral de dos años corresponde al indicador de atraso escolar; el de un año se presenta como rezago adicional. Para 2023 la última composición censal por grado suele ser de 2021. Esa brecha se conserva; no se inventan edades actuales ni se simulan alumnos individuales.
5. Contexto previo: departamento, provincia, distrito, dependencia de gestión y área de un archivo censal anterior. Son categorías, no magnitudes numéricas. AREA_SIG, AREA_MED y AREA_CENSO mantienen sus etiquetas de fuente y no se equiparan sin acreditar definiciones. No se reutilizó la geografía del padrón 2025 como si fuera histórica.
Los intervalos censales de edades mayores se usan únicamente en umbrales que cubren todo el intervalo; no se imputan edades puntuales. Edad vacía o cero en SIAGIE se refleja como edad no utilizable, conservando la matrícula y la fracción de edad conocida. No se eliminaron filas del modelado por esa condición.

COMPROBACIÓN ADICIONAL DEL OBJETIVO 2023
Se contrastó la publicación distrital oficial del desenlace de la cohorte 2023, que observa el retorno en 2024, con corte al 27 de enero de 2025. Este contraste no añade observaciones predictoras ni una cohorte de evaluación 2024.
Matrícula nacional: {audit['matricula_base_total']:,} en ambas fuentes. Desertores: {audit['desertores_base_total']:,} en nuestra base y {audit['desertores_oficial_total']:,} en la publicación. Hay diferencia de cortes y agregación; no se corrigieron etiquetas a partir de esa discrepancia.
Distritos con N y D coincidentes: {audit['distritos_N_y_D_iguales']} de {audit['distritos_comparables']} comparables. La publicación tiene {audit['distritos_cero_oficial']} distritos con cero desertores; ninguno presenta desertores positivos en nuestra agregación. Quedaron {audit['servicios_sin_geo_censal2023']} servicios sin cruce territorial censal de 2023, que se conservan en el modelado.
Es concordancia entre publicaciones de origen SIAGIE común. No constituye una validación individual independiente ni prueba que todos los ceros reflejen un seguimiento completo. Se conservan las discrepancias y los límites del cruce para consulta.

MODELADO Y CONTROL
C62 añade contexto previo a las 55 entradas de referencia. C73 incorpora además edad y cobertura previas. C78 incorpora también composición de edad contemporánea del servicio.
Se mantuvo la receta C55: pérdida cross_entropy, raíz de N normalizada como peso, 425 árboles, 15 hojas, tasa de aprendizaje 0,04, mínimo 100 observaciones por hoja, L2=20, fracción de columnas 0,8, semilla 42 y dos hilos. No se usó eval_set ni selección de iteraciones con los años evaluados. Los estados finales contemporáneos (aprobación, retiro, fallecimiento, etc.) no son X.
Vocabularios aprendidos solo en entrenamiento, categorías futuras desconocidas como ausentes, categoría explícita para contexto faltante y tratamiento nativo de faltantes numéricos. Se verificó recarga exacta y que alterar las respuestas evaluadas no cambia las predicciones.
La base conserva todos los registros de Secundaria de 2015–2023; los 20.450 registros de EBA permanecen en la fuente auditada y requieren un experimento separado.

INCERTIDUMBRE Y CEROS
Se entregan 1.000 réplicas pareadas por servicio para diferencias de R², RMSE, MAE y RMSE en ceros, manteniendo juntos los grados y años del mismo servicio. Los intervalos son condicionales a los ajustes; no incluyen incertidumbre de selección, reentrenamiento, shocks anuales ni corrección por comparaciones múltiples.
Los años ya se habían explorado: esta prueba es retrospectiva y no un nuevo holdout. La edición SIAGIE 2025 no demuestra disponibilidad prospectiva de esa versión para 2021–2023. Las fechas internas de los ZIP aportan trazabilidad, sin certificar por sí solas toda publicación.
En los ceros, MSE = media(predicción)² + varianza(predicción). La identidad se comprobó en cada receta. No demuestra sesgo causal ni implica que toda media condicional positiva sobre un cero observado sea incorrecta.
Se entrega error por tamaño de matrícula y ponderado por alumnos. Cambiar unidad, ponderación o suavizar el objetivo define otro problema y no se presenta como mejora directamente comparable.

SEGUIMIENTO PENDIENTE
Los archivos agregados no permiten confirmar retorno individual en t+1. Se prepararon una selección de casos y una solicitud de seguimiento seudonimizado, sin enviarla. Se necesitan cobertura, cortes, traslados y reglas sobre fallecimiento y conclusión de quinto, incluida promoción guiada 2020–2022. No se reemplazaron ceros, no se imputó el desenlace ni se excluyeron casos por el error de un modelo.

BIBLIOGRAFÍA APLICADA
'''
for r in protocol['bibliografia']:body+=f"{r['titulo']}. {r.get('anio','')}. {r['url']}\nAplicación: {r['aplica']}\n\n"
body+='Validación distrital del objetivo 2023: https://www.datosabiertos.gob.pe/dataset/tasa-y-n%C3%BAmero-de-desertores-en-educaci%C3%B3n-primaria-y-secundaria-20232024. Diccionario y metadatos descargados, corte 27/01/2025.\n'
(OUT/'INFORME_EDAD_CONTEXTO.txt').write_text(body,encoding='utf-8')
put=lambda p,o:p.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')
put(OUT/'verificacion_visual.json',{'figuras_revisadas':2,'legendas_y_ejes_legibles':True,'sin_recortes_observados':True})
with (OUT/'manifest_sha256.json').open(encoding='utf-8') as f:manifest=json.load(f)
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for p in [OUT/'INFORME_EDAD_CONTEXTO.txt',OUT/'verificacion_visual.json']:manifest['archivos'][p.name]=digest(p)
manifest['scripts']={n:digest(ROOT/n) for n in ['obtener_fuentes_edad_20261127.py','edad_censal_historica_20261127.py',
    'preparar_aporte_edad_20261127.py','contexto_censal_previo_20261127.py','probar_edad_contexto_2021_2023.py','evaluar_edad_contexto_2021_2023.py']}
put(OUT/'manifest_sha256.json',manifest)
print('Informe final actualizado con el contraste oficial y la revisión visual.')
