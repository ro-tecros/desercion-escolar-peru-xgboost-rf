"""Convierte la exploración actual en figuras y un informe previo al modelado."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from explorar_dataset_antes_modelar import ROOT, OUT, INFRA, LEVEL, YEAR, N, D, TARGET, sha256

BLUE, ORANGE, TEAL, GRAY = "#175B8F", "#C46B21", "#247C76", "#526171"
REFERENCES = [
    {"clave": "IBM_CRISP_DM", "referencia": "IBM. SPSS Modeler CRISP-DM Guide, capítulo Data Understanding.",
     "url": "https://www.ibm.com/docs/en/SS3RA7_19.0.0/pdf/ModelerCRISPDM.pdf",
     "sustenta": "Comprender calidad y distribución de los datos antes de su preparación y modelado."},
    {"clave": "NIST_Outliers", "referencia": "NIST/SEMATECH. e-Handbook of Statistical Methods, 1.3.5.17 Detection of Outliers.",
     "url": "https://www.itl.nist.gov/div898/handbook/eda/section3/eda35h.htm",
     "sustenta": "Distinguir anomalías de errores; investigar antes de eliminar. No se aplican aquí sus pruebas de normalidad a la tasa discreta."},
    {"clave": "PapkeWooldridge1996", "referencia": "Papke, L. E.; Wooldridge, J. M. (1996). Econometric methods for fractional response variables with an application to 401(k) plan participation rates. Journal of Applied Econometrics, 11(6), 619–632.",
     "url": "https://doi.org/10.1002/(SICI)1099-1255(199611)11:6%3C619::AID-JAE418%3E3.0.CO;2-1",
     "sustenta": "Modelos para una media fraccional que admiten respuestas en 0 y 1; no exige reemplazar extremos por epsilon."},
    {"clave": "PapkeWooldridge2008", "referencia": "Papke, L. E.; Wooldridge, J. M. (2008). Panel data methods for fractional response variables with an application to test pass rates. Journal of Econometrics, 145(1–2), 121–133.",
     "url": "https://doi.org/10.1016/j.jeconom.2008.05.009",
     "sustenta": "Tasas educativas y observaciones repetidas; el uso de árboles con rezagos es una adaptación predictiva, no un modelo causal de ese artículo."},
    {"clave": "Brown2008", "referencia": "Brown, L. D. (2008). In-season prediction of batting averages: A field test of empirical Bayes and Bayes methodologies. Annals of Applied Statistics, 2(1), 113–152.",
     "url": "https://doi.org/10.1214/07-AOAS138",
     "sustenta": "Estabilización de proporciones y uso explícito de denominadores. La aplicación educativa debe validarse con estos datos."},
    {"clave": "Roberts2017", "referencia": "Roberts, D. R. et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography, 40, 913–929.",
     "url": "https://doi.org/10.1111/ecog.02881",
     "sustenta": "Separación temporal y respeto por unidades repetidas; separar también la evaluación de servicios nuevos si ese es el uso."},
    {"clave": "KapoorNarayanan2023", "referencia": "Kapoor, S.; Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns, 4(9), 100804.",
     "url": "https://doi.org/10.1016/j.patter.2023.100804",
     "sustenta": "Auditar procedencia, preparación y disponibilidad de predictores, además del corte de etiquetas."},
    {"clave": "MINEDU2024", "referencia": "Candela Rojas, E. C.; Centeno Guzmán, C. D.; Aquino Baldeón, S. A. (2024). Alerta Escuela: metodología para el cálculo del riesgo de deserción interanual en el Perú con Machine Learning. MINEDU.",
     "url": "https://repositorio.minedu.gob.pe/handle/20.500.12799/10990",
     "sustenta": "Antecedente de historia administrativa; su clasificación individual difiere de esta regresión por servicio y grado."},
    {"clave": "Gneiting2011", "referencia": "Gneiting, T. (2011). Making and Evaluating Point Forecasts. JASA, 106(494), 746–762.",
     "url": "https://doi.org/10.1198/jasa.2011.r10138",
     "sustenta": "MSE/RMSE evalúan la media; MAE evalúa la mediana. Seleccionar pérdida y métricas conforme al objetivo."},
]


def read(prefix):
    return pd.read_csv(next(OUT.glob(prefix + "_*.csv")), sep=";", encoding="utf-8-sig")


def save(fig, name, caption):
    fig.text(.055, .025, caption, fontsize=9, color=GRAY, va="bottom")
    fig.savefig(OUT / name, dpi=170, facecolor="white")
    plt.close(fig)


def make_figures():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.labelcolor": GRAY})
    annual = read("10")
    sec = annual.loc[annual[LEVEL].eq("Secundaria")].sort_values(YEAR)
    eba = annual.loc[~annual[LEVEL].eq("Secundaria")].sort_values(YEAR)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    fig.subplots_adjust(left=.075, right=.97, bottom=.22, top=.82, wspace=.3)
    fig.suptitle("Primero definir la población que se quiere predecir", x=.055, ha="left", fontsize=16, fontweight="bold", y=.96)
    axes[0].bar(sec[YEAR], sec.filas / 1000, color=BLUE, label="Secundaria")
    axes[0].bar(eba[YEAR], eba.filas / 1000,
                bottom=sec.set_index(YEAR).loc[eba[YEAR], "filas"].to_numpy() / 1000,
                color=ORANGE, label="EBA avanzado")
    axes[0].set(title="Cobertura observada", xlabel="Año", ylabel="Miles de registros de servicio y grado", xticks=sec[YEAR])
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend(frameon=False, loc="upper left")
    for subset, color, label in [(sec, BLUE, "Secundaria"), (eba, ORANGE, "EBA avanzado")]:
        axes[1].plot(subset[YEAR], subset.tasa_ponderada_pp, marker="o", color=color, label=label)
    axes[1].set(title="Tasas diferentes entre niveles", xlabel="Año", ylabel="Σ desertores / Σ matrícula (%)", xticks=sec[YEAR], ylim=(0, 25))
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=.15)
    save(fig, "01_poblaciones_y_tasas.png", "Fuente: archivos actuales, sin imputación. EBA solo aparece desde 2020; su ausencia anterior no es tasa cero.\nLas sumas entre años son matrículas acumuladas, no personas únicas. 2024 carece de etiqueta completa y se excluye.")

    denominator = read("15")
    hist = read("14").query("d_niv_mod == 'Secundaria'").groupby("intervalo_target", sort=False).filas.sum()
    hist = hist.reindex(["0", "(0,5%]", "(5%,10%]", "(10%,20%]", "(20%,100%]"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4))
    fig.subplots_adjust(left=.055, right=.97, bottom=.27, top=.8, wspace=.4)
    fig.suptitle("Los extremos dependen también del tamaño del grupo", x=.055, ha="left", fontsize=16, fontweight="bold", y=.96)
    axes[0].bar(range(len(hist)), hist.to_numpy() / hist.sum() * 100, color=BLUE)
    axes[0].set(xticks=range(len(hist)), xticklabels=["0", "0–5", "5–10", "10–20", ">20"], xlabel="Tasa de deserción (%)", ylabel="Porcentaje de registros", title="Muchos ceros")
    axes[0].text(.98, .92, f"Ceros: {hist.iloc[0]/hist.sum()*100:.2f} %", ha="right", transform=axes[0].transAxes, color=BLUE, fontweight="bold")
    axes[1].bar(denominator.estrato_matricula, denominator.ceros_pct, color=TEAL)
    axes[1].set(xlabel="Estudiantes por registro", ylabel="Registros con tasa cero (%)", title="Ceros según denominador", ylim=(0, 100))
    axes[1].tick_params(axis="x", rotation=40)
    axes[2].bar(denominator.estrato_matricula, denominator.tasa100_filas, color=ORANGE)
    axes[2].set(xlabel="Estudiantes por registro", ylabel="Registros con tasa de 100 %", title="Concentración de los extremos")
    axes[2].tick_params(axis="x", rotation=40)
    pct = denominator.iloc[0].tasa100_filas / denominator.tasa100_filas.sum() * 100
    axes[2].text(.98, .92, f"{pct:.2f} % con N ≤ 5", ha="right", transform=axes[2].transAxes, color=ORANGE, fontweight="bold")
    save(fig, "02_ceros_extremos_y_denominador.png", "Secundaria, 2015–2023. Un caso cambia la tasa en 100/N puntos porcentuales; N=1 permite tasas de 0 % o 100 %.\nLos extremos aritméticamente válidos se conservan. Fuente: tablas 14 y 15; no se aplicó eliminación por IQR.")

    coverage = read("04").query("d_niv_mod == 'Secundaria'")
    matrix = coverage.pivot(index="variable", columns=YEAR, values="observados_pct").reindex(INFRA)
    labels = ["Saneamiento físico legal", "Acceso a internet", "Tres servicios básicos", "Estado de SSHH",
              "Carpetas", "Pizarras", "Abastecimiento de agua", "Abastecimiento de electricidad", "Conexión de desagüe", "Conectividad"]
    fig, ax = plt.subplots(figsize=(12, 6.8))
    fig.subplots_adjust(left=.27, right=.92, bottom=.17, top=.84)
    fig.suptitle("Faltante no equivale a ausencia del servicio", x=.055, ha="left", fontsize=16, fontweight="bold", y=.95)
    im = ax.imshow(matrix, vmin=0, vmax=100, cmap="Blues", aspect="auto")
    ax.set(xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
           yticks=range(len(labels)), yticklabels=labels, xlabel="Año censal")
    for i in range(len(matrix)):
        for j in range(len(matrix.columns)):
            value = matrix.iloc[i, j]
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", color="white" if value > 55 else GRAY, fontsize=9)
    fig.colorbar(im, ax=ax, pad=.025, shrink=.9, label="Observaciones comparables (%)")
    save(fig, "03_disponibilidad_infraestructura.png", "Secundaria. Se distinguen nulos, NO_RECOGIDO, SIN_REGISTRO_CENSAL y SIN_RESPUESTA (tabla 04).\nAño censal coincidente; la fecha histórica de publicación todavía debe verificarse para un pronóstico real.")

    history = read("18").query("d_niv_mod == 'Secundaria'").sort_values(YEAR)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.subplots_adjust(left=.08, right=.97, bottom=.19, top=.84, hspace=.52, wspace=.27)
    fig.suptitle("La distribución y la historia disponible cambian con el tiempo", x=.055, ha="left", fontsize=15, fontweight="bold", y=.96)
    series = [(sec.media_tasa_pp, "Media simple de tasas (%)", BLUE),
              (sec.ceros_pct, "Registros con tasa cero (%)", TEAL),
              (sec.repeticion_ponderada_pp, "Σ repetidores / Σ matrícula (%)", ORANGE),
              (100 * history.con_lag1_exacto / history.filas, "Registros con año anterior exacto (%)", BLUE)]
    for ax, (values, label, color) in zip(axes.flat, series):
        ax.plot(sec[YEAR], values, marker="o", color=color)
        ax.set(xticks=sec[YEAR], title=label, xlabel="Año")
        ax.tick_params(axis="x", rotation=45)
        ax.grid(axis="y", alpha=.18)
        ax.axvspan(2019.5, 2022.5, color="#E7E9EC", alpha=.5, zorder=0)
    save(fig, "04_cambios_temporales_y_panel.png", "Secundaria, archivos actuales. El sombreado 2020–2022 señala la salvedad del diccionario sobre promoción guiada.\nLa coincidencia temporal no demuestra causalidad. La primera fila observada de cada unidad carece de historia local.")


def make_report():
    manifest = json.loads((OUT / "manifest_exploracion_actual.json").read_text(encoding="utf-8"))
    checks = json.loads((OUT / "comprobaciones.json").read_text(encoding="utf-8"))
    levels, den, annual, hist, available = read("09"), read("15"), read("10"), read("18"), read("25")
    sec = levels.loc[levels[LEVEL].eq("Secundaria")].iloc[0]
    eba = levels.loc[~levels[LEVEL].eq("Secundaria")].iloc[0]
    oldyears = read("01")
    n2024 = int(oldyears.loc[oldyears[YEAR].eq(2024), "filas"].sum())
    ns100 = int(den.tasa100_filas.sum())
    small100 = int(den.iloc[0].tasa100_filas)
    no_measured = available.loc[available.ausente_completa_o_sin_medicion_comparable, "variable"].tolist()
    coverage = read("05")
    infra_missing = int(coverage.loc[~coverage.infra_observada, "filas"].sum())
    h19 = hist.loc[hist[LEVEL].eq("Secundaria") & hist[YEAR].eq(2019)].iloc[0]
    decisions = [
        {"hallazgo": "Poblaciones con cobertura y tasas diferentes", "evidencia": "09_resumen_por_nivel.csv; 10_serie_anual_por_nivel.csv", "decision": "Secundaria como experimento principal; EBA separado, con solo cuatro años completos", "referencias": ["IBM_CRISP_DM", "Roberts2017"]},
        {"hallazgo": "Etiqueta 2024 incompleta aunque contiene ceros", "evidencia": "01_fuente_por_anio_nivel.csv; diccionario Hoja 1 B56:B62", "decision": "Excluir 2024 de entrenamiento, evaluación y conteo de negativos; conservarlo únicamente como población sin etiqueta", "referencias": ["KapoorNarayanan2023"]},
        {"hallazgo": "Muchos ceros y extremos asociados a N pequeño", "evidencia": "11_respuesta_por_denominador.csv; 15_extremos_por_denominador.csv", "decision": "Conservar casos válidos y N; contrastar media fraccional, estabilización de historia y pérdida cuadrática. No diagnosticar ceros estructurales solo por su frecuencia", "referencias": ["NIST_Outliers", "PapkeWooldridge1996", "Brown2008"]},
        {"hallazgo": "Ausencia de medición y falta de coincidencia no son carencia física", "evidencia": "04_disponibilidad_infraestructura.csv; 05_cobertura_cruce.csv", "decision": "Cruce izquierdo por local/año; conservar marcadores distintos; imputación aprendida dentro de cada entrenamiento cuando el algoritmo la requiera", "referencias": ["IBM_CRISP_DM", "KapoorNarayanan2023"]},
        {"hallazgo": "Servicios y grados repetidos con cobertura previa desigual", "evidencia": "17_longitud_panel.csv; 18_historia_disponible_por_anio.csv", "decision": "Rezagos estrictamente anteriores con indicador de brecha; evaluar por tiempo y separar unidades sin historia", "referencias": ["Roberts2017", "PapkeWooldridge2008", "MINEDU2024"]},
        {"hallazgo": "Cambio de distribución y de repetición en años posteriores", "evidencia": "10_serie_anual_por_nivel.csv; 20_asociaciones_numericas_por_anio.csv", "decision": "Reportar cada año y no prometer estabilidad del aporte de repetidores; contraste con/sin esa variable", "referencias": ["Roberts2017"]},
        {"hallazgo": "Macrovariables repetidas por fila y padrón posterior", "evidencia": "08_fechas_padron.csv; 23_nacionales_unidad_anual.csv; 26_roles_y_disponibilidad.csv", "decision": "Núcleo de matrícula/historia separado del escenario retrospectivo con contexto; fechas de publicación pendientes", "referencias": ["KapoorNarayanan2023"]},
        {"hallazgo": "Media y mediana objetivo conducen a métricas distintas", "evidencia": "09_resumen_por_nivel.csv; comparación temporal con referencias simples", "decision": "RMSE como criterio principal para mejorar R² en las mismas filas; informar MAE, sesgo y errores por N/rango, con ponderación por estudiantes separada", "referencias": ["Gneiting2011"]},
    ]
    (OUT / "decisiones_eda.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(REFERENCES).to_csv(OUT / "bibliografia_y_alcance.csv", sep=";", index=False, encoding="utf-8-sig")
    text = f"""EXPLORACIÓN DE DATOS ANTES DEL MODELADO
Fecha de ejecución: {manifest['fecha_utc']}

Resultado principal
El manejo del dataset debe priorizar población comparable, fecha de disponibilidad y denominadores, antes de añadir algoritmos. La tasa es una respuesta agregada discreta y acotada, con abundantes ceros y observaciones repetidas. No hay evidencia aritmética que justifique borrar tasas extremas válidas. Se generaron 26 tablas y cuatro figuras desde los archivos actuales sin imputación ni entrenamiento.

1. Procedencia, unidad y alcance
Se reconstruyeron {manifest['filas_analiticas']:,} filas y 36 columnas de 2015–2023 usando el CSV sin imputar, las claves por fila y los conteos originales de alumnos. Una fila corresponde a cod_mod + anexo + nivel + grado + año; no a un alumno ni a una institución completa. Los códigos sirven para enlazar y agrupar, no como magnitudes numéricas.
Todas las {len(checks)} comprobaciones pasan: clave natural y huella únicas, cruce uno a uno con alumnos, conservación de filas, reconstrucción de numerador, denominador, tasa, repetición y retiro, límites aritméticos por sexo y coincidencia del año censal observado. Los archivos fuente y los notebooks originales conservan sus hashes. La suma de conteos coherentes no demuestra exclusión individual entre eventos; no hay identificadores de alumnos para verificarla.
El informe antiguo «Resumen exploracion y plan de modelamiento S2.md» describe otra versión: 643.922 filas con cruce interno e infraestructura posterior. No se debe citar esa cifra como cobertura de la base actual. Esta revisión conserva el documento antiguo y deja evidencia vigente aparte.

2. Definición y horizonte de la respuesta
Y_t = (desercion_solo1 + desercion_solo2 + retiro_y_desercion1 + retiro_y_desercion2) / (alumno1 + alumno2).
La falta de matrícula se conoce en t+1. El diccionario excluye fallecidos y egresados aprobados del último grado en desercion_solo y contiene una salvedad para la promoción guiada de 2020–2022. Fuente: Hoja de cálculo sin título.xlsx, Hoja 1 B55:B62. La extracción con coordenadas está en resultados_modelamiento_s2/mejora_bibliografica_20261126/diccionario_target_inspeccion.json.
Los {n2024:,} registros de 2024 tienen numerador cero, pero la entrega declara que no hay etiqueta completa. Se excluyen del aprendizaje y de la evaluación; no se interpretan como ausencia observada de deserción. «retiro_solo» identifica a quien retorna al año siguiente: su valor contemporáneo también revela información futura y se excluye de X.

3. Poblaciones que deben separarse
Secundaria: {int(sec.filas):,} filas, 2015–2023; media simple {sec.media_tasa_pp:.4f} %, razón de sumas {sec.tasa_ponderada_pp:.4f} %, ceros {sec.ceros_pct:.2f} %, mediana de matrícula {sec.mediana_matricula:.0f}.
EBA avanzado: {int(eba.filas):,} filas, únicamente 2020–2023; media simple {eba.media_tasa_pp:.4f} %, razón de sumas {eba.tasa_ponderada_pp:.4f} %, ceros {eba.ceros_pct:.2f} %.
La entrada de EBA cambia la mezcla. No comparar un R² conjunto posterior con un R² de secundaria anterior como si midieran la misma población. La razón de sumas pondera estudiantes; la media simple pondera registros. Las sumas de matrículas entre años no son personas únicas. Tablas 09–14 y figura 01.

4. Ceros, extremos y tamaño de grupo
En secundaria hay {ns100:,} tasas de 100 %; {small100:,} ({100*small100/ns100:.2f} %) corresponden a grupos de hasta cinco estudiantes. La desviación de las tasas es {den.iloc[0].desviacion_tasa_pp:.2f} puntos en N≤5, frente a {den.iloc[-1].desviacion_tasa_pp:.2f} puntos en N>100. Una única deserción modifica la tasa en 100/N puntos: 100 puntos con N=1, 20 con N=5 y 1 con N=100.
Decisión: mantener todas las etiquetas válidas, el denominador y los indicadores de historia. La señal IQR se aprendió en secundaria 2015–2018 y solo describe extremos; no se emplea para borrarlos. Con mediana cero y más de la mitad de tasas cero, la desviación absoluta mediana también es cero: un filtro basado en dividir por MAD sería inadecuado sin tratar esa degeneración. Isolation Forest y One-Class SVM no convierten rareza en error de medición. [NIST_Outliers]
Las tasas exactas en 0 y 1 desaconsejan una beta ordinaria sin adaptación. Una media fraccional admite esos límites; los modelos binomiales requieren declarar supuestos de independencia y heterogeneidad. La tabla 16 ilustra cuántos ceros podrían aparecer por N finito bajo p homogénea; no prueba inflación de ceros ni estima un techo del R². [PapkeWooldridge1996; Brown2008]

5. Faltantes y cruces
La base actual conserva {infra_missing:,} filas sin coincidencia censal local/año. No se perdieron en un cruce interno. Hay que distinguir: NO_RECOGIDO (pregunta no comparable/no recogida), SIN_REGISTRO_CENSAL (sin coincidencia), SIN_RESPUESTA o nulo (respuesta ausente), y una respuesta observada NO (carencia reportada). No deben rellenarse todas con «no tiene» ni con la moda global.
Durante 2015–2018 no hay medición comparable para: {', '.join(no_measured)}. El análisis de faltantes sobre un archivo ya imputado ocultaría este hecho. Cada corte debe aprender sus estadísticas y categorías únicamente con entrenamiento; conservar indicadores de motivo y aplicar el mismo transformador al año posterior. En árboles con tratamiento nativo se mantienen las ausencias compatibles; en SVM se imputan y escalan dentro del pipeline. Acceso a internet y conectividad se revisan por año (tabla 22); no se asume que siguen siendo duplicados a partir del informe antiguo.
Tablas 03–08, 21–25 y figura 03. El cruce usa año censal correcto; eso todavía no prueba la fecha de publicación necesaria para un pronóstico.

6. Panel, tiempo y disponibilidad
En 2019, {int(h19.con_historia_previa):,} de {int(h19.filas):,} grupos de secundaria tienen historia anterior; {int(h19.con_lag1_exacto):,} tienen exactamente t−1. «Último observado» y «año anterior» se guardan por separado. Los grupos nuevos necesitan referencia de grado/servicio o promedio previo, con indicador de ausencia. No se imputa la respuesta del año objetivo ni se incorpora al cálculo de sus rezagos.
La tasa, la fracción de ceros y la repetición cambian entre años. El periodo de promoción guiada coincide temporalmente con parte del cambio; no se atribuye causalidad. Las ocho variables nacionales tienen un solo valor por año: hay nueve pares anuales, no 660.154 observaciones temporales independientes. Sus correlaciones pueden reflejar tendencias. Los atributos de padrón actualizados después del periodo se separan de las entradas con un momento de observación compatible. Tablas 10, 17–26 y figura 04. [Roberts2017; KapoorNarayanan2023]

7. Secuencia de preparación y modelado derivada del diagnóstico
Primero fijar la unidad, la fórmula, la población y el momento de emisión. El escenario de matrícula t requiere haber observado matrícula t y disponer efectivamente de las etiquetas históricas; su publicación no está acreditada aquí. Hasta resolverlo, la evaluación se denomina retrospectiva.
Después preparar desde las fuentes sin imputar: claves preservadas, EBA separado, 2024 sin etiqueta fuera del aprendizaje, todos los casos válidos conservados, faltantes por motivo y transformación aprendida dentro de cada corte. Usar N y, como contraste, log1p(N); no transformar Y para elevar artificialmente R².
Luego establecer referencias simples (cero, media de entrenamiento, media del año previo y tasa histórica suavizada), antes de contrastar familias. Comparar con las mismas filas: (a) bosque/boosting con pérdida cuadrática sobre la tasa; (b) media fraccional para 0–1, con y sin ponderación por matrícula; (c) alternativa en dos etapas únicamente como hipótesis que debe ganar en validación. Los pesos N o raíz(N) cambian la influencia de los grupos y deben declararse; no sustituir métricas por estudiante por las métricas por registro. [PapkeWooldridge1996; Gneiting2011]
Priorizar ablaciones de entradas: núcleo matrícula/grado/historia; añadir repetición contemporánea condicionada a disponibilidad; después composición por sexo y, en escenario retrospectivo, contexto censal/padrón/macroeconomía. Así se distingue una mejora de datos de una mejora del algoritmo. [MINEDU2024; KapoorNarayanan2023]
Validar por origen temporal, no mezclando aleatoriamente años de los mismos servicios. Selección de referencia: entrenar 2015–2016 y validar 2017; entrenar 2015–2017 y validar 2018. Tanto las variables como los hiperparámetros se eligen dentro de desarrollo. 2019 y 2020–2023 ya se exploraron durante el trabajo previo: ningún resultado nuevo sobre esos años se presentará como prueba independiente. Confirmación final exige otra entrega compatible con etiquetas completas o evaluación prospectiva. [Roberts2017]
Usar RMSE por registro como criterio principal de comparación de medias; en una misma muestra, minimizar SSE mejora R². Informar también MAE, sesgo, métricas ponderadas separadas y errores por año, grado, departamento, N, rango de tasa y disponibilidad de historia. MAE y RMSE favorecen objetivos distintos; con muchos ceros, predecir siempre cero puede tener MAE competitivo y R² negativo. No prometer que todas las métricas suben simultáneamente. [Gneiting2011]

8. Qué se hizo y qué todavía no demuestra esta revisión
Se auditó todo el dataset, se recalcularon las asociaciones en su nivel correcto, se documentaron decisiones y se conservaron las fuentes. Esta exploración no entrena modelos ni certifica fechas de publicación. Las asociaciones no son efectos causales. Las métricas anteriores son evidencia exploratoria ya observada; no justifican por sí solas continuar una búsqueda ilimitada hasta encontrar un R² alto.

Reproducción
Desde la carpeta del proyecto:
tmp\\venv_mejora_modelo\\Scripts\\python.exe explorar_dataset_antes_modelar.py
tmp\\venv_mejora_modelo\\Scripts\\python.exe documentar_exploracion_actual.py
El cuaderno Exploracion de datos antes del modelado 20261126.ipynb abre las tablas verificadas y las figuras. Recalcular la exploración es opcional y no lanza entrenamientos.

BIBLIOGRAFÍA Y ALCANCE DE CADA CITA
"""
    text += "\n\n".join(f"[{r['clave']}] {r['referencia']}\n{r['url']}\nAlcance: {r['sustenta']}" for r in REFERENCES)
    (OUT / "INFORME_EXPLORACION_Y_TRATAMIENTO.txt").write_text(text + "\n", encoding="utf-8")
    return decisions


def main():
    manifest = json.loads((OUT / "manifest_exploracion_actual.json").read_text(encoding="utf-8"))
    assert all(sha256(OUT / name) == digest for name, digest in manifest["tablas_sha256"].items())
    make_figures()
    make_report()
    print("Informe, decisiones con referencias y cuatro figuras generados sin entrenamiento.")


if __name__ == "__main__":
    main()
