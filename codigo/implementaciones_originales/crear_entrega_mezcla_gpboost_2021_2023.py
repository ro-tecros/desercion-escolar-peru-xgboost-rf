"""Informe, figuras científicas y notebook ejecutado de la prueba anual."""
from __future__ import annotations

import argparse
import ast
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from probar_mezcla_gpboost_2021_2023 import ROOT, OUT, YEARS
from modelos_conteos_ceros import sha256, write

NOTEBOOK = ROOT / "Prueba mezcla y GPBoost 2021 2023 20261126.ipynb"
PRIMARY = ["C55_425", "Mezcla_75C55_25BB", "GPBoost_binomial_servicio", "GPBoost_gauss_busqueda_lineal"]
LABEL = {"C55_425": "C55 (425 árboles)", "Mezcla_75C55_25BB": "Mezcla 75/25",
         "BB_300": "Beta-binomial", "GPBoost_binomial_servicio": "GPBoost binomial",
         "GPBoost_gauss_servicio": "GPBoost gaussiano original", "GPBoost_gauss_busqueda_lineal": "GPBoost gaussiano con búsqueda de paso*", "C55_300_control": "C55 (300 árboles)",
         "Mezcla300_presupuesto_igual": "Mezcla 75/25 (300/300)"}
COLOR = dict(zip(PRIMARY, ["#243e5d", "#008577", "#ca6142", "#7753a6"]))
REFERENCES = [
    {"autores": "Breiman, L.", "anio": 1996, "titulo": "Stacked regressions",
     "url": "https://doi.org/10.1023/A:1018046112532",
     "aplicacion": "Combinar predicciones. El peso fijo 75/25 es una adaptación local propuesta antes de esta prueba; no se estima stacking con los años evaluados."},
    {"autores": "Sigrist, F.", "anio": 2022, "titulo": "Gaussian Process Boosting", "url": "https://jmlr.org/papers/v23/20-322.html",
     "aplicacion": "Árboles más efectos aleatorios para datos agrupados. Aquí se usa un intercepto por servicio educativo; no un proceso espacial."},
    {"autores": "GPBoost, documentación oficial", "anio": "s.f.", "titulo": "Main parameters; versión instalada 1.8.0",
     "url": "https://gpboost.readthedocs.io/en/stable/Main_parameters.html",
     "aplicacion": "Binomial: respuesta D/N y weights=N ensayos sin normalizar. Gaussiano: modelo puntual con pesos raízN; no se atribuye una masa de conteos en cero."},
    {"autores": "Williams, D. A.", "anio": 1982, "titulo": "Extra-binomial variation in logistic linear models",
     "url": "https://doi.org/10.2307/2347977",
     "aplicacion": "Fundamento de sobredispersión. Nuestra pérdida beta-binomial en LightGBM es una implementación local con estabilización explícita del hessiano."},
    {"autores": "Roberts et al.", "anio": 2017, "titulo": "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure",
     "url": "https://doi.org/10.1111/ecog.02881", "aplicacion": "Separación temporal: entrenar exclusivamente antes del año evaluado."},
    {"autores": "Field, C. A.; Welsh, A. H.", "anio": 2007, "titulo": "Bootstrapping clustered data",
     "url": "https://doi.org/10.1111/j.1467-9868.2007.00593.x",
     "aplicacion": "Remuestrear servicios completos, conservando sus grados y años. Intervalos condicionales a los ajustes guardados."},
    {"autores": "GPBoost, documentación oficial", "anio": "s.f.", "titulo": "Parameters: line_search_step_length",
     "url": "https://gpboost.readthedocs.io/en/stable/Parameters.html#line_search_step_length",
     "aplicacion": "Estimar la longitud de cada paso de boosting usando la pérdida de entrenamiento. Variante adicional exploratoria, propuesta después de observar2021."},
]


def tables():
    return (pd.read_csv(OUT / "metricas_anuales_y_conjuntas.csv", sep=";", dtype={"anio": str}),
            pd.read_csv(OUT / "metricas_por_grupo.csv", sep=";", dtype={"anio": str}),
            pd.read_csv(OUT / "bootstrap_pareado_servicios.csv", sep=";", dtype={"anio": str}))


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics, strata, boot = tables()
    dest = OUT / "figuras"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white"})
    def line(ax, metric):
        for name in PRIMARY:
            t = metrics.loc[metrics.modelo.eq(name) & metrics.anio.isin([str(y) for y in YEARS])].sort_values("anio")
            ax.plot(YEARS, t[metric], marker="o", linewidth=2, color=COLOR[name], label=LABEL[name])
        ax.set_xticks(YEARS)
        ax.grid(axis="y", alpha=.22)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), layout="constrained", gridspec_kw={"height_ratios":[2,1]})
    ax = axes[0]
    line(ax, "R2")
    ax.axhline(0, color="#777", linewidth=.8)
    ax.set(ylabel="R² por fila", title="Evaluación temporal: entrenar solo con años anteriores\n*Búsqueda de paso: extensión exploratoria posterior a 2021")
    ax.legend(loc="best", frameon=False, fontsize=9)
    original = metrics.loc[metrics.modelo.eq("GPBoost_gauss_servicio") & metrics.anio.isin([str(y) for y in YEARS])].sort_values("anio")
    axes[1].plot(YEARS, original.R2, marker="x", color="#8a5548", linewidth=2)
    axes[1].axhline(0, color="#777", linewidth=.8)
    axes[1].set_xticks(YEARS)
    axes[1].set(ylabel="R² por fila", title="Gaussiano original: resultado conservado, escala propia")
    axes[1].grid(axis="y", alpha=.22)
    fig.savefig(dest / "01_r2_por_anio.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3), layout="constrained")
    for ax, metric, title in zip(axes, ["RMSE_ceros_pp","RMSE_positivos_pp"], ["Filas con tasa observada = 0", "Filas con tasa observada > 0"]):
        line(ax, metric)
        ax.set(ylabel="RMSE (puntos porcentuales)", title=title)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("El efecto en ceros se contrasta con el error en positivos\n*Extensión exploratoria propuesta después de evaluar 2021")
    fig.savefig(dest / "02_ceros_y_positivos.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained", sharey=True)
    labels = ["1–5","6–10","11–20","21–50","51–100",">100"]
    for ax, year in zip(axes, YEARS):
        for name in PRIMARY:
            t = strata.loc[strata.anio.eq(str(year)) & strata.modelo.eq(name) & strata.eje.eq("estrato_N")].set_index("grupo").reindex(labels)
            ax.plot(range(6), t.RMSE_pp, marker="o", color=COLOR[name], label=LABEL[name])
        ax.set_xticks(range(6), labels, rotation=35)
        ax.set(title=str(year), xlabel="Alumnos por fila (N)")
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("RMSE (puntos porcentuales)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Mismas filas, resultados por tamaño de matrícula\n*Extensión exploratoria propuesta después de evaluar 2021")
    fig.savefig(dest / "03_error_por_matricula.png", dpi=160)
    plt.close(fig)
    names = ["Mezcla_75C55_25BB", "BB_300", "GPBoost_binomial_servicio", "GPBoost_gauss_busqueda_lineal"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), layout="constrained", sharey=True)
    for ax, metric, title in zip(axes, ["RMSE_pp","RMSE_ceros_pp","RMSE_positivos_pp"], ["Todas las filas","Ceros","Positivos"]):
        t = boot.loc[boot.anio.eq("2021–2023") & boot.control.eq("C55_425") & boot.metrica.eq(metric)].set_index("candidato").loc[names]
        center = t.delta_candidato_menos_control.to_numpy()
        ax.errorbar(center, range(len(names)), xerr=np.vstack([center-t.IC95_inferior.to_numpy(), t.IC95_superior.to_numpy()-center]),
                    fmt="o", color="#243e5d", ecolor="#008577", capsize=4)
        ax.axvline(0, color="#777", linewidth=.9)
        ax.set(title=title, xlabel="Δ RMSE frente a C55 (pp)\nNegativo: menor error")
        ax.set_yticks(range(len(names)), [LABEL[n] for n in names])
        ax.grid(axis="x", alpha=.22)
    axes[0].invert_yaxis()
    fig.suptitle("2021–2023: IC 95% por 1.000 remuestreos de servicios completos\n*Extensión exploratoria propuesta después de evaluar 2021")
    fig.savefig(dest / "04_incertidumbre_pareada.png", dpi=160)
    plt.close(fig)


def report():
    metrics, strata, boot = tables()
    by = metrics.set_index(["anio", "modelo"])
    baseline, mixture = by.loc[("2021–2023","C55_425")], by.loc[("2021–2023","Mezcla_75C55_25BB")]
    mix_boot = boot.loc[boot.control.eq("C55_425") & boot.candidato.eq("Mezcla_75C55_25BB")]
    pooled_ci = mix_boot.loc[mix_boot.anio.eq("2021–2023") & mix_boot.metrica.eq("RMSE_pp")].iloc[0]
    gain_pct = float(100*(1-mixture.RMSE_pp/baseline.RMSE_pp))
    summary = {"filas_por_modelo":219950,"sin_2024":True,
        "R2_conjunto_C55":float(baseline.R2),"R2_conjunto_mezcla":float(mixture.R2),
        "RMSE_conjunto_C55_pp":float(baseline.RMSE_pp),"RMSE_conjunto_mezcla_pp":float(mixture.RMSE_pp),
        "reduccion_RMSE_conjunto_pct":gain_pct,"delta_RMSE_IC95_pp":[float(pooled_ci.IC95_inferior),float(pooled_ci.IC95_superior)],
        "MAE_conjunto_C55_pp":float(baseline.MAE_pp),"MAE_conjunto_mezcla_pp":float(mixture.MAE_pp),
        "IC95_delta_RMSE_negativo_cada_anio":bool(mix_boot.loc[mix_boot.anio.isin([str(y) for y in YEARS]) & mix_boot.metrica.eq("RMSE_pp"),"IC95_superior"].lt(0).all()),
        "intervalos_condicionales_no_independientes":True}
    summary["mensaje"] = (f"La mezcla mejora R²/RMSE en los tres años, pero de forma pequeña: RMSE conjunto {baseline.RMSE_pp:.6f} → {mixture.RMSE_pp:.6f} pp "
        f"(reducción {gain_pct:.4f}%). El IC95% del delta RMSE es [{pooled_ci.IC95_inferior:.6f}, {pooled_ci.IC95_superior:.6f}] pp, condicional a los modelos ajustados. "
        f"El MAE conjunto empeora: {baseline.MAE_pp:.6f} → {mixture.MAE_pp:.6f} pp. Los ceros mejoran en2021/2023 y empeoran en2022; no hay mejora conjunta de todas las métricas.")
    write(OUT / "resumen_resultados_usuario.json",summary)
    lines = ["PRUEBA DE MEZCLA 75/25 Y GPBOOST EN 2021, 2022 Y 2023", "",
        summary["mensaje"], "",
        "Se evaluaron 219.950 filas de Secundaria por modelo (72.813 en 2021, 73.131 en 2022 y 74.006 en 2023).",
        "No se incorporaron datos de 2024 ni nuevas fuentes externas. Objetivo original D/N; no se eliminaron extremos ni ceros.",
        "Se reajusta con 2015–2020 para 2021, 2015–2021 para 2022 y 2015–2022 para 2023. Cada prueba usa solo el pasado.", "",
        "CONCLUSIONES SEGÚN EL CRITERIO FIJADO ANTES DE MEDIR", "",
        "Mejora conjunta exige menor RMSE, MAE no mayor y RMSE de ceros no mayor en CADA uno de los tres años.",
        "Se informa además el daño en positivos; la desviación de predicciones en ceros no equivale a una probabilidad de cero."]
    conclusions = []
    for candidate in ["Mezcla_75C55_25BB", "BB_300", "GPBoost_binomial_servicio", "GPBoost_gauss_servicio", "GPBoost_gauss_busqueda_lineal"]:
        successes, positives_worse, rows = [], [], []
        for year in YEARS:
            c, n = by.loc[(str(year), "C55_425")], by.loc[(str(year), candidate)]
            okay = n.RMSE_pp < c.RMSE_pp and n.MAE_pp <= c.MAE_pp and n.RMSE_ceros_pp <= c.RMSE_ceros_pp
            if okay:
                successes.append(year)
            if n.RMSE_positivos_pp > c.RMSE_positivos_pp:
                positives_worse.append(year)
            rows.append({"anio": year, "candidato": candidate, "delta_R2": n.R2-c.R2,
                         **{f"delta_{metric}": n[metric]-c[metric] for metric in ["RMSE_pp","MAE_pp","RMSE_ceros_pp","SD_pred_ceros_pp","RMSE_positivos_pp"]},
                         "cumple_criterio_anual": bool(okay)})
        all_good = len(successes) == 3
        lines.extend(["", f"{LABEL[candidate]}: {'CUMPLE' if all_good else 'NO CUMPLE'} la mejora conjunta en los tres años.",
                      f"Años que cumplen: {successes or 'ninguno'}. Aumenta RMSE en positivos en: {positives_worse or 'ninguno'}."])
        conclusions.append({"candidato": candidate, "cumple_tres_anios": all_good,
                            "anios_cumple": successes, "anios_empeora_positivos": positives_worse, "deltas": rows})
    selected = [x["candidato"] for x in conclusions if x["cumple_tres_anios"]]
    lines.extend(["", "Decisión: " + ("Hay candidatos que cumplen el criterio; revisar el compromiso en positivos y la incertidumbre antes de adoptarlos: " + str(selected)
                  if selected else "Conservar C55 como referencia comparativa: ninguna alternativa cumple la mejora conjunta. La mezcla queda implementada como alternativa de ganancia marginal en R²/RMSE con costes en otras métricas; la decisión depende de la prioridad de uso."),
        "", "MÉTRICAS (RMSE, MAE, sesgo y desviaciones en puntos porcentuales)",
        metrics[["anio","modelo","n","R2","RMSE_pp","MAE_pp","sesgo_pp","RMSE_ceros_pp","MAE_ceros_pp","SD_pred_ceros_pp","RMSE_positivos_pp"]].to_string(index=False, float_format=lambda v:f"{v:.6f}"),
        "", "INCERTIDUMBRE PAREADA FRENTE A C55 (candidato menos control)",
        boot.loc[boot.control.eq("C55_425") & boot.metrica.isin(["R2","RMSE_pp","RMSE_ceros_pp","RMSE_positivos_pp"])].to_string(index=False, float_format=lambda v:f"{v:.6f}"),
        "", "CONTEXTO TEMPORAL", pd.read_csv(OUT / "contexto_anual.csv", sep=";").to_string(index=False),
        "", "VARIABILIDAD EN CEROS", 
        "En filas con Y=0 y predicciones en[0,1], RMSE_ceros² = media_pred_ceros² + varianza_pred_ceros (SD poblacional). Se verificó la identidad numéricamente.",
        "MAE_ceros es la media predicha en ese subconjunto. Por eso reducir solo la desviación no garantiza mejorar el error: la media predicha puede aumentar.",
        pd.read_csv(OUT / "descomposicion_error_ceros.csv", sep=";").to_string(index=False, float_format=lambda v:f"{v:.6f}"),
        "", "POR QUÉ ESTAS PRUEBAS SON COMPARABLES", 
        "C55 usa 55 variables y 425 árboles de la receta anterior. Se conserva también el control de 300 y su mezcla 300/300 para comprobar presupuesto.",
        "La mezcla principal siempre es 0.75*C55_425+0.25*BB_300. No se seleccionan pesos distintos según año, N o respuesta verdadera.",
        "Beta-binomial usa D y N enteros y precisión estimada de predicciones temporales de 2016 hasta el año anterior. No usa respuestas del año de evaluación para la precisión.",
        "GPBoost: 300 árboles de 15 hojas y un intercepto aleatorio por cod_mod+anexo; identificadores fuera de las 55 entradas. Sin coordenadas ni matriz espacial densa.",
        "La versión binomial usa weights=N ensayos sin normalizar; la gaussiana pesos raízN normalizados. Son objetivos distintos; la última es una predicción puntual de la tasa.",
        "La comparación de GPBoost es entre recetas predictivas completas; cambian la familia de pérdida y el presupuesto frente a C55_425. No identifica por sí sola el aporte aislado de un intercepto aleatorio.",
        "Gaussiano se proyecta a [0,1] en TODAS las filas, sin mirar Y. No se presenta como distribución de conteos ni como P(Y=0).",
        "Se ajusta, guarda, recarga y perturba la respuesta contemporánea para verificar invariancia. Hay auditoría independiente de 600 filas por receta/año además de la prueba completa durante ajuste.",
        "", "COMPATIBILIDAD DE GPBOOST 1.8.0", 
        "Antes de los ajustes reales se probaron datos simulados. quasi_bernoulli_logit no está implementada en la derivada de árboles; beta_binomial falló por curvatura posterior negativa.",
        "Los protocolos v1 y v2 se conservaron; la v3 documenta la sustitución por binomial y gaussiano. No se eligió familia usando los resultados 2021–2023.",
        "Las NLL binomial y beta-binomial con N ensayos se contrastaron contra SciPy; la binomial y la gaussiana pasaron entrenamiento, grupos nuevos y recarga.",
        "El gaussiano original produjo residuos extremos incluso en entrenamiento. Se añadió UNA variante con line_search_step_length=True, que usa solo la pérdida de entrenamiento para ajustar el paso de cada árbol.",
        "Esta extensión se decidió DESPUÉS de ver los resultados de 2021 y C55 de 2022. Está documentada en protocolo_extension_v4_busqueda_lineal.json y es exploratoria; no reemplaza ni oculta el resultado original.",
        "Las figuras principales muestran la variante con búsqueda de paso; las tablas y predicciones conservan también el gaussiano original, incluido su deterioro.",
        "", "RECORTES GAUSSIANOS (conteo de predicciones originales fuera de0–1)"])
    for name in ["GPBoost_gauss_servicio", "GPBoost_gauss_busqueda_lineal"]:
        for year in YEARS:
            meta = json.loads((OUT / f"predicciones/{name}_{year}.json").read_text(encoding="utf-8"))
            lines.append(f"{LABEL[name]}, {year}: {meta['recortes_fuera_0_1']} de {meta['metricas']['n']}.")
    lines.extend(["", "LÍMITES DE LA CONCLUSIÓN", 
        "Esta evaluación es retrospectiva: 2021–2023 ya se exploraron en etapas anteriores. La prueba no crea un holdout independiente nuevo.",
        "2021–2022 tienen la salvedad de promoción guiada que afecta la definición administrativa de no retorno. No equivale automáticamente a deserción definitiva individual.",
        "Se ha verificado el orden temporal de las respuestas históricas; no se han acreditado las fechas de publicación de todos los insumos ni la disponibilidad operativa de las entradas contemporáneas.",
        "El bootstrap conserva los grados y años del servicio. Sus IC son condicionales a estos ajustes; no incluyen selección de hiperparámetros, reentrenamiento o nuevos choques temporales.",
        "Los resultados por N se conservan sin filtrar grupos pequeños. Un caso en N=5 cambia la tasa 20 pp; menor dispersión predictiva en ceros debe confrontarse con el error positivo.",
        "No se estima un techo de R² ni se garantiza una mejora universal por cambiar de algoritmo.",
        "No se hizo una búsqueda exhaustiva de hiperparámetros. El deterioro de una variante gaussiana no descarta toda esa familia; se conserva la variante original y se identifica la estabilización exploratoria.",
        "", "ARCHIVOS", "metricas_anuales_y_conjuntas.csv; metricas_por_grupo.csv; bootstrap_pareado_servicios.csv; contexto_anual.csv.",
        "predicciones/: las 24 evaluaciones en CSV comprimido. modelos/: ajustes anuales recargables. figuras/: cuatro PNG.",
        "verificacion_independiente_modelos.json; verificacion_filas_y_metricas.json; verificacion_piloto_gpboost.json.",
        "Notebook ejecutado: " + str(NOTEBOOK.name),
        "Funciones de uso: predecir_mezcla_gpboost_2021_2023.load_recipe y predict_recipe, con las 55 entradas construidas solo con historia previa.",
        "Entorno usado: tmp/venv_mejora_modelo/Scripts/python.exe; kernel tesis_mejora_20261126. El notebook muestra los resultados guardados por defecto.",
        "Para reproducir: probar_mezcla_gpboost_2021_2023.py --fase componentes; luego --fase gpboost; probar_gpboost_busqueda_lineal_2021_2023.py; evaluar_mezcla_gpboost_2021_2023.py --fase metricas y --fase recargas.",
        "", "BIBLIOGRAFÍA Y ALCANCE DE CADA FUENTE"])
    for r in REFERENCES:
        lines.extend([f"{r['autores']} ({r['anio']}). {r['titulo']}. {r['url']}", r["aplicacion"], ""])
    (OUT / "INFORME_PRUEBA_2021_2023.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    write(OUT / "conclusiones_comparacion.json", {"criterio_previo": "MejorarRMSE,MAEyRMSEceros en cada año", "candidatos": conclusions,
          "candidatos_que_cumplen": selected, "no_es_prueba_independiente": True})
    write(OUT / "bibliografia_aplicada.json", {"referencias": REFERENCES})
    bib = """@article{breiman1996stacked,
  author = {Breiman, Leo}, title = {Stacked Regressions},
  journal = {Machine Learning}, year = {1996}, volume = {24}, pages = {49--64},
  doi = {10.1023/A:1018046112532}
}
@article{sigrist2022gpboost,
  author = {Sigrist, Fabio}, title = {Gaussian Process Boosting},
  journal = {Journal of Machine Learning Research}, year = {2022}, volume = {23}, number = {232}, pages = {1--46},
  url = {https://jmlr.org/papers/v23/20-322.html}
}
@article{williams1982extrabinomial,
  author = {Williams, D. A.}, title = {Extra-Binomial Variation in Logistic Linear Models},
  journal = {Journal of the Royal Statistical Society. Series C (Applied Statistics)}, year = {1982}, volume = {31}, number = {2}, pages = {144--148},
  doi = {10.2307/2347977}
}
@article{roberts2017crossvalidation,
  author = {Roberts, David R. and others},
  title = {Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure},
  journal = {Ecography}, year = {2017}, volume = {40}, number = {8}, pages = {913--929}, doi = {10.1111/ecog.02881}
}
@article{fieldwelsh2007bootstrap,
  author = {Field, C. A. and Welsh, A. H.}, title = {Bootstrapping clustered data},
  journal = {Journal of the Royal Statistical Society: Series B}, year = {2007}, volume = {69}, number = {3}, pages = {369--390},
  doi = {10.1111/j.1467-9868.2007.00593.x}
}
@misc{gpboostdocs,
  author = {{GPBoost}}, title = {Main parameters for GPBoost},
  url = {https://gpboost.readthedocs.io/en/stable/Main_parameters.html},
  note = {Version instalada 1.8.0; consulta 2026-11-26. Se documentan por separado las limitaciones verificadas del binario.}
}
"""
    (OUT / "bibliografia_prueba.bib").write_text(bib, encoding="utf-8")


def notebook():
    import nbformat as nbf
    from nbclient import NotebookClient
    cells = []
    def md(s):
        cells.append(nbf.v4.new_markdown_cell(s.strip()))
    def code(s):
        s = s.strip()
        ast.parse(s)
        cells.append(nbf.v4.new_code_cell(s))
    md("""# Mezcla y GPBoost: evaluación temporal 2021–2023

Prueba solicitada sobre los años disponibles, sin incorporar datos de 2024.
Se conserva la tasa D/N y las 219.950 filas de Secundaria: 72.813, 73.131 y 74.006 por año.
Se entrena con 2015–2020, 2015–2021 y 2015–2022, respectivamente.

La evaluación es retrospectiva; estos años ya se habían explorado. Las fechas de publicación de todos los insumos no están certificadas.
""")
    code(r'''
from pathlib import Path
import json
import sys
import subprocess
import numpy as np
import pandas as pd
from IPython.display import display, Image
ROOT = Path.cwd()
OUT = ROOT / "resultados_modelamiento_s2/prueba_mezcla_gpboost_2021_2023_20261126"
REENTRENAR = False
if REENTRENAR:
    for fase in ["componentes", "gpboost"]:
        subprocess.run([sys.executable, "-u", "probar_mezcla_gpboost_2021_2023.py", "--fase", fase], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-u", "probar_gpboost_busqueda_lineal_2021_2023.py"], cwd=ROOT, check=True)
protocol = json.loads((OUT / "protocolo_antes_resultados_v3.json").read_text(encoding="utf-8"))
assert protocol["evaluaciones"] == [2021, 2022, 2023]
assert protocol["no_incorpora_datos_2024"]
assert protocol["mezcla_fija"] == {"C55": .75, "BetaBinomial": .25}
metrics = pd.read_csv(OUT / "metricas_anuales_y_conjuntas.csv", sep=";", dtype={"anio": str})
groups = pd.read_csv(OUT / "metricas_por_grupo.csv", sep=";", dtype={"anio": str})
boot = pd.read_csv(OUT / "bootstrap_pareado_servicios.csv", sep=";", dtype={"anio": str})
display(pd.read_csv(OUT / "contexto_anual.csv", sep=";"))
''')
    md("""## Recetas fijadas

C55 conserva 55 variables y 425 árboles. La mezcla aplica siempre 75% C55 + 25% beta-binomial.
Se añade el control de 300 árboles con su mezcla 300/300. Beta-binomial estima la precisión con predicciones temporales de años anteriores.
GPBoost añade un intercepto por servicio educativo (cod_mod+anexo), fuera de las variables numéricas, y 300 árboles.
La variante binomial usa D/N y N ensayos sin normalizar. La gaussiana usa pesos raízN y proyecta todas las predicciones a [0,1]; es un modelo puntual.

El piloto detectó incompatibilidades de las variantes quasi-Bernoulli y beta-binomial de GPBoost 1.8.0 antes de los ajustes reales. Los protocolos conservan las enmiendas.

El gaussiano original produjo predicciones extremas incluso en entrenamiento. Se añadió una variante con búsqueda de paso usando solo la pérdida de entrenamiento, DESPUÉS de observar 2021 y C55 de 2022: es exploratoria. Las tablas conservan ambas variantes; las figuras principales muestran la variante con búsqueda de paso.
""")
    code(r'''
cols = ["anio", "modelo", "n", "R2", "RMSE_pp", "MAE_pp", "sesgo_pp", "RMSE_ceros_pp", "SD_pred_ceros_pp", "RMSE_positivos_pp"]
display(metrics.loc[metrics.anio.ne("2021–2023"), cols].round(6))
summary = json.loads((OUT / "resumen_resultados_usuario.json").read_text(encoding="utf-8"))
print(summary["mensaje"])
display(Image(filename=str(OUT / "figuras/01_r2_por_anio.png")))
''')
    md("""## Ceros y tasas positivas

La desviación de las predicciones en filas con Y=0 se informa junto con el RMSE y el sesgo.
No se usa el valor observado para decidir qué fórmula aplicar a una fila.
Reducir el error en ceros puede aumentar el error en positivos; se muestran ambos efectos.

En ceros: **RMSE² = media predicha² + varianza de las predicciones**. Bajar la dispersión sin controlar la media no garantiza bajar el error.
""")
    code(r'''
display(Image(filename=str(OUT / "figuras/02_ceros_y_positivos.png")))
display(metrics.loc[metrics.anio.eq("2021–2023"), cols].round(6))
display(pd.read_csv(OUT / "descomposicion_error_ceros.csv", sep=";").round(6))
''')
    code(r'''
display(Image(filename=str(OUT / "figuras/03_error_por_matricula.png")))
display(groups.loc[groups.anio.eq("2021–2023") & groups.eje.eq("estrato_N"),
                   ["modelo","grupo","n","R2","RMSE_pp","RMSE_ceros_pp","RMSE_positivos_pp"]].round(5))
''')
    md("""## Incertidumbre por servicios

1.000 remuestreos pareados de servicios completos; sus grados y años permanecen juntos.
Los intervalos son condicionales a los modelos guardados. No cuantifican el efecto de volver a seleccionar, reentrenar o sufrir un choque temporal nuevo.
Delta = candidato menos C55. Un delta RMSE negativo indica menor error.
""")
    code(r'''
display(Image(filename=str(OUT / "figuras/04_incertidumbre_pareada.png")))
display(boot.loc[boot.control.eq("C55_425") & boot.metrica.eq("RMSE_pp"),
                 ["anio","candidato","delta_candidato_menos_control","IC95_inferior","IC95_superior","servicios"]].round(6))
''')
    code(r'''
conclusions = json.loads((OUT / "conclusiones_comparacion.json").read_text(encoding="utf-8"))
display(pd.DataFrame([{k:v for k,v in row.items() if k != "deltas"} for row in conclusions["candidatos"]]))
print("Cumplen la mejora conjunta en los tres años:", conclusions["candidatos_que_cumplen"])
''')
    md("""## Verificación y uso

Las 24 evaluaciones conservan las mismas filas, objetivo y denominador. Se verificaron los modelos recargados y su invariancia al cambiar Y, D y retiro contemporáneos.
Las fuentes y notebooks originales conservan sus SHA-256. No se incorporaron observaciones de 2024.

Para predecir con las variables ya preparadas desde historia previa:
```python
from predecir_mezcla_gpboost_2021_2023 import load_recipe, predict_recipe
receta = load_recipe(2023, "Mezcla_75C55_25BB")
predicciones = predict_recipe(receta, datos_con_55_entradas)
```
La receta se puede ejecutar; su disponibilidad no implica que deba sustituir al control. La comparación anterior determina el respaldo empírico.
""")
    code(r'''
audit = json.loads((OUT / "verificacion_filas_y_metricas.json").read_text(encoding="utf-8"))
reload = json.loads((OUT / "verificacion_independiente_modelos.json").read_text(encoding="utf-8"))
assert audit["evaluaciones_completas"] == 24 and audit["filas_por_modelo"] == 219950
assert len(reload["recargas_y_alteraciones"]) == 24
assert all(r["max_diferencia_recarga"] < 1e-9 for r in reload["recargas_y_alteraciones"])
assert all(r["sin_cambios"] for r in reload["fuentes_originales"])
print("24 evaluaciones y recargas verificadas; 55 entradas; fuentes originales intactas.")
''')
    md("## Sustento bibliográfico\n\n"+"\n\n".join(f"- {r['autores']} ({r['anio']}). [{r['titulo']}]({r['url']}). {r['aplicacion']}" for r in REFERENCES)+
       "\n\n2021–2022 conservan la salvedad administrativa de promoción guiada. Esta prueba no estima un techo de R².")
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec":{"name":"tesis_mejora_20261126","display_name":"Python (tesis mejora)","language":"python"}})
    nbf.write(nb, NOTEBOOK)
    client = NotebookClient(nb, timeout=240, startup_timeout=90, kernel_name="tesis_mejora_20261126", resources={"metadata":{"path":str(ROOT)}})
    client.execute()
    nbf.write(nb, NOTEBOOK)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs",[]) if o.output_type == "error"]
    assert not errors
    write(OUT / "verificacion_notebook.json", {"ruta": str(NOTEBOOK), "celdas": len(nb.cells),
          "celdas_codigo_ejecutadas": sum(c.cell_type == "code" for c in nb.cells), "errores": len(errors),
          "reentrenamiento_por_defecto": False, "sha256": sha256(NOTEBOOK)})
    print(f"Notebook ejecutado sin errores: {NOTEBOOK.name}", flush=True)


def close_manifest():
    assert (OUT / "verificacion_notebook.json").exists()
    paths = [p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest_entrega_sha256.json"]
    paths += [NOTEBOOK, ROOT / "probar_mezcla_gpboost_2021_2023.py", ROOT / "evaluar_mezcla_gpboost_2021_2023.py",
              ROOT / "predecir_mezcla_gpboost_2021_2023.py", ROOT / "crear_entrega_mezcla_gpboost_2021_2023.py",
              ROOT / "probar_gpboost_busqueda_lineal_2021_2023.py",
              ROOT / "tmp/verificar_entrega_mezcla_gpboost.py", ROOT / "tmp/estado_prueba_mezcla_gpboost.py",
              ROOT / "tmp/verificar_gpboost_conteos.py", ROOT / "trigamma_conteos.py",
              *[ROOT / f"{name}.py" for name in ["modelos_conteos_ceros", "validar_ceros_contexto", "contexto_actual_servicio", "mejorar_modelo_con_historial", "historial_desercion", "familias_solicitadas_tesis"]]]
    write(OUT / "manifest_entrega_sha256.json", {"fecha_utc":datetime.now(timezone.utc).isoformat(),
          "archivos": {str(p.relative_to(ROOT)): sha256(p) for p in sorted(paths)},
          "python":sys.version, "paquetes":{p:version(p) for p in ["numpy","pandas","scipy","scikit-learn","lightgbm","gpboost","optuna","numexpr","joblib","threadpoolctl","matplotlib","nbformat","nbclient","ipykernel"]}})
    print(f"Entrega con {len(paths)} archivos registrados.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fase", choices=["informe", "texto", "notebook", "cerrar"], required=True)
    fase = p.parse_args().fase
    if fase == "informe":
        figures()
        report()
    elif fase == "texto":
        report()
    elif fase == "notebook":
        notebook()
    else:
        close_manifest()


if __name__ == "__main__":
    main()
