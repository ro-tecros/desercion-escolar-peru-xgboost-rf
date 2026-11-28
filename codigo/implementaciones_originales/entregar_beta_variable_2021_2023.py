"""Figuras, informe y notebook reproducible de la beta-binomial variable."""
from __future__ import annotations

import argparse
import ast
import json
import sys
from datetime import datetime,timezone
from importlib.metadata import version

import numpy as np
import pandas as pd
from ejecutar_beta_variable_2021_2023 import OUT,ROOT,YEARS,MODELS
from modelos_conteos_ceros import write,sha256

NOTEBOOK = ROOT / "Prueba beta binomial media y dispersion 20261127.ipynb"
PRIMARY = ["C55_control","BB_global_actual","BB_media_kappaX_OOF","BB_media_kappaX_alternada"]
LABEL = {"C55_control":"C55","BB_global_actual":"BB global actual",
    "C55_solo_dispersionX":"C55 con dispersión variable",
    "BB_media_kappaX_OOF":"BB con precisión histórica variable",
    "BB_media_kappaX_alternada":"BB con media y precisión alternadas"}
COLOR = dict(zip(PRIMARY,["#243e5d","#887b58","#008577","#8955a3"]))
REFS = [
    {"autor":"Stasinopoulos, D. M.; Rigby, R. A.","anio":2007,"titulo":"Generalized Additive Models for Location Scale and Shape (GAMLSS) in R",
     "url":"https://www.jstatsoft.org/article/view/v023i07",
     "uso":"Modelar parámetros de una distribución con covariables. Aquí se implementa una adaptación local con media de árboles y precisión paramétrica penalizada; no se ejecuta Rgamlss."},
    {"autor":"Rigby, R. A.; Stasinopoulos, D. M.","anio":2005,"titulo":"Generalized additive models for location, scale and shape",
     "url":"https://doi.org/10.1111/j.1467-9876.2005.00510.x",
     "uso":"Marco de regresión distribucional. La alternancia de tres bloques de este ensayo es una aproximación de presupuesto fijo, no una garantía de óptimo conjunto."},
    {"autor":"gamlss.dist, documentación oficial","anio":"s.f.","titulo":"BB: Beta Binomial Distribution For Fitting a GAMLSS Model",
     "url":"https://cran.r-project.org/web/packages/gamlss.dist/refman/gamlss.dist.html#BB",
     "uso":"Respuesta de éxitos y fracasos con denominadorN; mu determina la media y sigma la dispersión. Nuestra kappa equivale a1/sigma."},
    {"autor":"SciPy, documentación oficial","anio":"s.f.","titulo":"scipy.stats.betabinom",
     "url":"https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.betabinom.html",
     "uso":"PMF de conteos0..N para verificar independientemente NLL, probabilidad de cero, varianza y derivadas."},
    {"autor":"LightGBM, documentación oficial","anio":"s.f.","titulo":"Booster.update y Dataset.init_score",
     "url":"https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html",
     "uso":"Actualizaciones de media con pérdida personalizada. Se comprobó que la continuación conserva el intercepto inicial y reproduce el control sklearn."},
    {"autor":"Roberts et al.","anio":2017,"titulo":"Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure",
     "url":"https://doi.org/10.1111/ecog.02881","uso":"Separación temporal estricta del ajuste y la evaluación."},
    {"autor":"Field, C. A.; Welsh, A. H.","anio":2007,"titulo":"Bootstrapping clustered data",
     "url":"https://doi.org/10.1111/j.1467-9868.2007.00593.x","uso":"Bootstrap de servicios completos; intervalos condicionales a los ajustes guardados."},
    {"autor":"Gneiting, T.","anio":2011,"titulo":"Making and Evaluating Point Forecasts",
     "url":"https://arxiv.org/abs/0912.0902","uso":"Elegir y evaluar pronósticos según su función de pérdida: media para error cuadrático, mediana para error absoluto."},
]


def tables():
    return (pd.read_csv(OUT / "metricas_anuales_y_conjuntas.csv",sep=";",dtype={"anio":str}),
        pd.read_csv(OUT / "metricas_por_grupo.csv",sep=";",dtype={"anio":str}),
        pd.read_csv(OUT / "bootstrap_pareado_servicios.csv",sep=";",dtype={"anio":str}))


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics,groups,boot = tables()
    dest = OUT / "figuras"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"axes.titleweight":"bold","figure.facecolor":"white"})
    def line(ax,metric):
        for name in PRIMARY:
            f = metrics.loc[metrics.modelo.eq(name) & metrics.anio.isin([str(y) for y in YEARS])].sort_values("anio")
            ax.plot(YEARS,f[metric],marker="o",linewidth=2,color=COLOR[name],label=LABEL[name])
        ax.set_xticks(YEARS)
        ax.grid(axis="y",alpha=.22)
    fig,axes = plt.subplots(1,2,figsize=(13,5.4),layout="constrained")
    for ax,metric,title in zip(axes,["R2","RMSE_pp"],["R² por fila","RMSE (puntos porcentuales)"]):
        line(ax,metric)
        ax.set(title=title)
    axes[0].axhline(0,color="#777",linewidth=.8)
    axes[0].legend(frameon=True,facecolor="white",edgecolor="none",framealpha=1.,fontsize=9)
    fig.suptitle("Evaluación 2021–2023: cada modelo se ajusta solo con años anteriores")
    fig.savefig(dest / "01_media_r2_rmse.png",dpi=160)
    plt.close(fig)
    remaining_figures(plt,metrics,groups,boot,dest,line)


def report():
    table,groups,boot = tables()
    index = table.set_index(["anio","modelo"])
    findings = []
    for name in ["C55_solo_dispersionX","BB_media_kappaX_OOF","BB_media_kappaX_alternada"]:
        annual,passing,point_improvement,distribution_improvement = [],[],[],[]
        for year in YEARS:
            base,current = index.loc[(str(year),"C55_control")],index.loc[(str(year),name)]
            bb = index.loc[(str(year),"BB_global_actual")]
            okay = current.RMSE_pp < base.RMSE_pp and current.MAE_pp <= base.MAE_pp and current.RMSE_ceros_pp <= base.RMSE_ceros_pp
            if okay:
                passing.append(year)
            if current.RMSE_pp < base.RMSE_pp:
                point_improvement.append(year)
            if current.NLL_BB < bb.NLL_BB and current.Brier_cero < bb.Brier_cero:
                distribution_improvement.append(year)
            annual.append({"anio":year,"R2":float(current.R2),"RMSE_pp":float(current.RMSE_pp),
                **{f"delta_{metric}_vs_C55":float(current[metric]-base[metric]) for metric in
                    ["R2","RMSE_pp","MAE_pp","RMSE_ceros_pp","SD_pred_ceros_pp","RMSE_positivos_pp","NLL_BB","Brier_cero"]},
                "criterio_conjunto":bool(okay)})
        findings.append({"modelo":name,"anios_cumple_criterio_conjunto":passing,"cumple_tres_anios":len(passing) == 3,
            "anios_mejora_RMSE":point_improvement,"anios_mejora_NLL_y_Brier_vs_BBglobal":distribution_improvement,
            "resultados_anuales":annual})
    candidates = [f["modelo"] for f in findings if f["cumple_tres_anios"]]
    write(OUT / "conclusiones_comparacion.json",{"hallazgos":findings,"candidatos_cumplen_criterio_conjunto":candidates,
        "evaluacion_retrospectiva":True,"sin_2024":True,"sin_nuevas_fuentes_incorporadas":True})
    summaries = []
    for name in PRIMARY:
        item = index.loc[("2021–2023",name)]
        base = index.loc[("2021–2023","C55_control")]
        summaries.append({"modelo":name,**{col:float(item[col]) for col in
            ["R2","RMSE_pp","MAE_pp","RMSE_ceros_pp","SD_pred_ceros_pp","RMSE_positivos_pp","Brier_cero","NLL_BB"]},
            "reduccion_RMSE_vs_C55_pct":float(100*(1-item.RMSE_pp/base.RMSE_pp))})
    write(OUT / "resumen_resultados_usuario.json",{"comparacion_conjunta":summaries,
        "candidatos_cumplen_criterio_conjunto":candidates,"filas_por_modelo":219950,
        "comparaciones_anuales":15,"ajustes_media_nuevos":6,"sin_2024":True,"evaluacion_retrospectiva":True})
    optim = []
    for year in YEARS:
        initial = json.loads((OUT / f"precision_inicial/kappa_OOF_{year}.json").read_text(encoding="utf-8"))
        optim.append({"anio":year,"etapa":"inicial_OOF","arboles_media":0,**initial["diagnostico"]})
        trace = json.loads((OUT / f"trazas/BB_media_kappaX_alternada_{year}.json").read_text(encoding="utf-8"))
        for step in trace["bloques"]:
            optim.append({"anio":year,"etapa":"alternada","arboles_media":step["arboles"],**step["diagnostico_precision"]})
    pd.DataFrame(optim).to_csv(OUT / "diagnosticos_optimizacion_precision.csv",sep=";",index=False,encoding="utf-8-sig")
    lines = ["BETA-BINOMIAL CON MEDIA Y DISPERSIÓN VARIABLES — 27/11/2026", "",
        (f"La variante histórica OOF elevó el R2 conjunto de {index.loc[('2021–2023','C55_control')].R2:.6f} "
         f"a {index.loc[('2021–2023','BB_media_kappaX_OOF')].R2:.6f}. "
         f"El RMSE bajó de {index.loc[('2021–2023','C55_control')].RMSE_pp:.6f} "
         f"a {index.loc[('2021–2023','BB_media_kappaX_OOF')].RMSE_pp:.6f} pp, "
         f"pero MAE y RMSE en ceros aumentaron. Ninguna variante acredita la mejora conjunta buscada."),
        "El intervalo de la diferencia de RMSE de la variante OOF en 2023 incluye cero; la mejora puntual de ese año no es concluyente.","",
        "15 comparaciones anuales; 219.950 filas por receta de Secundaria en 2021–2023. Mismo D/N y mismas filas que C55 y BB global.",
        "Cada evaluación usa 2015 hasta el año anterior para ajustar. No se incorporaron observaciones de 2024 ni fuentes externas nuevas.","",
        "RESULTADO FRENTE AL CRITERIO FIJADO", "",
        "El criterio conjunto exige menor RMSE, MAE no mayor y RMSE de ceros no mayor en CADA uno de los tres años. Se informa además el error en positivos."]
    for finding in findings:
        lines.extend(["",LABEL[finding["modelo"]]+":",
            f"Años con menor RMSE que C55: {finding['anios_mejora_RMSE'] or 'ninguno'}.",
            f"Años que cumplen las tres métricas:{finding['anios_cumple_criterio_conjunto'] or 'ninguno'}.",
            f"Años con NLL y Brier menores que BB global: {finding['anios_mejora_NLL_y_Brier_vs_BBglobal'] or 'ninguno'}."])
    lines.extend(["",("Candidatos que cumplen el criterio en esta evaluación retrospectiva:"+str(candidates) if candidates else
        "Ninguna variante cumple la mejora conjunta en los tres años. Conservar C55 como referencia; informar por separado las posibles mejoras de distribución."),
        "", "MÉTRICAS DE MEDIA (errores en puntos porcentuales)",
        table[["anio","modelo","n","R2","RMSE_pp","MAE_pp","sesgo_pp","RMSE_ceros_pp","MAE_ceros_pp","SD_pred_ceros_pp","RMSE_positivos_pp"]].to_string(index=False,float_format=lambda x:f"{x:.6f}"),
        "", "MÉTRICAS DE DISTRIBUCIÓN", 
        table[["anio","modelo","NLL_BB","Brier_cero","Logloss_cero","ceros_pct","P0_media_pct","kappa_mediana","kappa_p05","kappa_p95","SD_predictiva_media_pp"]].to_string(index=False,float_format=lambda x:f"{x:.6f}"),
        "", "QUÉ CAMBIÓ EN EL MODELO", 
        "BB global conserva una precisión común por ajuste. Se reutilizan sus modelos de 300 árboles y los C55 de 425 ya verificados; no se vuelven a seleccionar con 2021–2023.",
        "Precisión variable: log(kappa)=Zbeta, sigma GAMLSS=1/kappa. Z usa matrícula con bisagras fijas, grado, cambios de tasas previas y longitud/ausencia de historia. Todos sus insumos pertenecen a las 55 entradas.",
        "Kappa es concentración de la distribución beta, inversa de sigma; no representa porcentaje de aciertos ni equivale a mejor R2.",
        "La base Z se centra y escala con OOF del pasado; se limita a ±10 para estabilidad. Kappa se acota a 0.05..100000, pendientes a ±3 y ridge 0.001 fijados antes de resultados nuevos.",
        "Variante OOF: ajustar precisión con predicciones C55 de 300 árboles de 2016..t-1, cada una aprendida antes de su año; luego reajustar la media BB con 300 árboles usando kappa(X).",
        "Variante alternada: misma inicialización OOF; reajustar precisión después de 100, 200 y 300 árboles con respuestas del entrenamiento. Es una aproximación con presupuesto fijo, no una garantía de óptimo conjunto.",
        "Ninguna variante usa eval_set, early_stopping o respuestas del año evaluado para ajustar parámetros. La estabilidad del hessiano usa el mismo mínimo 1e-5 del control.",
        "", "OPTIMIZACIÓN DE LA PRECISIÓN",pd.DataFrame(optim).to_string(index=False),
        "", "CONTROL QUE DISTINGUE MEDIA Y DISPERSIÓN", 
        "C55_solo_dispersionX mantiene exactamente la misma media que C55 y solo cambia kappa. Sus R2, RMSE, MAE y SD de medias en ceros deben ser idénticos; se comprobó sobre las 219.950 filas.",
        "NLL y Brier pueden cambiar en ese control. Una mejor distribución o probabilidad de cero no implica una mejor predicción puntual de D/N.",
        "Para C55_control, P0 y NLL son una referencia BB añadida a su media, usando el kappa global previo; C55 no produce por sí mismo esa ley de conteos.",
        "La SD de medias predichas entre las filas con Y=0 es un diagnóstico retrospectivo de error. La SD predictiva BB expresa incertidumbre sobre Y antes de observarlo. No son la misma variable.",
        "En ceros: RMSE²=media predicha²+varianza de las medias predichas. Se conserva su descomposición en CSV.",
        "RMSE y R2 evalúan el error cuadrático; MAE usa error absoluto. Sus pronósticos óptimos son la media y la mediana condicional, respectivamente (Gneiting,2011). Por eso se mantienen ambas métricas y se explicitan compromisos; el criterio registrado no se cambia.",
        "Para N=1, BB es Bernoulli y kappa no afecta P0 ni la varianza. Se fija su derivada de precisión en 0; esas observaciones permanecen en el ajuste de la media y en todas las métricas.",
        "", "VERIFICACIONES", 
        "PMF, P0, varianza y derivadas de mu y kappa contrastadas con SciPy. El motor de media nativo reproduce exactamente el control sklearn en el piloto sintético, incluida la semilla y la continuación sin perder el intercepto.",
        "En los modelos reales de 2021 se contrastaron 23 parámetros efectivos del motor, incluida la construcción de bins y sus semillas: coinciden, con 300 árboles reales en ambos. Ver verificacion_configuracion_motor_real.json.",
        "Las recetas completas se guardan y recargan. Alterar Y, D y retiro contemporáneos no cambia la media, kappa, P0 o varianza predicha. Auditoría independiente de 600 filas por modelo/año.",
        "Filas, D, N, Y se contrastan con el CSV original. Se verifican los periodos OOF, los árboles reales, las 8 fuentes originales y los 124 archivos de la entrega anterior.",
        "", "INCERTIDUMBRE", 
        "1.000 remuestreos pareados de servicios completos; todos sus grados y años permanecen juntos. Delta=candidato-control. Menor es mejor para errores, NLL y Brier; mayor es mejor para R2.",
        "Los intervalos son condicionales a estos modelos. No incluyen selección, reentrenamiento o choques temporales nuevos. No se presentan los múltiples intervalos como pruebas familiares corregidas.",
        boot.loc[boot.anio.eq("2021–2023") & boot.control.eq("C55_control") & boot.candidato.isin(PRIMARY[2:])].to_string(index=False,float_format=lambda x:f"{x:.6f}"),
        "", "LÍMITES Y REVISIÓN DE NUEVAS VARIABLES", 
        "2021–2023 ya se exploraron anteriormente; la evaluación es retrospectiva. Las fechas de publicación de todas las entradas no están certificadas. Se mantiene la salvedad administrativa de promoción guiada en 2021–2022.",
        "El marco GAMLSS sustenta modelar parámetros con covariables; esta implementación es una adaptación Python/LightGBM con precisión paramétrica. No se ejecutó R gamlss ni se atribuye a la bibliografía el resultado de estos datos.",
        "Se revisaron las variables locales y un catálogo oficial con edad/atraso. Los diccionarios y recursos no pudieron verificarse por 403/verificación de seguridad; no se incorporaron esas variables. Detalles: REVISION_FUENTES_2021_2023.txt.",
        "Para incorporar variables nuevas al contraste 2021 también se necesitan antecedentes comparables anteriores a 2021. No se rellena esa carencia usando información futura.",
        "No se estima un techo de R2 ni se garantiza una mejora universal. Una caída en alguna métrica se conserva y se informa.",
        "", "ARCHIVOS Y REPRODUCCIÓN", 
        "Notebook: "+NOTEBOOK.name,"Entorno: tmp/venv_mejora_modelo/Scripts/python.exe; kernel tesis_mejora_20261126.",
        "ejecutar_beta_variable_2021_2023.py --fase OOF y --fase alternada. evaluar_beta_variable_2021_2023.py --fase metricas y --fase auditoria.",
        "predecir_beta_variable_2021_2023.load_recipe(year,name) y predict_recipe(receta,datos_con_55_entradas). No hay receta de 2024.",
        "CSV de métricas anuales, grupos, calibración, coeficientes y bootstrap; predicciones completas comprimidas; modelos recargables; trazas de optimización.",
        "", "BIBLIOGRAFÍA Y ALCANCE"])
    for ref in REFS:
        lines.extend([f"{ref['autor']} ({ref['anio']}). {ref['titulo']}. {ref['url']}",ref["uso"],""])
    (OUT / "INFORME_BETA_VARIABLE.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    write(OUT / "bibliografia_aplicada.json",{"referencias":REFS})
    (OUT / "bibliografia_prueba.bib").write_text("""@article{stasinopoulos2007gamlss,
  author={Stasinopoulos, D. Mikis and Rigby, Robert A.},
  title={Generalized Additive Models for Location Scale and Shape (GAMLSS) in R},
  journal={Journal of Statistical Software}, year={2007}, volume={23}, number={7}, pages={1--46},
  doi={10.18637/jss.v023.i07}
}
@article{rigby2005gamlss,
  author={Rigby, R. A. and Stasinopoulos, D. M.},
  title={Generalized additive models for location, scale and shape},
  journal={Journal of the Royal Statistical Society: Series C}, year={2005}, volume={54}, number={3}, pages={507--554},
  doi={10.1111/j.1467-9876.2005.00510.x}
}
@article{gneiting2011point,
  author={Gneiting, Tilmann}, title={Making and Evaluating Point Forecasts},
  journal={Journal of the American Statistical Association}, year={2011}, volume={106}, number={494}, pages={746--762},
  doi={10.1198/jasa.2011.r10138}, url={https://arxiv.org/abs/0912.0902}
}
@article{roberts2017temporal,
  author={Roberts, David R. and others}, title={Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure},
  journal={Ecography}, year={2017}, volume={40}, number={8}, pages={913--929}, doi={10.1111/ecog.02881}
}
@article{fieldwelsh2007bootstrap,
  author={Field, C. A. and Welsh, A. H.}, title={Bootstrapping clustered data},
  journal={Journal of the Royal Statistical Society: Series B}, year={2007}, volume={69}, number={3}, pages={369--390},
  doi={10.1111/j.1467-9868.2007.00593.x}
}
""",encoding="utf-8")


def remaining_figures(plt,metrics,groups,boot,dest,line):
    from matplotlib.ticker import MaxNLocator
    fig,axes = plt.subplots(1,3,figsize=(16,5.2),layout="constrained")
    for ax,metric,title in zip(axes,["RMSE_ceros_pp","SD_pred_ceros_pp","RMSE_positivos_pp"],
            ["RMSE en ceros","Desviación de la media predicha en ceros","RMSE en positivos"]):
        line(ax,metric)
        ax.set(title=title,ylabel="Puntos porcentuales")
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Dispersión de las predicciones y error: diagnósticos distintos")
    fig.savefig(dest / "02_ceros_y_positivos.png",dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(13,5.4),layout="constrained")
    for ax,metric,title in zip(axes,["Brier_cero","NLL_BB"],["Brier del evento cero","NLL de conteos beta-binomiales"]):
        line(ax,metric)
        only = metrics.loc[metrics.modelo.eq("C55_solo_dispersionX") & metrics.anio.isin([str(y) for y in YEARS])].sort_values("anio")
        ax.plot(YEARS,only[metric],linestyle="--",marker="s",color="#ca6142",label=LABEL["C55_solo_dispersionX"])
        ax.set(title=title,ylabel="Menor es mejor")
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Mejorar la distribución no implica mejorar automáticamente el R²")
    fig.savefig(dest / "03_probabilidad_cero_y_distribucion.png",dpi=160)
    plt.close(fig)
    bins = ["1–5","6–10","11–20","21–50","51–100",">100"]
    fig,axes = plt.subplots(1,2,figsize=(13,5.2),layout="constrained")
    for name in PRIMARY:
        f = groups.loc[groups.modelo.eq(name) & groups.anio.eq("2021–2023") & groups.eje.eq("estrato_N")].set_index("grupo").reindex(bins)
        axes[0].plot(range(6),f.RMSE_pp,marker="o",color=COLOR[name],label=LABEL[name])
        axes[1].plot(range(6),f.kappa_mediana,marker="o",color=COLOR[name],label=LABEL[name])
    for ax in axes:
        ax.set_xticks(range(6),bins,rotation=30)
        ax.set_xlabel("Alumnos por fila (N)")
        ax.grid(axis="y",alpha=.22)
    axes[0].set(title="Error por matrícula",ylabel="RMSE (puntos porcentuales)")
    axes[1].set(title="Concentración beta-binomial por matrícula",ylabel="Mediana de kappa (escala log)",yscale="log")
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle("2021–2023: se conservan los grupos pequeños y todas las tasas extremas")
    fig.savefig(dest / "04_matricula_y_precision.png",dpi=160)
    plt.close(fig)
    candidates = ["BB_global_actual","BB_media_kappaX_OOF","BB_media_kappaX_alternada"]
    fig,axes = plt.subplots(1,3,figsize=(15,4.8),layout="constrained",sharey=True)
    for ax,metric,title in zip(axes,["RMSE_pp","RMSE_ceros_pp","Brier_cero"],["RMSE global (pp)","RMSE en ceros (pp)","Brier del cero"]):
        f = boot.loc[boot.anio.eq("2021–2023") & boot.control.eq("C55_control") & boot.metrica.eq(metric)].set_index("candidato").loc[candidates]
        center = f.delta_candidato_menos_control.to_numpy()
        ax.hlines(range(3),f.IC95_inferior,f.IC95_superior,color="#008577",linewidth=2)
        ax.scatter(center,range(3),color="#243e5d",zorder=3)
        ax.axvline(0,color="#777",linewidth=.8)
        ax.set(title=title,xlabel="Candidato menos C55\nNegativo: menor error")
        ax.set_yticks(range(3),[LABEL[n] for n in candidates])
        ax.grid(axis="x",alpha=.22)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axes[0].invert_yaxis()
    fig.suptitle("IC 95%: 1.000 remuestreos pareados de servicios completos")
    fig.savefig(dest / "05_incertidumbre.png",dpi=160)
    plt.close(fig)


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
    md("""# Beta-binomial con media y dispersión variables

Ensayo retrospectivo de 2021–2023. Cada modelo aprende de 2015 hasta el año anterior.
Se conservan las mismas 219.950 filas de Secundaria, el denominador N y la respuesta D/N.
No se incorporaron observaciones de 2024 ni nuevas fuentes externas.

La prueba separa mejorar la predicción media, la probabilidad de cero y la incertidumbre sobre la tasa.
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
OUT = ROOT / "resultados_modelamiento_s2/prueba_beta_binomial_dispersion_variable_20261127"
REENTRENAR = False
if REENTRENAR:
    for fase in ["OOF", "alternada"]:
        subprocess.run([sys.executable, "-u", "ejecutar_beta_variable_2021_2023.py", "--fase", fase], cwd=ROOT, check=True)
protocol = json.loads((OUT / "protocolo_antes_ajustes.json").read_text(encoding="utf-8"))
assert protocol["evaluaciones"] == [2021, 2022, 2023] and protocol["sin_fuentes_2024"]
m = pd.read_csv(OUT / "metricas_anuales_y_conjuntas.csv", sep=";", dtype={"anio":str})
g = pd.read_csv(OUT / "metricas_por_grupo.csv", sep=";", dtype={"anio":str})
boot = pd.read_csv(OUT / "bootstrap_pareado_servicios.csv", sep=";", dtype={"anio":str})
display(m.loc[m.anio.ne("2021–2023"), ["anio","modelo","n","R2","RMSE_pp","MAE_pp","RMSE_ceros_pp","RMSE_positivos_pp"]].round(6))
''')
    md("""## Qué se ajusta

La media usa las mismas 55 entradas y 300 árboles de la beta-binomial anterior.
La precisión kappa es función de matrícula, grado, cambios previos de tasas y longitud/ausencia de historia; todos sus insumos pertenecen a esas 55 entradas.

- **Histórica OOF:** ajustar kappa con predicciones de años anteriores, cada una obtenida entrenando antes de su año; después reajustar la media con esa precisión.
- **Alternada:** misma inicialización; actualizar la precisión tras 100, 200 y 300 árboles usando únicamente el entrenamiento.

La base de precisión se fija con el pasado. La regularización y los límites se fijaron antes de los nuevos resultados.
Es una adaptación Python/LightGBM del principio GAMLSS; no es una ejecución del paquete R ni una garantía de óptimo conjunto.
""")
    code(r'''
display(Image(filename=str(OUT / "figuras/01_media_r2_rmse.png")))
display(m.loc[m.anio.eq("2021–2023"), ["modelo","R2","RMSE_pp","MAE_pp","sesgo_pp"]].round(6))
''')
    md("""## Ceros y positivos

La desviación de las medias predichas en filas con Y=0 es un diagnóstico retrospectivo.
La varianza predictiva beta-binomial describe incertidumbre antes de observar Y. Son cantidades diferentes.

En ceros, RMSE² = media predicha² + varianza de las medias predichas.
No se usa la respuesta observada para elegir la fórmula de predicción.
""")
    code(r'''
display(Image(filename=str(OUT / "figuras/02_ceros_y_positivos.png")))
display(pd.read_csv(OUT / "descomposicion_error_ceros.csv", sep=";").round(6))
''')
    md("""## Control que cambia solo la dispersión

`C55_solo_dispersionX` conserva exactamente la misma media que C55. Su R², RMSE, MAE y desviación de medias en ceros son idénticos.
La probabilidad de cero y la NLL pueden cambiar. Para C55 se añade una ley BB de referencia a su media; esa distribución no es una salida nativa del control.

Con N=1, BB se reduce a Bernoulli: kappa no afecta la probabilidad de cero. Estas filas siguen presentes en el ajuste de la media y la evaluación.
""")
    code(r'''
display(Image(filename=str(OUT / "figuras/03_probabilidad_cero_y_distribucion.png")))
display(m[["anio","modelo","NLL_BB","Brier_cero","Logloss_cero","ceros_pct","P0_media_pct"]].round(6))
''')
    code(r'''
display(Image(filename=str(OUT / "figuras/04_matricula_y_precision.png")))
display(g.loc[g.anio.eq("2021–2023") & g.eje.eq("estrato_N"),
              ["modelo","grupo","n","RMSE_pp","RMSE_ceros_pp","Brier_cero","kappa_mediana"]].round(6))
''')
    md("""## Incertidumbre

1.000 remuestreos pareados de servicios completos, con sus grados y años juntos.
Los intervalos son condicionales a los ajustes; no incluyen selección, reentrenamiento ni nuevos choques temporales.
No se interpretan los múltiples intervalos como pruebas familiares corregidas.
""")
    code(r'''
display(Image(filename=str(OUT / "figuras/05_incertidumbre.png")))
display(boot.loc[boot.control.eq("C55_control") & boot.candidato.str.startswith("BB_media_") & boot.metrica.eq("RMSE_pp"),
                 ["anio","candidato","delta_candidato_menos_control","IC95_inferior","IC95_superior"]].round(6))
findings = json.loads((OUT / "conclusiones_comparacion.json").read_text(encoding="utf-8"))
display(pd.DataFrame([{k:v for k,v in row.items() if k != "resultados_anuales"} for row in findings["hallazgos"]]))
''')
    md("""## Verificación y uso

Los controles anteriores permanecen intactos. Se verifican los nuevos modelos recargados, el número real de árboles, los periodos históricos y la invariancia al modificar las respuestas contemporáneas.

```python
from predecir_beta_variable_2021_2023 import load_recipe, predict_recipe
receta = load_recipe(2023, "BB_media_kappaX_OOF")
mu, kappa, prob_cero, varianza = predict_recipe(receta, datos_con_55_entradas)
```

La disponibilidad de una receta no implica que deba reemplazar al control: eso depende de las métricas anteriores.
""")
    code(r'''
audit = json.loads((OUT / "verificacion_independiente.json").read_text(encoding="utf-8"))
rows = json.loads((OUT / "verificacion_predicciones_y_filas.json").read_text(encoding="utf-8"))
pilot = json.loads((OUT / "verificacion_numerica_piloto.json").read_text(encoding="utf-8"))
assert len(audit["recargas"]) == 15 and rows["total"] == 15 and rows["filas_por_modelo"] == 219950
assert rows["dispersion_sola_no_cambia_media"] and rows["N1_prob_cero_no_depende_precision"]
assert pilot["native_igual_control_sklearn"] and pilot["derivadas_mu_y_kappa_verificadas"]
assert all(x["sin_cambios"] for x in audit["fuentes_originales"])
print("15 comparaciones verificadas; 55 entradas de media; ninguna observación de 2024 incorporada.")
''')
    md("""## Alcance

2021–2023 ya se habían explorado: esta evaluación es retrospectiva. No están acreditadas las fechas de publicación de todos los insumos.
2021–2022 mantienen la salvedad administrativa de promoción guiada.
Se revisaron fuentes con posibles variables nuevas, pero no se incorporaron porque no se pudieron verificar sus diccionarios, claves y cortes históricos; consultar `REVISION_FUENTES_2021_2023.txt`.
""")
    md("## Bibliografía aplicada\n\n"+"\n\n".join(f"- {r['autor']} ({r['anio']}). [{r['titulo']}]({r['url']}). {r['uso']}" for r in REFS))
    nb = nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"name":"tesis_mejora_20261126","display_name":"Python (tesis mejora)","language":"python"}})
    nbf.write(nb,NOTEBOOK)
    NotebookClient(nb,timeout=240,startup_timeout=90,kernel_name="tesis_mejora_20261126",resources={"metadata":{"path":str(ROOT)}}).execute()
    nbf.write(nb,NOTEBOOK)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs",[]) if o.output_type == "error"]
    assert not errors
    write(OUT / "verificacion_notebook.json",{"archivo":str(NOTEBOOK.relative_to(ROOT)),"sha256":sha256(NOTEBOOK),
        "celdas":len(nb.cells),"celdas_codigo":sum(c.cell_type == "code" for c in nb.cells),"errores":len(errors),"reentrenar_por_defecto":False})
    print("Notebook ejecutado sin errores",flush=True)


def manifest():
    assert json.loads((OUT / "verificacion_notebook.json").read_text(encoding="utf-8"))["errores"] == 0
    paths = [p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest_entrega_sha256.json"]
    paths += [NOTEBOOK,*[ROOT / file for file in ["beta_binomial_dispersion_variable.py","ejecutar_beta_variable_2021_2023.py",
        "evaluar_beta_variable_2021_2023.py","predecir_beta_variable_2021_2023.py","entregar_beta_variable_2021_2023.py",
        "tmp/verificar_beta_variable.py","tmp/estado_beta_variable.py","tmp/verificar_entrega_beta_variable.py","tmp/comparar_configuracion_beta_variable.py","modelos_conteos_ceros.py","trigamma_conteos.py",
        "probar_mezcla_gpboost_2021_2023.py","validar_ceros_contexto.py","contexto_actual_servicio.py",
        "mejorar_modelo_con_historial.py","historial_desercion.py","familias_solicitadas_tesis.py"]]]
    write(OUT / "manifest_entrega_sha256.json",{"fecha_utc":datetime.now(timezone.utc).isoformat(),
        "archivos":{str(p.relative_to(ROOT)):sha256(p) for p in sorted(paths)},"python":sys.version,
        "paquetes":{p:version(p) for p in ["numpy","pandas","scipy","scikit-learn","lightgbm","numexpr","joblib","threadpoolctl","matplotlib","nbformat","nbclient","ipykernel"]}})
    print(f"Entrega registrada:{len(paths)}archivos",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase",choices=["informe","texto","notebook","cerrar"],required=True)
    fase = parser.parse_args().fase
    if fase == "informe":
        figures()
        report()
    elif fase == "texto":
        report()
    elif fase == "notebook":
        notebook()
    else:
        manifest()
