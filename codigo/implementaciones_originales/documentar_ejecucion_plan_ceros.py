"""Entrega reproducible de la ejecución del plan de conteos y ceros."""
from __future__ import annotations

import json
import ast
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
from nbclient import NotebookClient

from modelos_conteos_ceros import OUT, ROOT, MEANS, sha256, write
from contrastar_plan_conteos import FINAL

NOTEBOOK = ROOT / "Ejecucion plan conteos y ceros 20261126.ipynb"
REFERENCES = [
    ("Williams (1982)", "Extra-Binomial Variation in Logistic Linear Models", "https://doi.org/10.2307/2347977", "Motiva incorporar variación extra-binomial; el boosting beta-binomial implementado es una adaptación local, no el algoritmo GLIM del artículo."),
    ("Brown (2008)", "In-season prediction of batting averages", "https://arxiv.org/abs/0803.3697", "Proporciones con denominadores, historia y estabilización bayesiana; aplicación de otro dominio, sin garantía de mejora educativa."),
    ("Niculescu-Mizil y Caruana (2005)", "Predicting good probabilities with supervised learning", "https://doi.org/10.1145/1102351.1102430", "Motiva comparar calibración logística e isotónica; sus resultados no garantizan transferencia temporal en esta base."),
    ("Roberts et al. (2017)", "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", "https://doi.org/10.1111/ecog.02881", "Fundamento de particiones compatibles con tiempo y dependencia; no convierte años explorados en holdout nuevo."),
    ("Gneiting (2011)", "Making and Evaluating Point Forecasts", "https://arxiv.org/abs/0912.0902", "Separar función predictiva y métricas; una mejora probabilística con media fija no aumenta R²."),
    ("Field y Welsh (2007)", "Bootstrapping clustered data", "https://doi.org/10.1111/j.1467-9868.2007.00593.x", "Remuestreo de servicios completos; los intervalos reportados son condicionales a los modelos ajustados."),
    ("SciPy, documentación oficial", "scipy.stats.betabinom", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.betabinom.html", "Implementación independiente de la distribución con soporte0..N, usada para verificar logpmf y P0."),
    ("scikit-learn, documentación oficial", "Probability calibration", "https://scikit-learn.org/stable/modules/calibration.html", "Separación de datos para entrenamiento/calibración; adaptación a bloques temporales anteriores y reajuste de base."),
    ("LightGBM, documentación oficial", "LGBMRegressor, custom objective", "https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html", "API de gradiente y hessiano sobre margen crudo; soporte para pérdida personalizada."),
    ("NIST DLMF", "Polygamma functions, ecuaciones5.15.5y5.15.8", "https://dlmf.nist.gov/5.15", "Recurrencia y expansión de trigamma usadas para acelerar las mismas ecuaciones; no es un cambio de modelo."),
    ("MINEDU, catálogo oficial", "Matriculación y Trayectoria Estudiantil2021–2024", "https://www.datosabiertos.gob.pe/dataset/matriculaci%C3%B3n-y-trayectoria-estudiantil-2021-2024", "Catálogo de señales posibles de edad y atraso; archivos/diccionario no inspeccionados por403. No cubre el desarrollo2015–2018 ni se incorporó a los resultados."),
]


def csv(name, final=False):
    return pd.read_csv((FINAL if final else OUT) / name, sep=";")


def figures():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    cv = csv("comparacion_oof.csv").set_index("modelo")
    names = ["C55_anterior", "C55_fijo300", "Binomial_N", "BetaBinomial", "Contexto_EB_estimado", "Contexto_ventana2", "Contexto_peso_temporal"]
    labels = ["C55 anterior", "C55 fijo300", "Binomial (peso N)", "Beta-binomial", "Contexto + EB", "Ventana 2 años", "Peso temporal"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.4), sharey=True, constrained_layout=True)
    for ax, metric, title in zip(axes, ["RMSE_pp", "MAE_pp", "RMSE_ceros_pp"], ["RMSE global", "MAE global", "RMSE en ceros observados"]):
        values = cv.loc[names, metric].to_numpy()
        ax.scatter(values, range(len(names)), c=["#222222"]+["#007c83"]*6, s=40)
        ax.axvline(values[0], color="#555555", linestyle="--", alpha=.5)
        spread = max(np.ptp(values), .01)
        ax.set_xlim(values.min()-spread*.25, values.max()+spread*.25)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.4f}", (v, i), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
        ax.set(title=title, xlabel="Puntos porcentuales · menor es mejor")
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(len(names)), labels)
    axes[0].invert_yaxis()
    fig.suptitle("Plan ejecutado · mismas 140.213 filas de desarrollo", fontweight="bold", fontsize=12)
    fig.savefig(OUT / "01_comparacion_tasa.png", dpi=160)
    plt.close(fig)

    ann = csv("comparacion_por_anio.csv")
    names = ["C55_anterior_binomial", "C55_anterior_beta_binomial", "C55_anterior", "C55_P0_logistica", "C55_P0_isotonica", "C55_P0_logistica_reciente"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    display_names = ["Binomial", "Beta-binomial", "P0 anterior", "Logística", "Isotónica", "Logística reciente"]
    for ax, metric, title in zip(axes, ["Brier_cero", "logloss_cero"], ["Brier de cero", "Log-loss de cero"]):
        for year, color, marker in [(2017, "#007c83", "o"), (2018, "#bc3c55", "s")]:
            part = ann.loc[ann["año"].eq(year)].set_index("modelo").loc[names]
            ax.plot(range(len(names)), part[metric], marker=marker, color=color, label=str(year))
        ax.set_xticks(range(len(names)), display_names, rotation=25, ha="right")
        ax.set_title(title+" · menor es mejor")
        ax.grid(axis="y", alpha=.2)
        ax.legend()
    fig.suptitle("Cambiar la distribución o calibrar conserva la media C55", fontweight="bold")
    fig.savefig(OUT / "02_distribucion_y_calibracion.png", dpi=160)
    plt.close(fig)

    future = csv("comparacion_2019_2023.csv", final=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    mean = future.loc[future.modelo.eq("C55_fijo300_binomial")]
    axes[0].plot(mean["año"], mean.R2, "o-", color="#007c83")
    axes[0].axhline(0, color="#555555", linewidth=1)
    axes[0].set(title="R² de la tasa C55 fijo300", ylabel="R² convencional")
    for name, label, color in [("C55_fijo300_binomial", "Referencia binomial", "#bb6d00"),
                                ("C55_fijo300_beta_binomial", "Beta-binomial", "#657786"),
                                ("C55_fijo300_P0_sin_calibrar", "Clasificador sin calibrar", "#007c83"),
                                ("C55_fijo300_P0_logistica_reciente", "Logística reciente", "#bc3c55")]:
        part = future.loc[future.modelo.eq(name)]
        axes[1].plot(part["año"], part.Brier_cero, "o-", label=label, color=color)
        axes[2].plot(part["año"], part.prob_cero_promedio_pct, "o-", color=color, label=label)
    axes[2].plot(mean["año"], mean.ceros_observados_pct, "k--", label="Ceros observados")
    axes[1].set(title="Brier de cero", ylabel="Menor es mejor")
    axes[2].set(title="Frecuencia de ceros y predicción", ylabel="Porcentaje")
    for ax in axes:
        ax.set_xticks(range(2019, 2024))
        ax.set_xlabel("Año evaluado; ajuste solo con pasado")
        ax.grid(alpha=.2)
        ax.axvspan(2019.8, 2022.2, color="#dddddd", alpha=.2)
    axes[2].legend(fontsize=7, loc="best")
    fig.suptitle("Estabilidad retrospectiva · 2020–2022 con salvedad de promoción guiada", fontweight="bold", fontsize=11)
    fig.savefig(OUT / "03_estabilidad_2019_2023.png", dpi=160)
    plt.close(fig)

    intervals = csv("sensibilidad_bootstrap_servicios.csv")
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    origin = cv.loc["C55_anterior"]
    for name, label, color, offset in [("BetaBinomial", "Beta-binomial", "#007c83", (8, 8)),
                                       ("Binomial_N", "Binomial con peso N", "#bc3c55", (8, -16))]:
        point = cv.loc[name]
        dx, dy = origin.RMSE_pp-point.RMSE_pp, origin.RMSE_ceros_pp-point.RMSE_ceros_pp
        part = intervals.loc[intervals.control.eq("C55_anterior") & intervals.candidato.eq(name)].set_index("metrica")
        xlo, xhi = part.loc["ganancia_RMSE_pp", ["p025", "p975"]]
        ylo, yhi = part.loc["ganancia_RMSE_ceros_pp", ["p025", "p975"]]
        ax.errorbar(dx, dy, xerr=[[max(0, dx-xlo)], [max(0, xhi-dx)]],
                    yerr=[[max(0, dy-ylo)], [max(0, yhi-dy)]], fmt="o", color=color, capsize=4)
        ax.annotate(label, (dx, dy), xytext=offset, textcoords="offset points", color=color)
    ax.axvline(0, color="#444444", linewidth=1)
    ax.axhline(0, color="#444444", linewidth=1)
    ax.scatter([0], [0], color="black", s=25)
    ax.set(title="Mejorar los ceros puede implicar un compromiso global",
           xlabel="Ganancia de RMSE global frente a C55 (pp) · positiva mejora",
           ylabel="Ganancia de RMSE en ceros (pp) · positiva mejora")
    ax.grid(alpha=.2)
    fig.suptitle("Desarrollo2017–2018 · intervalos marginales por servicios, condicionales", fontsize=10)
    fig.savefig(OUT / "04_compromisos_e_incertidumbre.png", dpi=160)
    plt.close(fig)


def report():
    selection = json.loads((OUT / "seleccion_antes_contraste_2019_2023.json").read_text(encoding="utf-8"))
    cv, annual = csv("comparacion_oof.csv"), csv("comparacion_por_anio.csv")
    future = csv("comparacion_2019_2023.csv", final=True)
    indexed = cv.set_index("modelo")
    base = indexed.loc["C55_anterior"]
    k17 = json.loads((OUT / "precision_solo_pasado_para_2017.json").read_text(encoding="utf-8"))
    k18 = json.loads((OUT / "precision_solo_pasado_para_2018.json").read_text(encoding="utf-8"))
    bibliography = "\n\n".join(f"{a}. {t}. {u}\nAlcance: {scope}" for a,t,u,scope in REFERENCES)
    compromise_path = OUT / "compromiso_beta_binomial_2019/comparacion_compromiso_2019.csv"
    compromise = pd.read_csv(compromise_path, sep=";")
    pd.DataFrame(REFERENCES, columns=["autores", "titulo", "url", "alcance"]).to_csv(OUT / "bibliografia_y_alcance.csv", sep=";", index=False, encoding="utf-8-sig")
    primary = ["modelo", "R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp", "RMSE_positivos_pp", "Brier_cero", "logloss_cero", "NLL_conteo"]
    lines = ["EJECUCIÓN DEL PLAN: CONTEOS, CEROS, SUAVIZADO Y TIEMPO", "",
        "Decisión registrada con desarrollo2017–2018:",
        "Media conservada/seleccionada: "+selection["media"],
        "Probabilidad de cero conservada/seleccionada: "+selection["probabilidad_cero"], "",
        "El control C55 anterior tiene R² %.9f, RMSE %.6f pp y MAE %.6f pp. La selección registrada conserva esa receta: esta ronda NO ha demostrado una mejora adicional conjunta de R², MAE y error de ceros en ambos años. La beta-binomial reduce MAE y error de ceros con un pequeño compromiso en RMSE global y un aumento del error en positivos. Una mejor NLL o probabilidad de cero no equivale a elevar R²." % (base.R2, base.RMSE_pp, base.MAE_pp), "",
        "Qué se ejecutó", 
        "1. Contrato temporal de55entradas y exploración del inventario. Fechas históricas de publicación NO_ACREDITADAS; escenario retrospectivo después de disponer de matrícula t. Las etiquetas de t-1 basadas en retorno maduran con matrícula t. No se garantiza uso antes del cierre de matrícula.2024excluido por etiqueta incompleta. No hay señales locales de asistencia o movilidad identificadas por nombre.",
        "2. Seis recetas de tasa: C55fijo300, binomial (CE con pesoN), beta-binomial con pérdida de conteos exacta, dos características EB aprendidas añadidas a55 (se mantienen pseudoconteos20/50), ventana2años y ponderación con semivida2años.300iteraciones fijadas antes de revisar resultados nuevos; ningún eval_set o early stopping en estos ajustes.",
        "Ponderar la entropía cruzada de D/N porN equivale a minimizar una pérdida binomial proporcional, omitiendo durante el ajuste el término combinatorio que no depende de la media; la NLL evaluada sí lo incluye. Las ponderaciones se normalizan según la receta. El mismo valor nominal de regularización no implica igual penalización relativa para distintas pérdidas: se comparan recetas predictivas completas, no un efecto causal aislado de la función objetivo.",
        "3. Calibración logística, isotónica, logística que añade log1p(N) y variantes de año reciente; comparación con el mismo clasificador sin calibrar. Datos de calibración son predicciones rolling de años anteriores. El clasificador se reajusta con todo el pasado, por lo que la transferencia del calibrador es una hipótesis evaluada, no una identidad de calibración futura.",
        "4. Sensibilidad pareada por servicios; congelación de decisión antes de medir nuevos contrastes2019–2023; ajuste expansivo de C55fijo300 y clasificador300 en cada año. Se comparan también todos los calibradores como contraste exploratorio, sin volver a elegir ganador. En2019se conserva adicionalmente C55anterior425/456.",
        "5. Verificación independiente de fuentes, claves, todas las etiquetas y matrículas, métricas y logpmf contra SciPy; modelos recargados y respuestas perturbadas sin cambiar predicciones. No se eliminaron filas de evaluación ni valores extremos válidos.", "",
        "Dispersión y fundamento del modelo", 
        f"Precisión antes de2017: kappa={k17['kappa']:.6f}, rho={k17['rho']:.6f}; Pearson medio respecto de varianza binomial={k17['Pearson_sobre_N']:.6f}.",
        f"Precisión antes de2018: kappa={k18['kappa']:.6f}, rho={k18['rho']:.6f}; Pearson medio={k18['Pearson_sobre_N']:.6f}.",
        "Var(D/N)=mu(1-mu)/N*[1+(N-1)/(kappa+1)] bajo la beta-binomial. La dispersión residual incluye heterogeneidad y posible error de la media; no identifica ceros estructurales ni mide ruido irreducible. ParaN=1, la ley coincide con Bernoulli. La pérdida personalizada usa gradiente y hessiano analíticos; su hessiano se estabiliza a mínimo1e-5 cuando la función no es convexa en el logit. No es un método nuevo atribuido a Williams ni una beta inflada continua.",
        "El diagnóstico MSE/varianza porN es descriptivo posterior a la selección; no se usó para retocar candidatos.", "",
        "Comparación de desarrollo: mismas140.213filas; errores de tasa en puntos porcentuales, Brier/log-loss sin multiplicar por100.",
        "Lectura de probabilidades en la tabla: C55_anterior conserva el clasificador previo. Los sufijos binomial y beta_binomial indican la ley usada. Binomial_N usa su ley binomial; las otras medias nuevas se acompañan de la referencia beta-binomial con precisión del pasado. C55_P0_* conserva la media anterior y cambia únicamente el clasificador/calibración. Las diferencias de Brier no se atribuyen exclusivamente al cambio de la media.",
        cv[primary].to_string(index=False, float_format=lambda v:f"{v:.6f}"), "",
        "Resultados de tasa por año", annual.loc[annual.modelo.isin(["C55_anterior", *MEANS]), ["modelo", "año", "R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp"]].to_string(index=False, float_format=lambda v:f"{v:.6f}"), "",
        "Reglas de aceptación, fijadas antes de comparar", csv("decisiones_desarrollo.csv").to_string(index=False),
        "Tasa: menorRMSE, MAEno mayor y RMSEde cerosno mayor en AMBOSaños frente aC55anterior. Probabilidad: Brier/log-loss menores en ambos años frente a mismo clasificador sin calibrar y frente a la salida anterior; sin empeorar esas métricas enN<=10. Los candidatos que solo mejoran una métrica quedan como compromisos, no ganadores conjuntos.", "",
        "Estabilidad2019–2023: todas las recetas principales con300iteraciones fijas",
        future.loc[future.modelo.isin(["C55_fijo300_binomial", "C55_fijo300_beta_binomial", "C55_fijo300_P0_sin_calibrar", "C55_fijo300_P0_logistica_reciente"]), ["modelo", "año", "n", "R2", "RMSE_pp", "MAE_pp", "Brier_cero", "logloss_cero"]].to_string(index=False, float_format=lambda v:f"{v:.6f}"), "",
        "Los años2019–2023ya se habían explorado y NOson una confirmación independiente.2020–2022tienen una salvedad sobre promoción guiada. La zona sombreada de la figura identifica ese período; no se interpretan sus diferencias como efecto causal. Los atributos mantienen límites de disponibilidad histórica. La lista de variantes no cambió por lo observado en estos años.",
        "Los intervalos de1.000remuestreos de servicios completos son condicionales a modelos ya ajustados. Excluyen selección, reajuste e incertidumbre temporal; no garantizan una mejora futura.", "",
        "Alternativa de compromiso: ampliación exploratoria2019", 
        "Después de cerrar desarrollo se registró una prueba adicional de la beta-binomial, porque mejora MAE y RMSEde ceros aunque no pasa el criterio conjunto de2018. Se reajustó con2015–2018,300iteraciones fijas, precisión aprendida con predicciones2016–2018. Se conserva la selección principal anterior, cualquiera sea el resultado de2019. La probabilidad del clasificador anterior se limita por la nueva media yN; esa combinación especifica momentos coherentes, no toda una ley de conteos. La NLLse informa solo para la ley beta-binomial.",
        compromise[["modelo", "R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp", "RMSE_positivos_pp", "Brier_cero"]].to_string(index=False, float_format=lambda v:f"{v:.6f}"),
        "La receta recargable alternativa está en compromiso_beta_binomial_2019/receta_alternativa_compromiso.json. No se declara ganador conjunto ni se elige por2019. La aceleración de trigamma se verificó contra SciPy: mismas ecuaciones y diferencias del hessiano del orden de1e-11. El código original del desarrollo se conserva con su SHA256.", "",
        "Estado de las etapas que dependen de nuevos datos", 
        "Se ejecutó la auditoría de disponibilidad, pero falta evidencia documental de fechas de publicación para certificar predicción ex ante. El catálogo oficial2023/2024describe alumnos matriculados en2023que no volvieron en2024(SIAGIE,corte27/01/2025); no es una etiqueta2024→2025. La descripción indica nivel distrital y otro campo menciona código modular; esa granularidad necesita inspección del archivo. Al abrir el portal se recibió403, aunque sus metadatos estaban indexados. No se incorporó como validación. No hay en los archivos una etiqueta completa aún no examinada. La confirmación independiente queda pendiente de ese insumo; no puede obtenerse repitiendo ajustes sobre años ya vistos. Fuente: https://www.datosabiertos.gob.pe/dataset/tasa-y-n%C3%BAmero-de-desertores-en-educaci%C3%B3n-primaria-y-secundaria-20232024", "",
        "La búsqueda adicional localizó el catálogo Matriculación y Trayectoria Estudiantil2021–2024con edad, sexo, nacionalidad y atraso escolar. La apertura del catálogo y diccionario también devolvió403: no se certifican sus columnas ni granularidad más allá del resumen indexado. No cubre2015–2018, por lo que no se mezcló con la comparación actual ni se trasladaron atributos futuros a filas antiguas. La situación final contemporánea requeriría, además, descartar información posterior a la fecha de emisión. Es una oportunidad registrada para otro protocolo, no una mejora medida aquí.", "",
        "Artefactos", 
        "contrato_temporal_55_variables.csv; protocolo_antes_resultados.json; bases/; modelos/; comparacion_oof.csv; comparacion_por_anio.csv; comparacion_por_matricula.csv; diagnostico_dispersion_por_N.csv; decisiones_desarrollo.csv; seleccion_antes_contraste_2019_2023.json; sensibilidad_bootstrap_servicios.csv; contraste_2019_2023/; verificacion_independiente_final.json.",
        "Cuaderno ejecutado: "+NOTEBOOK.name, "",
        "Sustento bibliográfico y alcance", bibliography]
    text = "\n\n".join(lines)+"\n"
    for before, after in {"desarrollo2017": "desarrollo 2017", "comparación2019": "comparación 2019",
        "55entradas": "55 entradas", "300iteraciones": "300 iteraciones", "2019se": "2019 se",
        "años2019": "años 2019", "2024en": "2024 en", "no retorno de t-1": "no retorno de t-1",
        "RMSEde": "RMSE de", "MAEy": "MAE y", "NLLse": "NLL se", "P0se": "P0 se",
        "C55anterior": "C55 anterior", "C55fijo300": "C55 fijo300", "AMBOSaños": "AMBOS años",
        "ambos años": "ambos años", "de1.000": "de 1.000", "20/50ya": "20/50 ya",
        "año2024": "año 2024", "dataset2023": "dataset 2023", "etiqueta2024": "etiqueta 2024"}.items():
        text = text.replace(before, after)
    (OUT / "INFORME_EJECUCION_PLAN_CEROS.txt").write_text(text, encoding="utf-8")
    return text


def notebook():
    nb = nbf.v4.new_notebook()
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip()))
    md("""
    # Ejecución del plan: conteos y ceros

    Secundaria, servicio × grado × año. Tasa original D/N, sin eliminar ceros o extremos válidos. Desarrollo2017–2018; contraste2019–2023ya explorado. **La ejecución normal de este cuaderno no entrena modelos.**
    """)
    code(r'''
    from pathlib import Path
    import json, sys
    import numpy as np
    import pandas as pd
    from IPython.display import display, Image
    roots = [Path.cwd(), *Path.cwd().parents, Path(r"C:/Users/USUARIO/Downloads/cod tesis")]
    ROOT = next(p for p in roots if (p / "modelos_conteos_ceros.py").exists())
    OUT = ROOT / "resultados_modelamiento_s2/plan_ceros_conteos_20261126"
    FINAL = OUT / "contraste_2019_2023"
    def table(name, final=False):
        return pd.read_csv((FINAL if final else OUT) / name, sep=";")
    def js(path):
        return json.loads(path.read_text(encoding="utf-8"))
    pd.set_option("display.max_columns", 16)
    pd.set_option("display.float_format", lambda v:f"{v:.6f}")
    print(OUT)
    ''')
    md("""
    ## Contrato y protocolo registrados

    Las fechas de publicación históricas no se inventan. Los resultados de no retorno de t-1 requieren conocer matrícula t. El escenario prospectivo debe precisar la fecha de emisión. No se convierten los ceros incompletos de2024en negativos. Las nuevas300iteraciones son fijas; el control anterior seleccionó iteraciones en desarrollo y se conserva explícitamente.
    """)
    code('''
    display(table("contrato_temporal_55_variables.csv"))
    display(pd.Series(js(OUT / "protocolo_antes_resultados.json")))
    ''')
    md("""
    ## Comprobación numérica de la pérdida

    La beta-binomial modela conteos de0aN. Precisión aprendida con predicciones de años pasados; media con objetivo de conteos exacto, adaptación a árboles. Se aplica enlace logit y se conserva el intercepto fuera del Booster al recargar. La estabilización de hessiano está documentada.
    """)
    code('''
    display(pd.Series(js(OUT / "verificacion_numerica_beta_binomial.json")))
    display(pd.DataFrame([js(OUT / f"precision_solo_pasado_para_{y}.json") for y in [2017,2018]]))
    ''')
    md("""
    ## Resultado de las recetas de tasa

    Comparación de la media actual con binomial, beta-binomial, dos entradas EB aprendidas, ventana2años y peso temporal. Los pseudoconteos20/50ya existían y se mantienen en el control. Se informan RMSEglobal, MAEy RMSEen ceros para impedir declarar una mejora conjunta cuando hay un compromiso.
    """)
    code('''
    cv = table("comparacion_oof.csv")
    names = ["C55_anterior", "C55_fijo300", "Binomial_N", "BetaBinomial", "Contexto_EB_estimado", "Contexto_ventana2", "Contexto_peso_temporal"]
    display(cv.loc[cv.modelo.isin(names), ["modelo", "R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp", "RMSE_positivos_pp", "NLL_conteo"]])
    display(Image(filename=str(OUT / "01_comparacion_tasa.png")))
    ''')
    md("""
    ## Distribución y calibración: media intacta

    Cambiar la ley binomial a beta-binomial o añadir un calibrador no cambia R²si la media permanece fija. Los calibradores usan predicciones rolling anteriores al año evaluado. Luego se aplica coherencia entre media y probabilidad positiva: mu<=P(Y>0)<=min(Nmu,1).
    """)
    code('''
    names = ["C55_anterior_binomial", "C55_anterior_beta_binomial", "C55_anterior", "C55_P0_sin_calibrar", "C55_P0_logistica", "C55_P0_isotonica", "C55_P0_logistica_reciente"]
    annual = table("comparacion_por_anio.csv")
    display(annual.loc[annual.modelo.isin(names), ["modelo", "año", "R2", "Brier_cero", "logloss_cero", "NLL_conteo"]])
    display(Image(filename=str(OUT / "02_distribucion_y_calibracion.png")))
    ''')
    md("""
    ## Diagnóstico por matrícula y dispersión

    La beta-binomial amplía la varianza binomial. La razón entre MSEy varianza estimada sirve como diagnóstico descriptivo; mezcla error de media y de dispersión. No estima un techo deR²ni demuestra ceros estructurales. Este diagnóstico no se usó para reajustar la lista de candidatos.
    """)
    code('''
    display(table("comparacion_por_matricula.csv").query("modelo in ['C55_anterior','Binomial_N','BetaBinomial']"))
    display(table("diagnostico_dispersion_por_N.csv"))
    ''')
    md("""
    ## Decisión antes del contraste posterior

    Una media candidata debe reducir RMSEsin elevar MAEni RMSEde ceros en ambos años. Para cambiarP0se exigen mejoras deBriery log-lossen ambos años, frente al mismo clasificador sin calibrar y frente a la salida anterior, incluyendoN<=10. No se escoge después una regla más favorable al ver2019.
    """)
    code('''
    display(table("decisiones_desarrollo.csv"))
    display(pd.Series(js(OUT / "seleccion_antes_contraste_2019_2023.json")))
    display(table("sensibilidad_bootstrap_servicios.csv"))
    ''')
    md("""
    ## Estabilidad2019–2023

    Entrenamiento expansivo solo con años previos. Control comparable de300iteraciones en todos los años; en2019también se conserva el modelo anterior425/456. Las variantes no elegibles son solo contrastes exploratorios.2020–2022tienen una salvedad de promoción guiada. Todos estos años ya se exploraron; no son una validación independiente.
    """)
    code('''
    future = table("comparacion_2019_2023.csv", final=True)
    display(future)
    display(Image(filename=str(OUT / "03_estabilidad_2019_2023.png")))
    ''')
    md("""
    ## Alternativa de compromiso conservada

    Ampliación exploratoria registrada después de desarrollo, antes de reajustar o medir la beta-binomial en2019. No cambia la selección principal. Se conserva el modelo y se compara su ley de conteos y su media con el clasificador de ceros anterior, con soporte coherente. Los intervalos no demuestran equivalencia ni no inferioridad del RMSE global.
    """)
    code('''
    alternative = OUT / "compromiso_beta_binomial_2019"
    display(pd.read_csv(alternative / "comparacion_compromiso_2019.csv", sep=";"))
    display(pd.Series(js(alternative / "receta_alternativa_compromiso.json")))
    display(Image(filename=str(OUT / "04_compromisos_e_incertidumbre.png")))
    ''')
    md("""
    ## Verificación independiente y límites de datos

    Se cotejan todas las etiquetas y matrículas con la fuente, se recalculan métricas y se compara la ley conSciPy. Se comprueban particiones, calibración anterior al año evaluado y recarga. Los intervalos por servicio son condicionales, sin selección ni incertidumbre temporal. La confirmación prospectiva requiere una etiqueta completa aún no examinada y fechas acreditadas.
    """)
    code('''
    verification = js(OUT / "verificacion_independiente_final.json")
    display(pd.Series({k:v for k,v in verification.items() if k != "chequeos_recarga_y_permutacion"}))
    display(pd.DataFrame(verification["chequeos_recarga_y_permutacion"]))
    display(pd.Series(js(OUT / "inventario_senales_y_limites.json")))
    ''')
    md("""
    ## Sustento bibliográfico

    Cada referencia tiene alcance explícito: el desempeño de otro dominio no acredita una mejora aquí, y la implementación con árboles es una adaptación.
    """)
    code('''
    display(table("bibliografia_y_alcance.csv"))
    print((OUT / "INFORME_EJECUCION_PLAN_CEROS.txt").read_text(encoding="utf-8"))
    ''')
    md("""
    ## Reproducción

    Los resultados son checkpoints. Esta celda lista el orden y conserva desactivado el reentrenamiento. El período posterior no decide qué receta pasa el criterio de desarrollo.
    """)
    code(r'''
    REENTRENAR = False
    commands = [
      ["tmp/verificar_perdida_beta_binomial.py"],
      ["tmp/auditar_contrato_plan_ceros.py"],
      ["ejecutar_plan_ceros.py", "--fase", "bases", "--tipo", "media"],
      ["ejecutar_plan_ceros.py", "--fase", "bases", "--tipo", "clasificador"],
      ["ejecutar_plan_ceros.py", "--fase", "candidatos", "--familia", "conteos"],
      ["ejecutar_plan_ceros.py", "--fase", "candidatos", "--familia", "contexto"],
      ["evaluar_plan_ceros.py", "--fase", "calibrar"],
      ["evaluar_plan_ceros.py", "--fase", "comparar"],
      ["tmp/reutilizar_historia_verificada_2023.py"],
      ["contrastar_plan_conteos.py", "--fase", "preparar"],
      ["contrastar_plan_conteos.py", "--fase", "bases", "--tipo", "media"],
      ["contrastar_plan_conteos.py", "--fase", "bases", "--tipo", "clasificador"],
      ["contrastar_plan_conteos.py", "--fase", "evaluar"],
      ["contrastar_compromiso_beta_binomial.py"],
      ["verificar_plan_conteos.py"]]
    if REENTRENAR:
        import subprocess
        for command in commands:
            subprocess.run([str(ROOT / "tmp/venv_mejora_modelo/Scripts/python.exe"), *command], cwd=ROOT, check=True)
    else:
        print("\n".join("python " + " ".join(command) for command in commands))
    ''')
    nb.cells = cells
    for cell in cells:
        if cell.cell_type == "code":
            ast.parse(cell.source)
    nb.metadata["kernelspec"] = {"display_name": "Python (tesis mejora2026)", "language": "python", "name": "tesis_mejora_20261126"}
    draft = OUT / "cuaderno_plan_borrador.ipynb"
    nbf.write(nb, draft)
    NotebookClient(nb, timeout=240, startup_timeout=90, kernel_name="tesis_mejora_20261126",
        resources={"metadata": {"path": str(ROOT)}}, allow_errors=False).execute()
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errors
    nbf.validate(nb)
    nbf.write(nb, draft)
    draft.replace(NOTEBOOK)
    write(OUT / "verificacion_notebook.json", {"notebook": NOTEBOOK.name, "sha256": sha256(NOTEBOOK), "errores": 0,
        "celdas_codigo_ejecutadas": sum(c.cell_type == "code" and c.execution_count is not None for c in nb.cells), "sin_reentrenar": True})


def main():
    assert (OUT / "verificacion_independiente_final.json").exists()
    assert (OUT / "compromiso_beta_binomial_2019/verificacion_prediccion.json").exists()
    figures()
    report()
    notebook()
    print("Informe, cuatro figuras y cuaderno ejecutado guardados.", flush=True)


if __name__ == "__main__":
    main()
