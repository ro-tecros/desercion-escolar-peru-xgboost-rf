"""Informe, figuras y cuaderno del experimento acotado de ceros y contexto.

Lee resultados ya calculados; nunca ajusta un modelo.
"""
from __future__ import annotations

import json
from pathlib import Path
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
from nbclient import NotebookClient

from familias_solicitadas_tesis import ROOT, sha256
from validar_ceros_contexto import OUT
from contrastar_contexto_2019 import FINAL

NOTEBOOK = ROOT / "Comprobacion aporte contexto y ceros 20261126.ipynb"
LABELS = {
    "CE47_raizN": "Control: 47 entradas",
    "CE48_composicion": "+ proporción de mujeres",
    "CE55_contexto": "+ contexto: 55 entradas",
    "DosEtapas_contexto55": "Dos etapas con contexto",
    "DosEtapas_contexto55_soporteN": "Dos etapas + soporte 1/N",
    "CE55_prob_cero_aprendida_coherente": "Contexto + prob. de cero",
}
REFERENCES = """
MINEDU (2024). Alerta Escuela. Tabla 12: antecedente de información administrativa, composición e historial. Dominio individual distinto de esta regresión agregada; las fórmulas de contexto son una adaptación local. https://repositorio.minedu.gob.pe/handle/20.500.12799/10990
Ospina, R. y Ferrari, S. L. P. (2012). A general class of zero-or-one inflated beta regression models. Computational Statistics & Data Analysis, 56, 1609–1623. Motiva separar masa en los límites; aquí se usa una adaptación con árboles y soporte discreto, no su densidad beta. https://doi.org/10.1016/j.csda.2011.10.005 (preprint de autores: https://arxiv.org/abs/1103.2372)
Papke, L. E. y Wooldridge, J. M. (1996). Econometric methods for fractional response variables with an application to 401(k) plan participation rates. Journal of Applied Econometrics, 11, 619–632. Sustenta modelar la media fraccional admitiendo 0 y 1; no demuestra rendimiento del boosting. https://doi.org/10.1002/(SICI)1099-1255(199611)11:6%3C619::AID-JAE418%3E3.0.CO;2-1
Brown, L. D. (2008). In-season prediction of batting averages: A field test of empirical Bayes and Bayes methodologies. Annals of Applied Statistics, 2, 113–152. Proporciones, denominadores y estabilización usando pasado; evidencia de otro dominio. https://arxiv.org/abs/0803.3697
Roberts et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography, 40, 913–929. Motiva respetar tiempo y dependencia; no convierte 2019 explorado en un holdout nuevo. https://doi.org/10.1111/ecog.02881
Gneiting, T. (2011). Making and Evaluating Point Forecasts. JASA, 106, 746–762. Elección previa del objetivo y métricas: error cuadrático y absoluto pueden favorecer pronósticos distintos. https://arxiv.org/abs/0912.0902
Field, C. A. y Welsh, A. H. (2007). Bootstrapping clustered data. JRSS B, 69, 369–390. Remuestreo por conglomerados sujeto a supuestos; aquí los intervalos son de sensibilidad condicional. https://doi.org/10.1111/j.1467-9868.2007.00593.x
SciPy. scipy.stats.betabinom, documentación oficial. Define la mezcla beta-binomial con soporte 0..N; herramienta propuesta para el siguiente ciclo, todavía no evaluada aquí. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.betabinom.html
""".strip()


def read(directory, name):
    return pd.read_csv(directory / name, sep=";")


def figures():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})
    strata = read(OUT, "errores_y_ceros_por_matricula.csv")
    a = strata.loc[strata.modelo.eq("CE47_raizN")].reset_index(drop=True)
    c = strata.loc[strata.modelo.eq("CE55_contexto")].reset_index(drop=True)
    z = strata.loc[strata.modelo.eq("CE55_prob_cero_aprendida_coherente")].reset_index(drop=True)
    x = np.arange(len(a))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    axes[0].plot(x, a.ceros_observados_pct, "o-", color="#222222", label="Ceros observados")
    axes[0].plot(x, c.prob_cero_promedio_pct, "s--", color="#bb6d00", label="Referencia binomial con media C55")
    axes[0].plot(x, z.prob_cero_promedio_pct, "^-", color="#007c83", label="Probabilidad de cero aprendida")
    axes[0].set(title="Los ceros dependen del tamaño del grupo", ylabel="Frecuencia o probabilidad media (%)", ylim=(0, 100))
    axes[1].plot(x, a.RMSE_pp, "o--", color="#657786", label="Control 47")
    axes[1].plot(x, c.RMSE_pp, "o-", color="#007c83", label="Contexto 55")
    axes[1].set(title="El error de la tasa aumenta con N pequeño", ylabel="RMSE de la tasa (puntos porcentuales)", ylim=(0, None))
    for ax in axes:
        ax.set_xticks(x, a.estrato_matricula)
        ax.set_xlabel("Alumnos por servicio y grado (N)")
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8, loc="best")
    fig.suptitle("Desarrollo temporal 2017–2018 · mismas 140.213 filas", fontweight="bold")
    fig.savefig(OUT / "01_ceros_y_matricula.png", dpi=160)
    plt.close(fig)

    cv = read(OUT, "calibracion_prob_cero.csv")
    test = read(FINAL, "calibracion_prob_cero_2019.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), constrained_layout=True)
    for ax, data, group_col, names, title in [
        (axes[0], cv, "modelo", ["CE55_contexto", "CE55_prob_cero_aprendida_coherente"], "Desarrollo 2017–2018"),
        (axes[1], test, "probabilidad", ["prob_cero_contexto_binomial", "prob_cero_aprendida"], "2019 retrospectivo, ya explorado"),
    ]:
        ax.plot([0, 1], [0, 1], "--", color="#777777", linewidth=1, label="Calibración ideal")
        for name, color, label in zip(names, ["#bb6d00", "#007c83"], ["Referencia binomial con C55", "Probabilidad aprendida"]):
            part = data.loc[data[group_col].eq(name)]
            ax.plot(part.prob_cero_predicha, part.fraccion_ceros_observada, "o-", color=color, label=label)
        ax.set(title=title, xlabel="Probabilidad de cero predicha", ylabel="Fracción observada de ceros", xlim=(0, 1), ylim=(0, 1))
        ax.set_aspect("equal")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Calibración de ceros por deciles de probabilidad", fontweight="bold")
    fig.savefig(OUT / "02_calibracion_ceros.png", dpi=160)
    plt.close(fig)

    summary = read(OUT, "comparacion_oof.csv").set_index("modelo")
    names = ["CE47_raizN", "CE55_contexto", "DosEtapas_contexto55", "DosEtapas_contexto55_soporteN"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, constrained_layout=True)
    for ax, metric, title in zip(axes, ["RMSE_pp", "MAE_pp", "RMSE_ceros_pp"], ["RMSE de toda la población", "MAE de toda la población", "RMSE en ceros observados"]):
        values = summary.loc[names, metric].to_numpy()
        ax.scatter(values, np.arange(4), c=["#657786", "#007c83", "#bc3c55", "#bb6d00"], s=55)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.4f}", (v, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Puntos porcentuales · menor es mejor")
        spread = max(values)-min(values)
        ax.set_xlim(min(values)-spread*.4, max(values)+spread*.4)
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(np.arange(4), [LABELS[n] for n in names])
    axes[0].invert_yaxis()
    fig.suptitle("Dos etapas: menor RMSE global, mayor error en ceros y MAE", fontweight="bold", fontsize=12)
    fig.savefig(OUT / "03_compromiso_dos_etapas.png", dpi=160)
    plt.close(fig)


def documentation():
    cv = read(OUT, "comparacion_oof.csv").set_index("modelo")
    test = read(FINAL, "comparacion_2019.csv").set_index("modelo")
    strata = read(OUT, "errores_y_ceros_por_matricula.csv")
    s = strata.loc[strata.modelo.eq("CE55_contexto")].reset_index(drop=True)
    small = s.iloc[0]
    share = float(small.n*small.RMSE_pp**2 / (s.n*s.RMSE_pp**2).sum()*100)
    control, context, auxiliary, hurdle = [cv.loc[n] for n in ["CE47_raizN", "CE55_contexto", "CE55_prob_cero_aprendida_coherente", "DosEtapas_contexto55"]]
    tc, tn = test.loc["CE47_raizN"], test.loc["CE55_contexto"]
    columns = ["R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp", "RMSE_positivos_pp", "Brier_cero"]
    future = f"""
PLAN PARA CONTINUAR: PRIORIDADES Y REGLAS DE DECISIÓN

Punto de partida comprobado
Usar C55 con media fraccional como referencia de la tasa. Añadir un clasificador de P(Y=0) como salida probabilística, con coherencia respecto de N. Mantener el control C47 para medir cualquier mejora posterior. El objetivo sigue siendo la tasa original D/N. El aporte es predictivo y retrospectivo; no una causa identificada ni una novedad bibliográfica reclamada.

1. Cerrar el contrato temporal de los datos (antes del próximo ajuste)
Registrar para cada columna su fecha de medición y de publicación. Excluir cualquier etiqueta incompleta; los ceros de 2024 no se convierten en ejemplos negativos. Mantener servicio-grado-año y niveles educativos separados. Si se requiere predicción al comienzo del año, verificar que el contexto de matrícula y la repetición ya estén disponibles. No usar retiro contemporáneo que informa retorno en t+1.
Salida: tabla de disponibilidad y población congelada. Condición: cero respuestas contemporáneas en X y mismas filas de evaluación entre candidatos.

2. Modelar D y N con sobredispersión: prioridad para la variabilidad
Comparar el control con un modelo binomial de conteos y uno beta-binomial que admita heterogeneidad en la probabilidad dentro de los grupos. Usar D como conteo entero y N como exposición, sin reemplazar ni suavizar las etiquetas de validación. En una primera prueba, mantener la media C55 y estimar precisión solo con entrenamiento para comprobar P0; eso no puede elevar R². Solo un reajuste de la media mediante una pérdida de conteos puede producir una mejora adicional de R².
Los históricos ya contienen pseudoconteos fijos 20 y 50; no presentar esa idea como nueva. Comparar, en una ablación aparte, fuerza de contracción estimada solo con el pasado frente a esas dos referencias. Usar numéricamente logpmf y betaln de SciPy; evitar asumir varianza binomial si hay sobredispersión.
Salida: NLL del conteo, Brier/log-loss de cero, calibración, R²/RMSE/MAE originales y resultados por N. Aceptar solo si mejora sobre el control en desarrollo; una mejora de distribución con media intacta se reporta separada de la tasa.

3. Corregir calibración y revisar ceros por N, sin forzar predicciones a cero
El clasificador actual ya mejora Brier, pero la frecuencia promedio observada no coincide exactamente con la predicha. Probar calibración logística e isotónica, aprendidas en bloques temporales internos previos al año evaluado. No ajustar el calibrador sobre el año usado para puntuarlo. Conservar el control sin calibrar y la regla de soporte media <= P(Y>0) <= min(N*media,1).
Salida: curvas por deciles, año y seis estratos de N; Brier y log-loss pareados. Exigir mejora en ambas métricas probabilísticas y comprobar especialmente N<=10. No aplicar un umbral arbitrario de cero para elevar artificialmente MAE a costa de los positivos.

4. Atacar la inestabilidad entre años y añadir señales oportunas
Contrastar ventana expansiva frente a ventana reciente y ponderación temporal predefinida. Separar períodos con cambios de definición o contexto. La evidencia actual no acredita generalización universal en 2020–2023. Explorar asistencia, movilidad y señales individuales solo si existen, se pueden enlazar y están disponibles en la fecha de predicción. Primero auditar la fuente y el momento de observación; después evaluar su contribución marginal.
Salida: tabla por año y por N con ablaciones de cada bloque. Mantener fuera del ajuste cualquier año evaluado en ese ciclo.

5. Criterios antes de cada nuevo ciclo y prueba final
Registrar una lista corta de candidatos y fijar métricas antes de revisar resultados. Para sustituir la media C55: menor RMSE, MAE no mayor y sin empeorar el RMSE de ceros en los cortes temporales de desarrollo; informar también el daño o mejora en positivos. En caso de compromiso, conservar ambas variantes y decidir según el uso, sin declarar una ganancia conjunta inexistente.
Repetir sensibilidad pareada por servicios, sin interpretar sus intervalos como incertidumbre de selección o de cambio de año. Las respuestas de 2019–2023 ya se inspeccionaron; se requiere un período completo no examinado o un ejercicio prospectivo para una confirmación independiente. No hacer un bucle indefinido buscando un R² deseado: el cierre de cada ciclo es una decisión documentada, incluso si resulta negativo.

Lo ya ejecutado en esta entrega
Plan previo conservado en PLAN_MEJORA_CEROS_20261126.txt; ablación 47/48/55, controles sin pesos, dos etapas, soporte positivo 1/N, P0 auxiliar coherente, diagnósticos por matrícula, bootstrap por servicio y contraste retrospectivo 2019 con iteraciones fijadas antes del reajuste. El bucle general anterior permanece detenido.

Fundamento bibliográfico y alcance
{REFERENCES}
""".strip()
    (ROOT / "PLAN_CONTINUACION_CEROS_20261126.txt").write_text(future+"\n", encoding="utf-8")
    report = f"""
APORTE DE CONTEXTO Y CEROS: RESULTADO COMPROBADO
Investigación iniciada el 26/11/2026. Todas las tasas y errores de tasa se calculan sobre Y original (0–1); errores mostrados en puntos porcentuales. Brier no está en puntos porcentuales.

Decisión
Conservar como referencia principal la media fraccional con 55 entradas: mejora R², RMSE y MAE frente a 47 en ambos cortes de desarrollo y en el contraste retrospectivo 2019. Añadir la probabilidad de cero aprendida como una salida distinta: mejora su puntuación probabilística sin alterar la tasa estimada. No sustituir la media por el producto de dos etapas bajo el criterio conjunto registrado.

Aporte medido de las ocho entradas de contexto
OOF 2017–2018, mismas 140.213 filas: R² {control.R2:.9f} -> {context.R2:.9f}; RMSE {control.RMSE_pp:.6f} -> {context.RMSE_pp:.6f} pp; MAE {control.MAE_pp:.6f} -> {context.MAE_pp:.6f} pp. El RMSE baja {100*(1-context.RMSE_pp/control.RMSE_pp):.3f}% en términos relativos. Añadir solo la proporción de mujeres no cumple el criterio conjunto.
La mejora supera también la mezcla estable previa 25% Random Forest + 75% control en las métricas conjuntas. La comparación 47/48/55 conserva arquitectura, parámetros y ponderación; el número efectivo de iteraciones se elige con early stopping de cada corte, por lo que es una ablación de la receta predictiva, no un efecto causal puro a iteraciones idénticas.

2019, 71.792 filas, ajustando únicamente con 2015–2018: R² {tc.R2:.9f} -> {tn.R2:.9f}; RMSE {tc.RMSE_pp:.6f} -> {tn.RMSE_pp:.6f} pp; MAE {tc.MAE_pp:.6f} -> {tn.MAE_pp:.6f} pp. Se fijaron 425 iteraciones para la media y 456 para el clasificador antes de abrir sus resultados de 2019. Ese año ya había sido explorado: no es un nuevo holdout independiente.

Qué se ha resuelto sobre los ceros
En desarrollo hay {int(control.n_ceros):,} ceros de {int(control.n):,} filas ({control.ceros_observados_pct:.3f}%). Todos los ceros observados tienen el mismo valor de Y; varían su frecuencia, el contexto y el error de la predicción. No se ha demostrado que sean ceros estructurales.
N<=5 representa {100*small.n/control.n:.3f}% de las filas y {share:.3f}% de la suma de errores cuadrados de C55. En ese estrato, {small.ceros_observados_pct:.3f}% son ceros y el RMSE es {small.RMSE_pp:.4f} pp. Con N=5, un solo caso cambia la tasa 20 pp. Esta discretización ayuda a explicar el problema, pero no establece un techo de R² ni cuantifica ruido irreducible.
La referencia binomial P0=(1-media)^N supone probabilidad común e independencia y se añadió para comparar; la regresión fraccional por sí sola no especifica P0. El clasificador aprendido reduce Brier de {context.Brier_cero:.9f} a {auxiliary.Brier_cero:.9f} en desarrollo y de {test.loc['CE55_contexto','Brier_cero']:.9f} a {test.loc['CE55_prob_cero_aprendida_coherente','Brier_cero']:.9f} en 2019. El log-loss también disminuye. Esta salida conserva exactamente la media C55 y, por tanto, no añade una mejora de R², RMSE o MAE de la tasa.
Coherencia: si D es entero entre 0 y N, media <= P(Y>0) <= min(N*media,1). El clasificador se limita a ese intervalo sin usar la etiqueta evaluada. Las restricciones de momentos no especifican la distribución completa del conteo ni identifican un mecanismo estructural.

Resultado negativo que debe conservarse
Dos etapas con contexto: R² {hurdle.R2:.9f} y RMSE {hurdle.RMSE_pp:.6f} pp; sin embargo, MAE {hurdle.MAE_pp:.6f} pp y RMSE de ceros {hurdle.RMSE_ceros_pp:.6f} pp, ambos peores que C55. Su menor RMSE global procede de mejorar positivos, no de reducir el error de los ceros. El límite 1/N corrige la coherencia positiva pero empeora más el MAE y no aporta una mejora global demostrada. No se adopta como ganador conjunto.
En 2019 el contexto tampoco mejora todo: RMSE de ceros {tc.RMSE_ceros_pp:.6f} -> {tn.RMSE_ceros_pp:.6f} pp y sesgo {tc.sesgo_pp:.6f} -> {tn.sesgo_pp:.6f} pp. La probabilidad de cero mejora, mientras que el error puntual en ceros sigue pendiente. El R² continúa siendo bajo; el aporte es modesto y medido.
El desglose 2019 también limita la conclusión: la ganancia de RMSE global se concentra en N<=5 (15.7752 -> 15.5405 pp). Los otros cinco estratos de N presentan aumentos pequeños de RMSE. La probabilidad aprendida de cero sí reduce Brier en los seis estratos, pero sigue subestimando la frecuencia de ceros en ese año. No se declara mejora uniforme por matrícula ni calibración perfecta.

Desarrollo: todas las variantes
{cv.reset_index()[['modelo']+columns].to_string(index=False, float_format=lambda v: f'{v:.6f}')}

Contraste retrospectivo 2019
{test.reset_index()[['modelo']+columns].to_string(index=False, float_format=lambda v: f'{v:.6f}')}

Sensibilidad del aporte de contexto, OOF
{read(OUT, 'sensibilidad_bootstrap_servicios.csv').query("comparacion == 'contexto_total'").to_string(index=False)}

Sensibilidad 2019
{read(FINAL, 'sensibilidad_bootstrap_servicios_2019.csv').to_string(index=False)}

Los intervalos percentiles se obtienen de 1.000 remuestreos de servicios completos; reúnen sus grados y, en desarrollo, ambos años. Son condicionales a modelos ajustados. No incorporan entrenamiento, selección de recetas o incertidumbre entre años; no son una certificación de mejora futura ni una prueba causal.

Comprobaciones y alcance
Las fuentes y los dos cuadernos originales conservan sus SHA256. Se cotejaron las claves, todas las etiquetas y matrículas con el CSV, se recalcularon métricas independientemente y se reprodujo el control 2019. Ambas funciones predicen todas las filas; no se utiliza Y real para decidir una rama. Las predicciones no cambian al permutar las respuestas. El contexto agrega matrícula, repetición y composición por servicio-año sin D contemporáneo; incluye el grado propio. Identificadores para enlace, no como entradas numéricas. No se eliminaron ceros válidos, positivos extremos ni grupos pequeños para elevar las métricas.
La separación por años de respuesta no acredita la disponibilidad histórica de cada publicación. Estos son modelos retrospectivos agregados, no una intervención causal ni una validación de uso individual en 2026. Las reglas de definición del target y disponibilidad se documentan en la auditoría de datos existente. No se reclama originalidad del modelo de dos partes ni de los árboles: el aporte local comprobado es la información de contexto, su contraste controlado y el diagnóstico probabilístico de ceros.

Artefactos
comparacion_oof.csv; comparacion_por_anio.csv; errores_y_ceros_por_matricula.csv; calibracion_prob_cero.csv; sensibilidad_bootstrap_servicios.csv; verificacion_independiente_comparacion.json.
contraste_retrospectivo_2019/: comparación, predicciones, dos modelos recargables, receta y verificación independiente.
Cuaderno ejecutado: {NOTEBOOK.name}. Plan de continuación: PLAN_CONTINUACION_CEROS_20261126.txt.

{future}
""".strip()
    (OUT / "INFORME_APORTE_Y_CEROS.txt").write_text(report+"\n", encoding="utf-8")
    return report


def notebook():
    nb = nbf.v4.new_notebook()
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
    code = lambda s: cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip()))
    md("""
    # Aporte del contexto y diagnóstico de ceros

    Se comprueba el nuevo bloque de ocho entradas y se contrasta la hipótesis de dos etapas. Unidad: servicio × grado × año, Secundaria. Target original D/N; no son observaciones individuales. Desarrollo 2017–2018 con entrenamiento anterior; 2019 es un contraste retrospectivo ya explorado. Ejecutar este cuaderno **no vuelve a entrenar**.
    """)
    code(r'''
    from pathlib import Path
    import json, sys
    import numpy as np
    import pandas as pd
    from IPython.display import display, Image, Markdown
    roots = [Path.cwd(), *Path.cwd().parents, Path(r"C:/Users/USUARIO/Downloads/cod tesis")]
    ROOT = next(p for p in roots if (p / "validar_ceros_contexto.py").exists())
    OUT = ROOT / "resultados_modelamiento_s2/ceros_y_contexto_20261126"
    FINAL = OUT / "contraste_retrospectivo_2019"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    def table(name, final=False):
        return pd.read_csv((FINAL if final else OUT) / name, sep=";")
    def js(path):
        return json.loads(path.read_text(encoding="utf-8"))
    pd.set_option("display.max_columns", 16)
    pd.set_option("display.float_format", lambda v: f"{v:.6f}")
    print("Lectura de artefactos reales:", OUT)
    ''')
    md("""
    ## Plan registrado antes de comparar

    Se mantienen etiquetas, población y filas. El plan se conserva con SHA256 en el protocolo. Las ocho entradas agregan tamaño, repetición, composición, distribución de matrícula entre grados y cambio del servicio. No agregan deserción contemporánea. Las fechas históricas de publicación todavía deben acreditarse para uso prospectivo.
    """)
    code('''
    protocol = js(OUT / "protocolo_diagnostico_antes_comparacion.json")
    from familias_solicitadas_tesis import sha256
    assert sha256(ROOT / "PLAN_MEJORA_CEROS_20261126.txt") == protocol["plan_sha256"]
    display(pd.Series({k: protocol[k] for k in ["cortes", "estratos_matricula", "regla_adopcion", "alcance_intervalos"]}))
    ''')
    md("""
    ## Comprobación 47 / 48 / 55 entradas

    Misma receta fraccional, parámetros y raíz de N como peso; early stopping por cada corte. La composición por sexo sola no mejora conjuntamente. El contexto completo sí mejora R², RMSE y MAE en ambos años. Es una contribución predictiva local, no un efecto causal.
    """)
    code('''
    cv = table("comparacion_oof.csv")
    cols = ["modelo", "R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp", "RMSE_positivos_pp", "Brier_cero"]
    display(cv.loc[cv.modelo.isin(["CE47_raizN", "CE48_composicion", "CE55_contexto", "Mezcla_RF_estable"]), cols])
    annual = table("comparacion_por_anio.csv")
    display(annual.loc[annual.modelo.isin(["CE47_raizN", "CE55_contexto"]), ["modelo", "año", "n", "R2", "RMSE_pp", "MAE_pp"]])
    ''')
    md("""
    ## Los ceros y los denominadores

    Cero observado no equivale a etiqueta ausente ni demuestra un estado estructural. Con N=5 un solo caso cambia la tasa 20 puntos. Bajo una referencia binomial, P(D=0)=(1-p)^N y Var(D/N)=p(1-p)/N; son supuestos de referencia, no una medición del ruido irreducible. La regresión de media por sí sola no especifica P0.
    """)
    code('''
    strata = table("errores_y_ceros_por_matricula.csv")
    display(strata.loc[strata.modelo.eq("CE55_contexto"), ["estrato_matricula", "n", "ceros_observados_pct", "R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp"]])
    display(Image(filename=str(OUT / "01_ceros_y_matricula.png")))
    ''')
    md(r"""
    ## Dos etapas: hipótesis con resultado mixto

    Se estima $\pi=P(Y>0|X)$ con todas las filas de entrenamiento y $m_+=E[Y|Y>0,X]$ con las positivas de entrenamiento. Se calcula $\pi m_+$ para **cada** fila de validación, sin usar su Y para elegir una rama. Se prueba además $m_+\geq1/N$.

    El producto reduce RMSE global, pero empeora MAE y RMSE de los ceros; no pasa la regla conjunta. La restricción de soporte corrige una incoherencia, sin garantizar mejor predicción.
    """)
    code('''
    display(cv.loc[cv.modelo.isin(["CE55_contexto", "Directo_contexto55_sin_pesos", "DosEtapas_contexto55", "DosEtapas_contexto55_soporteN"]), cols])
    display(table("incoherencia_soporte_positivo_sin_restriccion.csv"))
    display(Image(filename=str(OUT / "03_compromiso_dos_etapas.png")))
    ''')
    md(r"""
    ## Aporte de la probabilidad de cero

    Se conserva exactamente la media C55 y se añade la probabilidad del clasificador, limitada por $\mu\leq\pi\leq\min(N\mu,1)$. Se comparan Brier y log-loss contra una referencia binomial y contra frecuencia de ceros del pasado. Mejorar P0 **no añade R²** cuando la media permanece idéntica. No se impone un umbral para convertir tasas pequeñas en ceros.
    """)
    code('''
    display(cv.loc[cv.modelo.isin(["CE55_contexto", "CE55_prob_cero_aprendida_coherente"]), ["modelo", "R2", "Brier_cero", "logloss_cero", "ceros_observados_pct", "prob_cero_promedio_pct"]])
    display(table("referencia_prob_cero_frecuencia_pasada.csv"))
    display(Image(filename=str(OUT / "02_calibracion_ceros.png")))
    ''')
    md("""
    ## Contraste 2019: mejora global, ceros pendientes

    Se reajustó con 2015–2018, iteraciones fijas y sin early stopping sobre 2019. R², RMSE y MAE mejoran; el RMSE en los ceros y el sesgo no mejoran. 2019 ya se había inspeccionado, por lo que esto confirma un contraste retrospectivo, no generalización independiente.
    """)
    code('''
    display(table("comparacion_2019.csv", final=True))
    display(table("errores_y_ceros_por_matricula_2019.csv", final=True))
    display(pd.Series(js(FINAL / "referencia_constante_ceros_2019.json")))
    ''')
    md("""
    ## Sensibilidad pareada por servicios

    1.000 remuestreos; todos los grados del mismo servicio permanecen juntos y, en desarrollo, también ambos años. Ganancia positiva favorece al candidato. Intervalos condicionales a predicciones guardadas: excluyen entrenamiento, selección de modelos y cambio temporal. No deben interpretarse como una prueba causal.
    """)
    code('''
    sensitivity = table("sensibilidad_bootstrap_servicios.csv")
    display(sensitivity.loc[sensitivity.comparacion.isin(["contexto_total", "probabilidad_cero_sin_cambiar_media"])])
    display(table("sensibilidad_bootstrap_servicios_2019.csv", final=True))
    ''')
    md("""
    ## Verificación independiente

    Etiquetas y N cotejados con el CSV para cada fila; fuentes originales intactas; métricas recalculadas. Modelos recargados y predicciones invariantes ante cambios de respuestas. Se conserva toda la población de evaluación.
    """)
    code('''
    display(pd.Series(js(OUT / "verificacion_independiente_comparacion.json")))
    display(pd.Series(js(FINAL / "verificacion_independiente_2019.json")))
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    predictions = table("predicciones_recomendado_2019.csv.gz", final=True)
    stored = table("comparacion_2019.csv", final=True).set_index("modelo").loc["CE55_contexto"]
    y, p = predictions.tasa_desercion, predictions.prediccion
    assert np.isclose(r2_score(y, p), stored.R2, atol=1e-12)
    assert np.isclose(100*np.sqrt(mean_squared_error(y, p)), stored.RMSE_pp, atol=1e-12)
    assert np.isclose(100*mean_absolute_error(y, p), stored.MAE_pp, atol=1e-12)
    print("Métricas de 71.792 filas reproducidas sin ajustes.")
    ''')
    md("""
    ## Plan siguiente y sustentación

    Priorizar conteos beta-binomiales y sobredispersión para D/N; después calibración temporal de ceros, ventana de entrenamiento y señales disponibles a tiempo. Los históricos **ya** incluyen pseudoconteos 20 y 50: el paso nuevo sería estimar su fuerza con entrenamiento, no repetirlos como novedad. La confirmación final requiere un período completo aún no examinado.
    """)
    code('''
    print((ROOT / "PLAN_CONTINUACION_CEROS_20261126.txt").read_text(encoding="utf-8"))
    ''')
    md("""
    ## Reproducción controlada

    Los scripts conservan checkpoints. La celda siguiente lista los pasos; requiere las cachés y los controles previos del proyecto. La ejecución normal solo muestra los comandos. El ajuste final conserva la receta fijada y no vuelve a seleccionar usando 2019.
    """)
    code('''
    REENTRENAR = False
    commands = [
        ["validar_contexto_y_rf_nativo.py", "--solo-contexto"],
        ["validar_ceros_contexto.py"],
        ["evaluar_aporte_ceros.py", "--fase", "evaluar"],
        ["contrastar_contexto_2019.py", "--fase", "ajustar_media"],
        ["contrastar_contexto_2019.py", "--fase", "ajustar_ceros"],
        ["contrastar_contexto_2019.py", "--fase", "evaluar"],
        ["verificar_ceros_contexto.py"],
    ]
    if REENTRENAR:
        import subprocess
        python = ROOT / "tmp/venv_mejora_modelo/Scripts/python.exe"
        for command in commands:
            subprocess.run([str(python), *command], cwd=ROOT, check=True)
    else:
        for command in commands:
            print("python " + " ".join(command))
    ''')
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python (tesis mejora 2026)", "language": "python", "name": "tesis_mejora_20261126"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
    draft = OUT / "informe_ceros_borrador.ipynb"
    nbf.write(nb, draft)
    client = NotebookClient(nb, timeout=240, startup_timeout=90, kernel_name="tesis_mejora_20261126",
                            resources={"metadata": {"path": str(ROOT)}}, allow_errors=False)
    client.execute()
    nbf.validate(nb)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errors
    nbf.write(nb, draft)
    draft.replace(NOTEBOOK)
    status = {"notebook": str(NOTEBOOK), "sha256": sha256(NOTEBOOK), "errores": 0,
              "celdas_codigo_ejecutadas": sum(c.cell_type == "code" and c.execution_count is not None for c in nb.cells),
              "sin_reentrenar": True}
    (OUT / "verificacion_notebook.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)


def main():
    assert (OUT / "verificacion_independiente_comparacion.json").exists()
    assert (FINAL / "verificacion_independiente_2019.json").exists()
    figures()
    documentation()
    notebook()
    paths = [OUT / "INFORME_APORTE_Y_CEROS.txt", ROOT / "PLAN_CONTINUACION_CEROS_20261126.txt", NOTEBOOK,
             *sorted(OUT.glob("*.png")), FINAL / "receta_contexto_y_ceros.json"]
    manifest = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
    (OUT / "entregables_sha256.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
