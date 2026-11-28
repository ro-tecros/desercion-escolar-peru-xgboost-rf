"""Informe de resultados observados; no ajusta modelos ni selecciona con 2019."""
from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
CV = OUT / "validacion_historial_v1"
FINAL = OUT / "validacion_historial_matricula_v1/evaluacion_congelada_2019"
INITIAL = ROOT / "resultados_modelamiento_s2/train_2015_2018_test_2019/evaluacion_alternativas_20261126"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    frozen = read(FINAL / "seleccion_fijada_antes_2019.json")
    result = read(FINAL / "resultado_mejora.json")
    verified = read(FINAL / "verificacion_independiente.json")
    table = pd.read_csv(FINAL / "evaluacion_2019.csv", sep=";")
    initial = pd.read_csv(INITIAL / "evaluacion_exploratoria_2019.csv", sep=";")
    rf = initial.loc[initial["modelo"].str.startswith("RandomForest")]
    summary = pd.concat([table, rf], ignore_index=True)
    protocol = read(CV / "protocolo_temporal.json")
    expected = [f"{s['nombre']}_val{year}" for s in protocol["candidatos"] for year in protocol["cortes"]]
    complete = []
    for name in expected:
        path = CV / "modelos" / (name+".json")
        if path.exists():
            try:
                if read(path).get("estado") == "ok":
                    complete.append(name)
            except json.JSONDecodeError:
                pass
    primary = table.loc[table["modelo"].eq(frozen["primario"])].iloc[0]
    baseline = table.loc[table["modelo"].eq("Control_CatBoost_20")].iloc[0]
    report = ["MEJORA DEL MODELO: RESULTADOS VERIFICADOS Y TRABAJO EN CURSO", "",
        "Actualizado (UTC): " + datetime.now(timezone.utc).isoformat(), "",
        f"El contraste de matrícula e historial seleccionó {frozen['primario']} usando 2017 y 2018. "
        f"En las mismas 71792 filas de 2019 obtiene R2={primary['R2']:.6f}, RMSE={primary['RMSE_pp']:.6f} pp y MAE={primary['MAE_pp']:.6f} pp.",
        f"Frente al CatBoost actual: R2 {baseline['R2']:.6f} a {primary['R2']:.6f}; "
        f"RMSE baja {result['ganancia_RMSE_pct']:.3f}% y MAE baja {result['ganancia_MAE_pct']:.3f}%.", "",
        summary[["modelo", "R2", "MAE_pp", "RMSE_pp"]].round(6).to_string(index=False), "",
        "Se conservaron la tasa original, la unidad servicio-grado-año y todas las filas de evaluación. "
        "No se agregaron instituciones, no se transformó el target para comparar un R2 distinto y no se retiraron las tasas altas del test.", "",
        "La versión seleccionada contiene 47 entradas: 41 históricas, modalidad, grado, año, matrícula, fracción de repetidores actuales y marca de incoherencia. "
        "Excluye atributos del padrón, coordenadas, infraestructura y macroeconomía contemporáneas. "
        "El ajuste final usa 275510 filas de 2015–2018 y 134 iteraciones fijadas con 2018.", "",
        "La repetición describe el grado que el alumno repite actualmente, por lo que se infiere conocimiento al matricular. "
        "La entrega no acredita fechas históricas de publicación ni versiones originales. La mejora se interpreta retrospectivamente.", "",
        "El R2 continúa bajo: no es un porcentaje de aciertos de alumnos. 2019 ya se había explorado y no es una prueba externa independiente. "
        "Ningún cambio de candidato o parámetro de esta ronda se hizo por su resultado nuevo de 2019. "
        "La mejora agregada no se cumple en todos los subgrupos.", "",
        "La verificación independiente recalculó las métricas desde predicciones guardadas, las alineó con la fuente y comprobó que la base y el notebook original no cambiaron. "
        "El remuestreo pareado usa servicios completos y, por separado, departamentos. Los intervalos condicionan en modelos y 2019; no incorporan selección, variación entre años ni incertidumbre de ajuste."]
    for row in verified["bootstrap"]:
        report.append(f"Bloques {row['agrupacion']}: ganancia RMSE pp IC95={row['ganancia_RMSE_pp_ic95']}; "
                      f"ganancia MAE pp IC95={row['ganancia_MAE_pp_ic95']}; delta R2 IC95={row['delta_R2_ic95']}.")
    stability_path = OUT / "estabilidad_temporal_v1/comparacion_por_anio.csv"
    if stability_path.exists():
        stability = pd.read_csv(stability_path, sep=";")
        report += ["", "Contrastes posteriores disponibles (configuración fija, ajuste hasta el año previo):",
                   stability[["modelo", "evaluacion", "n", "R2", "MAE_pp", "RMSE_pp"]].round(6).to_string(index=False)]
        for year, cohort in stability.groupby("evaluacion", sort=True):
            if {frozen["primario"], "LGBM_base31_31hojas"}.issubset(cohort["modelo"]):
                current = cohort.loc[cohort["modelo"].eq(frozen["primario"])].iloc[0]
                reference = cohort.loc[cohort["modelo"].eq("LGBM_base31_31hojas")].iloc[0]
                both = current["RMSE_pp"] < reference["RMSE_pp"] and current["MAE_pp"] < reference["MAE_pp"]
                report.append(f"En {year}, frente al LightGBM sin historial, el candidato de matrícula cambia RMSE en "
                    f"{current['RMSE_pp']-reference['RMSE_pp']:+.6f} pp y MAE en {current['MAE_pp']-reference['MAE_pp']:+.6f} pp. "
                    f"Mejora simultánea: {bool(both)}. No se compara ese año con un CatBoost reajustado porque aún no se ha ajustado ese control posterior.")
        report.append("La ganancia observada en2019 no se extiende automáticamente a todos los periodos. Los resultados adversos también se conservan.")
    report += ["", "Sobre las sugerencias iniciales: se midieron Random Forest, Extra Trees, SVR lineal, RBF con muestra y aproximación RBF completa, "
               "además de Isolation Forest y One-Class SVM como auxiliares. La mejora de Random Forest en validación no se sostuvo en 2019. "
               "Los detectores no se presentan como regresores de tasas. El resultado del RBF exacto se limita a una muestra de 2000 filas. "
               "Twin SVR está documentado bibliográficamente y todavía no tiene una evaluación numérica propia.", "",
        f"La ronda amplia de catorce especificaciones tiene {len(complete)}/{len(expected)} ajustes de desarrollo terminados. " +
        ("Los catorce candidatos completaron ambos cortes de desarrollo. La evaluación2019 de su ganador se informa por separado. "
         if len(complete) == len(expected) else "La ronda de desarrollo todavía está incompleta. ") +
        "Los dos modelos de XGBoost ya completaron los cortes y no superaron al LightGBM31 con historial en RMSE OOF.",
        "La combinación 75% LightGBM y 25% HistGradientBoosting, elegida con 2017, reduce el RMSE de 2018 solo 0,00215 pp. "
        "Es una mejora pequeña de desarrollo y no tiene evaluación2019 propia.",
        "Se ejecuta un contraste fijo en 2020–2023, siempre con entrenamiento previo. Se conserva secundaria y se separan los años por la salvedad de promoción guiada de 2020–2022. "
        "No se vuelven a seleccionar parámetros usando sus resultados.",
        "La composición de matrícula y repetición por sexo está enlazada y verificada hasta2018, con275510 filas y sin incoherencias por sexo. "
        "Sus resultados se muestran a continuación cuando están guardados; no se les atribuye una mejora mientras estén pendientes.", "",
        "Sustento bibliográfico primario y alcance:",
        "MINEDU (2024), antecedentes administrativos y contexto del servicio: https://repositorio.minedu.gob.pe/handle/20.500.12799/10990",
        "Cueto, Felipe y León (2020), asociación longitudinal con repetición en Perú; no prueba causalidad ni rendimiento de estas tasas agregadas: https://grade.org.pe/en/publicaciones/predictors-of-school-dropout-across-ethiopia-india-peru-and-vietnam/",
        "Ke et al. (2017), algoritmo LightGBM: https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree",
        "Roberts et al. (2017), validación con dependencia temporal y jerárquica: https://doi.org/10.1111/ecog.02881", "",
        "Archivos para revisión:",
        "Mejora modelo con historial 20261126.ipynb (ejecución normal sin entrenar)",
        str((FINAL / "INFORME_MEJORA.txt").relative_to(ROOT)),
        str((FINAL / "VERIFICACION_INDEPENDIENTE.txt").relative_to(ROOT)),
        str((FINAL / (frozen["primario"]+"_ajuste_2015_2018.joblib")).relative_to(ROOT)),
        "SUSTENTO_METODOLOGICO_20261126.txt; papers_regresion/bibliografia_mejora_20261126.bib", "",
        "La investigación sigue activa hasta el regreso del usuario. Este informe describe un hito intermedio; no declara completados los experimentos pendientes."]
    supplements = [
        ("Composición, desarrollo", OUT / "validacion_composicion_matricula_v1/comparacion_oof.csv"),
        ("Respuesta fraccional, desarrollo", OUT / "validacion_fraccional_matricula_v1/comparacion_oof.csv"),
        ("Corrección con errores del año anterior", OUT / "ajuste_sesgo_previo_v1/comparacion_por_anio.csv"),
        ("Combinación con validación reciente", OUT / "combinacion_validacion_reciente_v1/comparacion_por_anio.csv"),
    ]
    for label, path in supplements:
        if path.exists():
            extra = pd.read_csv(path, sep=";")
            columns = [c for c in ["modelo", "evaluacion", "fase", "R2", "MAE_pp", "RMSE_pp"] if c in extra]
            report += ["", label + ":", extra[columns].round(6).to_string(index=False)]
    report += ["", "La corrección de sesgo mejora2019 pero empeora RMSE/R2 en2021. No se adopta automáticamente. "
        "El ajuste del año anterior pertenece a un modelo entrenado con menos años; su sesgo no tiene por qué persistir después del reentrenamiento.",
        "La combinación reciente mejora al LightGBM base en2022 y2023, pero no supera el RMSE del modelo de72entradas en2023. "
        "Se conservan sus pesos fijados con2021–2022 y las limitaciones de padrón posterior.",
        "El diagnóstico DERIVA_Y_PROMOCION_GUIADA.txt documenta el cambio de repetición y respuesta; su coincidencia con la promoción guiada es una hipótesis contextual y no una identificación causal."]
    target = OUT / "INFORME_GENERAL_MEJORA_20261126.txt"
    target.write_text("\n".join(report)+"\n", encoding="utf-8")
    print(target, flush=True)


if __name__ == "__main__":
    main()
