"""Contraste exploratorio: corregir con el error medio del año previo, sin reentrenar.

Se mantienen unidad, target y R2. El método se propuso tras examinar 2020:
no se presenta como hipótesis prospectiva ni como validación independiente.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
CV = OUT / "validacion_historial_matricula_v1"
RESULTS = OUT / "ajuste_sesgo_previo_v1"
RESULTS.mkdir(parents=True, exist_ok=True)
YEAR, TARGET = "año", "tasa_desercion"
PARENT = "LGBM_historial_matricula_15hojas_repetidores"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score(y, p):
    e = p-y
    return {"n": len(y), "R2": float(1-np.sum(e*e)/np.sum((y-y.mean())**2)),
            "MAE_pp": float(100*np.mean(np.abs(e))), "RMSE_pp": float(100*np.sqrt(np.mean(e*e))),
            "sesgo_pp": float(100*np.mean(e))}


def past_bias(forecasts, year):
    previous = forecasts.get(year-1)
    if previous is None:
        return 0., None
    assert previous[YEAR].eq(year-1).all()
    return float((previous["prediccion"]-previous[TARGET]).mean()), year-1


def predict_recipe(recipe, data):
    """Predice con el bundle original y un desplazamiento fijo aprendido del pasado."""
    import joblib
    from evaluar_mejora_historial import prediction
    assert data[YEAR].eq(recipe["anio_pronosticado"]).all()
    assert recipe["anio_calibracion"] is None or recipe["anio_calibracion"] < recipe["anio_pronosticado"]
    path = ROOT / recipe["bundle_base"]
    assert sha(path) == recipe["bundle_base_sha256"]
    work = data.copy()
    if "repetidores_fraccion_actual" not in work:
        work["repetidores_fraccion_actual"] = work["repetidor"]/work["total_alumnos"]
        bad = work["repetidores_fraccion_actual"].gt(1)
        work.loc[bad, "repetidores_fraccion_actual"] = np.nan
        work["repetidores_inconsistentes"] = bad.astype("int8")
    base = np.clip(prediction(joblib.load(path), work), 0, 1)
    return np.clip(base-recipe["sesgo_previo_en_tasa"], 0, 1)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    frozen = read(CV / "evaluacion_congelada_2019/seleccion_fijada_antes_2019.json")
    assert frozen["primario"] == PARENT
    assert sha(ROOT / "df_combined_2015_2023.csv") == frozen["fuente_sha256"]
    protocol = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "padre": PARENT,
        "formula": "clip(p_t - media(p_{t-1} - y_{t-1}), 0, 1)",
        "peso_offset": 1.0, "calibracion": "Solo año calendario anterior; error por servicio-grado con igual peso.",
        "primer_anio_sin_residuos_previos": "Offset cero; se registra ausencia de calibración.",
        "parametros_usan_solo_anios_previos": True, "propuesto_despues_examinar2020": True,
        "periodos_ya_explorados": True, "modelo_base_no_reentrenado": True,
        "fuente_sha256": frozen["fuente_sha256"], "seleccion_padre_sha256": sha(CV / "evaluacion_congelada_2019/seleccion_fijada_antes_2019.json"),
        "bibliografia": {"HyndmanAthanasopoulos": {"titulo": "Forecasting: Principles and Practice, 3rd edition",
            "url": "https://otexts.com/fpp3/toolbox.html#residual-diagnostics",
            "sustenta": "Diagnosticar error medio distinto de cero y considerar corrección de sesgo. Usar únicamente el año anterior y acotar a 0-1 es la adaptación local; no se garantiza que el sesgo persista."}},
        "limites": "La corrección supone persistencia del sesgo. Puede empeorar si cambia de signo, por lo que se conservan todos los años. Los vintages y fechas de publicación del error anterior no están acreditados."}
    path = RESULTS / "protocolo_antes_calcular.json"
    if path.exists():
        old = read(path)
        for field in ["padre", "formula", "peso_offset", "fuente_sha256", "seleccion_padre_sha256"]:
            assert old[field] == protocol[field]
    else:
        path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    forecasts, source_paths, bundle_paths = {}, {}, {}
    for year in [2017, 2018]:
        path = CV / "modelos" / f"{PARENT}_val{year}_pred.csv.gz"
        forecasts[year] = pd.read_csv(path, sep=";").rename(columns={"fila_csv": "_fila_csv"}).set_index("_fila_csv")
        source_paths[year] = path
        bundle_paths[year] = CV / "modelos" / f"{PARENT}_val{year}.joblib"
    path = CV / "evaluacion_congelada_2019/predicciones_2019.csv.gz"
    frame = pd.read_csv(path, sep=";")
    forecasts[2019] = frame.loc[frame["modelo"].eq(PARENT)].set_index("_fila_csv")
    source_paths[2019] = path
    bundle_paths[2019] = CV / "evaluacion_congelada_2019" / f"{PARENT}_ajuste_2015_2018.joblib"
    for year in [2020, 2021, 2022, 2023]:
        record_path = OUT / "estabilidad_temporal_v1/modelos" / f"{PARENT}_eval{year}.json"
        if not record_path.exists():
            continue
        try:
            record = read(record_path)
        except json.JSONDecodeError:
            continue
        if record.get("estado") != "ok":
            continue
        path = record_path.with_name(f"{PARENT}_eval{year}_pred.csv.gz")
        forecasts[year] = pd.read_csv(path, sep=";").set_index("_fila_csv")
        source_paths[year] = path
        bundle_paths[year] = record_path.with_suffix(".joblib")
    rows, recipes, checks = [], [], []
    for year, frame in sorted(forecasts.items()):
        assert frame.index.is_unique and frame[YEAR].eq(year).all()
        assert frame["modelo"].eq(PARENT).all()
        assert frame[TARGET].between(0, 1).all() and frame["prediccion"].between(0, 1).all()
        offset, calibration_year = past_bias(forecasts, year)
        p, y = frame["prediccion"].to_numpy(), frame[TARGET].to_numpy()
        adjusted = np.clip(p-offset, 0, 1)
        # Reemplazar respuestas actuales y futuras no debe alterar el parámetro.
        changed = {key: value.copy() if key >= year else value for key, value in forecasts.items()}
        for key, value in changed.items():
            if key >= year:
                value[TARGET] = np.random.default_rng(42+key).permutation(value[TARGET].to_numpy())
        alternative_offset, _ = past_bias(changed, year)
        assert offset == alternative_offset
        assert np.array_equal(adjusted, np.clip(p-alternative_offset, 0, 1))
        checks.append({"anio": year, "respuestas_actuales_y_futuras_no_afectan_offset": True})
        for name, prediction in [("Base_sin_ajuste", p), ("Ajuste_sesgo_previo", adjusted)]:
            rows.append({"modelo": name, "evaluacion": year, "anio_calibracion": calibration_year,
                         "offset_pp": 100*offset, **score(y, prediction)})
        exported = frame[[YEAR, TARGET, "total_alumnos"]].copy()
        exported["prediccion_base"] = p
        exported["prediccion_ajustada"] = adjusted
        exported.to_csv(RESULTS / f"predicciones_calibradas_{year}.csv.gz", sep=";", compression="gzip")
        recipe = {"anio_pronosticado": year, "anio_calibracion": calibration_year,
            "sesgo_previo_en_tasa": offset, "sesgo_previo_pp": 100*offset,
            "bundle_base": str(bundle_paths[year].relative_to(ROOT)), "bundle_base_sha256": sha(bundle_paths[year]),
            "predicciones_calibracion_sha256": sha(source_paths[calibration_year]) if calibration_year is not None else None,
            "predicciones_base_sha256": sha(source_paths[year]), "recorte": [0, 1],
            "formula": protocol["formula"], "uso": "ajustar_sesgo_temporal.predict_recipe(receta, dataframe_con_historia)"}
        (RESULTS / f"receta_modelo_{year}.json").write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")
        recipes.append(recipe)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "comparacion_por_anio.csv", sep=";", index=False, encoding="utf-8-sig")
    (RESULTS / "verificacion_sin_uso_respuestas_futuras.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["CORRECCIÓN EXPLORATORIA CON SESGO DEL AÑO PREVIO", "", protocol["formula"],
        "No se ajustaron árboles ni se eligió otro peso. Se conserva target, unidad y cohorte. Los parámetros de cada corrección proceden solo del año anterior.",
        "La hipótesis se propuso tras examinar2020. Los periodos ya observados no son una prueba independiente.", "",
        table.round(6).to_string(index=False), "", protocol["limites"], "",
        "Se verificó que permutar las respuestas del año evaluado y los posteriores no cambia su offset ni sus predicciones corregidas.",
        "La predicción de recetas también comprueba año y hash del bundle original. No se sustituye automáticamente el modelo principal.",
        "Sustento: Hyndman y Athanasopoulos, diagnóstico de residuos. La persistencia entre años y el rango0-1 son decisiones locales que deben contrastarse.",
        protocol["bibliografia"]["HyndmanAthanasopoulos"]["url"]]
    (RESULTS / "INFORME_AJUSTE_SESGO.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(table[["modelo", "evaluacion", "anio_calibracion", "offset_pp", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
