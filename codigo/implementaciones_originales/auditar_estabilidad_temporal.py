"""Audita exportaciones temporales y referencias utilizables sin conocer el año evaluado.

No ajusta modelos. Conserva R2 estándar y agrega referencias previas separadas,
sin sustituir el denominador del R2 ni seleccionar con los periodos posteriores.
"""
from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126/estabilidad_temporal_v1"
MODELS = OUT / "modelos"
TARGET, YEAR = "tasa_desercion", "año"
PRIMARY = "LGBM_historial_matricula_15hojas_repetidores"
CONTROL = "LGBM_base31_31hojas"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(y, p, n):
    error = p-y
    return {"n": len(y), "R2": float(1-np.sum(error*error)/np.sum((y-y.mean())**2)),
            "RMSE_pp": float(100*np.sqrt(np.mean(error*error))), "MAE_pp": float(100*np.mean(np.abs(error))),
            "sesgo_pp": float(100*np.mean(error)), "RMSE_ponderado_matricula_pp": float(100*np.sqrt(np.average(error*error, weights=n)))}


def bootstrap(rows, reference, proposed):
    y = rows[TARGET].to_numpy()
    e0, e1 = reference-y, proposed-y
    data = rows[["cod_mod", "anexo", "d_dpto"]].copy()
    data = data.assign(y=y, y2=y*y, se0=e0*e0, se1=e1*e1, ae0=np.abs(e0), ae1=np.abs(e1))
    checks = []
    with threadpool_limits(limits=1):
        for keys in [["cod_mod", "anexo"], ["d_dpto"]]:
            grouped = data.groupby(keys, observed=True, dropna=False).agg(n=("y", "size"), y=("y", "sum"), y2=("y2", "sum"),
                se0=("se0", "sum"), se1=("se1", "sum"), ae0=("ae0", "sum"), ae1=("ae1", "sum"))
            a = grouped[["n", "y", "y2", "se0", "se1", "ae0", "ae1"]].to_numpy(dtype=float)
            rng = np.random.default_rng(42)
            blocks = len(a)
            changes = []
            for _ in range(1000):
                counts = rng.multinomial(blocks, np.full(blocks, 1/blocks))
                count, sy, sy2, se0, se1, ae0, ae1 = counts @ a
                sst = sy2-sy*sy/count
                assert sst > 0
                changes.append([100*(np.sqrt(se0/count)-np.sqrt(se1/count)), 100*(ae0-ae1)/count, (se0-se1)/sst])
            changes = np.array(changes)
            checks.append({"agrupacion": keys, "bloques": blocks, "replicas": len(changes),
                "ganancia_RMSE_pp_ic95": np.quantile(changes[:, 0], [.025, .975]).tolist(),
                "ganancia_MAE_pp_ic95": np.quantile(changes[:, 1], [.025, .975]).tolist(),
                "delta_R2_ic95": np.quantile(changes[:, 2], [.025, .975]).tolist()})
    return checks


def main():
    global OUT, MODELS
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--escenario", choices=["original", "variantes"], default="original")
    args = parser.parse_args()
    if args.escenario == "variantes":
        OUT = OUT.parent / "estabilidad_variantes_matricula_v1"
        MODELS = OUT / "modelos"
    frozen = read(OUT / "protocolo_antes_evaluar.json")
    source = ROOT / "df_combined_2015_2023.csv"
    key_source = ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv"
    assert sha(source) == frozen["fuente_sha256"]
    assert sha(key_source) == frozen["claves_sha256"]
    raw = pd.read_csv(source, sep=";", usecols=[YEAR, TARGET, "total_alumnos", "desertores", "repetidor", "dsc_grado", "d_niv_mod", "d_dpto"])
    raw = raw.loc[raw["d_niv_mod"].isin(frozen["modalidades"])]
    assert raw["total_alumnos"].gt(0).all()
    assert np.allclose(raw[TARGET], raw["desertores"]/raw["total_alumnos"], atol=1e-12, rtol=0)
    keys = pd.read_csv(key_source, sep=";", usecols=["_fila", "cod_mod", "anexo"], dtype="string")
    outcomes = []
    for year, rows in raw.groupby(YEAR, sort=True):
        outcomes.append({"año": int(year), "n": len(rows), "media_tasa_pp": float(100*rows[TARGET].mean()),
            "sd_tasa_pp": float(100*rows[TARGET].std(ddof=0)), "fraccion_ceros": float(rows[TARGET].eq(0).mean()),
            "fraccion_tasas_mayores20pct": float(rows[TARGET].gt(.2).mean()), "mediana_matricula": float(rows["total_alumnos"].median())})
    pd.DataFrame(outcomes).to_csv(OUT / "distribucion_respuesta_por_anio.csv", sep=";", index=False, encoding="utf-8-sig")
    repetition = []
    for year, rows in raw.groupby(YEAR, sort=True):
        rate = rows["repetidor"]/rows["total_alumnos"]
        repetition.append({"año": int(year), "n": len(rows), "fraccion_grupos_sin_repetidores": float(rows["repetidor"].eq(0).mean()),
            "repetidores_por_matricula_pp": float(100*rows["repetidor"].sum()/rows["total_alumnos"].sum()),
            "media_tasa_repeticion_grupos_validos_pp": float(100*rate.loc[rate.le(1)].mean()),
            "conteos_repetidores_mayores_matricula": int(rate.gt(1).sum())})
    pd.DataFrame(repetition).to_csv(OUT / "distribucion_repeticion_por_anio.csv", sep=";", index=False, encoding="utf-8-sig")
    checks, baseline_rows, resampled, inspected = [], [], [], []
    for year in frozen["anios_evaluacion"]:
        test = raw.loc[raw[YEAR].eq(year)]
        train = raw.loc[raw[YEAR].between(frozen["inicio_train"], year-1)]
        previous_year = train.loc[train[YEAR].eq(year-1)]
        assert not train.empty and not test.empty and not previous_year.empty
        mean_train = float(train[TARGET].mean())
        mean_previous = float(previous_year[TARGET].mean())
        grade_previous = previous_year.groupby("dsc_grado", observed=True)[TARGET].mean()
        baselines = {"B_media_train": np.full(len(test), mean_train),
            "B_media_ultimo_anio": np.full(len(test), mean_previous),
            "B_media_grado_ultimo_anio": test["dsc_grado"].map(grade_previous).fillna(mean_train).to_numpy(dtype=float)}
        y, n = test[TARGET].to_numpy(), test["total_alumnos"].to_numpy(dtype=float)
        for name, prediction in baselines.items():
            baseline_rows.append({"modelo": name, "evaluacion": year, "ultimo_anio_utilizado": year-1, **metrics(y, prediction, n)})
        predictions = {}
        for spec in frozen["modelos"]:
            stem = f"{spec['nombre']}_eval{year}"
            path = MODELS / (stem+".json")
            if not path.exists():
                continue
            try:
                record = read(path)
            except json.JSONDecodeError:
                continue  # El proceso de entrenamiento puede estar cerrando un checkpoint.
            if record.get("estado") != "ok":
                continue
            assert record["fuente_sha256"] == frozen["fuente_sha256"]
            assert record["modelo2018_sha256"] == spec["modelo2018_sha256"]
            assert record["parada_en_evaluacion"] is False
            prediction_path = path.with_name(stem+"_pred.csv.gz")
            exported = pd.read_csv(prediction_path, sep=";", dtype={"cod_mod": "string", "anexo": "string", "_fila": "string"}).set_index("_fila_csv")
            assert exported.index.is_unique and set(exported.index) == set(test.index)
            exported = exported.loc[test.index]
            assert exported[YEAR].eq(year).all()
            for col in ["total_alumnos", "dsc_grado"]:
                assert np.array_equal(exported[col].to_numpy(), test[col].to_numpy())
            assert np.allclose(exported[TARGET], y, rtol=0, atol=1e-12)
            for col in ["_fila", "cod_mod", "anexo"]:
                assert np.array_equal(exported[col].to_numpy(), keys.loc[test.index, col].to_numpy())
            p = exported["prediccion"].to_numpy()
            assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            actual = metrics(y, p, n)
            for name, value in actual.items():
                assert abs(value-record["metricas"][name]) < 1e-8, (stem, name)
            assert record["metricas"]["n_train"] == len(train)
            bundle = joblib.load(path.with_suffix(".joblib"))
            assert bundle["ajuste"] == [2015, year-1] and bundle["evaluacion"] == year
            assert bundle["predictores"] == spec["predictores"]
            assert bundle["modelo"].n_features_in_ == len(spec["predictores"])
            assert bundle["modelo"].get_params()["n_estimators"] == spec["iteraciones"]
            assert bundle["modelo"].best_iteration_ == 0
            native_categories = bundle["modelo"].booster_.pandas_categorical
            assert native_categories == [bundle["vocabulario"][c] for c in spec["categoricas"]]
            predictions[spec["nombre"]] = p
            inspected.append({"experimento": stem, "iteraciones_solicitadas": spec["iteraciones"],
                              "iteraciones_reales": bundle["modelo"].booster_.current_iteration()})
            checks.append({"modelo": spec["nombre"], "evaluacion": year, "n_train": len(train), **actual,
                "ganancia_RMSE_vs_media_train_pct": float(100*(1-actual["RMSE_pp"]/metrics(y, baselines["B_media_train"], n)["RMSE_pp"])),
                "predicciones_sha256": sha(prediction_path)})
            del bundle
        if {PRIMARY, CONTROL}.issubset(predictions):
            grouped = test[[TARGET, "d_dpto"]].join(keys.loc[test.index, ["cod_mod", "anexo"]], validate="one_to_one")
            resampled.append({"evaluacion": year, "control": CONTROL, "propuesto": PRIMARY,
                              "bootstrap": bootstrap(grouped, predictions[CONTROL], predictions[PRIMARY])})
    pd.DataFrame(checks).to_csv(OUT / "metricas_recalculadas_independientes.csv", sep=";", index=False, encoding="utf-8-sig")
    baselines = pd.DataFrame(baseline_rows)
    baselines.to_csv(OUT / "referencias_previas_por_anio.csv", sep=";", index=False, encoding="utf-8-sig")
    result = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "modelos_verificados": len(checks),
        "modelos_previstos": len(frozen["modelos"])*len(frozen["anios_evaluacion"]),
        "metricas_cohortes_y_fuente_recalculadas": True, "parada_temporal_no_usada_en_test": True,
        "vocabularios_y_esquemas_verificados": True, "nuevos_ajustes": 0,
        "iteraciones": inspected, "bootstrap": resampled,
        "limite_bootstrap": "Remuestreo pareado por bloques condicionado al año y modelos. Sensibilidad entre grupos; no incluye incertidumbre de ajuste, selección, cambio temporal ni cobertura garantizada para la población completa.",
        "referencias": {"HyndmanAthanasopoulos": "https://otexts.com/fpp3/toolbox.html#evaluating-point-forecast-accuracy",
                        "FieldWelsh2007": "https://doi.org/10.1111/j.1467-9868.2007.00593.x"}}
    (OUT / "verificacion_independiente_estabilidad.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report = ["AUDITORÍA DE ESTABILIDAD Y REFERENCIAS ESTRICTAMENTE PREVIAS", "",
        f"Comprobados {len(checks)} de {result['modelos_previstos']} modelos previstos al ejecutar esta auditoría.",
        "Se recalcularon métricas y se cotejaron filas, años, matrículas, grados y claves con las fuentes.",
        "También se comprobaron las iteraciones solicitadas, el esquema categórico y la ausencia de parada con el año evaluado.", "",
        pd.DataFrame(checks).drop(columns=["predicciones_sha256"]).round(6).to_string(index=False), "",
        "Referencias que solo conocen años anteriores:", baselines.round(6).to_string(index=False), "",
        "Se mantiene el R2 estándar. Su referencia es la media del año evaluado, que no era conocida al emitir el pronóstico. "
        "Comparar también con medias de años anteriores ayuda a interpretar el resultado, pero no reemplaza ni mejora artificialmente el R2 reportado.", "",
        "Sensibilidad de diferencias por bloques (ganancia positiva favorece al candidato):",
        json.dumps(resampled, ensure_ascii=False, indent=2), result["limite_bootstrap"], "",
        "Sustento: referencias de media y comparación temporal en Hyndman y Athanasopoulos; el remuestreo de grupos depende del diseño y supuestos, como discuten Field y Welsh (2007).",
        *result["referencias"].values()]
    (OUT / "AUDITORIA_ESTABILIDAD.txt").write_text("\n".join(report)+"\n", encoding="utf-8")
    print(json.dumps({"verificados": len(checks), "previstos": result["modelos_previstos"], "nuevos_ajustes": 0}, ensure_ascii=False), flush=True)
    print(baselines.loc[baselines["evaluacion"].eq(2020), ["modelo", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
