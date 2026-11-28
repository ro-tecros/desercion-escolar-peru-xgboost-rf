"""Comparación temporal aislada de bosques, SVR y detección de anomalías.

Uso: python -u evaluar_alternativas_modelo.py --fase todo
También se pueden ejecutar --fase validar y --fase evaluar por separado.
No modifica el notebook, la base ni los experimentos anteriores.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import warnings
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "4")

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, IsolationForest, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_approximation import Nystroem
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVR, OneClassSVM, SVR
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "resultados_modelamiento_s2/train_2015_2018_test_2019"
OUT = BASE / "evaluacion_alternativas_20261126"
DATA = ROOT / "df_combined_2015_2023.csv"
NOTEBOOK = ROOT / "modelamiento S2.ipynb"
TARGET, YEAR = "tasa_desercion", "año"
SEED, THREADS = 42, min(4, os.cpu_count() or 1)
ABSENCE = {"NO_RECOGIDO", "SIN_REGISTRO_CENSAL", "SIN_RESPUESTA"}
SOURCES = {
    "bosques": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html",
    "extra_trees": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html",
    "svr": "https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVR.html",
    "anomalias": "https://scikit-learn.org/stable/modules/outlier_detection.html",
    "twin_svr": "https://doi.org/10.1016/j.neunet.2015.10.007",
    "Breiman2001": "https://doi.org/10.1023/A:1010933404324",
    "Geurts2006": "https://doi.org/10.1007/s10994-006-6226-1",
    "SmolaScholkopf2004": "https://doi.org/10.1023/B:STCO.0000035301.49549.88",
    "LiuTingZhou2008": "https://doi.org/10.1109/ICDM.2008.17",
    "Scholkopf2001": "https://research.google/pubs/estimating-the-support-of-a-high-dimensional-distribution/",
}


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(name, rows):
    table = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    table.to_csv(OUT / name, sep=";", encoding="utf-8-sig", index=False)


def log(message):
    print(message, flush=True)


def configuration():
    config = read_json(BASE / "configuracion_modelamiento.json")
    assert config["entrenamiento_interno"] == [2015, 2017]
    assert config["validacion"] == 2018 and config["test"] == 2019
    assert fingerprint(DATA) == config["sha256_entrada"], "La fuente cambió respecto al control."
    return config


def load_years(config, first, last):
    """El test no se incorpora al DataFrame durante la selección."""
    schema = read_json(ROOT / "exploracion_correlacion/metodologia.json")["tipos_csv"]
    columns = config["predictores"] + [TARGET, "desertores"]
    blocks = []
    for block in pd.read_csv(DATA, sep=";", encoding="utf-8-sig", dtype=schema,
                             usecols=columns, chunksize=100_000, float_precision="round_trip"):
        keep = block.loc[block[YEAR].between(first, last)]
        if len(keep):
            blocks.append(keep.copy())
    result = pd.concat(blocks)
    assert result.index.is_unique and result["total_alumnos"].gt(0).all()
    assert result[TARGET].between(0, 1).all()
    assert np.allclose(result[TARGET], result["desertores"] / result["total_alumnos"], atol=1e-12, rtol=0)
    return result


def learn_imputation(data, categorical):
    rules = {}
    for column in categorical:
        observed = data.loc[data[column].notna() & ~data[column].isin(ABSENCE), column]
        mode = observed.mode()
        rules[column] = str(mode.iloc[0]) if len(mode) else "SIN_RESPUESTA"
    for column in ("nlat_ie", "nlong_ie"):
        rules[column] = float(data[column].median())
        assert np.isfinite(rules[column])
    return rules


def impute(data, rules):
    result = data.copy()
    for column, value in rules.items():
        if column in result:
            result[column] = result[column].fillna(value)
    assert not result.isna().any().any()
    return result


def matrix(data, columns, categorical):
    result = data[columns].copy()
    for column in categorical:
        if column in columns:
            result[column] = data[column].astype(str).to_numpy(dtype=object)
    for column in set(columns) - set(categorical):
        result[column] = result[column].astype("float64")
    return result


def encoding(categorical, numerical):
    return ColumnTransformer([
        ("categorias", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), categorical),
        ("numericas", StandardScaler(), numerical),
    ], sparse_threshold=0)


def metrics(data, raw):
    y = data[TARGET].to_numpy(dtype=float)
    raw = np.asarray(raw, dtype=float)
    assert raw.shape == y.shape and np.isfinite(raw).all()
    pred = np.clip(raw, 0, 1)
    error = pred - y
    sst = np.square(y - y.mean()).sum()
    high, zero = y > .20, y == 0
    return {
        "n": len(y), "R2": float(1 - np.square(error).sum() / sst) if sst else None,
        "MAE_pp": float(100 * np.abs(error).mean()),
        "RMSE_pp": float(100 * np.sqrt(np.square(error).mean())),
        "sesgo_pp": float(100 * error.mean()),
        "RMSE_altas_pp": float(100 * np.sqrt(np.square(error[high]).mean())) if high.any() else None,
        "sesgo_altas_pp": float(100 * error[high].mean()) if high.any() else None,
        "n_altas": int(high.sum()),
        "RMSE_ceros_pp": float(100 * np.sqrt(np.square(error[zero]).mean())) if zero.any() else None,
        "RMSE_ponderado_matricula_pp": float(100 * np.sqrt(np.average(np.square(error), weights=data["total_alumnos"]))),
        "predicciones_recortadas": int(((raw < 0) | (raw > 1)).sum()),
    }


def group_metrics(data, raw, name, stage):
    y = data[TARGET].to_numpy(dtype=float)
    n = data["total_alumnos"].to_numpy()
    groups = {
        "rango_tasa": np.select([y == 0, y <= .05, y <= .10, y <= .20], ["0", "(0,5%]", "(5%,10%]", "(10%,20%]"], default=">20%"),
        "matricula": np.select([n <= 5, n <= 20, n <= 50], ["1-5", "6-20", "21-50"], default=">50"),
        "grado": data["dsc_grado"].astype(str).to_numpy(),
    }
    rows = []
    for dimension, labels in groups.items():
        for label in sorted(set(labels)):
            mask = labels == label
            rows.append({"etapa": stage, "modelo": name, "dimension": dimension, "grupo": label,
                         **metrics(data.loc[mask], np.asarray(raw)[mask])})
    return rows


def bundle_prediction(bundle, data):
    columns, categorical = bundle["predictores"], bundle["categoricas"]
    x = matrix(data, columns, categorical)
    if bundle.get("tipo", "catboost") == "catboost":
        return np.asarray(bundle["modelo"].predict(x, thread_count=THREADS))
    return np.asarray(bundle["modelo"].predict(x))


def candidates():
    # Cuadrícula pequeña fijada antes de observar resultados de estas alternativas.
    specs = []
    for depth, leaf in [(12, 100), (18, 20)]:
        specs.append({"nombre": f"RandomForest_d{depth}_hoja{leaf}", "familia": "RandomForest",
                      "parametros": {"n_estimators": 120, "max_depth": depth, "min_samples_leaf": leaf,
                                     "max_features": .7, "max_samples": .75}})
    for depth, leaf in [(14, 100), (20, 20)]:
        specs.append({"nombre": f"ExtraTrees_d{depth}_hoja{leaf}", "familia": "ExtraTrees",
                      "parametros": {"n_estimators": 40, "max_depth": depth, "min_samples_leaf": leaf,
                                     "max_features": .8}})
    for c, epsilon in [(.1, .001), (1., .01)]:
        specs.append({"nombre": f"LinearSVR_C{c}_eps{epsilon}", "familia": "SVR_lineal",
                      "parametros": {"C": c, "epsilon": epsilon}})
    for c, epsilon in [(.1, .005), (1., .005), (1., .02)]:
        specs.append({"nombre": f"SVR_RBF_C{c}_eps{epsilon}_m2000", "familia": "SVR_RBF_muestra",
                      "parametros": {"C": c, "epsilon": epsilon, "gamma": "scale"}, "muestra_maxima": 2000})
    specs.append({"nombre": "SVR_RBF_aprox_Nystroem256", "familia": "SVR_RBF_aproximado",
                  "parametros": {"C": 1., "epsilon": .005}, "n_componentes": 256})
    for detector, action in [("IsolationForest", "excluir"), ("OneClassSVM", "atenuar")]:
        specs.append({"nombre": f"CatBoost_{detector}_{action}_1pct", "familia": detector,
                      "parametros": {"fraccion_sensibilidad": .01, "peso_anomalo": 0. if action == "excluir" else .25},
                      "accion": action})
    return specs


def make_regressor(spec):
    family, params = spec["familia"], spec["parametros"].copy()
    if family == "RandomForest":
        return RandomForestRegressor(**params, n_jobs=THREADS, random_state=SEED)
    if family == "ExtraTrees":
        return ExtraTreesRegressor(**params, n_jobs=THREADS, random_state=SEED)
    if family in {"SVR_lineal", "SVR_RBF_aproximado"}:
        return LinearSVR(**params, loss="squared_epsilon_insensitive", dual=False,
                         max_iter=10_000, tol=1e-6, random_state=SEED)
    if family == "SVR_RBF_muestra":
        return SVR(**params, kernel="rbf", cache_size=256, tol=1e-4, max_iter=100_000)
    raise ValueError(family)


def train_regressor(spec, x_train, y_train, x_eval):
    regressor = make_regressor(spec)
    kernel = None
    fitted_x, fitted_y = x_train, y_train
    if spec["familia"] == "SVR_RBF_muestra":
        idx = np.sort(np.random.default_rng(SEED).choice(len(y_train), min(spec["muestra_maxima"], len(y_train)), replace=False))
        fitted_x, fitted_y = x_train[idx], y_train[idx]
    elif spec["familia"] == "SVR_RBF_aproximado":
        kernel = Nystroem(kernel="rbf", gamma=1 / x_train.shape[1], n_components=spec["n_componentes"],
                          random_state=SEED, n_jobs=THREADS)
        fitted_x = kernel.fit_transform(x_train).astype(np.float32)
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always", ConvergenceWarning)
        regressor.fit(fitted_x, fitted_y)
    messages = [str(item.message) for item in observed]
    if getattr(regressor, "fit_status_", 0) != 0:
        messages.append(f"fit_status_={regressor.fit_status_}")
    eval_x = kernel.transform(x_eval).astype(np.float32) if kernel is not None else x_eval
    pred = regressor.predict(eval_x)
    # Evitar una pasada kernel costosa sobre filas que no se usaron para ajustar el SVR exacto.
    train_pred = None
    if spec["familia"] != "SVR_RBF_muestra":
        fitted_train_x = fitted_x if kernel is not None else x_train
        train_pred = regressor.predict(fitted_train_x)
    return {"regresor": regressor, "kernel": kernel}, pred, train_pred, len(fitted_y), messages


def detector_features(data, categorical):
    # Año y series nacionales se excluyen: el avance del calendario no es un error de datos.
    result = matrix(data, categorical + ["nlat_ie", "nlong_ie"], categorical)
    result["log_matricula"] = np.log1p(data["total_alumnos"].to_numpy(dtype=float))
    return result


def fit_detector(family, data, categorical):
    preprocess = encoding(categorical, ["nlat_ie", "nlong_ie", "log_matricula"])
    x = np.asarray(preprocess.fit_transform(detector_features(data, categorical)), dtype=np.float32)
    if family == "IsolationForest":
        detector = IsolationForest(n_estimators=150, max_samples=1024, contamination="auto",
                                   n_jobs=THREADS, random_state=SEED)
        detector.fit(x)
        sample = len(data)
    else:
        # Kernel exacto en muestra aleatoria sin usar el target; no se presenta como ajuste completo.
        idx = np.random.default_rng(SEED).choice(len(data), min(5000, len(data)), replace=False)
        detector = OneClassSVM(kernel="rbf", gamma="scale", nu=.01, cache_size=256)
        detector.fit(x[idx])
        sample = len(idx)
    scores = detector.score_samples(x)
    threshold = float(np.quantile(scores, .01))
    anomalous = scores < threshold
    return {"transformador": preprocess, "detector": detector, "umbral": threshold,
            "categoricas": categorical, "n_ajuste_detector": sample}, anomalous, scores


def anomaly_audit(data, anomalous, scores, name, stage):
    rows = []
    for flag, label in [(False, "resto"), (True, "atipicos_X")]:
        subset = data.loc[anomalous == flag]
        rows.append({"etapa": stage, "detector": name, "grupo": label, "n": len(subset),
                     "porcentaje": float(100 * len(subset) / len(data)),
                     "tasa_media_pct": float(100 * subset[TARGET].mean()) if len(subset) else None,
                     "tasas_altas_pct": float(100 * subset[TARGET].gt(.2).mean()) if len(subset) else None,
                     "matricula_mediana": float(subset["total_alumnos"].median()) if len(subset) else None,
                     "matricula_hasta5_pct": float(100 * subset["total_alumnos"].le(5).mean()) if len(subset) else None})
    detail = pd.DataFrame({"fila_fuente": data.index, "detector": name, "score": scores, "atipico_X": anomalous})
    return rows, detail


def train_anomaly_variant(spec, data, eval_data, config):
    columns, categorical = config["predictores"], config["categoricas"]
    detector, flagged, scores = fit_detector(spec["familia"], data, categorical)
    y = data[TARGET].to_numpy(dtype=float)
    weights = np.where(flagged, spec["parametros"]["peso_anomalo"], 1.)
    hp = config["candidatos"]["M2_CatBoost_depth6"]
    model = CatBoostRegressor(iterations=400, depth=hp["depth"], learning_rate=.06, l2_leaf_reg=10,
                             loss_function="RMSE", random_seed=SEED, thread_count=THREADS,
                             allow_writing_files=False, verbose=False)
    keep = weights > 0
    model.fit(matrix(data.loc[keep], columns, categorical), y[keep], sample_weight=weights[keep], cat_features=categorical)
    pred = model.predict(matrix(eval_data, columns, categorical), thread_count=THREADS)
    train_pred = model.predict(matrix(data, columns, categorical), thread_count=THREADS)
    audit, details = anomaly_audit(data, flagged, scores, spec["familia"], "ajuste_" + str(int(data[YEAR].max())))
    return {"modelo": model, "detector": detector}, pred, train_pred, int(keep.sum()), audit, details


def validation(resume=False):
    OUT.mkdir(parents=True, exist_ok=True)
    config = configuration()
    protected = {"datos": fingerprint(DATA), "notebook": fingerprint(NOTEBOOK)}
    specs = candidates()
    protocol = {
        "fecha": datetime.now(ZoneInfo("America/Bogota")).isoformat(), "fuente_sha256": protected["datos"],
        "ajuste": [2015, 2017], "validacion": 2018, "reajuste": [2015, 2018], "evaluacion": 2019,
        "criterio": "Menor RMSE de validación 2018, incluidos los controles existentes; sin avisos de convergencia.",
        "anomalias": "Solo X; umbral del percentil 1 del ajuste como sensibilidad, no como contaminación conocida; no se filtra validación ni test.",
        "svr": "Epsilon en escala 0-1; RBF exacto con 2000 filas por coste; aproximación Nystroem con todas las filas.",
        "regla_test": "Solo el mejor candidato nuevo por RMSE 2018 y los dos CatBoost de control. No se reselecciona con 2019.",
        "candidatos": specs, "fuentes": SOURCES,
    }
    if resume:
        protocol["ajuste_por_coste"] = "Se conservan todos los candidatos terminados: Random Forest de 120 árboles, Extra Trees de 40 y LinearSVR. El intento RBF con 8000 filas se interrumpió por coste sin obtener métricas; los RBF exactos se limitan a 2000 filas. Se mantiene la alternativa RBF aproximada sobre todo el ajuste y no se consulta 2019."
        write_json("protocolo_ajustado_por_coste.json", protocol)
    else:
        write_json("protocolo_previo.json", protocol)
    log("Cargando exclusivamente 2015-2018; el test 2019 queda fuera de selección.")
    raw = load_years(config, 2015, 2018)
    raw_train, raw_val = raw.loc[raw[YEAR] <= 2017], raw.loc[raw[YEAR] == 2018]
    rules = learn_imputation(raw_train, config["categoricas"])
    # Acreditar equivalencia exacta con la imputación del experimento de control.
    old = config["imputacion_validacion"]["parametros"]
    assert all(rules[c] == old[c]["valor"] for c in rules)
    train, val = impute(raw_train, rules), impute(raw_val, rules)
    assert len(train) == 204791 and len(val) == 70719
    log(f"Ajuste: {len(train):,}; validación: {len(val):,}; predictores: {len(config['predictores'])}.")
    write_json("imputacion_validacion.json", rules)
    rows, strata, audit_rows, best = [], [], [], None
    if resume:
        def previous_rows(name):
            path = OUT / name
            if not path.exists():
                return []
            try:
                previous = pd.read_csv(path, sep=";")
            except pd.errors.EmptyDataError:
                return []
            return previous.astype(object).where(previous.notna(), None).to_dict("records")
        rows = previous_rows("comparacion_validacion_2018.csv")
        strata = previous_rows("metricas_por_grupo_validacion.csv")
        audit_rows = previous_rows("auditoria_anomalias.csv")
        for row in rows:
            row["avisos"] = row.get("avisos") or ""
        recovered = joblib.load(OUT / "mejor_nuevo_validacion.joblib")
        best_spec = recovered["especificacion"]
        best_row = next(row for row in rows if row["modelo"] == best_spec["nombre"])
        best = {"especificacion": best_spec, "metricas": best_row}
        del recovered
    existing = joblib.load(BASE / "modelos_validacion.joblib")
    reduced = joblib.load(BASE / "seleccion_variables/modelos_validacion_reducidos.joblib")
    controls = [("Control_CatBoost_31", existing["M2_CatBoost_depth6"]),
                ("Control_CatBoost_20", reduced["rfe_20"])]
    frozen_controls = {}
    for name, bundle in controls:
        pred = bundle_prediction(bundle, val)
        row = {"modelo": name, "familia": "control", "filas_ajuste": len(train),
               "segundos_ajuste_y_prediccion": 0., "avisos": "", **metrics(val, pred)}
        previous_control = next((item for item in rows if item["modelo"] == name), None)
        if previous_control is None:
            rows.append(row)
            strata.extend(group_metrics(val, pred, name, "validacion_2018"))
        else:
            assert abs(previous_control["RMSE_pp"] - row["RMSE_pp"]) < 1e-10
        frozen_controls[name] = row
        log(f"{name}: RMSE={row['RMSE_pp']:.6f} pp; R2={row['R2']:.6f}")
    del existing, reduced, controls
    # Estadísticas de extremos; las tasas no se usan para definir anomalías.
    extrema = []
    for stage, data in [("ajuste_2015_2017", train), ("validacion_2018", val)]:
        for threshold in [.2, 1.]:
            mask = data[TARGET].eq(1.) if threshold == 1. else data[TARGET].gt(.2)
            subset = data.loc[mask]
            extrema.append({"etapa": stage, "rango": "100%" if threshold == 1. else ">20%", "n": len(subset),
                            "porcentaje": 100 * len(subset) / len(data),
                            "matricula_hasta5": int(subset["total_alumnos"].le(5).sum())})
    write_csv("auditoria_extremos.csv", extrema)
    preprocessing = encoding(config["categoricas"], config["numericas"])
    x_train = np.asarray(preprocessing.fit_transform(matrix(train, config["predictores"], config["categoricas"])), dtype=np.float32)
    x_val = np.asarray(preprocessing.transform(matrix(val, config["predictores"], config["categoricas"])), dtype=np.float32)
    y = train[TARGET].to_numpy(dtype=float)
    log(f"Matriz one-hot: {x_train.shape}; columnas nominales sin imponer orden.")
    for spec in specs:
        if any(row["modelo"] == spec["nombre"] for row in rows):
            log("Conservando resultado terminado: " + spec["nombre"])
            continue
        log("Ajustando " + spec["nombre"])
        start = time.monotonic()
        if spec["familia"] in {"IsolationForest", "OneClassSVM"}:
            fitted, pred, train_pred, n_fit, audit, details = train_anomaly_variant(spec, train, val, config)
            messages = []
            audit_rows.extend(audit)
            details.to_csv(OUT / (spec["familia"] + "_scores_ajuste.csv.gz"), sep=";", index=False, compression="gzip")
            fitted["tipo"] = "anomalia_catboost"
        else:
            fitted, pred, train_pred, n_fit, messages = train_regressor(spec, x_train, y, x_val)
            fitted["tipo"] = "regresor_codificado"
        duration = time.monotonic() - start
        row = {"modelo": spec["nombre"], "familia": spec["familia"], "filas_ajuste": n_fit,
               "segundos_ajuste_y_prediccion": duration, "avisos": " | ".join(messages), **metrics(val, pred)}
        if train_pred is not None:
            train_metrics = metrics(train, train_pred)
            row.update({"RMSE_ajuste_pp": train_metrics["RMSE_pp"], "R2_ajuste": train_metrics["R2"]})
        rows.append(row)
        strata.extend(group_metrics(val, pred, spec["nombre"], "validacion_2018"))
        log(f"  RMSE={row['RMSE_pp']:.6f} pp; R2={row['R2']:.6f}; tiempo={duration:.1f}s; avisos={len(messages)}")
        if not messages and (best is None or row["RMSE_pp"] < best["metricas"]["RMSE_pp"]):
            best = {"especificacion": spec, "metricas": row}
            fitted.update({"predictores": config["predictores"], "categoricas": config["categoricas"],
                           "imputacion": rules, "especificacion": spec, "transformador": preprocessing})
            joblib.dump(fitted, OUT / "mejor_nuevo_validacion.joblib", compress=3)
        write_csv("comparacion_validacion_2018.csv", pd.DataFrame(rows).sort_values("RMSE_pp"))
        write_csv("metricas_por_grupo_validacion.csv", strata)
        write_csv("auditoria_anomalias.csv", audit_rows)
        del fitted, pred, train_pred
        gc.collect()
    assert best is not None
    control = min(frozen_controls, key=lambda name: frozen_controls[name]["RMSE_pp"])
    control_rmse = frozen_controls[control]["RMSE_pp"]
    winner = best["especificacion"]["nombre"] if best["metricas"]["RMSE_pp"] < control_rmse else control
    frozen = {"fecha": datetime.now(ZoneInfo("America/Bogota")).isoformat(), "protegidos": protected,
              "ganador_validacion": winner, "mejor_nuevo": best, "controles": frozen_controls,
              "mejora_nuevo_rmse_validacion_pct": 100 * (control_rmse - best["metricas"]["RMSE_pp"]) / control_rmse,
              "test_usado_para_seleccionar": False, "test_ya_examinado_antes": True,
              "versiones": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "catboost", "joblib", "scipy"]}}
    write_json("seleccion_congelada_antes_test.json", frozen)
    assert fingerprint(DATA) == protected["datos"] and fingerprint(NOTEBOOK) == protected["notebook"]
    log("Selección congelada: " + winner + "; mejor alternativa nueva: " + best["especificacion"]["nombre"])


def evaluate():
    frozen = read_json(OUT / "seleccion_congelada_antes_test.json")
    config = configuration()
    assert fingerprint(NOTEBOOK) == frozen["protegidos"]["notebook"]
    spec = frozen["mejor_nuevo"]["especificacion"]
    log("Reajustando la alternativa congelada con 2015-2018; evaluación exploratoria en 2019.")
    raw_train, raw_test = load_years(config, 2015, 2018), load_years(config, 2019, 2019)
    rules = learn_imputation(raw_train, config["categoricas"])
    assert all(rules[c] == config["imputacion_final"]["parametros"][c]["valor"] for c in rules)
    train, test = impute(raw_train, rules), impute(raw_test, rules)
    assert len(train) == 275510 and len(test) == 71792
    write_json("imputacion_final.json", rules)
    rows, strata, predictions = [], [], []
    for name, path in [("Control_CatBoost_31", BASE / "modelo_regresion.joblib"),
                       ("Control_CatBoost_20", BASE / "seleccion_variables/modelo_seleccionado.joblib")]:
        bundle = joblib.load(path)
        pred = bundle_prediction(bundle, test)
        rows.append({"modelo": name, **metrics(test, pred)})
        strata.extend(group_metrics(test, pred, name, "evaluacion_2019"))
        predictions.append(pd.DataFrame({"fila_fuente": test.index, "modelo": name,
                                         "observado": test[TARGET].to_numpy(), "prediccion": np.clip(pred, 0, 1)}))
        del bundle
    start = time.monotonic()
    prefit_seconds = 0.
    cache_path = OUT / "preajuste_RandomForest_d18_hoja20_2015_2018.joblib"
    if spec["nombre"] == "RandomForest_d18_hoja20" and cache_path.exists():
        # Ajuste anticipado con años de desarrollo; no contiene ni consultó el test.
        fitted = joblib.load(cache_path)
        assert fitted["especificacion"] == spec and fitted["imputacion"] == rules
        assert fitted["fuente_sha256"] == config["sha256_entrada"] and fitted["ajuste"] == [2015, 2018]
        assert fitted["filas_ajuste"] == len(train) and fitted["consulto_test"] is False
        encoded = fitted["transformador"].transform(matrix(test, config["predictores"], config["categoricas"])).astype(np.float32)
        pred = fitted["regresor"].predict(encoded)
        train_pred, n_fit, messages = None, len(train), []
        prefit_seconds = float(fitted["segundos_ajuste"])
        log("Se reutiliza el reajuste completo anticipado, realizado sin consultar 2019.")
    elif spec["familia"] in {"IsolationForest", "OneClassSVM"}:
        fitted, pred, train_pred, n_fit, audit, details = train_anomaly_variant(spec, train, test, config)
        fitted["tipo"] = "anomalia_catboost"
        messages = []
        write_csv("auditoria_anomalias_final.csv", audit)
    else:
        preprocessing = encoding(config["categoricas"], config["numericas"])
        x_train = np.asarray(preprocessing.fit_transform(matrix(train, config["predictores"], config["categoricas"])), dtype=np.float32)
        x_test = np.asarray(preprocessing.transform(matrix(test, config["predictores"], config["categoricas"])), dtype=np.float32)
        fitted, pred, train_pred, n_fit, messages = train_regressor(spec, x_train, train[TARGET].to_numpy(), x_test)
        fitted.update({"tipo": "regresor_codificado", "transformador": preprocessing})
    if messages:
        raise RuntimeError("El reajuste tiene avisos de convergencia: " + " | ".join(messages))
    rows.append({"modelo": spec["nombre"], "segundos_ajuste_y_prediccion": prefit_seconds + time.monotonic() - start, "filas_ajuste": n_fit,
                 **metrics(test, pred)})
    strata.extend(group_metrics(test, pred, spec["nombre"], "evaluacion_2019"))
    predictions.append(pd.DataFrame({"fila_fuente": test.index, "modelo": spec["nombre"],
                                     "observado": test[TARGET].to_numpy(), "prediccion": np.clip(pred, 0, 1)}))
    fitted.update({"predictores": config["predictores"], "categoricas": config["categoricas"], "imputacion": rules,
                   "especificacion": spec, "fuente_sha256": config["sha256_entrada"], "ajuste": [2015, 2018]})
    path = OUT / "mejor_nuevo_ajustado_2015_2018.joblib"
    joblib.dump(fitted, path, compress=3)
    restored = joblib.load(path)
    if restored["tipo"] == "anomalia_catboost":
        restored_pred = restored["modelo"].predict(matrix(test, restored["predictores"], restored["categoricas"]), thread_count=THREADS)
    else:
        encoded = restored["transformador"].transform(matrix(test, restored["predictores"], restored["categoricas"])).astype(np.float32)
        if restored["kernel"] is not None:
            encoded = restored["kernel"].transform(encoded).astype(np.float32)
        restored_pred = restored["regresor"].predict(encoded)
    assert np.allclose(pred, restored_pred, rtol=0, atol=1e-12)
    write_csv("evaluacion_exploratoria_2019.csv", rows)
    write_csv("metricas_por_grupo_2019.csv", strata)
    pd.concat(predictions, ignore_index=True).to_csv(OUT / "predicciones_2019.csv.gz", sep=";", index=False, compression="gzip")
    control_name = min(frozen["controles"], key=lambda name: frozen["controles"][name]["RMSE_pp"])
    reference = next(row for row in rows if row["modelo"] == control_name)
    alternative = rows[-1]
    result = {"ganador_validacion": frozen["ganador_validacion"], "alternativa_evaluada": spec["nombre"],
              "control": control_name, "mejora_rmse_2019_pct": 100 * (reference["RMSE_pp"] - alternative["RMSE_pp"]) / reference["RMSE_pp"],
              "supera_control_validacion": frozen["mejor_nuevo"]["metricas"]["RMSE_pp"] < frozen["controles"][control_name]["RMSE_pp"],
              "supera_control_2019": alternative["RMSE_pp"] < reference["RMSE_pp"],
              "evaluacion_independiente": False, "recarga_modelo_verificada": True, "metricas_2019": rows,
              "motivo_no_independiente": "2019 ya fue examinado en experimentos previos. Las covariables contemporáneas requieren auditar disponibilidad.",
              "sin_cambios_datos": fingerprint(DATA) == frozen["protegidos"]["datos"],
              "sin_cambios_notebook": fingerprint(NOTEBOOK) == frozen["protegidos"]["notebook"]}
    assert result["sin_cambios_datos"] and result["sin_cambios_notebook"]
    write_json("resultado_evaluacion.json", result)
    write_report(frozen, result)
    log(pd.DataFrame(rows)[["modelo", "R2", "MAE_pp", "RMSE_pp", "RMSE_altas_pp"]].to_string(index=False))
    log(f"Cambio relativo del RMSE en 2019: {result['mejora_rmse_2019_pct']:+.3f}% (positivo = mejora).")


def pretrain_forest():
    """Adelanta un candidato conocido solo con desarrollo, sin abrir el test."""
    config = configuration()
    spec = next(item for item in candidates() if item["nombre"] == "RandomForest_d18_hoja20")
    raw = load_years(config, 2015, 2018)
    rules = learn_imputation(raw, config["categoricas"])
    data = impute(raw, rules)
    preprocess = encoding(config["categoricas"], config["numericas"])
    x = np.asarray(preprocess.fit_transform(matrix(data, config["predictores"], config["categoricas"])), dtype=np.float32)
    model = make_regressor(spec)
    start = time.monotonic()
    log("Adelantando Random Forest con 2015-2018; no se carga ni se evalúa 2019.")
    model.fit(x, data[TARGET].to_numpy())
    bundle = {"tipo": "regresor_codificado", "regresor": model, "kernel": None,
              "transformador": preprocess, "imputacion": rules, "especificacion": spec,
              "fuente_sha256": config["sha256_entrada"], "ajuste": [2015, 2018],
              "filas_ajuste": len(data), "consulto_test": False,
              "segundos_ajuste": time.monotonic() - start}
    path = OUT / "preajuste_RandomForest_d18_hoja20_2015_2018.joblib"
    joblib.dump(bundle, path, compress=3)
    log(f"Preajuste completo guardado ({bundle['segundos_ajuste']:.1f}s). No cambia la selección.")


def write_report(frozen, result):
    validation_table = pd.read_csv(OUT / "comparacion_validacion_2018.csv", sep=";")
    lines = ["EVALUACIÓN DE LAS PROPUESTAS PARA EL MODELO DE DESERCIÓN", "Fecha: 26/11/2026, America/Bogota", "",
             "Se interpreta 'SBM' como SVM. La respuesta es una tasa continua agregada: se compara SVR, no SVC.",
             "Ajuste 2015-2017, selección 2018, reajuste 2015-2018 y evaluación exploratoria 2019.",
             "Se usan los mismos 31 predictores del control. La selección anterior de 20 variables se incluye como segundo control.",
             "Las estadísticas de imputación, one-hot, escalado y detectores se aprenden solo con el ajuste de cada etapa.", "",
             "RESULTADOS DE VALIDACIÓN 2018 (menor RMSE es mejor; errores en puntos porcentuales)",
             validation_table[["modelo", "R2", "MAE_pp", "RMSE_pp", "RMSE_altas_pp", "filas_ajuste"]].round(6).to_string(index=False), "",
             "La alternativa nueva se congela antes de abrir el test: " + result["alternativa_evaluada"],
             "Ganador incluyendo controles según 2018: " + result["ganador_validacion"], "",
             "EVALUACIÓN EXPLORATORIA 2019",
             pd.DataFrame(result["metricas_2019"])[["modelo", "R2", "MAE_pp", "RMSE_pp", "RMSE_altas_pp", "sesgo_pp"]].round(6).to_string(index=False), "",
             f"Mejora relativa de RMSE frente al control de 20 variables en 2019: {result['mejora_rmse_2019_pct']:.3f}%.",
             "Un signo negativo indica empeoramiento. No se elige otro candidato después de mirar 2019.", "",
             "INTERPRETACIÓN DE CADA PROPUESTA",
             "1. Outliers: son un diagnóstico, no un predictor por sí mismos. La tasa >20% o incluso 100% puede ser válida con matrículas pequeñas.",
             "   No se recorta el target ni se elimina ningún registro de validación o test. Revisar auditoria_extremos.csv.",
             "2. Random Forest y Extra Trees: candidatos de regresión con árboles regularizados; se probaron dos configuraciones de cada familia.",
             "   Random Forest: 120 árboles por configuración. Extra Trees: 40; reducción por coste antes de terminar esa familia, documentada antes del test.",
             "   Los resultados corresponden a esta búsqueda pequeña, no descartan todas sus configuraciones posibles.",
             "3. SVM: se probaron LinearSVR con pérdida cuadrática epsilon-insensible, SVR RBF exacto con muestra de 2000 y RBF aproximado con Nystroem256 sobre todo el ajuste.",
             "   Los SVR exactos con muestra no tienen el mismo volumen de ajuste; no equivalen a SVR entrenado con todas las filas.",
             "   epsilon se fijó entre 0.001 y 0.02 en escala 0-1, evitando ignorar automáticamente errores de 10 puntos.",
             "4. Twin SVM: la variante pertinente es Twin SVR/TWSVR. Existe literatura de regresión; no se implementó ni se le atribuyen mejoras medidas.",
             "   Requiere elegir una formulación reproducible y verificar su optimizador antes de compararla con estos controles.",
             "5. Isolation Forest: no estima la tasa. Se ajustó solo sobre X y se excluyó del ajuste de CatBoost el 1% de menor score.",
             "6. One-Class SVM: no estima la tasa. Se ajustó un RBF exacto con 5000 filas de X y se redujo a 0.25 el peso del 1% más atípico del ajuste completo.",
             "   Año y macroeconomía se excluyeron de ambos detectores para no confundir el avance temporal con errores.",
             "   Ese 1% es una sensibilidad prefijada, no una estimación de cuántos registros están equivocados.",
             "   Las variantes de anomalías son pruebas distintas (exclusión y atenuación), no una comparación pura de detectores.", "",
             "ALCANCE Y SIGUIENTE DECISIÓN",
             "El R2 expresa variación explicada, no porcentaje de aciertos. El error de las tasas altas se conserva como diagnóstico adicional.",
             "Un cambio pequeño en un solo año no demuestra superioridad general; se requiere replicar en otros orígenes temporales con preprocesamiento ajustado a cada corte.",
             "2019 ya participó en análisis anteriores y algunas covariables son contemporáneas: los resultados siguen siendo retrospectivos y exploratorios.",
             "Las filas representan servicio-grado-año, no estudiantes; no se ha evaluado generalización a servicios nuevos.",
             "El experimento activo no contiene EBA antes de 2020. No se trasladan estos resultados automáticamente a EBA.",
             "Se preservaron la base, los notebooks y los modelos oficiales; la alternativa queda guardada separadamente.", "",
             "REPRODUCCIÓN", "python -u evaluar_alternativas_modelo.py --fase todo", "",
             "FUENTES PRIMARIAS"]
    lines.extend(f"{name}: {url}" for name, url in SOURCES.items())
    (OUT / "INFORME_EVALUACION.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=["validar", "evaluar", "preajustar", "todo"], default="todo")
    parser.add_argument("--reanudar", action="store_true", help="Conservar candidatos de validación ya terminados.")
    args = parser.parse_args()
    with threadpool_limits(limits=THREADS):
        if args.fase in {"validar", "todo"}:
            validation(resume=args.reanudar)
        if args.fase in {"evaluar", "todo"}:
            evaluate()
        if args.fase == "preajustar":
            pretrain_forest()


if __name__ == "__main__":
    main()
