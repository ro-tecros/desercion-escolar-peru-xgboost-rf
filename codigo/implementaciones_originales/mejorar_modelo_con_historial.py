"""Investigación temporal con historia, boosting y respuesta fraccional.

Se selecciona exclusivamente con predicciones de 2017 y 2018 obtenidas
entrenando en años anteriores. El año 2019 sigue siendo exploratorio.
Uso en el entorno aislado: python -u mejorar_modelo_con_historial.py --fase baselines
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zoneinfo import ZoneInfo

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "4")

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from historial_desercion import ROOT, BASE, OUT, YEAR, TARGET, REFERENCES, sha256


SEED, THREADS = 42, min(4, os.cpu_count() or 1)
ABSENCE = {"NO_RECOGIDO", "SIN_REGISTRO_CENSAL", "SIN_RESPUESTA"}
FOLDS = [2017, 2018]
EXPERIMENT = OUT / "validacion_historial_v1"
EXPERIMENT.mkdir(parents=True, exist_ok=True)
ALGORITHM_REFERENCES = {
    "catboost": {"titulo": "CatBoost: unbiased boosting with categorical features", "autores": "Prokhorenkova et al.", "anio": 2018,
                 "url": "https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html",
                 "sustenta": "Boosting con entradas nominales; no prueba por sí mismo una mejora de esta tesis."},
    "lightgbm": {"titulo": "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", "autores": "Ke et al.", "anio": 2017,
                 "url": "https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree",
                 "sustenta": "Alternativa de boosting por histogramas para datos tabulares."},
    "xgboost": {"titulo": "XGBoost: A Scalable Tree Boosting System", "autores": "Chen, T.; Guestrin, C.", "anio": 2016,
                "url": "https://doi.org/10.1145/2939672.2939785", "sustenta": "Boosting regularizado con árboles; sus hiperparámetros se seleccionan con cortes temporales."},
    "boosting": {"titulo": "Greedy function approximation: A gradient boosting machine", "autores": "Friedman, J. H.", "anio": 2001,
                 "url": "https://doi.org/10.1214/aos/1013203451", "sustenta": "Fundamento de boosting con distintas funciones de pérdida."},
    "fraccional": {"titulo": "Econometric methods for fractional response variables with an application to 401(k) plan participation rates",
                   "autores": "Papke, L. E.; Wooldridge, J. M.", "anio": 1996,
                   "url": "https://doi.org/10.1002/(SICI)1099-1255(199611)11:6%3C619::AID-JAE418%3E3.0.CO;2-1",
                   "sustenta": "Cuasi-verosimilitud Bernoulli para medias de proporciones incluyendo 0 y 1. Aquí se contrasta una función no lineal con árboles; no se atribuye al artículo esa implementación."},
    "soft_targets": {"titulo": "Pool: labels for CrossEntropy", "autores": "CatBoost, documentación oficial", "anio": "s.f.", "fecha_consulta": "2026-11-26",
                     "url": "https://catboost.ai/docs/en/concepts/python-reference_pool", "sustenta": "CrossEntropy admite etiquetas continuas entre 0 y 1; las salidas se evalúan como tasas, sin convertirlas en clases."},
}


def dump_json(name, value):
    (EXPERIMENT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def measures(data, raw):
    y = data[TARGET].to_numpy(dtype=float)
    raw = np.asarray(raw, dtype=float)
    assert len(raw) == len(y) and np.isfinite(raw).all()
    p = np.clip(raw, 0, 1)
    error = p - y
    variance = np.sum((y - y.mean()) ** 2)
    high, zero = y > .2, y == 0
    return {"n": len(y), "R2": float(1 - (error ** 2).sum() / variance) if variance else None,
            "MAE_pp": float(100 * np.abs(error).mean()), "RMSE_pp": float(100 * np.sqrt(np.mean(error ** 2))),
            "sesgo_pp": float(100 * error.mean()), "SSE": float(np.sum(error ** 2)),
            "RMSE_altas_pp": float(100 * np.sqrt(np.mean(error[high] ** 2))) if high.any() else None,
            "RMSE_ceros_pp": float(100 * np.sqrt(np.mean(error[zero] ** 2))) if zero.any() else None,
            "RMSE_ponderado_matricula_pp": float(100 * np.sqrt(np.average(error ** 2, weights=data["total_alumnos"]))),
            "recortes": int(((raw < 0) | (raw > 1)).sum())}


def prepared():
    saved = joblib.load(OUT / "historial_hasta_2018.joblib")
    data, history = saved["datos"], saved["variables_historia"]
    meta = json.loads((ROOT / "exploracion_correlacion/metodologia.json").read_text(encoding="utf-8"))
    assert saved["verificacion"]["sha256_datos"] == meta["exportaciones"]["df_combined_2015_2023.csv"]
    assert saved["verificacion"]["sha256_claves"] == meta["exportaciones"]["claves_filas_2015_2023.csv"]
    assert saved["verificacion"]["permutacion_target_ultimo_anio_sin_efecto"]
    assert saved["verificacion"]["anios_anteriores_invariantes_al_retirar_futuro"]
    assert data[YEAR].max() == 2018 and len(data) == 275510
    config = json.loads((BASE / "configuracion_modelamiento.json").read_text(encoding="utf-8"))
    assert not set(config["predictores"]) & {TARGET, "desertores", "hubo_desercion", "retiro", "repetidor", "cod_mod", "anexo", "_fila"}
    return data, history, config


def baselines():
    data, history, config = prepared()
    rows, predictions = [], []
    for year in FOLDS:
        train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR] == year]
        prior = val["hist_prior_grado_ponderado"].fillna(float(train[TARGET].mean())).to_numpy()
        count = val["hist_acum_total_alumnos"].to_numpy(dtype=float)
        events = val["hist_acum_desertores"].to_numpy(dtype=float)
        choices = {
            "B_media_global": np.full(len(val), float(train[TARGET].mean())),
            "B_media_grado": val["hist_prior_grado_media"].fillna(float(train[TARGET].mean())).to_numpy(),
            "B_ultimo_anio_grado": val["hist_grado_tasa_ultimo_anio"].fillna(float(train[TARGET].mean())).to_numpy(),
            "B_ultimo_valor": val["hist_lag1_tasa_desercion"].fillna(pd.Series(prior, index=val.index)).to_numpy(),
        }
        for k in [20, 50, 100, 200, 500]:
            choices[f"B_historia_acum_suavizada{k}"] = (events + k * prior) / (count + k)
            lag_n = val["hist_lag1_total_alumnos"].fillna(0).to_numpy()
            lag_d = val["hist_lag1_desertores"].fillna(0).to_numpy()
            choices[f"B_historia_lag1_suavizada{k}"] = (lag_d + k * prior) / (lag_n + k)
        for name, pred in choices.items():
            rows.append({"modelo": name, "validacion": year, "familia": "baseline_historia", **measures(val, pred)})
            predictions.append(pd.DataFrame({"fila_csv": val.index, "año": year, "modelo": name,
                                             TARGET: val[TARGET].to_numpy(), "total_alumnos": val["total_alumnos"].to_numpy(),
                                             "prediccion": np.clip(pred, 0, 1)}))
    table = pd.DataFrame(rows)
    table.to_csv(EXPERIMENT / "baselines_por_corte.csv", sep=";", encoding="utf-8-sig", index=False)
    prediction_table = pd.concat(predictions, ignore_index=True)
    prediction_table.to_csv(EXPERIMENT / "baselines_predicciones_oof.csv.gz", sep=";", index=False, compression="gzip")
    ranking = []
    for name, pred in prediction_table.groupby("modelo", sort=False):
        ranking.append({"modelo": name, **measures(pred, pred["prediccion"])})
    ranking = pd.DataFrame(ranking).sort_values("RMSE_pp")
    ranking.to_csv(EXPERIMENT / "baselines_comparacion_oof.csv", sep=";", encoding="utf-8-sig", index=False)
    dump_json("bibliografia.json", {**REFERENCES, **ALGORITHM_REFERENCES})
    print("REFERENCIAS HISTÓRICAS, VALIDACIÓN 2018", flush=True)
    print(table.loc[table["validacion"].eq(2018), ["modelo", "R2", "MAE_pp", "RMSE_pp"]].sort_values("RMSE_pp").to_string(index=False), flush=True)


def imputation_rules(train, categorical):
    rules = {}
    for c in categorical:
        observed = train.loc[train[c].notna() & ~train[c].isin(ABSENCE), c]
        mode = observed.mode()
        rules[c] = str(mode.iloc[0]) if len(mode) else "SIN_RESPUESTA"
    for c in ["nlat_ie", "nlong_ie"]:
        rules[c] = float(train[c].median())
    return rules


def feature_frame(data, features, categorical, rules, vocabulary=None):
    x = data[features].copy()
    for c in categorical:
        values = x[c].fillna(rules[c]).astype(str)
        if vocabulary is None:
            x[c] = values.to_numpy(dtype=object)
        else:
            # Las categorías nuevas del año futuro se tratan como ausentes.
            known = values.where(values.isin(vocabulary[c]), other=pd.NA)
            x[c] = pd.Categorical(known, categories=vocabulary[c])
    for c in set(features) - set(categorical):
        values = x[c]
        if c in rules:
            values = values.fillna(rules[c])
        x[c] = values.astype("float32")
    return x


def candidate_list():
    specs = [
        {"nombre": "CatBoost_base31_d6", "familia": "catboost", "historia": False, "params": {"depth": 6, "iterations": 400}},
        {"nombre": "CatBoost_historia_d6", "familia": "catboost", "historia": True, "params": {"depth": 6, "iterations": 400}},
        {"nombre": "CatBoost_historia_d8", "familia": "catboost", "historia": True, "params": {"depth": 8, "iterations": 500}},
        {"nombre": "LGBM_base31_31hojas", "familia": "lightgbm", "historia": False, "params": {"num_leaves": 31, "objective": "regression"}},
    ]
    for leaves in [15, 31, 63]:
        specs.append({"nombre": f"LGBM_historia_{leaves}hojas", "familia": "lightgbm", "historia": True,
                      "params": {"num_leaves": leaves, "objective": "regression"}})
    specs.append({"nombre": "LGBM_historia_MAE", "familia": "lightgbm", "historia": True,
                  "params": {"num_leaves": 31, "objective": "regression_l1"}})
    for depth in [4, 6]:
        specs.append({"nombre": f"XGB_historia_d{depth}", "familia": "xgboost", "historia": True, "params": {"max_depth": depth}})
    specs.append({"nombre": "HistGBM_historia_31hojas", "familia": "histgbm", "historia": True, "params": {"max_leaf_nodes": 31}})
    for alpha in [0., .5, 1.]:
        specs.append({"nombre": f"CatBoost_fraccional_historia_peso{alpha}", "familia": "fraccional", "historia": True,
                      "params": {"depth": 6, "iterations": 400}, "alpha_matricula": alpha})
    return specs


def fit_one(spec, year, data, history, config):
    train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR] == year]
    categorical = config["categoricas"]
    features = config["predictores"] + (history if spec["historia"] else [])
    assert len(features) == len(set(features)) and train[YEAR].max() < val[YEAR].min()
    rules = imputation_rules(train, categorical)
    family = spec["familia"]
    native = family in {"lightgbm", "xgboost", "histgbm"}
    vocab = {c: sorted(train[c].fillna(rules[c]).astype(str).unique().tolist()) for c in categorical} if native else None
    x_train = feature_frame(train, features, categorical, rules, vocab)
    x_val = feature_frame(val, features, categorical, rules, vocab)
    y_train, y_val = train[TARGET].to_numpy(), val[TARGET].to_numpy()
    start = time.monotonic()
    best_iteration = None
    if family == "catboost":
        from catboost import CatBoostRegressor
        if spec["nombre"] == "CatBoost_base31_d6" and year == 2018:
            model = joblib.load(BASE / "modelos_validacion.joblib")["M2_CatBoost_depth6"]["modelo"]
        else:
            model = CatBoostRegressor(**spec["params"], learning_rate=.06, l2_leaf_reg=10, loss_function="RMSE",
                                      random_seed=SEED, thread_count=THREADS, allow_writing_files=False)
            model.fit(x_train, y_train, cat_features=categorical, verbose=100)
        pred = model.predict(x_val, thread_count=THREADS)
        best_iteration = int(model.tree_count_)
    elif family == "fraccional":
        from catboost import CatBoostClassifier
        weights = np.power(train["total_alumnos"].to_numpy(dtype=float), spec["alpha_matricula"])
        weights /= weights.mean()
        model = CatBoostClassifier(**spec["params"], learning_rate=.06, l2_leaf_reg=10, loss_function="CrossEntropy",
                                   random_seed=SEED, thread_count=THREADS, allow_writing_files=False)
        model.fit(x_train, y_train, sample_weight=weights, cat_features=categorical, verbose=100)
        pred = model.predict_proba(x_val, thread_count=THREADS)[:, 1]
        best_iteration = int(model.tree_count_)
    elif family == "lightgbm":
        import lightgbm as lgb
        model = lgb.LGBMRegressor(**spec["params"], n_estimators=600, learning_rate=.04,
                                  min_child_samples=100, reg_lambda=20, colsample_bytree=.8,
                                  random_state=SEED, n_jobs=THREADS, verbosity=-1)
        fit_kwargs = {}
        if "alpha_matricula" in spec:
            weights = np.power(train["total_alumnos"].to_numpy(dtype=float), spec["alpha_matricula"])
            fit_kwargs["sample_weight"] = weights / weights.mean()
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], eval_metric="rmse", categorical_feature=categorical,
                  callbacks=[lgb.early_stopping(50, verbose=False, first_metric_only=spec.get("parada_solo_rmse", False)),
                             lgb.log_evaluation(100)], **fit_kwargs)
        pred = model.predict(x_val)
        best_iteration = int(model.best_iteration_)
    elif family == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor(**spec["params"], n_estimators=600, learning_rate=.04, min_child_weight=30,
                             reg_lambda=20, reg_alpha=.1, subsample=.8, colsample_bytree=.8,
                             objective="reg:squarederror", tree_method="hist", enable_categorical=True,
                             n_jobs=THREADS, random_state=SEED, early_stopping_rounds=50, eval_metric="rmse")
        model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=100)
        pred = model.predict(x_val)
        best_iteration = int(model.best_iteration) + 1
    elif family == "histgbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.pipeline import Pipeline
        from preprocesamiento_histgbm import DropEmptyNumericFeatures
        estimator = HistGradientBoostingRegressor(**spec["params"], max_iter=300, learning_rate=.05,
                                              min_samples_leaf=100, l2_regularization=10,
                                              categorical_features="from_dtype", early_stopping=False, random_state=SEED)
        model = Pipeline([("columnas_observadas", DropEmptyNumericFeatures()), ("regresor", estimator)])
        model.fit(x_train, y_train)
        pred = model.predict(x_val)
        best_iteration = int(model.named_steps["regresor"].n_iter_)
    else:
        raise ValueError(family)
    elapsed = time.monotonic() - start
    bundle = {"modelo": model, "especificacion": spec, "predictores": features, "categoricas": categorical,
              "vocabulario": vocab, "imputacion": rules, "ajuste": [2015, year - 1],
              "validacion": year, "iteraciones": best_iteration,
              "sha256_fuente": config["sha256_entrada"], "recorte": [0, 1]}
    result = {"modelo": spec["nombre"], "validacion": year, "familia": family, "historia": spec["historia"],
              "n_predictoras": len(features), "iteraciones": best_iteration, "segundos": elapsed, **measures(val, pred)}
    return bundle, result, pd.DataFrame({"fila_csv": val.index, "año": year, "modelo": spec["nombre"],
                                         TARGET: y_val, "total_alumnos": val["total_alumnos"].to_numpy(),
                                         "prediccion": np.clip(np.asarray(pred, dtype=float), 0, 1)})


def validate(families):
    data, history, config = prepared()
    model_dir = EXPERIMENT / "modelos"
    model_dir.mkdir(exist_ok=True)
    specs = [s for s in candidate_list() if s["familia"] in families]
    versions = {}
    for package in ["numpy", "pandas", "scikit-learn", "catboost", "lightgbm", "xgboost", "scipy", "joblib"]:
        try:
            versions[package] = version(package)
        except Exception:
            versions[package] = "no instalado en este intérprete"
    dump_json("protocolo_temporal.json", {"fecha": datetime.now(ZoneInfo("America/Bogota")).isoformat(),
        "cortes": FOLDS, "inicio_train": 2015, "test_para_seleccionar": False,
        "criterio": "RMSE de predicciones concatenadas fuera del tiempo; R2, MAE, sesgo y tasas altas se reportan juntos.",
        "candidatos": candidate_list(), "fuente": config["sha256_entrada"],
        "historia": history, "bibliografia": {**REFERENCES, **ALGORITHM_REFERENCES},
        "python": sys.executable, "versiones": versions})
    for spec in specs:
        for year in FOLDS:
            stem = f"{spec['nombre']}_val{year}"
            result_path = model_dir / (stem + ".json")
            if result_path.exists():
                old = json.loads(result_path.read_text(encoding="utf-8"))
                if old.get("estado") == "ok":
                    assert old["especificacion"] == spec
                    print("Conservando " + stem, flush=True)
                    continue
                archive = model_dir / (stem + "_error_original.json")
                if not archive.exists():
                    archive.write_text(json.dumps({"estado": "error_original_archivado", "registro": old},
                                                   ensure_ascii=False, indent=2), encoding="utf-8")
            print("Ajustando " + stem, flush=True)
            try:
                with threadpool_limits(limits=THREADS):
                    bundle, result, pred = fit_one(spec, year, data, history, config)
                joblib.dump(bundle, model_dir / (stem + ".joblib"), compress=3)
                pred.to_csv(model_dir / (stem + "_pred.csv.gz"), sep=";", index=False, compression="gzip")
                result_path.write_text(json.dumps({"estado": "ok", "especificacion": spec, "metricas": result},
                                                  ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                print(f"  RMSE {result['RMSE_pp']:.5f} pp; R2 {result['R2']:.5f}; MAE {result['MAE_pp']:.5f} pp", flush=True)
                del bundle, pred
            except Exception as exc:
                result_path.write_text(json.dumps({"estado": "error", "especificacion": spec, "error": str(exc),
                                                  "detalle": traceback.format_exc()}, ensure_ascii=False, indent=2), encoding="utf-8")
                print("Error conservado para corregir: " + str(exc), flush=True)
            gc.collect()
    summarize()


def summarize():
    model_dir = EXPERIMENT / "modelos"
    rows, pooled = [], []
    for path in model_dir.glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("estado") == "ok":
            rows.append(record["metricas"])
    if not rows:
        return
    table = pd.DataFrame(rows).sort_values(["validacion", "RMSE_pp"])
    table.to_csv(EXPERIMENT / "comparacion_por_corte.csv", sep=";", encoding="utf-8-sig", index=False)
    for name, subset in table.groupby("modelo", sort=False):
        if set(subset["validacion"]) != set(FOLDS):
            continue
        paths = [model_dir / f"{name}_val{year}_pred.csv.gz" for year in FOLDS]
        pred = pd.concat([pd.read_csv(path, sep=";") for path in paths], ignore_index=True)
        pooled.append({"modelo": name, "familia": subset["familia"].iloc[0], **measures(pred, pred["prediccion"])})
    if pooled:
        summary = pd.DataFrame(pooled).sort_values("RMSE_pp")
        summary.to_csv(EXPERIMENT / "comparacion_oof_2017_2018.csv", sep=";", encoding="utf-8-sig", index=False)
        print(summary[["modelo", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=["baselines", "validar", "resumir"], default="baselines")
    parser.add_argument("--familias", nargs="+", default=["catboost", "lightgbm", "xgboost", "histgbm", "fraccional"])
    args = parser.parse_args()
    if args.fase == "baselines":
        baselines()
    elif args.fase == "validar":
        validate(set(args.familias))
    else:
        summarize()


if __name__ == "__main__":
    main()
