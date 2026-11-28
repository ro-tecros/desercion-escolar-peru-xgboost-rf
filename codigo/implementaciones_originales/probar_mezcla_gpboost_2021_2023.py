"""Prueba solicitada: mezcla75/25 y GPBoost, evaluación2021–2023sin2024.

Entrenar exclusivamente con años anteriores a cada evaluación. La selección
de pesos y parámetros está fijada antes de medir estas nuevas predicciones.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from threadpoolctl import threadpool_limits

from modelos_conteos_ceros import (ROOT, YEAR, TARGET, N, PARAMS, OUT as PRIOR,
    get_data, fit_mean, mean_predict, atomic_model, write, sha256)
from validar_ceros_contexto import prepare_matrices
from mejorar_modelo_con_historial import feature_frame

OUT = ROOT / "resultados_modelamiento_s2/prueba_mezcla_gpboost_2021_2023_20261126"
PROTOCOL = OUT / "protocolo_antes_resultados_v3.json"
YEARS = [2021, 2022, 2023]
GP_SPECS = [
    {"nombre": "GPBoost_binomial_servicio", "likelihood": "binomial_logit", "pesos": "N_ensayos_sin_normalizar"},
    {"nombre": "GPBoost_gauss_servicio", "likelihood": "gaussian", "pesos": "raizN_normalizada"},
]
GP_PARAMS = {"learning_rate": .04, "num_leaves": 15, "min_data_in_leaf": 100,
             "lambda_l2": 20, "feature_fraction": .8, "seed": 42,
             "num_threads": 2, "verbose": -1, "metric": "None"}
GP_OPTIM = {"maxit": 50, "trace": False}


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "modelos").mkdir(exist_ok=True)
    (OUT / "predicciones").mkdir(exist_ok=True)
    protocol = {"version": 3, "solicitud": "Aplicar mezcla75/25y GPBoost; evaluar2021–2023sin datos2024",
        "enmienda_previa_a_ajustes_GP_reales": "Piloto1.8.0: quasi_bernoulli_logit no implementado en derivada de árboles; beta_binomial produce curvatura posterior negativa y falla. Probar binomial_logit y gaussian con interceptos por servicio. No se ajustó GPBoost sobre2021–2023 para decidirlo.",
        "componentes_v2_conservados": "La receta C55/BB/mezcla no cambia. Los componentes iniciados con v2 conservan sus metadatos y checkpoints.",
        "protocolo_original_sha256": sha256(OUT / "protocolo_antes_resultados.json"),
        "protocolo_v2_sha256": sha256(OUT / "protocolo_antes_resultados_v2.json"),
        "evaluaciones": YEARS, "entrenamiento": {str(y): [2015, y-1] for y in YEARS},
        "modalidad": "Secundaria", "unidad": "servicio-grado-anio", "respuesta": "D/N original en0–1",
        "no_incorpora_datos_2024": True, "no_incorpora_fuentes_externas_2021_2024": True,
        "mezcla_fija": {"C55": .75, "BetaBinomial": .25},
        "control_principal": "C55 con425iteraciones de la receta anterior, raízN normalizada; reajuste anual solo con pasado",
        "control_presupuesto": "C55 fijo300ya entrenado y verificado; se reutiliza sin cambiar",
        "beta_binomial": {"parametros": PARAMS, "iteraciones": 300,
            "precision": "Reutilizar MLE con predicciones rolling16..t-1; nunca Ydel año evaluado"},
        "gpboost": {"candidatos": GP_SPECS, "arboles": GP_PARAMS, "optim": GP_OPTIM,
            "iteraciones": 300, "grupo": "cod_mod+anexo; un intercepto aleatorio por servicio, identificadores fuera de X",
            "cantidad_variables": 55, "gp_coords": None, "sin_busqueda_con_2021_2023": True},
        "sin_eval_set_ni_early_stopping_test": True,
        "poblacion_fija": {"2021": 72813, "2022": 73131, "2023": 74006},
        "metricas": ["R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp", "MAE_ceros_pp", "SD_pred_ceros_pp", "RMSE_positivos_pp", "sesgo_pp"],
        "criterio": "Informar por año y N. Mejora conjunta: menorRMSE, MAEno mayor y RMSEde cerosno mayor en los tres años; informar daño en positivos.",
        "incertidumbre": "1000remuestreos pareados de servicios completos; condicional a modelos ajustados, sin selección, reajuste ni incertidumbre temporal",
        "alcance": "Retrospectivo;2021–2023ya se exploraron.2021–2022tienen salvedad de promoción guiada. Vintages de publicación no acreditados.",
        "fuente_sha256": sha256(ROOT / "df_combined_2015_2023.csv"),
        "referencias": ["https://statistics.berkeley.edu/sites/default/files/tech-reports/367.pdf",
            "https://jmlr.org/papers/v23/20-322.html", "https://gpboost.readthedocs.io/en/stable/Main_parameters.html",
            "https://doi.org/10.2307/2347977", "https://doi.org/10.1111/ecog.02881"]}
    path = PROTOCOL
    if path.exists():
        before = json.loads(path.read_text(encoding="utf-8"))
        assert {k:v for k,v in before.items() if k != "fecha_utc"} == protocol
    else:
        write(path, {**protocol, "fecha_utc": datetime.now(timezone.utc).isoformat()})


def data_for_experiment():
    data, features = get_data(2023)
    assert data[YEAR].max() == 2023 and len(features) == 55
    # El preprocesador heredado calcula medianas de coordenadas aunque no sean
    # entradas del modelo. Se conservan para compatibilidad, fuera de las55 X.
    needed = list(dict.fromkeys(features+[YEAR, TARGET, N, "desertores", "retiro", "cod_mod", "anexo", "nlat_ie", "nlong_ie"]))
    data = data[needed].copy()
    assert data.d_niv_mod.eq("Secundaria").all()
    assert not set(features) & {TARGET, "desertores", "retiro", "retiro_solo", "cod_mod", "anexo", "nlat_ie", "nlong_ie"}
    return data, features


def service_keys(data):
    assert data.cod_mod.notna().all() and data.anexo.notna().all()
    return np.asarray(data.cod_mod.astype(str)+"|"+data.anexo.astype(str), dtype=str).reshape(-1, 1)


def point_metrics(data, prediction):
    y = data[TARGET].to_numpy(dtype=float)
    p = np.asarray(prediction, dtype=float)
    assert len(p) == len(y) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    error, z, pos = p-y, y == 0, y > 0
    return {"n": len(y), "R2": float(r2_score(y, p)) if np.var(y) else np.nan,
        "RMSE_pp": float(100*np.sqrt(mean_squared_error(y, p))), "MAE_pp": float(100*mean_absolute_error(y, p)),
        "sesgo_pp": float(100*error.mean()), "n_ceros": int(z.sum()), "n_positivos": int(pos.sum()),
        "ceros_pct": float(100*z.mean()), "RMSE_ceros_pp": float(100*np.sqrt(np.mean(error[z]**2))) if z.any() else np.nan,
        "MAE_ceros_pp": float(100*np.mean(np.abs(error[z]))) if z.any() else np.nan,
        "SD_pred_ceros_pp": float(100*np.std(p[z])) if z.any() else np.nan,
        "RMSE_positivos_pp": float(100*np.sqrt(np.mean(error[pos]**2))) if pos.any() else np.nan,
        "MAE_positivos_pp": float(100*np.mean(np.abs(error[pos]))) if pos.any() else np.nan,
        "RMSE_ponderado_N_pp": float(100*np.sqrt(np.average(error**2, weights=data[N])))}


def save_predictions(name, year, val, p, seen):
    frame = pd.DataFrame({"fila_csv": val.index, YEAR: year, TARGET: val[TARGET].to_numpy(),
        N: val[N].to_numpy(), "desertores": val.desertores.to_numpy(), "servicio_visto_antes": seen,
        "modelo": name, "prediccion": np.asarray(p)})
    path = OUT / "predicciones" / f"{name}_{year}.csv.gz"
    temporary = path.with_name(path.name+".tmp")
    frame.to_csv(temporary, sep=";", index=False, compression={"method": "gzip", "compresslevel": 1})
    temporary.replace(path)
    return frame


def fit_c55(year, data, features):
    train = data.loc[data[YEAR] < year]
    transform, x, _ = prepare_matrices(train, train.iloc[:1], features)
    params = {**PARAMS, "n_estimators": 425}
    model = LGBMRegressor(**params, objective="cross_entropy", metric="None")
    weights = np.sqrt(train[N].to_numpy(dtype=float))
    with threadpool_limits(limits=2):
        model.fit(x, train[TARGET], sample_weight=weights/weights.mean(), categorical_feature=transform["categoricas"])
    return {**transform, "modelo": model, "nombre": "C55_425", "enlace": "identidad_acotada", "intercepto": 0.,
        "ajuste": [2015, year-1], "filas_ajuste": len(train), "iteraciones_fijas": 425,
        "sin_eval_set": True, "sin_early_stopping": True}


def components():
    freeze()
    data, features = data_for_experiment()
    for year in YEARS:
        train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR].eq(year)]
        assert len(val) == {2021:72813, 2022:73131, 2023:74006}[year]
        seen = np.isin(service_keys(val).ravel(), service_keys(train).ravel())
        predictions = {}
        for name in ["C55_425", "BB_300"]:
            stem = OUT / "modelos" / f"{name}_{year}"
            if stem.with_suffix(".json").exists():
                print("Conservando " + stem.name, flush=True)
                bundle = joblib.load(stem.with_suffix(".joblib"))
            else:
                started = time.monotonic()
                print(f"Ajustando {name}:2015–{year-1}, evaluar{year}", flush=True)
                if name == "C55_425":
                    bundle = fit_c55(year, data, features)
                else:
                    prec_path = PRIOR / f"contraste_2019_2023/precision_solo_pasado_{year}.json"
                    precision = json.loads(prec_path.read_text(encoding="utf-8"))
                    assert precision["max_anio"] == year-1
                    bundle = fit_mean("BetaBinomial", year, data, features, precision)
                    bundle["fuente_precision_sha256"] = sha256(prec_path)
                atomic_model(stem.with_suffix(".joblib"), bundle)
                write(stem.with_suffix(".json"), {"estado": "ajuste_completo", "ajuste": bundle["ajuste"],
                    "filas_ajuste": len(train), "iteraciones": bundle["iteraciones_fijas"], "sin_eval_set": True,
                    "modelo_sha256": sha256(stem.with_suffix(".joblib")), "segundos": time.monotonic()-started,
                    "protocolo_sha256": sha256(PROTOCOL)})
            with threadpool_limits(limits=2):
                p = mean_predict(bundle, val)
                assert np.allclose(p, mean_predict(joblib.load(stem.with_suffix(".joblib")), val), atol=1e-12, rtol=0)
                altered = val.copy()
                altered[TARGET], altered["desertores"], altered["retiro"] = 0, -999, 999
                assert np.allclose(p, mean_predict(bundle, altered), atol=1e-12, rtol=0)
            predictions[name] = p
            save_predictions(name, year, val, p, seen)
            result = point_metrics(val, p)
            write(OUT / "predicciones" / f"{name}_{year}.json", {"estado": "ok", "metricas": result,
                "recarga_y_permutacion_correctas": True, "no_usa_Y_test_para_ajustar": True})
            print(f"{name} {year}: R2={result['R2']:.6f}, RMSE={result['RMSE_pp']:.6f}, ceros={result['RMSE_ceros_pp']:.6f}", flush=True)
        old = pd.read_csv(PRIOR / f"bases/media_val{year}_pred.csv.gz", sep=";")
        assert np.array_equal(old.fila_csv, val.index) and np.allclose(old[TARGET], val[TARGET], atol=1e-14, rtol=0)
        predictions["C55_300_control"] = old.prediccion.to_numpy()
        predictions["Mezcla_75C55_25BB"] = .75*predictions["C55_425"]+.25*predictions["BB_300"]
        predictions["Mezcla300_presupuesto_igual"] = .75*predictions["C55_300_control"]+.25*predictions["BB_300"]
        for name in ["C55_300_control", "Mezcla_75C55_25BB", "Mezcla300_presupuesto_igual"]:
            save_predictions(name, year, val, predictions[name], seen)
        del train, val, predictions, bundle
        gc.collect()


def numeric_matrix(data, transform):
    frame = feature_frame(data, transform["predictores"], transform["categoricas"], transform["imputacion"], transform["vocabulario"])
    for col in transform["categoricas"]:
        codes = frame[col].cat.codes.to_numpy(dtype=float)
        codes[codes < 0] = np.nan
        frame[col] = codes
    return frame.to_numpy(dtype=np.float64)


def gp_raw_predict(model, data, transform):
    result = model.predict(data=numeric_matrix(data, transform), group_data_pred=service_keys(data), pred_latent=False,
                           predict_var=False, predict_cov_mat=False)
    p = np.asarray(result["response_mean"], dtype=float)
    assert np.isfinite(p).all()
    if transform.get("likelihood") != "gaussian":
        assert ((p >= -1e-9) & (p <= 1+1e-9)).all()
    return p


def gp_predict(model, data, transform):
    p = gp_raw_predict(model, data, transform)
    return np.clip(p, 0, 1)


def gp_models():
    import gpboost as gpb
    freeze()
    assert (OUT / "verificacion_piloto_gpboost.json").exists()
    data, features = data_for_experiment()
    for year in YEARS:
        train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR].eq(year)]
        seen = np.isin(service_keys(val).ravel(), service_keys(train).ravel())
        transform, _, _ = prepare_matrices(train, train.iloc[:1], features)
        x = numeric_matrix(train, transform)
        for spec in GP_SPECS:
            transform["likelihood"] = spec["likelihood"]
            name = spec["nombre"]
            stem = OUT / "modelos" / f"{name}_{year}"
            complete = OUT / "predicciones" / f"{name}_{year}.json"
            if complete.exists():
                assert json.loads(complete.read_text(encoding="utf-8"))["estado"] == "ok"
                print("Conservando " + stem.name, flush=True)
                continue
            print(f"Ajustando {name}:2015–{year-1}, evaluar{year}, 300fijas", flush=True)
            started = time.monotonic()
            if stem.with_suffix(".gpboost.json").exists():
                model = gpb.Booster(model_file=str(stem.with_suffix(".gpboost.json")))
            else:
                weights = train[N].to_numpy(dtype=float)
                if spec["pesos"] == "raizN_normalizada":
                    weights = np.sqrt(weights)
                    weights /= weights.mean()
                gp_model = gpb.GPModel(group_data=service_keys(train), likelihood=spec["likelihood"],
                                      weights=weights, num_parallel_threads=2, seed=42)
                gp_model.set_optim_params(params=GP_OPTIM)
                dataset = gpb.Dataset(x, label=train[TARGET].to_numpy(), feature_name=features,
                                      categorical_feature=[features.index(c) for c in transform["categoricas"]], free_raw_data=False)
                with threadpool_limits(limits=2):
                    model = gpb.train(params=GP_PARAMS, train_set=dataset, gp_model=gp_model, num_boost_round=300, verbose_eval=False)
                temp = stem.with_name(stem.name+".gpboost.tmp")
                model.save_model(str(temp), save_raw_data=False)
                temp.replace(stem.with_suffix(".gpboost.json"))
                atomic_model(stem.with_suffix(".transform.joblib"), transform)
                write(stem.with_suffix(".ajuste.json"), {"estado": "ajuste_completo", "ajuste": [2015, year-1],
                    "filas_ajuste": len(train), "iteraciones": 300, "especificacion": spec,
                    "gpboost_version": version("gpboost"), "sin_eval_set": True,
                    "modelo_sha256": sha256(stem.with_suffix(".gpboost.json")),
                    "protocolo_sha256": sha256(PROTOCOL)})
            with threadpool_limits(limits=2):
                raw = gp_raw_predict(model, val, transform)
                p = np.clip(raw, 0, 1)
                loaded = gpb.Booster(model_file=str(stem.with_suffix(".gpboost.json")))
                alternate = gp_predict(loaded, val, transform)
                assert np.allclose(p, alternate, atol=1e-9, rtol=0)
                changed = val.copy()
                changed[TARGET], changed["desertores"], changed["retiro"] = 0, -999, 999
                assert np.allclose(p, gp_predict(loaded, changed, transform), atol=1e-9, rtol=0)
            save_predictions(name, year, val, p, seen)
            result = point_metrics(val, p)
            write(complete, {"estado": "ok", "metricas": result, "recarga_y_permutacion_correctas": True,
                "no_usa_Y_test_para_ajustar": True, "servicios_nuevos": int((~seen).sum()),
                "recortes_fuera_0_1": int(((raw < 0)|(raw > 1)).sum()),
                "segundos": time.monotonic()-started, "codigo_sha256": sha256(__file__)})
            print(f"{name} {year}: R2={result['R2']:.6f}, RMSE={result['RMSE_pp']:.6f}, ceros={result['RMSE_ceros_pp']:.6f}", flush=True)
            del model, loaded
            gc.collect()
        del x, train, val
        gc.collect()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fase", choices=["congelar", "componentes", "gpboost"], required=True)
    args = p.parse_args()
    {"congelar": freeze, "componentes": components, "gpboost": gp_models}[args.fase]()


if __name__ == "__main__":
    main()
