"""Prueba acotada de la masa en cero y del contexto actual del servicio.

E[Y|X] = P(Y>0|X) E[Y|Y>0,X]. Esta identidad no presupone ceros
estructurales. Se ajusta el clasificador con todas las filas y la media
positiva con las filas positivas DE ENTRENAMIENTO. Al predecir se aplican
ambos modelos a TODAS las filas; nunca se enruta con la respuesta observada.

Adaptación predictiva de la descomposición de modelos de dos partes, no una
implementación de la distribución beta inflada de Ospina/Ferrari (2012).
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from threadpoolctl import threadpool_limits

from familias_solicitadas_tesis import ROOT, RESULTS, OLD, FOLDS, load_development, sha256, measures, YEAR, N, TARGET
from contexto_actual_servicio import prepare, FEATURES
from mejorar_modelo_con_historial import imputation_rules, feature_frame

OUT = ROOT / "resultados_modelamiento_s2/ceros_y_contexto_20261126"
SPECS = [
    {"nombre": "DosEtapas_historia47", "arquitectura": "dos_etapas", "contexto": False},
    {"nombre": "DosEtapas_contexto55", "arquitectura": "dos_etapas", "contexto": True},
    {"nombre": "Directo_contexto55_sin_pesos", "arquitectura": "directo", "contexto": True},
]
PARAMS = {"num_leaves": 15, "n_estimators": 600, "learning_rate": .04,
          "min_child_samples": 100, "reg_lambda": 20, "colsample_bytree": .8,
          "random_state": 42, "n_jobs": 4, "verbosity": -1}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_data(last_year=2018):
    if last_year == 2018:
        data, features, config = load_development()
    else:
        saved = joblib.load(OLD / f"historial_hasta_{last_year}.joblib")
        data = saved["datos"]
        data["repetidores_fraccion_actual"] = data.repetidor/data[N]
        data["repetidores_inconsistentes"] = data.repetidor.gt(data[N]).astype(int)
        features = ["d_niv_mod", "dsc_grado", YEAR, N, "repetidores_fraccion_actual", "repetidores_inconsistentes"]+saved["variables_historia"]
        config = {"sha256_entrada": saved["verificacion"]["sha256_datos"]}
    context = prepare(last_year)
    for col in FEATURES:
        data[col] = context["datos"].loc[data.index, col]
    return data, features, config


def prepare_matrices(train, val, features):
    categorical = ["d_niv_mod", "dsc_grado"]
    rules = imputation_rules(train, categorical)
    vocab = {c: sorted(train[c].fillna(rules[c]).astype(str).unique().tolist()) for c in categorical}
    transform = {"predictores": features, "categoricas": categorical, "imputacion": rules, "vocabulario": vocab}
    xt = feature_frame(train, features, categorical, rules, vocab)
    xv = feature_frame(val, features, categorical, rules, vocab)
    return transform, xt, xv


def predict(bundle, data):
    x = feature_frame(data, bundle["predictores"], bundle["categoricas"], bundle["imputacion"], bundle["vocabulario"])
    mean_positive = np.clip(bundle["regresor"].predict(x), 0, 1)
    if bundle["clasificador"] is None:
        mean = mean_positive
        # Referencia distribucional, no una identidad: supone independencia
        # condicional y una probabilidad común dentro del grupo de N alumnos.
        probability_zero = np.exp(data[N].to_numpy()*np.log1p(-np.clip(mean, 1e-12, 1-1e-12)))
    else:
        probability_positive = bundle["clasificador"].predict_proba(x)[:, 1]
        probability_zero = 1-probability_positive
        mean = probability_positive*mean_positive
    return mean, probability_zero, mean_positive


def fit_pair(spec, year, data, base_features):
    train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR].eq(year)]
    features = base_features+(FEATURES if spec["contexto"] else [])
    assert len(features) in [47, 55] and len(features) == len(set(features))
    assert not set(features) & {TARGET, "desertores", "retiro", "hubo_desercion", "cod_mod", "anexo"}
    transform, xt, xv = prepare_matrices(train, val, features)
    yt, yv = train[TARGET].to_numpy(), val[TARGET].to_numpy()
    classifier = None
    if spec["arquitectura"] == "dos_etapas":
        classifier = LGBMClassifier(**PARAMS, objective="binary", metric="binary_logloss")
        classifier.fit(xt, (yt > 0).astype(int), eval_set=[(xv, (yv > 0).astype(int))],
                       eval_metric="binary_logloss", categorical_feature=transform["categoricas"],
                       callbacks=[early_stopping(50, first_metric_only=True, verbose=False)])
        training_positive, validation_positive = yt > 0, yv > 0
    else:
        training_positive, validation_positive = np.ones(len(yt), dtype=bool), np.ones(len(yv), dtype=bool)
    regressor = LGBMRegressor(**PARAMS, objective="cross_entropy", metric="rmse")
    regressor.fit(xt.loc[training_positive], yt[training_positive],
                  sample_weight=np.ones(int(training_positive.sum())),
                  eval_set=[(xv.loc[validation_positive], yv[validation_positive])], eval_metric="rmse",
                  categorical_feature=transform["categoricas"],
                  callbacks=[early_stopping(50, first_metric_only=True, verbose=False)])
    bundle = {**transform, "clasificador": classifier, "regresor": regressor,
              "especificacion": spec, "ajuste": [2015, year-1], "validacion": year,
              "filas_clasificador": len(train) if classifier is not None else 0,
              "filas_regresor": int(training_positive.sum()),
              "iteraciones_clasificador": int(classifier.best_iteration_) if classifier is not None else None,
              "iteraciones_regresor": int(regressor.best_iteration_),
              "ponderacion_clasificador": "Ninguna; sin balanceo de clases",
              "ponderacion_regresor": "Ninguna; comparación adicional con controles sin pesos",
              "enrutamiento_validacion_usa_respuesta": False}
    mean, p_zero, positive_mean = predict(bundle, val)
    frame = pd.DataFrame({"fila_csv": val.index, YEAR: year, "modelo": spec["nombre"],
                          TARGET: yv, N: val[N].to_numpy(), "prediccion": mean,
                          "prob_cero": p_zero, "media_condicional_positiva": positive_mean})
    return bundle, frame


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "modelos").mkdir(exist_ok=True)
    data, base_features, config = load_data()
    protocol = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "candidatos": SPECS,
                "parametros": PARAMS, "cortes": FOLDS, "fuente_sha256": config["sha256_entrada"],
                "contexto_sha256": sha256(RESULTS / "contexto_actual_servicio_hasta_2018.joblib"),
                "codigo_modelo_sha256": sha256(__file__),
                "respuesta": "Tasa original D/N en 0–1; todas las filas de validación",
                "identidad": "E[Y|X] = P(Y>0|X) E[Y|Y>0,X]",
                "no_afirma_ceros_estructurales": True, "seleccion_no_usa_2019": True,
                "clasificador_sin_balanceo_clases": True,
                "controles": ["CE47 con raíz(N)", "CE47 sin pesos", "CE48 con raíz(N)", "CE55 con raíz(N)", "CE55 sin pesos", "mezcla RF estable"],
                "referencias": ["https://doi.org/10.1016/j.csda.2011.10.005",
                                 "https://doi.org/10.1002/(SICI)1099-1255(199611)11:6%3C619::AID-JAE418%3E3.0.CO;2-1",
                                 "https://doi.org/10.1111/ecog.02881"],
                "adaptacion": "Clasificador binario y media fraccional positiva con árboles. No es una beta inflada paramétrica: Y tiene soporte discreto dependiente de N.",
                "limite": "Retrospectivo; publicación histórica de entradas no acreditada; 2019–2023 ya explorados."}
    protocol_path = OUT / "protocolo_antes_ajustes.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        assert {k:v for k,v in old.items() if k != "fecha_utc"} == {k:v for k,v in protocol.items() if k != "fecha_utc"}
    else:
        write(protocol_path, protocol)
    for spec in SPECS:
        for year in FOLDS:
            stem = OUT / "modelos" / f"{spec['nombre']}_val{year}"
            record_path = stem.parent / (stem.name+".json")
            if record_path.exists() and json.loads(record_path.read_text(encoding="utf-8")).get("estado") == "ok":
                print("Conservando " + stem.name, flush=True)
                continue
            print("Ajustando " + stem.name, flush=True)
            start = time.monotonic()
            with threadpool_limits(limits=2):
                bundle, frame = fit_pair(spec, year, data, base_features)
                bundle["protocolo_sha256"] = sha256(protocol_path)
                bundle_path = stem.parent / (stem.name+".joblib")
                temporary = bundle_path.with_name(bundle_path.name+".tmp")
                joblib.dump(bundle, temporary, compress=3)
                temporary.replace(bundle_path)
                val = data.loc[data[YEAR].eq(year)]
                mean, p0, _ = predict(joblib.load(bundle_path), val)
                assert np.allclose(mean, frame.prediccion, atol=1e-12, rtol=0)
                assert np.allclose(p0, frame.prob_cero, atol=1e-12, rtol=0)
                alternate = val.copy()
                alternate[TARGET] = np.random.default_rng(year).permutation(alternate[TARGET])
                alternate["desertores"] = -999
                alternate["retiro"] = 999999
                alternate_mean, alternate_p0, _ = predict(bundle, alternate)
                assert np.allclose(mean, alternate_mean, atol=1e-12, rtol=0)
                assert np.allclose(p0, alternate_p0, atol=1e-12, rtol=0)
            frame.to_csv(stem.parent / (stem.name+"_pred.csv.gz"), sep=";", index=False, compression="gzip")
            metric = {"modelo": spec["nombre"], "validacion": year, **measures(frame, mean)}
            write(record_path, {"estado": "ok", "especificacion": spec, "metricas": metric,
                    "protocolo_sha256": sha256(protocol_path), "segundos": time.monotonic()-start,
                    "recarga_correcta": True, "permutar_respuesta_validacion_no_cambia_prediccion": True,
                    "filas_clasificador": bundle["filas_clasificador"], "filas_regresor": bundle["filas_regresor"]})
            print(f"  R2 {metric['R2']:.6f}; RMSE {metric['RMSE_pp']:.6f}; MAE {metric['MAE_pp']:.6f}", flush=True)
    print("Comparación de ceros terminada; no se ha abierto una nueva evaluación de 2019.", flush=True)


if __name__ == "__main__":
    main()
