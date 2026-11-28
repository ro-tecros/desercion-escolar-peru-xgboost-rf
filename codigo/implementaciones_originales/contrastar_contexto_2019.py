"""Contraste retrospectivo 2019 del aporte de contexto y probabilidad de cero.

Cada ajustador lee únicamente 2015-2018. Las iteraciones se fijan con el
prototipo de desarrollo de 2018. Evaluar es una fase posterior sin .fit().
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from validar_ceros_contexto import OUT, load_data
from familias_solicitadas_tesis import ROOT, OLD, RESULTS, FOLDS, YEAR, TARGET, N, sha256
from mejorar_modelo_con_historial import feature_frame, imputation_rules

FINAL = OUT / "contraste_retrospectivo_2019"
CONTROL_PATH = OLD / "validacion_fraccional_matricula_v1/evaluacion_congelada_2019/LGBM_fraccional_matricula_peso0.5_ajuste_2015_2018.joblib"


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def preprocessing(data, features):
    categorical = ["d_niv_mod", "dsc_grado"]
    rules = imputation_rules(data, categorical)
    vocab = {c: sorted(data[c].fillna(rules[c]).astype(str).unique().tolist()) for c in categorical}
    bundle = {"predictores": features, "categoricas": categorical, "imputacion": rules, "vocabulario": vocab}
    return bundle, feature_frame(data, features, categorical, rules, vocab)


def adjust(kind):
    FINAL.mkdir(parents=True, exist_ok=True)
    if kind == "media":
        source = RESULTS / "contexto_y_rf_nativo/modelos/LGBM_CE_contexto55_val2018.joblib"
        model_path = FINAL / "modelo_contexto55_2015_2018.joblib"
    else:
        source = OUT / "modelos/DosEtapas_contexto55_val2018.joblib"
        model_path = FINAL / "clasificador_ceros55_2015_2018.joblib"
    prototype = joblib.load(source)
    features = prototype["predictores"]
    estimator = prototype["modelo"] if kind == "media" else prototype["clasificador"]
    iterations = int(prototype["iteraciones"] if kind == "media" else prototype["iteraciones_clasificador"])
    selection_path = FINAL / f"seleccion_{kind}_antes_2019.json"
    selection = {"tipo": kind, "prototipo_sha256": sha256(source), "iteraciones": iterations,
                 "predictores": features, "ajuste": [2015, 2018], "evaluacion": 2019,
                 "no_early_stopping_test": True, "2019_ya_explorado": True,
                 "fuente_sha256": sha256(ROOT / "df_combined_2015_2023.csv"),
                 "protocolo": "Iteraciones de desarrollo fijadas; no optimizar a partir del resultado de 2019."}
    if selection_path.exists():
        previous = json.loads(selection_path.read_text(encoding="utf-8"))
        assert {k:v for k,v in previous.items() if k != "fecha_utc"} == selection
    else:
        write(selection_path, dict(selection, fecha_utc=datetime.now(timezone.utc).isoformat()))
    if model_path.exists():
        bundle = joblib.load(model_path)
        assert bundle["seleccion_sha256"] == sha256(selection_path)
        print("Conservando ajuste final " + kind, flush=True)
        return
    data, _, _ = load_data(2018)
    assert len(data) == 275510 and data[YEAR].max() == 2018
    transform, x = preprocessing(data, features)
    params = estimator.get_params()
    params["n_estimators"] = iterations
    model = LGBMRegressor(**params) if kind == "media" else LGBMClassifier(**params)
    y = data[TARGET].to_numpy() if kind == "media" else data[TARGET].gt(0).to_numpy(dtype=int)
    kwargs = {"categorical_feature": transform["categoricas"]}
    if kind == "media":
        weights = np.sqrt(data[N].to_numpy(dtype=float))
        kwargs["sample_weight"] = weights/weights.mean()
    print(f"Ajustando {kind}: {len(data)} filas, {iterations} iteraciones fijas; solo 2015–2018.", flush=True)
    with threadpool_limits(limits=2):
        model.fit(x, y, **kwargs)
    bundle = {**transform, "modelo": model, "ajuste": [2015, 2018], "filas_ajuste": len(data),
              "tipo": kind, "seleccion_sha256": sha256(selection_path), "iteraciones": iterations,
              "usa_etiqueta2019_para_ajustar": False, "prototipo_sha256": sha256(source)}
    temporary = model_path.with_name(model_path.name+".tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(model_path)
    write(FINAL / f"ajuste_{kind}_completo.json", {"modelo": model_path.name, "sha256": sha256(model_path),
                 "filas_ajuste": len(data), "max_anio_ajuste": 2018, "iteraciones": iterations,
                 "sin_eval_set": True, "sin_early_stopping_test": True})
    print("Ajuste guardado antes de abrir el panel de 2019.", flush=True)


def predict_mean(bundle, data):
    x = feature_frame(data, bundle["predictores"], bundle["categoricas"], bundle["imputacion"], bundle["vocabulario"])
    return np.clip(bundle["modelo"].predict(x), 0, 1)


def predict_aux(data):
    mean_bundle = joblib.load(FINAL / "modelo_contexto55_2015_2018.joblib")
    class_bundle = joblib.load(FINAL / "clasificador_ceros55_2015_2018.joblib")
    mean = predict_mean(mean_bundle, data)
    x = feature_frame(data, class_bundle["predictores"], class_bundle["categoricas"], class_bundle["imputacion"], class_bundle["vocabulario"])
    positive = class_bundle["modelo"].predict_proba(x)[:, 1]
    positive = np.clip(positive, mean, np.minimum(data[N].to_numpy()*mean, 1))
    return mean, 1-positive


def evaluate():
    assert (FINAL / "ajuste_media_completo.json").exists() and (FINAL / "ajuste_ceros_completo.json").exists()
    data, _, _ = load_data(2019)
    test = data.loc[data[YEAR].eq(2019)].copy()
    assert len(test) == 71792
    with threadpool_limits(limits=2):
        mean, pzero = predict_aux(test)
        control = predict_mean(joblib.load(CONTROL_PATH), test)
        changed = test.copy()
        changed[TARGET] = np.random.default_rng(42).permutation(changed[TARGET])
        changed["desertores"] = -99
        changed["retiro"] = 9999
        alternative, alternative_pzero = predict_aux(changed)
    assert np.allclose(mean, alternative, atol=1e-12, rtol=0) and np.allclose(pzero, alternative_pzero, atol=1e-12, rtol=0)
    y, n = test[TARGET].to_numpy(), test[N].to_numpy()
    zero = y == 0
    def p0_binomial(p):
        return np.exp(n*np.log1p(-np.clip(p, 1e-12, 1-1e-12)))
    rows = []
    for name, prediction, probability_zero in [
        ("CE47_raizN", control, p0_binomial(control)),
        ("CE55_contexto", mean, p0_binomial(mean)),
        ("CE55_prob_cero_aprendida_coherente", mean, pzero)]:
        error = prediction-y
        rows.append({"modelo": name, "n": len(y), "R2": float(r2_score(y, prediction)),
                     "RMSE_pp": float(100*np.sqrt(mean_squared_error(y, prediction))),
                     "MAE_pp": float(100*mean_absolute_error(y, prediction)), "sesgo_pp": float(100*error.mean()),
                     "RMSE_ceros_pp": float(100*np.sqrt(np.mean(error[zero]**2))),
                     "RMSE_positivos_pp": float(100*np.sqrt(np.mean(error[~zero]**2))),
                     "Brier_cero": float(brier_score_loss(zero, probability_zero)),
                     "logloss_cero": float(log_loss(zero, np.clip(probability_zero, 1e-15, 1-1e-15), labels=[False, True]))})
    frame = pd.DataFrame({"fila_csv": test.index, YEAR: 2019, TARGET: y, N: n,
                          "prediccion_control": control, "prediccion": mean,
                          "prob_cero_control_binomial": p0_binomial(control),
                          "prob_cero_contexto_binomial": p0_binomial(mean), "prob_cero_aprendida": pzero})
    frame.to_csv(FINAL / "predicciones_recomendado_2019.csv.gz", sep=";", index=False, compression="gzip")
    pd.DataFrame(rows).to_csv(FINAL / "comparacion_2019.csv", sep=";", index=False, encoding="utf-8-sig")
    recipe = {"version": 1, "modelo_media": "modelo_contexto55_2015_2018.joblib",
              "modelo_ceros": "clasificador_ceros55_2015_2018.joblib", "ajuste": [2015, 2018],
              "funcion_prediccion": "contrastar_contexto_2019.predict_aux",
              "regla_coherencia": "media <= P(Y>0) <= min(N*media,1)",
              "media_sha256": sha256(FINAL / "modelo_contexto55_2015_2018.joblib"),
              "ceros_sha256": sha256(FINAL / "clasificador_ceros55_2015_2018.joblib"),
              "limite": "2019 ya explorado; retrospectivo, no disponibilidad histórica de publicaciones acreditada."}
    write(FINAL / "receta_contexto_y_ceros.json", recipe)
    write(FINAL / "verificacion_prediccion.json", {"filas": len(frame), "respuestas_permutadas_no_cambian_prediccion": True,
              "modelo_media_ajustado_sin_test": True, "clasificador_ajustado_sin_test": True,
              "predicciones_acotadas": bool(frame.prediccion.between(0,1).all() and frame.prob_cero_aprendida.between(0,1).all()),
              "predicciones_sha256": sha256(FINAL / "predicciones_recomendado_2019.csv.gz")})
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=["ajustar_media", "ajustar_ceros", "evaluar"], required=True)
    args = parser.parse_args()
    if args.fase == "evaluar":
        evaluate()
    else:
        adjust("media" if args.fase == "ajustar_media" else "ceros")


if __name__ == "__main__":
    main()
