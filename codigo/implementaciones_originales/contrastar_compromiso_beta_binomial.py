"""Reajuste2019de la alternativa que mejora ceros y MAE, sin cambiar ganador."""
from __future__ import annotations

import json
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from modelos_conteos_ceros import (OUT, BASE, ROOT, YEAR, TARGET, N, get_data,
    fit_mean, fit_precision, mean_predict, class_predict, coherence,
    probability_zero, logpmf, atomic_model, write, sha256)
from ejecutar_plan_ceros import past_predictions, predframe, save_prediction
from evaluar_plan_ceros import sensitivity, BINS, BIN_NAMES
from evaluar_aporte_ceros import metrics

FINAL = OUT / "compromiso_beta_binomial_2019"
CLASSIFIER = BASE / "contraste_retrospectivo_2019/clasificador_ceros55_2015_2018.joblib"


def predict_recipe(data):
    bundle = joblib.load(FINAL / "modelo_beta_binomial_2015_2018.joblib")
    p = mean_predict(bundle, data)
    raw_zero = class_predict(joblib.load(CLASSIFIER), data)
    return p, coherence(p, raw_zero, data[N].to_numpy()), probability_zero(p, data[N], bundle["precision"]["kappa"])


def main():
    amended = OUT / "ampliacion_exploratoria_compromiso_2019.json"
    assert amended.exists()
    selection_path = OUT / "seleccion_antes_contraste_2019_2023.json"
    selection_hash = sha256(selection_path)
    FINAL.mkdir(exist_ok=True)
    past = past_predictions("media", 2019)
    precision = fit_precision(past.desertores, past[N], past.prediccion)
    assert past[YEAR].max() == 2018
    write(FINAL / "precision_solo_predicciones_2016_2018.json", {**precision,
        "anios": sorted(past[YEAR].unique().astype(int).tolist()), "no_usa_Y2019": True})
    data, features = get_data(2019)
    path = FINAL / "modelo_beta_binomial_2015_2018.joblib"
    if not path.exists():
        print("Compromiso beta-binomial: ajuste2015–2018,300fijas, sin evaluar2019", flush=True)
        started = time.monotonic()
        bundle = fit_mean("BetaBinomial", 2019, data, features, precision)
        atomic_model(path, bundle)
        write(FINAL / "ajuste_completo_antes_evaluacion.json", {"modelo_sha256": sha256(path),
            "ajuste": bundle["ajuste"], "filas_ajuste": bundle["filas_ajuste"], "iteraciones_fijas": 300,
            "sin_eval_set": True, "sin_early_stopping": True, "segundos": time.monotonic()-started,
            "codigo_sha256": sha256(ROOT / "modelos_conteos_ceros.py"),
            "backend_trigamma_sha256": sha256(ROOT / "trigamma_conteos.py"),
            "seleccion_principal_sha256": selection_hash})
    test = data.loc[data[YEAR].eq(2019)]
    with threadpool_limits(limits=2):
        p, q_classifier, q_counts = predict_recipe(test)
        changed = test.copy()
        changed[TARGET] = np.random.default_rng(42).permutation(changed[TARGET])
        changed["desertores"], changed["retiro"] = -999, 99999
        pp, qq, qc = predict_recipe(changed)
    assert np.allclose(p, pp, atol=1e-12, rtol=0)
    assert np.allclose(q_classifier, qq, atol=1e-12, rtol=0)
    assert np.allclose(q_counts, qc, atol=1e-12, rtol=0)
    old = pd.read_csv(BASE / "contraste_retrospectivo_2019/predicciones_recomendado_2019.csv.gz", sep=";")
    assert np.array_equal(old.fila_csv, test.index)
    cases = {
        "C55_anterior": predframe(test, 2019, old.prediccion.to_numpy(), old.prob_cero_aprendida.to_numpy(), "C55_anterior"),
        "BetaBinomial_ley_conteo": predframe(test, 2019, p, q_counts, "BetaBinomial_ley_conteo"),
        "BetaBinomial_P0_anterior": predframe(test, 2019, p, q_classifier, "BetaBinomial_P0_anterior"),
    }
    rows, strata = [], []
    for name, frame in cases.items():
        row = {"modelo": name, **metrics(frame)}
        if name == "BetaBinomial_ley_conteo":
            row["NLL_conteo"] = float(-np.mean(logpmf(test.desertores, test[N], p, precision["kappa"])))
        rows.append(row)
        save_prediction(FINAL / f"predicciones_{name}.csv.gz", frame)
        for size, part in frame.groupby(pd.cut(frame[N], BINS, labels=BIN_NAMES), observed=True):
            strata.append({"modelo": name, "N_estrato": str(size), **metrics(part)})
    pd.DataFrame(rows).to_csv(FINAL / "comparacion_compromiso_2019.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(strata).to_csv(FINAL / "comparacion_por_matricula.csv", sep=";", index=False, encoding="utf-8-sig")
    pairs = [("C55_anterior", name) for name in cases if name != "C55_anterior"]
    write(FINAL / "metadatos_bootstrap.json", sensitivity(cases, pairs, output_name="sensibilidad_compromiso_2019.csv"))
    write(FINAL / "receta_alternativa_compromiso.json", {"modelo_media": str(path.relative_to(ROOT)),
        "modelo_media_sha256": sha256(path), "clasificador_P0_alternativo": str(CLASSIFIER.relative_to(ROOT)),
        "funcion_prediccion": "contrastar_compromiso_beta_binomial.predict_recipe",
        "salidas": ["media_beta_binomial", "P0_clasificador_anterior_coherente", "P0_ley_beta_binomial"],
        "ajuste": [2015, 2018], "test_retrospectivo": 2019, "uso": "Alternativa de compromiso, no ganador conjunto",
        "seleccion_principal_sigue_sin_cambios": True, "media_y_P0_clasificador_son_momentos_sin_ley_completa": True,
        "NLL_solo_corresponde_ley_beta_binomial": True})
    assert selection_hash == sha256(selection_path)
    write(FINAL / "verificacion_prediccion.json", {"filas": len(test), "ajuste_solo_2015_2018": True,
        "sin_early_stopping_test": True, "recarga_y_respuestas_modificadas_no_cambian_salidas": True,
        "no_cambia_ganador_conjunto": True, "comparacion_exploratoria_posterior_a_desarrollo": True})
    print(pd.DataFrame(rows)[["modelo", "R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp", "RMSE_positivos_pp", "Brier_cero"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
