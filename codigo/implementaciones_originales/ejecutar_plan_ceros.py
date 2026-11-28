"""Experimento registrado de conteos, calibración, EB y adaptación temporal."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from modelos_conteos_ceros import (OUT, BASE, ROOT, YEAR, TARGET, N, PARAMS, MEANS,
    CALIBRATORS, write, atomic_model, sha256, get_data, fit_mean, fit_classifier,
    mean_predict, class_predict, fit_precision, probability_zero, coherence,
    logpmf, fit_calibrator, calibrate)
from evaluar_aporte_ceros import metrics


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "modelos").mkdir(exist_ok=True)
    (OUT / "bases").mkdir(exist_ok=True)
    protocol = {"version": 1, "plan_sha256": sha256(ROOT / "PLAN_CONTINUACION_CEROS_20261126.txt"),
        "parametros": PARAMS, "cortes_desarrollo": [2017, 2018], "bases_rolling": [2016, 2017, 2018],
        "candidatos_media": MEANS, "calibradores": CALIBRATORS,
        "precision": "MLE beta-binomial con predicciones rolling de años estrictamente anteriores al evaluado; media fija para la ablación de distribución",
        "calibracion": "OOF temporal 2016..t-1; sin reequilibrio de clases. Calibrar P0 raw y luego coherencia con media y N.",
        "EB": "Kappa MLE con D,N y prior de grado histórico en filas de entrenamiento. Añadir dos columnas a las 55, conservar suavizados20/50.",
        "ventana_reciente": 2, "semivida_peso_temporal_anios": 2,
        "iteraciones": "300 fijadas antes de resultados nuevos; ningún eval_set ni early stopping en nuevos ajustes",
        "regla_media": "RMSE menor, MAE no mayor, RMSE ceros no mayor en AMBOS años frente a C55 anterior. Informar compromisos y comparación con C55_fijo300.",
        "regla_prob_cero": "Brier y logloss menores en ambos años frente a mismo clasificador fijo300 sin calibrar; comprobar N<=10 y soporte. No atribuir R2 a calibración.",
        "retrospectivo": "2019–2023 ya explorados. Congelar receta con 2017–2018 y contrastarlos sin reajustar candidatos a sus resultados.",
        "sin_2024_etiqueta_incompleta": True, "misma_poblacion_sin_borrar_extremos": True,
        "referencias": ["https://doi.org/10.2307/2347977", "https://arxiv.org/abs/0803.3697",
                        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.betabinom.html",
                        "https://scikit-learn.org/stable/modules/calibration.html",
                        "https://doi.org/10.1111/ecog.02881"]}
    path = OUT / "protocolo_antes_resultados.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        assert {k:v for k,v in previous.items() if k != "fecha_utc"} == protocol
    else:
        write(path, {**protocol, "fecha_utc": datetime.now(timezone.utc).isoformat()})


def predframe(data, year, mean, q0, name):
    return pd.DataFrame({"fila_csv": data.index, YEAR: year, TARGET: data[TARGET].to_numpy(),
                         N: data[N].to_numpy(), "desertores": data.desertores.to_numpy(),
                         "prediccion": mean, "prob_cero": q0, "modelo": name})


def save_prediction(path, frame):
    frame.to_csv(path, sep=";", index=False, compression={"method": "gzip", "compresslevel": 1})


def bases(kind):
    freeze()
    data, features = get_data()
    for year in [2016, 2017, 2018]:
        stem = OUT / "bases" / f"{kind}_val{year}"
        record = stem.with_suffix(".json")
        if record.exists():
            assert json.loads(record.read_text(encoding="utf-8"))["estado"] == "ok"
            print("Conservando " + stem.name, flush=True)
            continue
        print(f"Base {kind}, entrenar <{year}, predecir {year}: 300 iteraciones fijas", flush=True)
        start = time.monotonic()
        bundle = fit_mean("C55_fijo300", year, data, features) if kind == "media" else fit_classifier(year, data, features)
        val = data.loc[data[YEAR].eq(year)]
        model_path = stem.with_suffix(".joblib")
        atomic_model(model_path, bundle)
        with threadpool_limits(limits=2):
            if kind == "media":
                p = mean_predict(bundle, val)
                p_reload = mean_predict(joblib.load(model_path), val)
                frame = predframe(val, year, p, probability_zero(p, val[N]), "C55_fijo300")
            else:
                p = class_predict(bundle, val)
                p_reload = class_predict(joblib.load(model_path), val)
                frame = val[[YEAR, TARGET, N, "desertores"]].copy()
                frame.insert(0, "fila_csv", val.index)
                frame["prob_cero_raw"] = p
        assert np.allclose(p, p_reload, atol=1e-12, rtol=0)
        save_prediction(stem.with_name(stem.name+"_pred.csv.gz"), frame)
        info = {"estado": "ok", "year": year, "tipo": kind, "ajuste_max": year-1,
                "filas_ajuste": bundle["filas_ajuste"], "codigo_sha256": sha256(ROOT / "modelos_conteos_ceros.py"),
                "sin_eval_set": True, "iteraciones_fijas": 300, "recarga_correcta": True,
                "segundos": time.monotonic()-start}
        if kind == "media":
            info["metricas"] = metrics(frame)
            print(f"{year}: R2={info['metricas']['R2']:.6f}, RMSE={info['metricas']['RMSE_pp']:.6f}", flush=True)
        write(record, info)


def past_predictions(kind, year):
    pieces = [pd.read_csv(OUT / f"bases/{kind}_val{t}_pred.csv.gz", sep=";") for t in range(2016, year)]
    past = pd.concat(pieces, ignore_index=True)
    assert past[YEAR].max() < year and past.fila_csv.is_unique
    return past


def candidates(family):
    freeze()
    data, features = get_data()
    names = ["Binomial_N", "BetaBinomial"] if family == "conteos" else ["Contexto_EB_estimado", "Contexto_ventana2", "Contexto_peso_temporal"]
    for year in [2017, 2018]:
        past = past_predictions("media", year)
        precision = fit_precision(past.desertores, past[N], past.prediccion)
        write(OUT / f"precision_solo_pasado_para_{year}.json", {**precision, "anios": sorted(past[YEAR].unique().astype(int).tolist()), "evaluacion": year})
        for name in names:
            stem = OUT / "modelos" / f"{name}_val{year}"
            if stem.with_suffix(".json").exists():
                print("Conservando " + stem.name, flush=True)
                continue
            start = time.monotonic()
            print(f"Ajustando {name}, validar {year}, kappa previa {precision['kappa']:.4f}", flush=True)
            if name == "Contexto_ventana2" and year == 2017:
                bundle = joblib.load(OUT / "bases/media_val2017.joblib")
                bundle = {**bundle, "nombre": name, "reutiliza_base_identica": True}
            else:
                bundle = fit_mean(name, year, data, features, precision)
            val = data.loc[data[YEAR].eq(year)]
            model_path = stem.with_suffix(".joblib")
            atomic_model(model_path, bundle)
            with threadpool_limits(limits=2):
                p = mean_predict(bundle, val)
                assert np.allclose(p, mean_predict(joblib.load(model_path), val), atol=1e-12, rtol=0)
                altered = val.copy()
                altered[TARGET] = np.random.default_rng(year).permutation(altered[TARGET])
                altered["desertores"] = -999
                altered["retiro"] = 99999
                assert np.allclose(p, mean_predict(bundle, altered), atol=1e-12, rtol=0)
            # Dos leyes de conteo para cada media: permiten separar pérdida y distribución.
            frame = predframe(val, year, p, probability_zero(p, val[N], precision["kappa"]), name)
            frame["prob_cero_binomial"] = probability_zero(p, val[N])
            frame["kappa"] = precision["kappa"]
            frame["NLL_conteo_binomial"] = -logpmf(val.desertores, val[N], p)
            frame["NLL_conteo_beta_binomial"] = -logpmf(val.desertores, val[N], p, precision["kappa"])
            save_prediction(stem.with_name(stem.name+"_pred.csv.gz"), frame)
            result = metrics(frame)
            write(stem.with_suffix(".json"), {"estado": "ok", "nombre": name, "year": year,
                  "metricas": result, "precision_solo_pasado": precision, "ajuste": bundle["ajuste"],
                  "filas_ajuste": bundle["filas_ajuste"], "sin_eval_set": True, "iteraciones_fijas": 300,
                  "recarga_correcta": True, "invariante_a_respuesta_validacion": True,
                  "codigo_sha256": sha256(ROOT / "modelos_conteos_ceros.py"), "segundos": time.monotonic()-start})
            print(f"{name} {year}: R2 {result['R2']:.6f}; RMSE {result['RMSE_pp']:.6f}; MAE {result['MAE_pp']:.6f}; ceros {result['RMSE_ceros_pp']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", required=True, choices=["congelar", "bases", "candidatos"])
    parser.add_argument("--tipo", choices=["media", "clasificador"])
    parser.add_argument("--familia", choices=["conteos", "contexto"])
    args = parser.parse_args()
    if args.fase == "congelar":
        freeze()
    elif args.fase == "bases":
        assert args.tipo
        bases(args.tipo)
    else:
        assert args.familia
        candidates(args.familia)


if __name__ == "__main__":
    main()
