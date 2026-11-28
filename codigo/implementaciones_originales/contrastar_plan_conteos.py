"""Extensión temporal de recetas congeladas, sin seleccionar con 2019–2023."""
from __future__ import annotations

import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from modelos_conteos_ceros import (OUT, BASE, ROOT, YEAR, TARGET, N, CALIBRATORS,
    get_data, write, sha256, atomic_model, fit_mean, fit_classifier,
    mean_predict, class_predict, fit_precision, probability_zero, logpmf,
    coherence, fit_calibrator, calibrate)
from ejecutar_plan_ceros import predframe, save_prediction, past_predictions
from evaluar_plan_ceros import sensitivity, BINS, BIN_NAMES
from evaluar_aporte_ceros import metrics

FINAL = OUT / "contraste_2019_2023"


def selection():
    decision = json.loads((OUT / "seleccion_antes_contraste_2019_2023.json").read_text(encoding="utf-8"))
    assert decision["solo_desarrollo_2017_2018"] and decision["no_seleccion_con_2019_2023"]
    FINAL.mkdir(exist_ok=True)
    protocol = FINAL / "protocolo_extension.json"
    if not protocol.exists():
        write(protocol, {"seleccion_desarrollo_sha256": sha256(OUT / "seleccion_antes_contraste_2019_2023.json"),
            "anios": [2019, 2020, 2021, 2022, 2023],
            "control_comparable_extension": "Media y clasificador C55 con300 iteraciones fijas, definidos antes de nuevos resultados",
            "referencia_adicional2019": "Modelos previos425/456 sin volver a ajustarlos",
            "adaptacion": "Cada año entrena únicamente con años anteriores; precisión y calibración con predicciones rolling anteriores",
            "ninguna_reseleccion": True, "calibradores_no_elegibles_solo_contraste_exploratorio": True,
            "cambio_definicion": "2020–2022 contienen salvedad de promoción guiada; describir separados de2019 y2023",
            "limite": "Todos estos años fueron explorados antes; no certifica validación prospectiva ni vintages históricos"})
    return decision


def prepare():
    data, features = get_data(2023)
    assert data[YEAR].max() == 2023 and len(features) == 55
    write(OUT / "verificacion_entradas_extension.json", {"filas": len(data), "anios": sorted(data[YEAR].unique().astype(int).tolist()),
          "variables": len(features), "incluye_etiquetas_2024": False,
          "historia_solo_anios_previos": True, "contexto_mismo_servicio_y_anio_sin_D": True,
          "datos_futuros_no_se_usan_para_imputar_ni_vocabulario": True})
    print("Entradas de extensión listas; no se ajustó ni seleccionó con respuestas futuras.", flush=True)


def bases(kind, start_year, last_year, prefit=False):
    if prefit:
        assert start_year == last_year == 2019
        FINAL.mkdir(exist_ok=True)
        write(FINAL / "preajuste_control2019_sin_evaluar.json", {"ajuste": [2015, 2018],
            "tipo": kind, "receta": "Control fijo300 ya registrado; se guarda sin calcular métricas2019",
            "seleccion_de_candidatos_sigue_solo_2017_2018": True})
    else:
        selection()
    data, features = get_data(2019 if last_year == 2019 else 2023)
    for year in range(start_year, last_year+1):
        stem = OUT / "bases" / f"{kind}_val{year}"
        if stem.with_suffix(".json").exists():
            print("Conservando " + stem.name, flush=True)
            continue
        start = time.monotonic()
        print(f"Extensión {kind}: ajuste 2015–{year-1}, evaluación {year}, 300 fijas", flush=True)
        bundle = fit_mean("C55_fijo300", year, data, features) if kind == "media" else fit_classifier(year, data, features)
        atomic_model(stem.with_suffix(".joblib"), bundle)
        val = data.loc[data[YEAR].eq(year)]
        with threadpool_limits(limits=2):
            if kind == "media":
                p = mean_predict(bundle, val)
                frame = predframe(val, year, p, probability_zero(p, val[N]), "C55_fijo300")
                assert np.allclose(p, mean_predict(joblib.load(stem.with_suffix(".joblib")), val), atol=1e-12, rtol=0)
            else:
                p = class_predict(bundle, val)
                frame = val[[YEAR, TARGET, N, "desertores"]].copy()
                frame.insert(0, "fila_csv", val.index)
                frame["prob_cero_raw"] = p
                assert np.allclose(p, class_predict(joblib.load(stem.with_suffix(".joblib")), val), atol=1e-12, rtol=0)
        save_prediction(stem.with_name(stem.name+"_pred.csv.gz"), frame)
        write(stem.with_suffix(".json"), {"estado": "ok", "year": year, "ajuste_max": year-1,
            "filas_ajuste": bundle["filas_ajuste"], "tipo": kind, "sin_eval_set": True, "iteraciones_fijas": 300,
            "recarga_correcta": True, "segundos": time.monotonic()-start,
            "seleccion_previa_sha256": sha256(OUT / "seleccion_antes_contraste_2019_2023.json") if (OUT / "seleccion_antes_contraste_2019_2023.json").exists() else None,
            "preajuste_control_sin_evaluacion": prefit})


def evaluate(start_year, last_year):
    chosen = selection()
    data, features = get_data(2023)
    annual, strata, curves = [], [], []
    for year in range(start_year, last_year+1):
        val = data.loc[data[YEAR].eq(year)]
        mean_frame = pd.read_csv(OUT / f"bases/media_val{year}_pred.csv.gz", sep=";")
        raw_class = pd.read_csv(OUT / f"bases/clasificador_val{year}_pred.csv.gz", sep=";")
        assert np.array_equal(mean_frame.fila_csv, val.index) and np.array_equal(raw_class.fila_csv, val.index)
        past_mu, past_q = past_predictions("media", year), past_predictions("clasificador", year)
        precision = fit_precision(past_mu.desertores, past_mu[N], past_mu.prediccion)
        write(FINAL / f"precision_solo_pasado_{year}.json", {**precision, "max_anio": int(past_mu[YEAR].max())})
        mean = mean_frame.prediccion.to_numpy()
        cases = {}
        for law, k in [("binomial", None), ("beta_binomial", precision["kappa"])]:
            name = "C55_fijo300_"+law
            frame = predframe(val, year, mean, probability_zero(mean, val[N], k), name)
            frame["NLL_conteo"] = -logpmf(val.desertores, val[N], mean, k)
            cases[name] = frame
        for kind in CALIBRATORS:
            bundle = fit_calibrator(kind, past_q)
            q = coherence(mean, calibrate(bundle, raw_class.prob_cero_raw.to_numpy(), val[N].to_numpy()), val[N].to_numpy())
            name = "C55_fijo300_P0_"+kind
            cases[name] = predframe(val, year, mean, q, name)
            atomic_model(FINAL / f"calibrador_{kind}_{year}.joblib", bundle)
        # Candidato de tasa solo si pasó la regla registrada en desarrollo.
        name = chosen["media"]
        if name != "C55_anterior" and name != "C55_fijo300":
            path = FINAL / f"modelo_media_{name}_{year}.joblib"
            if path.exists():
                bundle = joblib.load(path)
            else:
                bundle = fit_mean(name, year, data, features, precision)
                atomic_model(path, bundle)
            with threadpool_limits(limits=2):
                p = mean_predict(bundle, val)
            cases["Media_elegible_"+name] = predframe(val, year, p, probability_zero(p, val[N], precision["kappa"]), "Media_elegible_"+name)
        # En 2019 se conserva también el contraste contra los modelos anteriores
        # de 425/456 iteraciones, ajustados y verificados en la entrega previa.
        if year == 2019:
            previous = pd.read_csv(BASE / "contraste_retrospectivo_2019/predicciones_recomendado_2019.csv.gz", sep=";")
            assert np.array_equal(previous.fila_csv, val.index)
            old_mean = previous.prediccion.to_numpy()
            cases["C55_anterior425_P0_anterior456"] = predframe(val, year, old_mean, previous.prob_cero_aprendida.to_numpy(), "C55_anterior425_P0_anterior456")
            for kind in CALIBRATORS:
                bundle = fit_calibrator(kind, past_q)
                q = coherence(old_mean, calibrate(bundle, raw_class.prob_cero_raw.to_numpy(), val[N].to_numpy()), val[N].to_numpy())
                label = "C55_anterior425_P0_"+kind
                cases[label] = predframe(val, year, old_mean, q, label)
            cases["C55_anterior425_beta_binomial"] = predframe(val, year, old_mean, probability_zero(old_mean, val[N], precision["kappa"]), "C55_anterior425_beta_binomial")
            cases["C55_anterior425_beta_binomial"]["NLL_conteo"] = -logpmf(val.desertores, val[N], old_mean, precision["kappa"])
        for name, frame in cases.items():
            result = metrics(frame)
            annual.append({"modelo": name, YEAR: year, **result,
                "NLL_conteo": float(frame.NLL_conteo.mean()) if "NLL_conteo" in frame else np.nan})
            for size, part in frame.groupby(pd.cut(frame[N], BINS, labels=BIN_NAMES), observed=True):
                strata.append({"modelo": name, YEAR: year, "N_estrato": str(size), **metrics(part)})
            for interval, part in frame.groupby(pd.qcut(frame.prob_cero, 10, duplicates="drop"), observed=True):
                curves.append({"modelo": name, YEAR: year, "intervalo": str(interval), "n": len(part),
                    "prob_cero_predicha": float(part.prob_cero.mean()), "ceros_observados": float(part[TARGET].eq(0).mean())})
            save_prediction(FINAL / f"predicciones_{name}_{year}.csv.gz", frame)
        print(f"Año {year}, {len(val)} filas: media C55_300 R2={annual[-len(cases)]['R2']:.6f}; kappa previa={precision['kappa']:.3f}", flush=True)
        # Guardar cada año como checkpoint completo; no perder un contraste por
        # un fallo posterior ni repetir entrenamiento por documentación.
        pd.DataFrame(annual).to_csv(FINAL / f"comparacion_{start_year}_{last_year}.csv", sep=";", index=False, encoding="utf-8-sig")
        pd.DataFrame(strata).to_csv(FINAL / f"matricula_{start_year}_{last_year}.csv", sep=";", index=False, encoding="utf-8-sig")
        pd.DataFrame(curves).to_csv(FINAL / f"calibracion_{start_year}_{last_year}.csv", sep=";", index=False, encoding="utf-8-sig")
        if year == 2019:
            pairs = [("C55_anterior425_P0_anterior456", "C55_anterior425_P0_"+kind) for kind in CALIBRATORS]
            pairs.append(("C55_anterior425_P0_anterior456", "C55_anterior425_beta_binomial"))
            write(FINAL / "bootstrap_2019_metadatos.json", sensitivity(cases, pairs, output_name="sensibilidad_2019.csv"))
    write(FINAL / f"ejecucion_{start_year}_{last_year}_completa.json", {"anios": list(range(start_year, last_year+1)),
        "seleccion_sha256": sha256(OUT / "seleccion_antes_contraste_2019_2023.json"),
        "sin_reseleccion_con_estos_resultados": True, "validacion_retrospectiva_ya_explorada": True,
        "control_extension": "C55_fijo300; en2019 se conserva además referencia previa425/456",
        "calibracion_y_precision_solo_respuestas_anteriores_al_anio": True})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fase", choices=["preparar", "bases", "preajustar2019", "evaluar"], required=True)
    p.add_argument("--tipo", choices=["media", "clasificador"])
    p.add_argument("--desde", type=int, default=2019)
    p.add_argument("--hasta", type=int, default=2023)
    args = p.parse_args()
    assert 2019 <= args.desde <= args.hasta <= 2023
    if args.fase == "preparar":
        prepare()
    elif args.fase in ["bases", "preajustar2019"]:
        assert args.tipo
        bases(args.tipo, 2019 if args.fase == "preajustar2019" else args.desde,
              2019 if args.fase == "preajustar2019" else args.hasta, prefit=args.fase == "preajustar2019")
    else:
        evaluate(args.desde, args.hasta)


if __name__ == "__main__":
    main()
