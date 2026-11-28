"""Calibración solo con pasado, comparación y selección de recetas del plan."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from modelos_conteos_ceros import (OUT, BASE, ROOT, YEAR, TARGET, N, MEANS, CALIBRATORS,
    fit_calibrator, calibrate, coherence, probability_zero, fit_precision, logpmf,
    atomic_model, write, sha256)
from ejecutar_plan_ceros import past_predictions, save_prediction, freeze
from evaluar_aporte_ceros import metrics

BINS = [0, 5, 10, 20, 50, 100, np.inf]
BIN_NAMES = ["1–5", "6–10", "11–20", "21–50", "51–100", ">100"]


def old_frame(year, probability=True):
    case = "CE55_prob_cero_aprendida_coherente" if probability else "CE55_contexto"
    frame = pd.read_csv(BASE / f"predicciones_oof_{case}.csv.gz", sep=";")
    return frame.loc[frame[YEAR].eq(year)].copy()


def calibrations():
    freeze()
    rule = OUT / "regla_adopcion_auxiliar_antes_comparacion.json"
    if not rule.exists():
        write(rule, {"fecha_utc": datetime.now(timezone.utc).isoformat(),
            "condicion_adicional_para_sustituir_salida_previa": "Brier y logloss menores en AMBOS años frente a P0 anterior; además no empeorar Brier/logloss en N<=10 en cada año. Regla conservadora adicional a comparar con el mismo clasificador sin calibrar.",
            "media_intacta": True})
    for year in [2017, 2018]:
        past = past_predictions("clasificador", year)
        raw = pd.read_csv(OUT / f"bases/clasificador_val{year}_pred.csv.gz", sep=";")
        mean = old_frame(year)
        assert np.array_equal(raw.fila_csv, mean.fila_csv)
        assert np.allclose(raw[TARGET], mean[TARGET], atol=1e-14, rtol=0)
        for kind in CALIBRATORS:
            name = "C55_P0_"+kind
            model_path = OUT / "modelos" / f"{name}_val{year}.joblib"
            bundle = fit_calibrator(kind, past)
            atomic_model(model_path, bundle)
            q = calibrate(bundle, raw.prob_cero_raw.to_numpy(), raw[N].to_numpy())
            q = coherence(mean.prediccion.to_numpy(), q, raw[N].to_numpy())
            assert np.isfinite(q).all() and ((q >= 0) & (q <= 1)).all()
            frame = mean.copy()
            frame["modelo"] = name
            frame["prob_cero"] = q
            frame["tipo_prob_cero"] = kind+"_entrenada_con_pasado_y_soporte_N"
            save_prediction(OUT / "modelos" / f"{name}_val{year}_pred.csv.gz", frame)
            result = metrics(frame)
            write(OUT / "modelos" / f"{name}_val{year}.json", {"estado": "ok", "year": year,
                "nombre": name, "anios_calibracion": sorted(past[YEAR].unique().astype(int).tolist()) if bundle is None else bundle["anios"],
                "max_anio_calibracion_menor_a_evaluacion": True, "media_C55_anterior_intacta": True,
                "metricas": result, "codigo_sha256": sha256(ROOT / "modelos_conteos_ceros.py")})
            print(f"{name} {year}: Brier {result['Brier_cero']:.6f}; logloss {result['logloss_cero']:.6f}", flush=True)


def all_cases():
    cases = {}
    def add(name, frame):
        frame = frame.copy()
        frame["modelo"] = name
        cases.setdefault(name, []).append(frame)
    for year in [2017, 2018]:
        previous = old_frame(year)
        add("C55_anterior", previous)
        prior = past_predictions("media", year)
        precision = fit_precision(prior.desertores, prior[N], prior.prediccion)
        k = precision["kappa"]
        for law in ["binomial", "beta_binomial"]:
            frame = previous.copy()
            frame["prob_cero"] = probability_zero(frame.prediccion, frame[N], k if law == "beta_binomial" else None)
            events = pd.read_csv(OUT / f"bases/media_val{year}_pred.csv.gz", sep=";")
            assert np.array_equal(events.fila_csv, frame.fila_csv)
            frame["desertores"] = events.desertores.to_numpy()
            frame["NLL_conteo"] = -logpmf(events.desertores, frame[N], frame.prediccion, k if law == "beta_binomial" else None)
            frame["ley_conteo"] = law
            add("C55_anterior_"+law, frame)
        for name in MEANS:
            path = OUT / (f"bases/media_val{year}_pred.csv.gz" if name == "C55_fijo300" else f"modelos/{name}_val{year}_pred.csv.gz")
            frame = pd.read_csv(path, sep=";")
            assert np.array_equal(frame.fila_csv, previous.fila_csv)
            use_k = None if name == "Binomial_N" else k
            frame["prob_cero"] = probability_zero(frame.prediccion, frame[N], use_k)
            frame["NLL_conteo"] = -logpmf(frame.desertores, frame[N], frame.prediccion, use_k)
            frame["ley_conteo"] = "binomial" if use_k is None else "beta_binomial"
            add(name, frame)
        for kind in CALIBRATORS:
            name = "C55_P0_"+kind
            frame = pd.read_csv(OUT / f"modelos/{name}_val{year}_pred.csv.gz", sep=";")
            add(name, frame)
    return {name: pd.concat(frames, ignore_index=True) for name, frames in cases.items()}


def sensitivity(cases, comparisons, output_name="sensibilidad_bootstrap_servicios.csv", seed=20261127):
    names = list(cases)
    reference = cases[names[0]]
    keys = pd.read_csv(ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv", sep=";", usecols=["cod_mod", "anexo"], dtype="string")
    key = keys.loc[reference.fila_csv]
    g, labels = pd.factorize((key.cod_mod+"|"+key.anexo).to_numpy())
    y = reference[TARGET].to_numpy()
    zero = y == 0
    stat = [np.bincount(g), np.bincount(g, weights=y), np.bincount(g, weights=y*y),
            np.bincount(g, weights=zero), np.bincount(g, weights=~zero)]
    for name in names:
        frame = cases[name]
        assert np.array_equal(reference.fila_csv, frame.fila_csv)
        e, q = frame.prediccion.to_numpy()-y, np.clip(frame.prob_cero.to_numpy(), 1e-15, 1-1e-15)
        stat += [np.bincount(g, weights=e*e), np.bincount(g, weights=np.abs(e)),
                 np.bincount(g, weights=e*e*zero), np.bincount(g, weights=e*e*(~zero)),
                 np.bincount(g, weights=(q-zero)**2),
                 np.bincount(g, weights=-(zero*np.log(q)+(~zero)*np.log1p(-q)))]
    stats = np.column_stack(stat)
    rng = np.random.default_rng(seed)
    samples = {tuple(pair): [] for pair in comparisons}
    with threadpool_limits(limits=2):
        for _ in range(1000):
            w = np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
            totals = w @ stats
            n, sy, sy2, nz, npos = totals[:5]
            for old, new in comparisons:
                i, j = names.index(old), names.index(new)
                a, b = totals[5+i*6:11+i*6], totals[5+j*6:11+j*6]
                samples[(old, new)].append([100*(np.sqrt(a[0]/n)-np.sqrt(b[0]/n)),
                    100*(a[1]-b[1])/n, (a[0]-b[0])/(sy2-sy*sy/n),
                    100*(np.sqrt(a[2]/nz)-np.sqrt(b[2]/nz)),
                    100*(np.sqrt(a[3]/npos)-np.sqrt(b[3]/npos)), (a[4]-b[4])/n, (a[5]-b[5])/n])
    metrics_ = ["ganancia_RMSE_pp", "ganancia_MAE_pp", "delta_R2", "ganancia_RMSE_ceros_pp", "ganancia_RMSE_positivos_pp", "ganancia_Brier_cero", "ganancia_logloss_cero"]
    result = []
    for (old, new), values in samples.items():
        values = np.asarray(values)
        for i, metric in enumerate(metrics_):
            result.append({"control": old, "candidato": new, "metrica": metric,
                "p025": float(np.quantile(values[:, i], .025)), "p975": float(np.quantile(values[:, i], .975))})
    pd.DataFrame(result).to_csv(OUT / output_name, sep=";", index=False, encoding="utf-8-sig")
    return {"replicas": 1000, "servicios": len(labels), "filas": len(reference), "condicional_a_modelos_ajustados": True,
            "no_incluye_reajuste_seleccion_o_cambio_temporal": True}


def compare():
    freeze()
    cases = all_cases()
    rows, annual, strata, curves = [], [], [], []
    for name, frame in cases.items():
        row = {"modelo": name, **metrics(frame)}
        row["NLL_conteo"] = float(frame.NLL_conteo.mean()) if "NLL_conteo" in frame else np.nan
        rows.append(row)
        for year, part in frame.groupby(YEAR):
            annual.append({"modelo": name, YEAR: int(year), **metrics(part),
                           "NLL_conteo": float(part.NLL_conteo.mean()) if "NLL_conteo" in part else np.nan})
        for size, part in frame.groupby(pd.cut(frame[N], BINS, labels=BIN_NAMES), observed=True):
            strata.append({"modelo": name, "N_estrato": str(size), **metrics(part)})
        for interval, part in frame.groupby(pd.qcut(frame.prob_cero, 10, duplicates="drop"), observed=True):
            curves.append({"modelo": name, "intervalo": str(interval), "n": len(part),
                "prob_cero_predicha": float(part.prob_cero.mean()), "ceros_observados": float(part[TARGET].eq(0).mean())})
    summary = pd.DataFrame(rows).set_index("modelo")
    yearly = pd.DataFrame(annual)
    summary.reset_index().to_csv(OUT / "comparacion_oof.csv", sep=";", index=False, encoding="utf-8-sig")
    yearly.to_csv(OUT / "comparacion_por_anio.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(strata).to_csv(OUT / "comparacion_por_matricula.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(curves).to_csv(OUT / "calibracion_ceros.csv", sep=";", index=False, encoding="utf-8-sig")
    eligible_mean, eligible_prob = [], []
    decisions = []
    for name in MEANS:
        checks = []
        for year in [2017, 2018]:
            baseline = yearly.loc[yearly.modelo.eq("C55_anterior") & yearly[YEAR].eq(year)].iloc[0]
            candidate = yearly.loc[yearly.modelo.eq(name) & yearly[YEAR].eq(year)].iloc[0]
            checks.append(bool(candidate.RMSE_pp < baseline.RMSE_pp and candidate.MAE_pp <= baseline.MAE_pp and candidate.RMSE_ceros_pp <= baseline.RMSE_ceros_pp))
        if all(checks):
            eligible_mean.append(name)
        decisions.append({"tipo": "media", "candidato": name, "acepta_2017": checks[0], "acepta_2018": checks[1], "elegible": all(checks)})
    for kind in CALIBRATORS[1:]:
        name = "C55_P0_"+kind
        checks = []
        for year in [2017, 2018]:
            candidate = yearly.loc[yearly.modelo.eq(name) & yearly[YEAR].eq(year)].iloc[0]
            accept = True
            for control in ["C55_P0_sin_calibrar", "C55_anterior"]:
                baseline = yearly.loc[yearly.modelo.eq(control) & yearly[YEAR].eq(year)].iloc[0]
                accept &= bool(candidate.Brier_cero < baseline.Brier_cero and candidate.logloss_cero < baseline.logloss_cero)
            frame = cases[name].loc[cases[name][YEAR].eq(year) & cases[name][N].le(10)]
            base = cases["C55_anterior"].loc[cases["C55_anterior"][YEAR].eq(year) & cases["C55_anterior"][N].le(10)]
            cm, bm = metrics(frame), metrics(base)
            accept &= cm["Brier_cero"] <= bm["Brier_cero"] and cm["logloss_cero"] <= bm["logloss_cero"]
            checks.append(bool(accept))
        if all(checks):
            eligible_prob.append(name)
        decisions.append({"tipo": "probabilidad_cero", "candidato": name, "acepta_2017": checks[0], "acepta_2018": checks[1], "elegible": all(checks)})
    winner_mean = min(eligible_mean, key=lambda n: summary.loc[n, "RMSE_pp"]) if eligible_mean else "C55_anterior"
    winner_prob = min(eligible_prob, key=lambda n: summary.loc[n, "Brier_cero"]) if eligible_prob else "C55_anterior"
    decision = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "solo_desarrollo_2017_2018": True,
        "media": winner_mean, "probabilidad_cero": winner_prob, "elegibles_media": eligible_mean,
        "elegibles_probabilidad": eligible_prob, "reglas_por_candidato": decisions,
        "no_seleccion_con_2019_2023": True, "protocolo_sha256": sha256(OUT / "protocolo_antes_resultados.json")}
    path = OUT / "seleccion_antes_contraste_2019_2023.json"
    if path.exists():
        before = json.loads(path.read_text(encoding="utf-8"))
        assert {k:v for k,v in before.items() if k != "fecha_utc"} == {k:v for k,v in decision.items() if k != "fecha_utc"}
    else:
        write(path, decision)
    pd.DataFrame(decisions).to_csv(OUT / "decisiones_desarrollo.csv", sep=";", index=False, encoding="utf-8-sig")
    pairs = [("C55_anterior", name) for name in MEANS]
    pairs += [("C55_anterior", "C55_anterior_beta_binomial")]
    pairs += [("C55_anterior", "C55_P0_"+kind) for kind in CALIBRATORS]
    write(OUT / "metadatos_bootstrap.json", sensitivity(cases, pairs))
    print(summary[["R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp", "Brier_cero", "logloss_cero", "NLL_conteo"]].to_string(), flush=True)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fase", choices=["calibrar", "comparar"], required=True)
    args = p.parse_args()
    (calibrations if args.fase == "calibrar" else compare)()


if __name__ == "__main__":
    main()
