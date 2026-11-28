"""Verifica fuentes, particiones, predicciones y métricas del plan ejecutado."""
from __future__ import annotations

import json
import argparse
import joblib
import numpy as np
import pandas as pd
from scipy.stats import betabinom
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

from modelos_conteos_ceros import OUT, ROOT, YEAR, TARGET, N, write, sha256, mean_predict, class_predict, get_data
from evaluar_plan_ceros import all_cases, BINS, BIN_NAMES
from contrastar_plan_conteos import FINAL


def score_independent(frame):
    y, p = frame[TARGET].to_numpy(), frame.prediccion.to_numpy()
    q = np.clip(frame.prob_cero.to_numpy(), 1e-15, 1-1e-15)
    z = y == 0
    return {"R2": float(r2_score(y, p)), "RMSE_pp": float(100*np.sqrt(mean_squared_error(y, p))),
        "MAE_pp": float(100*mean_absolute_error(y, p)),
        "RMSE_ceros_pp": float(100*np.sqrt(np.mean((p[z]-y[z])**2))),
        "Brier_cero": float(brier_score_loss(z, q)),
        "logloss_cero": float(log_loss(z, q, labels=[False, True]))}


def verify(partial=False):
    manifest = json.loads((ROOT / "resultados_exploracion_20261126/manifest_exploracion_actual.json").read_text(encoding="utf-8"))
    unchanged = {name: sha256(ROOT / name) == digest for name, digest in manifest["fuentes_sha256"].items()}
    assert all(unchanged.values())
    source = pd.read_csv(ROOT / "df_combined_2015_2023.csv", sep=";", usecols=[YEAR, TARGET, N, "desertores", "d_niv_mod", "dsc_grado"])
    assert (source[N] > 0).all() and np.equal(source[N], np.floor(source[N])).all()
    assert np.equal(source.desertores, np.floor(source.desertores)).all()
    assert np.allclose(source[TARGET], source.desertores/source[N], atol=1e-12, rtol=0)
    cases = all_cases()
    recorded = pd.read_csv(OUT / "comparacion_oof.csv", sep=";").set_index("modelo")
    for name, frame in cases.items():
        expected = source.loc[frame.fila_csv]
        assert len(frame) == 140213 and frame.fila_csv.is_unique
        assert np.array_equal(frame[YEAR], expected[YEAR]) and expected.d_niv_mod.eq("Secundaria").all()
        assert np.allclose(frame[TARGET], expected[TARGET], atol=1e-14, rtol=0)
        assert np.array_equal(frame[N], expected[N])
        p, pany = frame.prediccion.to_numpy(), 1-frame.prob_cero.to_numpy()
        assert np.all(p <= pany+1e-9) and np.all(pany <= np.minimum(p*frame[N].to_numpy(), 1)+1e-9)
        for metric, value in score_independent(frame).items():
            assert np.isclose(value, recorded.loc[name, metric], atol=1e-11, rtol=0), (name, metric)
        if "NLL_conteo" in frame and "ley_conteo" in frame and frame.ley_conteo.eq("beta_binomial").all():
            # Verificación de la ley con la implementación independiente SciPy.
            for year, part in frame.groupby(YEAR):
                precision = json.loads((OUT / f"precision_solo_pasado_para_{year}.json").read_text(encoding="utf-8"))["kappa"]
                independent = -betabinom.logpmf(part.desertores, part[N], precision*part.prediccion, precision*(1-part.prediccion))
                assert np.allclose(independent, part.NLL_conteo, atol=1e-10, rtol=0)
    # La comparación probabilística conserva exactamente la media C55 anterior.
    for name, frame in cases.items():
        if name.startswith("C55_P0_") or name.startswith("C55_anterior_"):
            assert np.array_equal(frame.prediccion, cases["C55_anterior"].prediccion)
    for year in [2017, 2018]:
        precision = json.loads((OUT / f"precision_solo_pasado_para_{year}.json").read_text(encoding="utf-8"))
        assert max(precision["anios"]) < year
        for path in (OUT / "modelos").glob(f"C55_P0_*_val{year}.joblib"):
            bundle = joblib.load(path)
            if bundle is not None:
                assert max(bundle["anios"]) < year and bundle["solo_predicciones_fuera_del_tiempo"]
    decision_path = OUT / "seleccion_antes_contraste_2019_2023.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    assert decision["solo_desarrollo_2017_2018"]
    if partial:
        write(OUT / "verificacion_independiente_desarrollo.json", {"fuentes_originales_intactas": unchanged,
            "casos_oof": len(cases), "filas_por_caso": 140213,
            "metricas_coinciden": True, "ley_beta_binomial_coincide_SciPy": True,
            "soporte_conteos_coherente": True, "calibracion_y_precision_solo_pasado": True,
            "media_intacta_en_comparaciones_probabilisticas": True})
        print("Verificación independiente de desarrollo: 15casos x140213filas, correcta.", flush=True)
        return

    data, _ = get_data(2023)
    reload_checks = []
    for kind in ["media", "clasificador"]:
        for year in range(2016, 2024):
            path = OUT / f"bases/{kind}_val{year}.joblib"
            record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            assert record["estado"] == "ok" and record["sin_eval_set"] and record["iteraciones_fijas"] == 300
            bundle = joblib.load(path)
            assert bundle["ajuste"][-1] == year-1 and bundle["sin_early_stopping"]
            assert bundle["modelo"].get_params()["n_estimators"] == 300
            assert not set(bundle["predictores"]) & {TARGET, "desertores", "retiro", "retiro_solo", "hubo_desercion"}
            stored = pd.read_csv(path.with_name(path.stem+"_pred.csv.gz"), sep=";")
            check = data.loc[stored.fila_csv].sample(n=min(1000, len(stored)), random_state=42)
            altered = check.copy()
            altered[TARGET] = np.random.default_rng(42).permutation(altered[TARGET])
            altered["desertores"], altered["retiro"] = -99, 999
            function = mean_predict if kind == "media" else class_predict
            column = "prediccion" if kind == "media" else "prob_cero_raw"
            with threadpool_limits(limits=2):
                p = function(bundle, check)
                p_other = function(bundle, altered)
            assert np.allclose(p, stored.set_index("fila_csv").loc[check.index, column], atol=1e-12, rtol=0)
            assert np.allclose(p, p_other, atol=1e-12, rtol=0)
            reload_checks.append({"tipo": kind, "year": year, "filas_comprobadas": len(check), "invariante_a_Y": True})

    future = pd.read_csv(FINAL / "comparacion_2019_2023.csv", sep=";")
    for row in future.itertuples(index=False):
        year = int(getattr(row, YEAR))
        name = row.modelo
        frame = pd.read_csv(FINAL / f"predicciones_{name}_{year}.csv.gz", sep=";")
        expected = source.loc[source[YEAR].eq(year) & source.d_niv_mod.eq("Secundaria")]
        assert np.array_equal(frame.fila_csv, expected.index)
        assert np.array_equal(frame[N], expected[N]) and np.allclose(frame[TARGET], expected[TARGET], atol=1e-14, rtol=0)
        for metric, value in score_independent(frame).items():
            assert np.isclose(value, getattr(row, metric), atol=1e-11, rtol=0), (year, name, metric)
    for year in range(2019, 2024):
        prec = json.loads((FINAL / f"precision_solo_pasado_{year}.json").read_text(encoding="utf-8"))
        assert prec["max_anio"] < year
        for path in FINAL.glob(f"calibrador_*_{year}.joblib"):
            bundle = joblib.load(path)
            if bundle is not None:
                assert max(bundle["anios"]) < year

    # La variante de compromiso tiene etiqueta explícita; no cambia selección.
    alternative_folder = OUT / "compromiso_beta_binomial_2019"
    alternative_summary = pd.read_csv(alternative_folder / "comparacion_compromiso_2019.csv", sep=";")
    for row in alternative_summary.itertuples(index=False):
        frame = pd.read_csv(alternative_folder / f"predicciones_{row.modelo}.csv.gz", sep=";")
        expected = source.loc[source[YEAR].eq(2019) & source.d_niv_mod.eq("Secundaria")]
        assert np.array_equal(frame.fila_csv, expected.index) and np.array_equal(frame[N], expected[N])
        assert np.allclose(frame[TARGET], expected[TARGET], atol=1e-14, rtol=0)
        for metric, value in score_independent(frame).items():
            assert np.isclose(value, getattr(row, metric), atol=1e-11, rtol=0)
    from contrastar_compromiso_beta_binomial import predict_recipe
    bundle = joblib.load(alternative_folder / "modelo_beta_binomial_2015_2018.joblib")
    assert bundle["ajuste"] == [2015, 2018] and bundle["filas_ajuste"] == 275510
    assert bundle["sin_eval_set"] and bundle["sin_early_stopping"] and bundle["iteraciones_fijas"] == 300
    prediction_alt = pd.read_csv(alternative_folder / "predicciones_BetaBinomial_ley_conteo.csv.gz", sep=";")
    subset = data.loc[prediction_alt.fila_csv].sample(n=1000, random_state=42)
    changed = subset.copy()
    changed[TARGET], changed["desertores"], changed["retiro"] = 0, -999, 999
    with threadpool_limits(limits=2):
        p1, q1, qc1 = predict_recipe(subset)
        p2, q2, qc2 = predict_recipe(changed)
    assert np.allclose(p1, prediction_alt.set_index("fila_csv").loc[subset.index, "prediccion"], atol=1e-12, rtol=0)
    assert np.allclose(qc1, prediction_alt.set_index("fila_csv").loc[subset.index, "prob_cero"], atol=1e-12, rtol=0)
    assert np.allclose(p1, p2, atol=1e-12) and np.allclose(q1, q2, atol=1e-12) and np.allclose(qc1, qc2, atol=1e-12)
    alt_precision = bundle["precision"]["kappa"]
    alt_nll = -betabinom.logpmf(prediction_alt.desertores, prediction_alt[N],
        alt_precision*prediction_alt.prediccion, alt_precision*(1-prediction_alt.prediccion))
    stored_nll = alternative_summary.set_index("modelo").loc["BetaBinomial_ley_conteo", "NLL_conteo"]
    assert np.isclose(np.mean(alt_nll), stored_nll, atol=1e-11, rtol=0)

    # Diagnóstico descriptivo por grado; no participa en selección.
    from evaluar_aporte_ceros import metrics
    grade_rows = []
    for name, frame in cases.items():
        frame = frame.copy()
        frame["dsc_grado"] = source.loc[frame.fila_csv, "dsc_grado"].to_numpy()
        for (year, grade), part in frame.groupby([YEAR, "dsc_grado"], observed=True):
            grade_rows.append({"modelo": name, YEAR: int(year), "grado": str(grade), **metrics(part)})
    pd.DataFrame(grade_rows).to_csv(OUT / "diagnostico_por_grado_y_anio.csv", sep=";", index=False, encoding="utf-8-sig")

    # Diagnóstico descriptivo de dispersión; no cambia selección ni etiquetas.
    diagnostics = []
    for year in [2017, 2018]:
        frame = cases["C55_anterior_beta_binomial"].loc[lambda f: f[YEAR].eq(year)].copy()
        kappa = json.loads((OUT / f"precision_solo_pasado_para_{year}.json").read_text(encoding="utf-8"))["kappa"]
        mu, n = frame.prediccion, frame[N]
        frame["var_binomial"] = mu*(1-mu)/n
        frame["var_beta_binomial"] = mu*(1-mu)/n*(1+(n-1)/(1+kappa))
        frame["error_cuadrado"] = (frame.prediccion-frame[TARGET])**2
        for size, part in frame.groupby(pd.cut(frame[N], BINS, labels=BIN_NAMES), observed=True):
            diagnostics.append({YEAR: year, "N_estrato": str(size), "filas": len(part),
                "MSE_observado": float(part.error_cuadrado.mean()), "var_binomial_media": float(part.var_binomial.mean()),
                "var_beta_binomial_media": float(part.var_beta_binomial.mean()),
                "MSE_sobre_var_binomial": float(part.error_cuadrado.mean()/part.var_binomial.mean()),
                "MSE_sobre_var_beta_binomial": float(part.error_cuadrado.mean()/part.var_beta_binomial.mean())})
    pd.DataFrame(diagnostics).to_csv(OUT / "diagnostico_dispersion_por_N.csv", sep=";", index=False, encoding="utf-8-sig")
    result = {"fuentes_originales_intactas": unchanged, "casos_oof": len(cases), "filas_por_caso": 140213,
        "metricas_recalculadas_independientemente": True, "NLL_beta_binomial_coincide_SciPy": True,
        "soporte_conteos_coherente": True, "calibracion_y_precision_solo_pasado": True,
        "comparaciones_probabilisticas_con_media_intacta": True, "chequeos_recarga_y_permutacion": reload_checks,
        "extensiones_2019_2023_verificadas": len(future), "no_reseleccion_2019_2023": True,
        "compromiso2019_verificado_con_scipy_y_respuestas_modificadas": True,
        "seleccion_sha256": sha256(decision_path), "confirmacion_prospectiva_independiente": False}
    write(OUT / "verificacion_independiente_final.json", result)
    print({k:v for k,v in result.items() if k not in ["chequeos_recarga_y_permutacion", "fuentes_originales_intactas"]}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solo-desarrollo", action="store_true")
    args = p.parse_args()
    verify(partial=args.solo_desarrollo)
