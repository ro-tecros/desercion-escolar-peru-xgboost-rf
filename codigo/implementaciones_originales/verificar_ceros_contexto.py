"""Comprobación independiente del contraste 2019, sin ajustar modelos."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, brier_score_loss, log_loss

from familias_solicitadas_tesis import ROOT, YEAR, TARGET, N, sha256
from contrastar_contexto_2019 import FINAL


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def run():
    manifest = json.loads((ROOT / "resultados_exploracion_20261126/manifest_exploracion_actual.json").read_text(encoding="utf-8"))
    sources = {name: sha256(ROOT / name) == value for name, value in manifest["fuentes_sha256"].items()}
    assert all(sources.values())
    pred = pd.read_csv(FINAL / "predicciones_recomendado_2019.csv.gz", sep=";")
    raw = pd.read_csv(ROOT / "df_combined_2015_2023.csv", sep=";", usecols=[YEAR, TARGET, N, "desertores", "d_niv_mod"])
    test = raw.loc[raw[YEAR].eq(2019) & raw.d_niv_mod.eq("Secundaria")]
    assert len(test) == len(pred) == 71792 and pred.fila_csv.is_unique
    assert np.array_equal(pred.fila_csv, test.index)
    assert np.array_equal(pred[N], test[N])
    assert np.allclose(pred[TARGET], test[TARGET], atol=1e-14, rtol=0)
    assert np.allclose(test[TARGET], test.desertores/test[N], atol=1e-12, rtol=0)
    y = pred[TARGET].to_numpy()
    z = y == 0
    n = pred[N].to_numpy()
    mean = pred.prediccion.to_numpy()
    p_any = 1-pred.prob_cero_aprendida.to_numpy()
    assert np.all(mean <= p_any+1e-12) and np.all(p_any <= np.minimum(n*mean, 1)+1e-12)
    recorded = pd.read_csv(FINAL / "comparacion_2019.csv", sep=";").set_index("modelo")
    cases = [
        ("CE47_raizN", "prediccion_control", "prob_cero_control_binomial"),
        ("CE55_contexto", "prediccion", "prob_cero_contexto_binomial"),
        ("CE55_prob_cero_aprendida_coherente", "prediccion", "prob_cero_aprendida"),
    ]
    independent = []
    for name, pcol, qcol in cases:
        p, q = pred[pcol].to_numpy(), pred[qcol].to_numpy()
        errors = p-y
        result = {"R2": float(r2_score(y, p)), "RMSE_pp": float(100*np.sqrt(mean_squared_error(y, p))),
                  "MAE_pp": float(100*mean_absolute_error(y, p)), "sesgo_pp": float(100*errors.mean()),
                  "RMSE_ceros_pp": float(100*np.sqrt(np.mean(errors[z]**2))),
                  "RMSE_positivos_pp": float(100*np.sqrt(np.mean(errors[~z]**2))),
                  "Brier_cero": float(brier_score_loss(z, q)),
                  "logloss_cero": float(log_loss(z, np.clip(q, 1e-15, 1-1e-15), labels=[False, True]))}
        for metric, value in result.items():
            assert np.isclose(value, recorded.loc[name, metric], atol=1e-12, rtol=0), (name, metric)
        independent.append({"modelo": name, **result})
    assert np.isclose(independent[0]["R2"], .10150177973092134, atol=1e-10, rtol=0)
    for kind in ["media", "ceros"]:
        selection = json.loads((FINAL / f"seleccion_{kind}_antes_2019.json").read_text(encoding="utf-8"))
        completed = json.loads((FINAL / f"ajuste_{kind}_completo.json").read_text(encoding="utf-8"))
        bundle = joblib.load(FINAL / completed["modelo"])
        assert selection["ajuste"] == bundle["ajuste"] == [2015, 2018]
        assert completed["max_anio_ajuste"] == 2018 and bundle["filas_ajuste"] == 275510
        assert bundle["iteraciones"] == selection["iteraciones"] == bundle["modelo"].get_params()["n_estimators"]
        assert bundle["seleccion_sha256"] == sha256(FINAL / f"seleccion_{kind}_antes_2019.json")
        assert completed["sha256"] == sha256(FINAL / completed["modelo"])
        assert not bundle["usa_etiqueta2019_para_ajustar"] and completed["sin_eval_set"]
        assert len(bundle["predictores"]) == 55 and not set([TARGET, "desertores", "retiro", "retiro_solo"]) & set(bundle["predictores"])

    # Bloques de servicio completos: se conservan juntos sus grados.
    keys = pd.read_csv(ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv", sep=";", usecols=["cod_mod", "anexo"], dtype="string")
    key = keys.loc[pred.fila_csv]
    groups, services = pd.factorize((key.cod_mod+"|"+key.anexo).to_numpy())
    old_error, new_error = pred.prediccion_control.to_numpy()-y, mean-y
    old_q, new_q = pred.prob_cero_contexto_binomial.to_numpy(), pred.prob_cero_aprendida.to_numpy()
    clip = lambda a: np.clip(a, 1e-15, 1-1e-15)
    old_ll = -(z*np.log(clip(old_q))+(~z)*np.log1p(-clip(old_q)))
    new_ll = -(z*np.log(clip(new_q))+(~z)*np.log1p(-clip(new_q)))
    per_row = [np.ones(len(y)), y, y*y, old_error**2, new_error**2,
               np.abs(old_error), np.abs(new_error), (old_q-z)**2, (new_q-z)**2,
               old_ll, new_ll]
    stats = np.column_stack([np.bincount(groups, weights=column) for column in per_row])
    rng = np.random.default_rng(20261126)
    samples = []
    with threadpool_limits(limits=2):
        for _ in range(1000):
            w = np.bincount(rng.integers(0, len(services), len(services)), minlength=len(services))
            count, sy, sy2, s0, s1, a0, a1, b0, b1, l0, l1 = w @ stats
            samples.append([100*(np.sqrt(s0/count)-np.sqrt(s1/count)), 100*(a0-a1)/count,
                            (s0-s1)/(sy2-sy*sy/count), (b0-b1)/count, (l0-l1)/count])
    samples = np.asarray(samples)
    names = ["ganancia_RMSE_pp_contexto_vs47", "ganancia_MAE_pp_contexto_vs47", "delta_R2_contexto_vs47",
             "ganancia_Brier_prob_cero_aprendida_vs_binomial55", "ganancia_logloss_prob_cero_aprendida_vs_binomial55"]
    bootstrap = pd.DataFrame([{"metrica": name, "p025": float(np.quantile(samples[:, i], .025)),
                               "p975": float(np.quantile(samples[:, i], .975))} for i, name in enumerate(names)])
    bootstrap.to_csv(FINAL / "sensibilidad_bootstrap_servicios_2019.csv", sep=";", index=False, encoding="utf-8-sig")

    bins = pd.cut(pred[N], [0, 5, 10, 20, 50, 100, np.inf], labels=["1–5", "6–10", "11–20", "21–50", "51–100", ">100"])
    strata, calibration = [], []
    for size, part in pred.groupby(bins, observed=True):
        target = part[TARGET].to_numpy()
        zero = target == 0
        strata.append({"matricula": str(size), "n": len(part), "ceros_pct": float(100*zero.mean()),
                       "RMSE_control_pp": float(100*np.sqrt(np.mean((part.prediccion_control-target)**2))),
                       "RMSE_contexto_pp": float(100*np.sqrt(np.mean((part.prediccion-target)**2))),
                       "MAE_control_pp": float(100*np.mean(np.abs(part.prediccion_control-target))),
                       "MAE_contexto_pp": float(100*np.mean(np.abs(part.prediccion-target))),
                       "Brier_binomial55": float(np.mean((part.prob_cero_contexto_binomial-zero)**2)),
                       "Brier_aprendida": float(np.mean((part.prob_cero_aprendida-zero)**2)),
                       "prob_cero_aprendida_pct": float(100*part.prob_cero_aprendida.mean())})
    for col in ["prob_cero_contexto_binomial", "prob_cero_aprendida"]:
        for interval, part in pred.groupby(pd.qcut(pred[col], 10, duplicates="drop"), observed=True):
            calibration.append({"probabilidad": col, "intervalo": str(interval), "n": len(part),
                                "prob_cero_predicha": float(part[col].mean()),
                                "fraccion_ceros_observada": float(part[TARGET].eq(0).mean())})
    pd.DataFrame(strata).to_csv(FINAL / "errores_y_ceros_por_matricula_2019.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(calibration).to_csv(FINAL / "calibracion_prob_cero_2019.csv", sep=";", index=False, encoding="utf-8-sig")
    pzero_past = float(raw.loc[raw[YEAR].between(2015, 2018) & raw.d_niv_mod.eq("Secundaria"), TARGET].eq(0).mean())
    write(FINAL / "referencia_constante_ceros_2019.json", {"prob_cero_2015_2018": pzero_past,
          "Brier_cero": float(np.mean((pzero_past-z)**2)), "ceros_observados_2019_pct": float(100*z.mean())})
    write(FINAL / "verificacion_independiente_2019.json", {"fuentes_sha256_sin_cambios": sources,
          "filas": len(pred), "etiquetas_matriculas_y_conteos_iguales_al_csv": True,
          "metricas_recalculadas_y_coincidentes": True, "control_previo_reproducido": True,
          "ambos_ajustes_solo_2015_2018": True, "iteraciones_fijadas_sin_early_stopping_test": True,
          "momentos_coherentes_con_soporte_conteo": True,
          "bootstrap_replicas": 1000, "bootstrap_servicios": len(services),
          "bootstrap_condicional_a_predicciones_sin_seleccion_reajuste_ni_incertidumbre_temporal": True,
          "2019_retrospectivo_ya_explorado": True})
    print(pd.DataFrame(independent).to_string(index=False), flush=True)
    print(bootstrap.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
