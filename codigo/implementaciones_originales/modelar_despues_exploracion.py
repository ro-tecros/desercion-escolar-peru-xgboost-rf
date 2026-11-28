"""Experimento acotado posterior a la EDA: referencias y media fraccional.

Cuatro ajustes: dos ponderaciones fijas por dos cortes de desarrollo. No usa
2019 ni años posteriores para ajustar, seleccionar o parar. Papke/Wooldridge
motivan la media fraccional; L2 y la ponderación raíz(N) son adaptaciones cuya
utilidad se contrasta aquí, sin atribuirles el resultado del artículo.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from explorar_dataset_antes_modelar import ROOT, OUT as EDA, YEAR, TARGET, N, sha256
from mejorar_modelo_con_historial import prepared, measures

OUT = EDA / "modelado_despues_eda"
OLD = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
FOLDS = [2017, 2018]
RIDGE = .001
ALPHAS = [0., .5]


def dump_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def fit_design(train, features):
    numeric = [c for c in features if c not in ["d_niv_mod", "dsc_grado"]]
    # Log del tamaño actual, con Y intacta. Las tasas y diferencias históricas
    # conservan su escala original antes de estandarizar con entrenamiento.
    values = train[numeric].astype(float).copy()
    values[N] = np.log1p(values[N])
    assert not np.isinf(values.to_numpy()).any()
    keep = values.columns[values.notna().any()].tolist()
    medians = values[keep].median().to_dict()
    means = values[keep].fillna(medians).mean().to_dict()
    stds = values[keep].fillna(medians).std(ddof=0).replace(0, 1).to_dict()
    levels = sorted(train["dsc_grado"].dropna().astype(str).unique().tolist())
    design = {"numericas": keep, "medianas": medians, "medias": means, "desviaciones": stds,
              "grados": levels, "categorias_referencia": levels[0],
              "columnas_entrada": features, "numericas_descartadas_por_ausencia": sorted(set(numeric)-set(keep)),
              "ajuste_hasta": int(train[YEAR].max()), "filas_ajuste": len(train)}
    return design


def transform(data, design):
    values = data[design["numericas"]].astype(float).copy()
    values[N] = np.log1p(values[N])
    assert not np.isinf(values.to_numpy()).any()
    missing = values.isna().astype(float)
    standardized = (values.fillna(design["medianas"]) - pd.Series(design["medias"])) / pd.Series(design["desviaciones"])
    names = ["intercepto"] + ["z_" + c for c in standardized] + ["ausente_" + c for c in missing]
    arrays = [np.ones((len(data), 1)), standardized.to_numpy(), missing.to_numpy()]
    grade = data["dsc_grado"].astype("string")
    for value in design["grados"][1:]:
        arrays.append(grade.eq(value).fillna(False).to_numpy(dtype=float)[:, None])
        names.append("grado=" + value)
    arrays.append((grade.isna() | ~grade.isin(design["grados"])).to_numpy(dtype=float)[:, None])
    names.append("grado_no_observado")
    matrix = np.ascontiguousarray(np.column_stack(arrays), dtype=float)
    assert np.isfinite(matrix).all() and matrix.shape[1] == len(names)
    return matrix, names


def loss_gradient(beta, x, y, weights, ridge=RIDGE):
    linear = x @ beta
    loss = np.mean(weights * (np.logaddexp(0, linear) - y * linear)) + .5 * ridge * np.dot(beta[1:], beta[1:])
    gradient = x.T @ (weights * (expit(linear) - y)) / len(y)
    gradient[1:] += ridge * beta[1:]
    return float(loss), gradient


def predict(bundle, data):
    x, names = transform(data, bundle["diseno"])
    assert names == bundle["nombres_coeficientes"]
    return expit(x @ bundle["coeficientes"])


def verify_gradient():
    rng = np.random.default_rng(26011)
    x = np.column_stack([np.ones(40), rng.normal(size=(40, 5))])
    y = rng.choice([0., .25, .6, 1.], size=40)
    weights = rng.uniform(.5, 2, 40)
    weights /= weights.mean()
    beta = rng.normal(scale=.2, size=6)
    _, analytic = loss_gradient(beta, x, y, weights)
    approximate = []
    for i in range(len(beta)):
        delta = np.zeros_like(beta)
        delta[i] = 1e-6
        approximate.append((loss_gradient(beta + delta, x, y, weights)[0] - loss_gradient(beta - delta, x, y, weights)[0]) / 2e-6)
    difference = float(np.max(np.abs(analytic-np.array(approximate))))
    assert difference < 1e-8
    return difference


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert (EDA / "decisiones_eda.json").exists(), "Completar diagnóstico y decisiones antes de ajustar."
    assert all(row["correcto"] for row in json.loads((EDA / "comprobaciones.json").read_text(encoding="utf-8")))
    data, history, config = prepared()
    assert data[YEAR].max() == 2018
    data["repetidores_fraccion_actual"] = data.repetidor / data[N]
    data["repetidores_inconsistentes"] = data.repetidor.gt(data[N]).astype(int)
    assert data.repetidores_inconsistentes.eq(0).all()
    features = ["d_niv_mod", "dsc_grado", YEAR, N, "repetidores_fraccion_actual", "repetidores_inconsistentes"] + history
    assert len(features) == 47 and not set(features) & {TARGET, "desertores", "hubo_desercion", "retiro", "cod_mod", "anexo", "d_estado", "nlat_ie", "nlong_ie"}
    protocol = {"version": 1, "eda_manifest_sha256": sha256(EDA / "manifest_exploracion_actual.json"),
                "decisiones_eda_sha256": sha256(EDA / "decisiones_eda.json"),
                "fuente_sha256": config["sha256_entrada"], "historia_cache_sha256": sha256(OLD / "historial_hasta_2018.joblib"),
                "cortes": FOLDS, "predictores": features, "ponderaciones_alpha": ALPHAS, "ridge": RIDGE,
                "transformacion": "log1p matrícula actual; mediana y estandarización solo en entrenamiento; indicadores de ausencia y grado one-hot",
                "criterio": "Comparación de RMSE no ponderado, R2, MAE y sesgo en idénticas filas; pesos de ajuste no cambian métricas por registro",
                "no_usa_2019_ni_posteriores": True, "parada": "Convergencia en entrenamiento, sin early stopping por validación",
                "limite": "Retrospectivo; fecha de publicación histórica de entradas no acreditada. No interpreta coeficientes como efectos causales.",
                "bibliografia": ["https://doi.org/10.1002/(SICI)1099-1255(199611)11:6%3C619::AID-JAE418%3E3.0.CO;2-1",
                                  "https://doi.org/10.1111/ecog.02881", "https://doi.org/10.1198/jasa.2011.r10138"],
                "adaptacion": "Media logística fraccional penalizada L2. La penalización y raíz(N) no son una afirmación de mejora del artículo original."}
    protocol_path = OUT / "protocolo_antes_ajuste.json"
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text(encoding="utf-8"))
        assert {k: v for k, v in previous.items() if k != "fecha_utc"} == protocol
    else:
        dump_json(protocol_path, dict(protocol, fecha_utc=datetime.now(timezone.utc).isoformat()))
    gradient_difference = verify_gradient()
    rows, frames, checks = [], [], []
    for year in FOLDS:
        train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR] == year]
        assert train[YEAR].max() < year and len(val) in [69494, 70719]
        references = {"R_cero": np.zeros(len(val)), "R_media_entrenamiento": np.full(len(val), train[TARGET].mean()),
                      "R_media_anio_previo": np.full(len(val), train.loc[train[YEAR].eq(year-1), TARGET].mean()),
                      "R_historia_suavizada50": val.hist_acum_suavizada_50.fillna(train[TARGET].mean()).to_numpy()}
        for name, p in references.items():
            frame = pd.DataFrame({"fila_csv": val.index, YEAR: year, "modelo": name, TARGET: val[TARGET].to_numpy(), N: val[N].to_numpy(), "prediccion": p})
            frames.append(frame)
            rows.append({"modelo": name, "validacion": year, **measures(frame, p)})
        design = fit_design(train, features)
        x, names = transform(train, design)
        xv, names_val = transform(val, design)
        assert names == names_val
        y = train[TARGET].to_numpy(dtype=float)
        for alpha in ALPHAS:
            name = f"Logit_fraccional_L2_peso{alpha}"
            record = OUT / f"{name}_val{year}.json"
            bundle_path = OUT / f"{name}_val{year}.joblib"
            start = time.monotonic()
            if record.exists():
                bundle = joblib.load(bundle_path)
                assert bundle["protocolo_sha256"] == sha256(protocol_path)
                p = predict(bundle, val)
                optimization = bundle["convergencia"]
            else:
                print(f"Ajustando {name}, validación {year}; entrenamiento hasta {year-1}.", flush=True)
                weights = np.power(train[N].to_numpy(dtype=float), alpha)
                weights /= weights.mean()
                initial = np.zeros(x.shape[1])
                initial[0] = logit(np.average(y, weights=weights))
                with threadpool_limits(limits=2):
                    fit = minimize(loss_gradient, initial, args=(x, y, weights), jac=True,
                                   method="L-BFGS-B", options={"maxiter": 350, "ftol": 1e-12, "gtol": 1e-7})
                assert fit.success, str(fit.message)
                optimization = {"correcta": bool(fit.success), "iteraciones": int(fit.nit),
                                "mensaje": str(fit.message), "gradiente_max_abs": float(np.max(np.abs(fit.jac)))}
                bundle = {"coeficientes": fit.x, "diseno": design, "nombres_coeficientes": names,
                          "protocolo_sha256": sha256(protocol_path), "modelo": name, "convergencia": optimization,
                          "validacion": year, "ajuste": [2015, year-1], "alpha_matricula": alpha}
                joblib.dump(bundle, bundle_path, compress=3)
                p = expit(xv @ fit.x)
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            reloaded = predict(joblib.load(bundle_path), val)
            max_difference = float(np.max(np.abs(p-reloaded)))
            assert max_difference < 1e-12
            perturbed = val.copy()
            perturbed[TARGET] = np.random.default_rng(year).permutation(perturbed[TARGET])
            perturbed["desertores"] = 999999
            perturbed["retiro"] = 999999
            assert np.array_equal(predict(bundle, val), predict(bundle, perturbed))
            frame = pd.DataFrame({"fila_csv": val.index, YEAR: year, "modelo": name, TARGET: val[TARGET].to_numpy(), N: val[N].to_numpy(), "prediccion": p})
            frame.to_csv(OUT / f"{name}_val{year}_pred.csv.gz", sep=";", index=False, compression="gzip")
            result = {"modelo": name, "validacion": year, "segundos": time.monotonic()-start, **measures(frame, p)}
            dump_json(record, {"estado": "ok", "metricas": result, "convergencia": optimization})
            frames.append(frame)
            rows.append(result)
            checks.append({"modelo": name, "validacion": year, "predicciones_recargadas_max_diferencia": max_difference,
                           "cambiar_respuesta_validacion_no_cambia_prediccion": True, "filas_completas": len(p), "acotadas": True})
            print(f"  R2 {result['R2']:.5f}; RMSE {result['RMSE_pp']:.5f}; MAE {result['MAE_pp']:.5f}", flush=True)
    # Comparadores ya ajustados: se reconstruyen métricas en las mismas claves,
    # sin volver a entrenar boosting ni consultar sus resultados de 2019.
    for name, directory in [
        ("LGBM_historial_matricula_15hojas_repetidores", OLD / "validacion_historial_matricula_v1/modelos"),
        ("LGBM_fraccional_matricula_peso0.0", OLD / "validacion_fraccional_matricula_v1/modelos"),
        ("LGBM_fraccional_matricula_peso0.5", OLD / "validacion_fraccional_matricula_v1/modelos")]:
        for year in FOLDS:
            frame = pd.read_csv(directory / f"{name}_val{year}_pred.csv.gz", sep=";")
            raw = data.loc[data[YEAR].eq(year)]
            assert np.array_equal(frame.fila_csv, raw.index)
            assert np.allclose(frame[TARGET], raw[TARGET], rtol=0, atol=1e-14)
            assert np.array_equal(frame[N], raw[N])
            frame["modelo"] = name
            frames.append(frame)
            rows.append({"modelo": name, "validacion": year, **measures(frame, frame.prediccion)})
    pd.DataFrame(rows).sort_values(["validacion", "RMSE_pp"]).to_csv(OUT / "comparacion_por_corte.csv", sep=";", index=False, encoding="utf-8-sig")
    all_predictions = pd.concat(frames, ignore_index=True)
    pooled, grouped = [], []
    for name, g in all_predictions.groupby("modelo", sort=False):
        assert set(g[YEAR]) == set(FOLDS) and len(g) == 140213 and not g.duplicated("fila_csv").any()
        pooled.append({"modelo": name, **measures(g, g.prediccion)})
        g = g.assign(estrato_matricula=pd.cut(g[N], [0, 5, 10, 20, 50, 100, np.inf], labels=["1–5", "6–10", "11–20", "21–50", "51–100", ">100"]))
        for size, part in g.groupby("estrato_matricula", observed=True):
            grouped.append({"modelo": name, "estrato_matricula": str(size), **measures(part, part.prediccion)})
    ranking = pd.DataFrame(pooled).sort_values("RMSE_pp")
    ranking.to_csv(OUT / "comparacion_oof.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(grouped).to_csv(OUT / "errores_por_denominador.csv", sep=";", index=False, encoding="utf-8-sig")
    dump_json(OUT / "verificacion_ajustes.json", {"gradiente_max_diferencia_numerica": gradient_difference,
              "ajustes": checks, "cortes_temporales_estrictos": True, "etiquetas_0_1_sin_binarizar": True,
              "modelos_nuevos": 4, "comparadores_reutilizados": 6, "filas_por_modelo_en_oof": 140213})
    print(ranking[["modelo", "R2", "RMSE_pp", "MAE_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
