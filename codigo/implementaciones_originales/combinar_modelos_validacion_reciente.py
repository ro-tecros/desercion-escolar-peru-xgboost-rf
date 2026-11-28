"""Combinación convexa: aprender2021, comprobar2022, reajustar pesos2021–2022 para2023.

No entrena árboles nuevos ni cambia el target. Las etapas se conservan por
separado y los pesos de2023 se fijan antes de leer sus predicciones.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
STABILITY = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126/estabilidad_temporal_v1"
OUT = STABILITY.parent / "combinacion_validacion_reciente_v1"
OUT.mkdir(parents=True, exist_ok=True)
TARGET = "tasa_desercion"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load(year, names):
    cohort, vectors, hashes = None, [], {}
    for name in names:
        stem = f"{name}_eval{year}"
        record_path = STABILITY / "modelos" / (stem+".json")
        if not record_path.exists():
            return None
        try:
            record = read(record_path)
        except json.JSONDecodeError:
            return None
        if record.get("estado") != "ok":
            return None
        path = record_path.with_name(stem+"_pred.csv.gz")
        frame = pd.read_csv(path, sep=";").sort_values("_fila_csv").set_index("_fila_csv")
        assert frame.index.is_unique and frame["año"].eq(year).all()
        if cohort is None:
            cohort = frame[["año", TARGET, "total_alumnos"]].copy()
        else:
            assert frame.index.equals(cohort.index)
            assert np.array_equal(frame[TARGET], cohort[TARGET])
            assert np.array_equal(frame["total_alumnos"], cohort["total_alumnos"])
        p = frame["prediccion"].to_numpy()
        assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
        vectors.append(p)
        hashes[name] = sha(path)
    return cohort, np.column_stack(vectors), hashes


def fit_weights(x, y):
    k = x.shape[1]
    with threadpool_limits(limits=1):
        q, b, c = x.T @ x/len(y), x.T @ y/len(y), float(y @ y/len(y))
        objective = lambda w: float(w @ q @ w-2*b @ w+c)
        gradient = lambda w: 2*(q @ w-b)
        solutions = []
        for start in [np.full(k, 1/k), *np.eye(k)]:
            result = minimize(objective, start, jac=gradient, method="SLSQP", bounds=[(0., 1.)]*k,
                constraints=[{"type": "eq", "fun": lambda w: w.sum()-1., "jac": lambda w: np.ones_like(w)}],
                options={"ftol": 1e-14, "maxiter": 500})
            if result.success:
                solutions.append(result)
        assert solutions, "No convergió la optimización de pesos."
        result = min(solutions, key=lambda r: r.fun)
        w = np.clip(result.x, 0, 1)
        w /= w.sum()
        assert np.all(w >= 0) and abs(w.sum()-1) < 1e-12
        assert objective(w) <= min(objective(single) for single in np.eye(k))+1e-10
        assert abs(objective(w)-float(np.mean((x @ w-y)**2))) < 1e-12
    return w, {"convergencia": bool(result.success), "iteraciones": int(result.nit), "MSE_aprendizaje": objective(w),
               "inicios_mismo_problema_convexo": len(solutions)}


def metrics(y, p):
    e = p-y
    return {"n": len(y), "R2": float(1-np.sum(e*e)/np.sum((y-y.mean())**2)),
            "MAE_pp": float(100*np.mean(np.abs(e))), "RMSE_pp": float(100*np.sqrt(np.mean(e*e))),
            "sesgo_pp": float(100*np.mean(e))}


def freeze_weights(path, years, frames, names):
    matrix = np.vstack([frames[year][1] for year in years])
    y = np.concatenate([frames[year][0][TARGET].to_numpy() for year in years])
    weights, optimization = fit_weights(matrix, y)
    record = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "anios_aprendizaje": years,
        "pesos": dict(zip(names, weights.tolist())), "optimizacion": optimization,
        "huellas_predicciones": {str(year): frames[year][2] for year in years}}
    if path.exists():
        old = read(path)
        assert old["huellas_predicciones"] == record["huellas_predicciones"]
        assert np.allclose([old["pesos"][name] for name in names], weights, atol=1e-10, rtol=0)
        return old
    write(path, record)
    return record


def predict_recipe(recipe, data):
    import joblib
    from evaluar_mejora_historial import prediction
    assert data["año"].eq(recipe["anio_pronosticado"]).all()
    assert max(recipe["anios_aprendizaje_pesos"]) < recipe["anio_pronosticado"]
    work = data.copy()
    if "repetidores_fraccion_actual" not in work:
        work["repetidores_fraccion_actual"] = work["repetidor"]/work["total_alumnos"]
        bad = work["repetidores_fraccion_actual"].gt(1)
        work.loc[bad, "repetidores_fraccion_actual"] = np.nan
        work["repetidores_inconsistentes"] = bad.astype("int8")
    combined = np.zeros(len(work))
    for component in recipe["componentes"]:
        path = ROOT / component["bundle"]
        assert sha(path) == component["sha256"]
        if component["peso"] > 0:
            combined += component["peso"]*np.clip(prediction(joblib.load(path), work), 0, 1)
    return np.clip(combined, 0, 1)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    source_protocol = read(STABILITY / "protocolo_antes_evaluar.json")
    names = [spec["nombre"] for spec in source_protocol["modelos"]]
    assert names[0] == "LGBM_base31_31hojas"
    protocol = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "componentes": names,
        "secuencia": "Aprender pesos con2021; comprobar2022; reajustar pesos con2021–2022 antes de leer2023.",
        "restricciones": "Pesos no negativos, suma1, sin intercepto. Menor MSE por servicio-grado.",
        "arboles_nuevos": 0, "parametros_arboles": "Los de2017–2018 ya congelados en estabilidad_temporal_v1.",
        "sin_reseleccion_por2023": True, "hipotesis_tras_examinar2020_2021": True,
        "protocolo_componentes_sha256": sha(STABILITY / "protocolo_antes_evaluar.json"),
        "limite": "Contraste retrospectivo. Las entradas de las versiones31/72 incluyen padrón posterior y variables contemporáneas; no se acredita disponibilidad ex ante. Se conserva resultado2022 adverso si aparece.",
        "bibliografia": {"Breiman1996": {"titulo": "Stacked regressions", "url": "https://doi.org/10.1007/BF00117832",
            "sustenta": "Combinar predicciones de validación con coeficientes no negativos. La suma1 y el orden cronológico son restricciones de este experimento."},
            "SciPySLSQP": {"titulo": "SciPy: minimize(method='SLSQP')", "url": "https://docs.scipy.org/doc/scipy/reference/optimize.minimize-slsqp.html",
            "sustenta": "Solución numérica con restricciones, gradiente analítico y comprobación de convergencia."}}}
    path = OUT / "protocolo_antes_evaluar.json"
    if path.exists():
        assert read(path)["protocolo_componentes_sha256"] == protocol["protocolo_componentes_sha256"]
    else:
        write(path, protocol)
    frames = {2021: load(2021, names)}
    if frames[2021] is None:
        raise RuntimeError("Faltan componentes de2021; no se aprende con otro periodo.")
    weights21 = freeze_weights(OUT / "pesos_aprendidos2021.json", [2021], frames, names)
    table, pending = [], []
    for year in [2021, 2022, 2023]:
        if year == 2023 and 2022 not in frames:
            pending.append(2023)
            continue
        if year == 2023:
            # Se fija este archivo antes de abrir los cuatro resultados de2023.
            chosen = freeze_weights(OUT / "pesos_fijados2021_2022_para2023.json", [2021, 2022], frames, names)
        else:
            chosen = weights21
        if year not in frames:
            loaded = load(year, names)
            if loaded is None:
                pending.append(year)
                continue
            frames[year] = loaded
        cohort, matrix, _ = frames[year]
        y = cohort[TARGET].to_numpy()
        w = np.array([chosen["pesos"][name] for name in names])
        combined = matrix @ w
        assert np.all((combined >= -1e-12) & (combined <= 1+1e-12))
        for name, p in [(names[0], matrix[:, 0]), ("Combinacion_convexa", combined)]:
            table.append({"modelo": name, "evaluacion": year, "fase": "aprendizaje_pesos" if year == 2021 else "evaluacion_posterior",
                          "anios_aprendizaje_pesos": ",".join(map(str, chosen["anios_aprendizaje"])), **metrics(y, p)})
        exported = cohort.copy()
        exported["prediccion"] = combined
        exported.to_csv(OUT / f"predicciones_combinadas_{year}.csv.gz", sep=";", compression="gzip")
        recipe = {"anio_pronosticado": year, "anios_aprendizaje_pesos": chosen["anios_aprendizaje"],
            "componentes": [{"modelo": name, "peso": chosen["pesos"][name],
                "bundle": str((STABILITY / "modelos" / f"{name}_eval{year}.joblib").relative_to(ROOT)),
                "sha256": sha(STABILITY / "modelos" / f"{name}_eval{year}.joblib")} for name in names],
            "contiene_padron_posterior": True, "disponibilidad_ex_ante_acreditada": False}
        if year > max(chosen["anios_aprendizaje"]):
            write(OUT / f"receta_combinacion_{year}.json", recipe)
    results = pd.DataFrame(table)
    results.to_csv(OUT / "comparacion_por_anio.csv", sep=";", index=False, encoding="utf-8-sig")
    write(OUT / "estado.json", {"anios_pendientes": pending, "arboles_nuevos": 0, "sin_reseleccion_por2023": True})
    lines = ["COMBINACIÓN CON VALIDACIÓN RECIENTE", "", protocol["secuencia"], protocol["restricciones"],
        "Pesos aprendidos solo con2021:", json.dumps(weights21["pesos"], ensure_ascii=False, indent=2), "",
        results.round(6).to_string(index=False), "", protocol["limite"],
        "2021 es aprendizaje de pesos y no una evaluación independiente.2022 usa pesos de2021;2023 usa pesos reajustados con2021–2022. "
        "No se modifican los pesos al observar2023. La hipótesis surgió tras examinar2020–2021; la interpretación sigue siendo exploratoria.",
        "Años todavía pendientes: " + str(pending), "https://doi.org/10.1007/BF00117832"]
    (OUT / "INFORME_COMBINACION.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"pesos2021": weights21["pesos"], "pendientes": pending}, ensure_ascii=False, indent=2), flush=True)
    print(results[["modelo", "evaluacion", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
