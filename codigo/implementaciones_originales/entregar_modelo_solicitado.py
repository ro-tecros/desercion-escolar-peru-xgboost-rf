"""Congela la selección en desarrollo, reajusta sin test y entrega una receta.

El ajuste final lee solo el cache de 2015–2018. El panel de 2019 se abre
después de guardar el modelo nuevo. 2019 ya había sido explorado y su nueva
evaluación conserva esa condición; no se presenta como prueba externa nueva.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from familias_solicitadas_tesis import (ROOT, RESULTS, OLD, FOLDS, SEED, THREADS,
    load_development, specs, sha256, measures, design_fit, design_apply, kernel_fit,
    median_gamma, detector_fit, predict as predict_family, YEAR, N, TARGET)
from mejorar_modelo_con_historial import feature_frame, imputation_rules
from contexto_actual_servicio import prepare as prepare_context, FEATURES as CONTEXT_FEATURES

CONTROL = "LGBM_fraccional_matricula_peso0.5"
CONTROL_MODEL = OLD / f"validacion_fraccional_matricula_v1/evaluacion_congelada_2019/{CONTROL}_ajuste_2015_2018.joblib"
FINAL = RESULTS / "evaluacion_congelada_2019"
WEIGHTS = [1., .1, .25, .5, .75]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def registry():
    result = [{"nombre": spec["nombre"], "especificacion": spec, "tipo": "familia_r1",
               "directorio": str((RESULTS / "modelos").relative_to(ROOT))} for spec in specs()]
    context_protocol = RESULTS / "contexto_y_rf_nativo/protocolo_antes_ajustes.json"
    if context_protocol.exists():
        protocol = json.loads(context_protocol.read_text(encoding="utf-8"))
        result += [{"nombre": spec["nombre"], "especificacion": spec, "tipo": "nativo_contexto",
                    "directorio": str((context_protocol.parent / "modelos").relative_to(ROOT))} for spec in protocol["candidatos"]]
    return result


def read_predictions(component, year):
    directory = ROOT / component["directorio"]
    stem = f"{component['nombre']}_val{year}"
    record = json.loads((directory / (stem+".json")).read_text(encoding="utf-8"))
    assert record["estado"] == "ok"
    return pd.read_csv(directory / (stem+"_pred.csv.gz"), sep=";")


def freeze():
    FINAL.mkdir(parents=True, exist_ok=True)
    components = registry()
    # Exigir la implementación y medición de todas las familias, no elegir
    # silenciosamente solo aquellas cuyos ajustes alcanzaron a terminar.
    assert any(c["tipo"] == "nativo_contexto" for c in components), "Terminar el ciclo de contexto antes de congelar."
    controls = {year: pd.read_csv(OLD / f"validacion_fraccional_matricula_v1/modelos/{CONTROL}_val{year}_pred.csv.gz", sep=";") for year in FOLDS}
    baseline = pd.concat(list(controls.values()), ignore_index=True)
    baseline_metrics = measures(baseline, baseline.prediccion)
    mixture_protocol = {"componentes": components, "pesos_nuevo": WEIGHTS,
                        "control": CONTROL, "cortes": FOLDS, "usa_2019": False,
                        "regla": "Menor RMSE OOF entre candidatos con MAE no mayor al control; registrar estabilidad por corte.",
                        "no_es_prueba_externa": True}
    mix_path = FINAL / "protocolo_mezclas_antes_medir.json"
    if mix_path.exists():
        assert json.loads(mix_path.read_text(encoding="utf-8")) == mixture_protocol
    else:
        write(mix_path, mixture_protocol)
    rows, hashes = [], {}
    for component in components:
        frames = {year: read_predictions(component, year) for year in FOLDS}
        for year, frame in frames.items():
            assert np.array_equal(frame.fila_csv, controls[year].fila_csv)
            assert np.allclose(frame[TARGET], controls[year][TARGET], atol=1e-14, rtol=0)
            stem = ROOT / component["directorio"] / f"{component['nombre']}_val{year}"
            hashes[stem.name] = {"modelo": sha256(stem.parent/(stem.name+".joblib")),
                                 "predicciones": sha256(stem.parent/(stem.name+"_pred.csv.gz")),
                                 "registro": sha256(stem.parent/(stem.name+".json"))}
        for weight in WEIGHTS:
            pooled, per_year = [], []
            for year in FOLDS:
                frame = frames[year].copy()
                frame["prediccion"] = weight*frame.prediccion+(1-weight)*controls[year].prediccion
                metric = measures(frame, frame.prediccion)
                control_year = measures(controls[year], controls[year].prediccion)
                per_year.append({"validacion": year, **metric,
                                 "mejora_RMSE": metric["RMSE_pp"] < control_year["RMSE_pp"],
                                 "no_empeora_MAE": metric["MAE_pp"] <= control_year["MAE_pp"]})
                pooled.append(frame)
            pooled = pd.concat(pooled, ignore_index=True)
            metrics = measures(pooled, pooled.prediccion)
            eligible = metrics["RMSE_pp"] < baseline_metrics["RMSE_pp"] and metrics["MAE_pp"] <= baseline_metrics["MAE_pp"]
            rows.append({"componente": component["nombre"], "tipo": component["tipo"], "peso_nuevo": weight,
                         "elegible": eligible, "mejora_RMSE_ambos": all(m["mejora_RMSE"] for m in per_year),
                         "no_empeora_MAE_ambos": all(m["no_empeora_MAE"] for m in per_year), **metrics})
    ranking = pd.DataFrame(rows).sort_values(["RMSE_pp", "MAE_pp"])
    ranking.to_csv(FINAL / "ranking_congelado_desarrollo.csv", sep=";", index=False, encoding="utf-8-sig")
    eligible = ranking.loc[ranking.elegible]
    assert not eligible.empty, "Ningún candidato mejora ambos errores: continuar el desarrollo, no abrir una evaluación nueva."
    best = eligible.iloc[0]
    component = next(c for c in components if c["nombre"] == best.componente)
    source = ROOT / component["directorio"] / f"{component['nombre']}_val2018.joblib"
    prototype = joblib.load(source)
    iterations = prototype.get("iteraciones", prototype.get("extra", {}).get("iteraciones"))
    selection = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "componente": component,
                 "peso_nuevo": float(best.peso_nuevo), "peso_control": 1-float(best.peso_nuevo),
                 "iteraciones_fijas": int(iterations) if iterations is not None else None,
                 "metricas_desarrollo": {k:float(best[k]) for k in ["R2", "RMSE_pp", "MAE_pp", "sesgo_pp"]},
                 "control_desarrollo": baseline_metrics, "huellas_de_desarrollo": hashes,
                 "fuente_sha256": sha256(ROOT / "df_combined_2015_2023.csv"),
                 "mezclas_protocolo_sha256": sha256(mix_path), "prototipo2018_sha256": sha256(source),
                 "ajuste_final": [2015, 2018], "evaluacion": 2019, "seleccion_usa_2019": False,
                 "2019_ya_explorado": True, "todas_filas_evaluacion": True,
                 "limite": "Comparación retrospectiva. Las fechas de publicación histórica no están acreditadas."}
    path = FINAL / "seleccion_fijada_antes_2019.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        assert {k:v for k,v in previous.items() if k != "fecha_utc"} == {k:v for k,v in selection.items() if k != "fecha_utc"}
    else:
        write(path, selection)
    print(eligible[["componente", "peso_nuevo", "R2", "RMSE_pp", "MAE_pp"]].head(10).to_string(index=False), flush=True)


def native_preprocessing(train, features, categorical):
    rules = imputation_rules(train, categorical)
    vocab = {c: sorted(train[c].fillna(rules[c]).astype(str).unique().tolist()) for c in categorical}
    native = {"predictores": features, "categoricas": categorical, "imputacion": rules, "vocabulario": vocab}
    return native, feature_frame(train, features, categorical, rules, vocab)


def fit_full(selection):
    component = selection["componente"]
    source = ROOT / component["directorio"] / f"{component['nombre']}_val2018.joblib"
    prototype = joblib.load(source)
    data, _, config = load_development()
    assert data[YEAR].max() == 2018 and len(data) == 275510
    if component["tipo"] == "nativo_contexto":
        context = prepare_context(2018)
        for col in CONTEXT_FEATURES:
            data[col] = context["datos"].loc[data.index, col]
    spec = component["especificacion"]
    features = prototype["predictores"]
    y = data[TARGET].to_numpy(dtype=float)
    if component["tipo"] == "nativo_contexto":
        native, x = native_preprocessing(data, features, prototype["categoricas"])
        params = prototype["modelo"].get_params()
        params["n_estimators"] = selection["iteraciones_fijas"]
        model = LGBMRegressor(**params)
        weights = np.power(data[N].to_numpy(dtype=float), spec["alpha_matricula"])
        model.fit(x, y, sample_weight=weights/weights.mean(), categorical_feature=native["categoricas"])
        bundle = {**native, "modelo": model, "especificacion": spec}
    else:
        design, x = design_fit(data, features)
        family, extra = spec["familia"], {}
        model = clone(prototype["modelo"])
        if family in ["rf", "extra", "svr_lineal"]:
            model.fit(x, y)
        elif family == "svr_exacto":
            indices = np.random.default_rng(SEED).choice(len(x), min(spec["muestra"], len(x)), replace=False)
            model = SVR(**spec["params"], kernel="rbf", gamma=median_gamma(x), cache_size=256)
            model.fit(x[indices], y[indices])
            extra["indices_muestra"] = indices
        elif family in ["svr_nystroem", "twin"]:
            z, _, kernel = kernel_fit(x, x[:1], spec)
            model.fit(z, y)
            extra["kernel"] = kernel
        elif family == "anomalias":
            native, xt = native_preprocessing(data, features, prototype["extra"]["preprocesamiento_nativo"]["categoricas"])
            exclusions = {"z_año", "z_hist_ultimo_anio", "z_hist_n_anios"}
            mask = np.array([c not in exclusions for c in design["nombres_transformados"]])
            dx = x[:, mask]
            extra["mascara_entradas_detectores"] = mask
            extra["entradas_detectores"] = [c for c, keep in zip(design["nombres_transformados"], mask) if keep]
            detectors = ["iforest", "ocsvm"] if spec["detector"] == "ambos" else [spec["detector"]]
            weights = np.sqrt(data[N].to_numpy(dtype=float))
            saved_detectors = []
            for name in detectors:
                dt, _, saved = detector_fit(dx, dx[:1], name, spec["contaminacion"])
                saved_detectors.append(saved)
                if spec["metodo"] == "feature":
                    for j, suffix in enumerate(["score", "flag"]):
                        xt[f"anomalia_{name}_{suffix}"] = dt[:, j]
                else:
                    weights *= np.where(dt[:, 1] > 0, .25, 1.)
            model.set_params(n_estimators=selection["iteraciones_fijas"])
            model.fit(xt, y, sample_weight=weights/weights.mean(), categorical_feature=native["categoricas"])
            extra.update({"detectores": saved_detectors, "preprocesamiento_nativo": native,
                          "iteraciones": selection["iteraciones_fijas"]})
        else:
            raise ValueError(family)
        bundle = {"modelo": model, "diseno": design, "especificacion": spec, "extra": extra, "predictores": features}
    bundle.update({"tipo": component["tipo"], "ajuste": [2015, 2018], "filas_ajuste": len(data),
                   "seleccion_sha256": sha256(FINAL / "seleccion_fijada_antes_2019.json"),
                   "fuente_sha256": config["sha256_entrada"], "usa_test_para_ajustar": False,
                   "iteraciones_fijas": selection["iteraciones_fijas"]})
    return bundle


def predict_component(bundle, data):
    if bundle["tipo"] == "familia_r1":
        return predict_family(bundle, data)
    x = feature_frame(data, bundle["predictores"], bundle["categoricas"], bundle["imputacion"], bundle["vocabulario"])
    return np.clip(bundle["modelo"].predict(x), 0, 1)


def predict_control(data, path=CONTROL_MODEL):
    bundle = joblib.load(path)
    x = feature_frame(data, bundle["predictores"], bundle["categoricas"], bundle["imputacion"], bundle["vocabulario"])
    return np.clip(bundle["modelo"].predict(x), 0, 1)


def fit_final():
    selection = json.loads((FINAL / "seleccion_fijada_antes_2019.json").read_text(encoding="utf-8"))
    path = FINAL / "modelo_nuevo_ajuste_2015_2018.joblib"
    if path.exists():
        bundle = joblib.load(path)
        assert bundle["seleccion_sha256"] == sha256(FINAL / "seleccion_fijada_antes_2019.json")
        print("Modelo final ya ajustado; se conserva.", flush=True)
    else:
        with threadpool_limits(limits=2):
            bundle = fit_full(selection)
        temporary = path.with_name(path.name+".tmp")
        joblib.dump(bundle, temporary, compress=3)
        temporary.replace(path)
        print("Modelo final guardado antes de abrir el panel de 2019.", flush=True)
    recipe = {"version": 1, "modelo_nuevo": str(path.relative_to(ROOT)), "modelo_nuevo_sha256": sha256(path),
              "control": str(CONTROL_MODEL.relative_to(ROOT)), "control_sha256": sha256(CONTROL_MODEL),
              "peso_nuevo": selection["peso_nuevo"], "peso_control": selection["peso_control"],
              "ajuste": [2015, 2018], "evaluacion": 2019, "predictores_nuevos": bundle["predictores"],
              "seleccion_sha256": sha256(FINAL / "seleccion_fijada_antes_2019.json"),
              "requiere_contexto_servicio": bundle["tipo"] == "nativo_contexto",
              "limite": "El momento de publicación de las entradas debe acreditarse para un uso prospectivo."}
    write(FINAL / "receta_modelo_recomendado.json", recipe)


def predict_recipe(data, recipe_path=None):
    recipe_path = recipe_path or FINAL / "receta_modelo_recomendado.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    path = ROOT / recipe["modelo_nuevo"]
    assert sha256(path) == recipe["modelo_nuevo_sha256"]
    assert sha256(ROOT / recipe["control"]) == recipe["control_sha256"]
    bundle = joblib.load(path)
    new = predict_component(bundle, data)
    if recipe["peso_control"] == 0:
        return new
    baseline = predict_control(data, ROOT / recipe["control"])
    return recipe["peso_nuevo"]*new+recipe["peso_control"]*baseline


def evaluate():
    recipe = json.loads((FINAL / "receta_modelo_recomendado.json").read_text(encoding="utf-8"))
    # No se llama al ajustador después de abrir estas etiquetas.
    saved = joblib.load(OLD / "historial_hasta_2019.joblib")
    data = saved["datos"]
    data["repetidores_fraccion_actual"] = data.repetidor/data[N]
    data["repetidores_inconsistentes"] = data.repetidor.gt(data[N]).astype(int)
    if recipe["requiere_contexto_servicio"]:
        context = prepare_context(2019)
        for col in CONTEXT_FEATURES:
            data[col] = context["datos"].loc[data.index, col]
    test = data.loc[data[YEAR].eq(2019)].copy()
    assert len(test) == 71792
    with threadpool_limits(limits=2):
        prediction = predict_recipe(test)
        baseline = predict_control(test)
        modified = test.copy()
        modified[TARGET] = np.random.default_rng(42).permutation(modified[TARGET])
        modified["desertores"] = 99999
        modified["retiro"] = -99999
        alternate = predict_recipe(modified)
    assert np.allclose(prediction, alternate, atol=1e-12, rtol=0)
    frame = pd.DataFrame({"fila_csv": test.index, YEAR: 2019, TARGET: test[TARGET].to_numpy(),
                          N: test[N].to_numpy(), "prediccion_control": baseline, "prediccion": prediction})
    frame.to_csv(FINAL / "predicciones_recomendado_2019.csv.gz", sep=";", index=False, compression="gzip")
    metrics = [{"modelo": "control_fraccional_47", **measures(test, baseline)},
               {"modelo": "modelo_recomendado", **measures(test, prediction)}]
    pd.DataFrame(metrics).to_csv(FINAL / "comparacion_2019.csv", sep=";", index=False, encoding="utf-8-sig")
    result = {"seleccion_solo_desarrollo": True, "2019_ya_explorado": True, "n": len(test),
              "metricas": metrics, "cambiar_respuesta_actual_no_cambia_prediccion": True,
              "receta_sha256": sha256(FINAL / "receta_modelo_recomendado.json"),
              "predicciones_sha256": sha256(FINAL / "predicciones_recomendado_2019.csv.gz")}
    write(FINAL / "resultado_evaluacion_2019.json", result)
    print(pd.DataFrame(metrics)[["modelo", "R2", "RMSE_pp", "MAE_pp"]].to_string(index=False), flush=True)


def uncertainty():
    frame = pd.read_csv(FINAL / "predicciones_recomendado_2019.csv.gz", sep=";")
    keys = pd.read_csv(ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv", sep=";",
                       dtype={"cod_mod": "string", "anexo": "string"}, usecols=["cod_mod", "anexo"])
    aligned = keys.loc[frame.fila_csv]
    groups, labels = pd.factorize((aligned.cod_mod+"|"+aligned.anexo).to_numpy())
    y = frame[TARGET].to_numpy()
    errors_old = frame.prediccion_control.to_numpy()-y
    errors_new = frame.prediccion.to_numpy()-y
    statistics = np.column_stack([np.bincount(groups), np.bincount(groups, weights=y),
        np.bincount(groups, weights=y*y), np.bincount(groups, weights=errors_old**2),
        np.bincount(groups, weights=errors_new**2), np.bincount(groups, weights=np.abs(errors_old)),
        np.bincount(groups, weights=np.abs(errors_new))])
    rng = np.random.default_rng(20261126)
    draws = []
    for _ in range(1000):
        multiplicity = np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
        n, sy, sy2, old_sse, new_sse, old_sae, new_sae = multiplicity @ statistics
        sst = sy2-sy*sy/n
        draws.append([100*(np.sqrt(old_sse/n)-np.sqrt(new_sse/n)),
                      100*(old_sae-new_sae)/n, (old_sse-new_sse)/sst])
    draws = np.asarray(draws)
    intervals = {}
    for i, name in enumerate(["ganancia_RMSE_pp", "ganancia_MAE_pp", "delta_R2"]):
        intervals[name] = {"p025": float(np.quantile(draws[:, i], .025)),
                           "p975": float(np.quantile(draws[:, i], .975))}
    result = {"n_filas": len(frame), "n_servicios": len(labels), "replicas": 1000,
              "semilla": 20261126, "intervalos_95": intervals,
              "agrupacion": "cod_mod+anexo; todos los grados del servicio se remuestrean juntos",
              "signo": "Ganancias positivas favorecen al modelo nuevo",
              "alcance": "Sensibilidad condicional a este año y a modelos ya ajustados; no incluye selección, reajuste ni incertidumbre entre años.",
              "referencia": "https://doi.org/10.1111/j.1467-9868.2007.00593.x"}
    write(FINAL / "sensibilidad_bootstrap_servicios_2019.json", result)
    print(json.dumps(result, ensure_ascii=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=["congelar", "ajustar", "evaluar", "incertidumbre"], required=True)
    args = parser.parse_args()
    {"congelar": freeze, "ajustar": fit_final, "evaluar": evaluate, "incertidumbre": uncertainty}[args.fase]()


if __name__ == "__main__":
    main()
