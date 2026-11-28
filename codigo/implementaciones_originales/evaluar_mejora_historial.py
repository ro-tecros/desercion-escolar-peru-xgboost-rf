"""Congelar decisiones de desarrollo y evaluar la mejora en 2019.

La selección usa solo los cortes 2017 y 2018. 2019 ya fue explorado antes:
no se presenta como una prueba independiente ni se usa para reseleccionar.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from historial_desercion import (ROOT, BASE, OUT, SOURCE, KEY_SOURCE, YEAR, TARGET,
                                 REFERENCES, load_panel, build_history,
                                 verify_temporal_invariance, sha256)
from mejorar_modelo_con_historial import (EXPERIMENT, FOLDS, THREADS, candidate_list,
                                        prepared, summarize, measures,
                                        imputation_rules, feature_frame,
                                        ALGORITHM_REFERENCES)


FINAL = EXPERIMENT / "evaluacion_congelada_2019"
FINAL.mkdir(parents=True, exist_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def freeze(families=None):
    missing, failures, hashes = [], [], {}
    development, _, _ = prepared()
    all_specs = candidate_list()
    specs = [s for s in all_specs if families is None or s["familia"] in families]
    assert specs, "La ronda debe incluir al menos una familia válida."
    for spec in specs:
        for year in FOLDS:
            stem = f"{spec['nombre']}_val{year}"
            path = EXPERIMENT / "modelos" / (stem + ".json")
            if not path.exists():
                missing.append(stem)
                continue
            record = read_json(path)
            if record.get("estado") != "ok":
                failures.append({"experimento": stem, "error": record.get("error")})
                continue
            assert record["especificacion"] == spec
            pred_path = path.with_name(stem + "_pred.csv.gz")
            assert pred_path.exists() and path.with_suffix(".joblib").exists()
            exported = pd.read_csv(pred_path, sep=";")
            expected = development.loc[development[YEAR].eq(year)]
            assert len(exported) == len(expected) and exported["fila_csv"].is_unique
            assert set(exported["fila_csv"]) == set(expected.index)
            aligned = expected.loc[exported["fila_csv"]]
            assert np.allclose(exported[TARGET], aligned[TARGET], rtol=0, atol=1e-12)
            assert exported["año"].eq(year).all()
            recalculated = measures(exported, exported["prediccion"])
            for metric in ["R2", "MAE_pp", "RMSE_pp"]:
                assert abs(recalculated[metric] - record["metricas"][metric]) < 1e-8, (stem, metric)
            hashes[stem] = {"registro": sha256(path), "predicciones": sha256(pred_path)}
    if missing or failures:
        write_json(FINAL / "pendientes_antes_congelar.json", {"pendientes": missing, "errores": failures})
        raise RuntimeError(f"Faltan {len(missing)} ajustes y hay {len(failures)} errores por resolver; no se abre 2019.")
    expected_names = {s["nombre"] for s in specs}
    ranked_rows = []
    for spec in specs:
        frames = [pd.read_csv(EXPERIMENT / "modelos" / f"{spec['nombre']}_val{year}_pred.csv.gz", sep=";") for year in FOLDS]
        combined = pd.concat(frames, ignore_index=True)
        ranked_rows.append({"modelo": spec["nombre"], "familia": spec["familia"], **measures(combined, combined["prediccion"])})
    ranking = pd.DataFrame(ranked_rows)
    assert set(ranking["modelo"]) == expected_names
    baseline_path = EXPERIMENT / "baselines_comparacion_oof.csv"
    if baseline_path.exists():
        baselines = pd.read_csv(baseline_path, sep=";")
        baselines["familia"] = "baseline_historia"
        ranking = pd.concat([ranking, baselines], ignore_index=True)
    ranking = ranking.sort_values(["RMSE_pp", "MAE_pp"], kind="stable")
    control_name = "CatBoost_base31_d6" if "CatBoost_base31_d6" in expected_names else "LGBM_base31_31hojas"
    assert control_name in expected_names, "La ronda debe incluir su control sin historial."
    control = ranking.loc[ranking["modelo"].eq(control_name)].iloc[0]
    balanced = ranking.loc[(ranking["RMSE_pp"] < control["RMSE_pp"]) & (ranking["MAE_pp"] <= control["MAE_pp"])]
    primary = balanced.iloc[0] if len(balanced) else ranking.iloc[0]
    best_rmse = ranking.iloc[0]
    selected = list(dict.fromkeys([str(primary["modelo"]), str(best_rmse["modelo"])]))
    path = FINAL / "seleccion_fijada_antes_2019.json"
    if path.exists():
        old = read_json(path)
        assert old["primario"] == primary["modelo"] and old["huellas_oof"] == hashes, "La selección congelada cambió: crear una nueva revisión explícita."
        print("Se conserva la selección ya congelada.", flush=True)
        return old
    record = {
        "fecha": datetime.now(ZoneInfo("America/Bogota")).isoformat(),
        "cortes_desarrollo": FOLDS, "seleccion_usa_2019": False,
        "criterio": "Menor RMSE OOF entre candidatos que también mejoran el MAE del control; si ninguno cumple, menor RMSE con intercambio explícito.",
        "primario": str(primary["modelo"]), "menor_rmse": str(best_rmse["modelo"]),
        "modelos_para_evaluar": selected, "control_oof": control_name,
        "familias_de_esta_ronda": sorted({s["familia"] for s in specs}),
        "candidatos_de_esta_ronda": sorted(expected_names),
        "candidatos_fuera_de_esta_ronda": [s["nombre"] for s in all_specs if s["nombre"] not in expected_names],
        "ronda_intermedia": families is not None,
        "huellas_oof": hashes, "fuente_sha256": sha256(SOURCE), "claves_sha256": sha256(KEY_SOURCE),
        "2019_ya_explorado": True,
        "interpretacion": "Evaluación temporal retrospectiva y exploratoria; no certifica disponibilidad ex ante ni generalización a otros años o servicios nuevos.",
        "referencias": {**REFERENCES, **ALGORITHM_REFERENCES},
    }
    ranking.to_csv(FINAL / "ranking_congelado_desarrollo.csv", sep=";", encoding="utf-8-sig", index=False)
    write_json(path, record)
    print("Selección fijada sin consultar resultados nuevos de 2019: " + record["primario"], flush=True)
    return record


def fit_final(name, source_model_dir=None, specs=None, config_override=None, data_transform=None):
    """Se puede adelantar con 2015-2018; no carga el año evaluado."""
    data, history, config = prepared()
    if config_override is not None:
        config = {**config, **config_override}
    if data_transform is not None:
        original_index, original_y = data.index.copy(), data[TARGET].to_numpy(copy=True)
        data = data_transform(data)
        assert data.index.equals(original_index) and np.array_equal(data[TARGET], original_y)
    spec = next(s for s in (candidate_list() if specs is None else specs) if s["nombre"] == name)
    source_bundle = (EXPERIMENT / "modelos" if source_model_dir is None else Path(source_model_dir)) / f"{name}_val2018.joblib"
    source_result = source_bundle.with_suffix(".json")
    result = read_json(source_result)
    assert result["estado"] == "ok" and result["especificacion"] == spec
    path = FINAL / f"{name}_ajuste_2015_2018.joblib"
    if path.exists():
        old = joblib.load(path)
        assert old["sha256_modelo_validacion"] == sha256(source_bundle)
        assert old["sha256_fuente"] == config["sha256_entrada"] and old["test_consultado"] is False
        print("Reutilizando reajuste completo: " + name, flush=True)
        return old
    previous = joblib.load(source_bundle)
    assert previous["predictores"] == config["predictores"] + (history if spec["historia"] else [])
    rules = imputation_rules(data, config["categoricas"])
    native = spec["familia"] in {"lightgbm", "xgboost", "histgbm"}
    vocabulary = {c: sorted(data[c].fillna(rules[c]).astype(str).unique().tolist()) for c in config["categoricas"]} if native else None
    x = feature_frame(data, previous["predictores"], config["categoricas"], rules, vocabulary)
    iterations = int(previous["iteraciones"])
    model = clone(previous["modelo"])
    family = spec["familia"]
    if family in {"lightgbm", "xgboost"}:
        model.set_params(n_estimators=iterations)
        if family == "xgboost":
            model.set_params(early_stopping_rounds=None)
    elif family == "histgbm":
        if hasattr(model, "named_steps"):
            model.set_params(regresor__max_iter=iterations, regresor__early_stopping=False)
        else:
            model.set_params(max_iter=iterations, early_stopping=False)
    else:
        model.set_params(iterations=iterations)
    print(f"Reajustando {name}, {len(data)} filas, {iterations} iteraciones; solo 2015-2018.", flush=True)
    start = time.monotonic()
    with threadpool_limits(limits=THREADS):
        if family in {"catboost", "fraccional"}:
            kwargs = {"cat_features": config["categoricas"], "verbose": 100}
            if family == "fraccional":
                weights = np.power(data["total_alumnos"].to_numpy(dtype=float), spec["alpha_matricula"])
                kwargs["sample_weight"] = weights / weights.mean()
            model.fit(x, data[TARGET].to_numpy(), **kwargs)
        elif family == "lightgbm":
            fit_kwargs = {}
            if "alpha_matricula" in spec:
                weights = np.power(data["total_alumnos"].to_numpy(dtype=float), spec["alpha_matricula"])
                fit_kwargs["sample_weight"] = weights / weights.mean()
            model.fit(x, data[TARGET].to_numpy(), categorical_feature=config["categoricas"], **fit_kwargs)
        elif family == "xgboost":
            model.fit(x, data[TARGET].to_numpy(), verbose=False)
        else:
            model.fit(x, data[TARGET].to_numpy())
    bundle = {
        "modelo": model, "especificacion": spec, "predictores": previous["predictores"],
        "categoricas": config["categoricas"], "vocabulario": vocabulary, "imputacion": rules,
        "ajuste": [2015, 2018], "iteraciones_fijadas_en_2018": iterations,
        "filas_ajuste": len(data), "segundos_ajuste": time.monotonic() - start,
        "sha256_fuente": config["sha256_entrada"], "sha256_modelo_validacion": sha256(source_bundle),
        "test_consultado": False, "recorte": [0, 1],
    }
    temporary = path.with_suffix(".joblib.tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(path)
    print(f"Reajuste guardado: {name} ({bundle['segundos_ajuste']:.1f}s).", flush=True)
    return bundle


def prediction(bundle, data):
    x = feature_frame(data, bundle["predictores"], bundle["categoricas"],
                      bundle["imputacion"], bundle["vocabulario"])
    family = bundle["especificacion"]["familia"]
    with threadpool_limits(limits=THREADS):
        if family == "fraccional":
            raw = bundle["modelo"].predict_proba(x, thread_count=THREADS)[:, 1]
        elif family == "catboost":
            raw = bundle["modelo"].predict(x, thread_count=THREADS)
        else:
            raw = bundle["modelo"].predict(x)
    return np.asarray(raw, dtype=float)


def history_2019(frozen):
    path = OUT / "historial_hasta_2019.joblib"
    if path.exists():
        saved = joblib.load(path)
    else:
        panel = load_panel(2019)
        built, features = build_history(panel)
        check = verify_temporal_invariance(panel, built, features)
        check.update({"sha256_datos": sha256(SOURCE), "sha256_claves": sha256(KEY_SOURCE),
                      "filas": len(built), "predictores_historia": len(features)})
        saved = {"datos": built, "variables_historia": features, "verificacion": check}
        joblib.dump(saved, path, compress=3)
        write_json(OUT / "verificacion_historia_2019.json", check)
    assert saved["verificacion"]["sha256_datos"] == frozen["fuente_sha256"]
    assert saved["verificacion"]["sha256_claves"] == frozen["claves_sha256"]
    assert saved["verificacion"]["permutacion_target_ultimo_anio_sin_efecto"]
    data = saved["datos"]
    assert len(data) == 347302 and data[YEAR].max() == 2019
    test = data.loc[data[YEAR].eq(2019)].copy()
    assert len(test) == 71792 and test.index.is_unique
    return data, test


def control_prediction(path, test):
    old = joblib.load(path)
    params = old["imputacion"].get("parametros", old["imputacion"])
    rules = {c: r["valor"] if isinstance(r, dict) else r for c, r in params.items()
             if c in old["predictores"]}
    x = feature_frame(test, old["predictores"], old["categoricas"], rules)
    return np.asarray(old["modelo"].predict(x, thread_count=THREADS))


def baseline_prediction(name, train, val):
    mean = float(train[TARGET].mean())
    prior = val["hist_prior_grado_ponderado"].fillna(mean).to_numpy()
    if name == "B_media_global":
        return np.full(len(val), mean)
    if name == "B_media_grado":
        return val["hist_prior_grado_media"].fillna(mean).to_numpy()
    if name == "B_ultimo_anio_grado":
        return val["hist_grado_tasa_ultimo_anio"].fillna(mean).to_numpy()
    if name == "B_ultimo_valor":
        return val["hist_lag1_tasa_desercion"].fillna(pd.Series(prior, index=val.index)).to_numpy()
    k = int(name.rsplit("suavizada", 1)[1])
    if "_acum_" in name:
        n, events = val["hist_acum_total_alumnos"].to_numpy(), val["hist_acum_desertores"].to_numpy()
    else:
        n, events = val["hist_lag1_total_alumnos"].fillna(0).to_numpy(), val["hist_lag1_desertores"].fillna(0).to_numpy()
    return (events + k * prior) / (n + k)


def group_rows(test, raw, name):
    y = test[TARGET].to_numpy()
    n = test["total_alumnos"].to_numpy()
    dimensions = {
        "tasa_observada": np.select([y == 0, y <= .05, y <= .1, y <= .2], ["0", "(0,5%]", "(5%,10%]", "(10%,20%]"], default=">20%"),
        "matricula": np.select([n <= 5, n <= 20, n <= 50], ["1-5", "6-20", "21-50"], default=">50"),
        "historia_servicio_grado": np.where(test["hist_tiene_historia"].to_numpy() == 1, "Con antecedente", "Sin antecedente"),
        "grado": test["dsc_grado"].astype(str).to_numpy(),
        "gestion": test["d_gestion"].fillna("Sin dato").astype(str).to_numpy(),
        "departamento": test["d_dpto"].fillna("Sin dato").astype(str).to_numpy(),
    }
    rows = []
    for dimension, labels in dimensions.items():
        for group in sorted(set(labels)):
            mask = labels == group
            rows.append({"modelo": name, "dimension": dimension, "grupo": group, **measures(test.loc[mask], raw[mask])})
    return rows


def calibration(test, raw, name):
    p = np.clip(raw, 0, 1)
    labels = pd.qcut(p, q=min(10, len(np.unique(p))), duplicates="drop") if len(np.unique(p)) > 1 else np.full(len(p), "Constante")
    d = pd.DataFrame({"grupo": labels, "observado": test[TARGET].to_numpy(), "predicho": p})
    out = d.groupby("grupo", observed=True).agg(n=("observado", "size"), observado=("observado", "mean"), predicho=("predicho", "mean")).reset_index()
    out.insert(0, "modelo", name)
    return out


def bootstrap(test, baseline, proposed):
    data = test[["cod_mod", "anexo", "d_dpto"]].copy()
    y = test[TARGET].to_numpy()
    data["se_control"] = (np.clip(baseline, 0, 1) - y) ** 2
    data["se_nuevo"] = (np.clip(proposed, 0, 1) - y) ** 2
    rows = []
    for grouping in [["cod_mod", "anexo"], ["d_dpto"]]:
        blocks = data.groupby(grouping, observed=True, dropna=False).agg(n=("se_control", "size"),
                    control=("se_control", "sum"), nuevo=("se_nuevo", "sum"))
        rng = np.random.default_rng(42)
        gain, gain_mae = [], []
        for _ in range(1000):
            counts = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)))
            size = np.sum(counts * blocks["n"].to_numpy())
            old = 100 * np.sqrt(np.sum(counts * blocks["control"].to_numpy()) / size)
            new = 100 * np.sqrt(np.sum(counts * blocks["nuevo"].to_numpy()) / size)
            gain.append(old - new)
        rows.append({"agrupacion": grouping, "bloques": len(blocks), "replicas": 1000,
                     "ic95_ganancia_RMSE_pp": np.quantile(gain, [.025, .975]).tolist()})
    return {"semilla": 42, "resultados": rows,
            "alcance": "Intervalos percentiles pareados condicionados a los modelos y 2019; no incluyen selección, variación entre años ni incertidumbre de ajuste."}


def evaluate(fitter=None, data_transform=None, comparators=None):
    frozen = read_json(FINAL / "seleccion_fijada_antes_2019.json")
    assert sha256(SOURCE) == frozen["fuente_sha256"] and sha256(KEY_SOURCE) == frozen["claves_sha256"]
    data, test = history_2019(frozen)
    if data_transform is not None:
        original_index, original_y = data.index.copy(), data[TARGET].to_numpy(copy=True)
        data = data_transform(data)
        assert data.index.equals(original_index) and np.array_equal(data[TARGET], original_y)
        test = data.loc[data[YEAR].eq(2019)].copy()
    train = data.loc[data[YEAR] <= 2018]
    predictions, rows, grouped, calibrated, raw_by_model = [], [], [], [], {}
    controls = [("Control_CatBoost_31", BASE / "modelo_regresion.joblib"),
                ("Control_CatBoost_20", BASE / "seleccion_variables/modelo_seleccionado.joblib")]
    for name, path in controls:
        raw_by_model[name] = control_prediction(path, test)
    for name, path in (comparators or {}).items():
        raw_by_model[name] = prediction(joblib.load(path), test)
    for name in frozen["modelos_para_evaluar"]:
        if name.startswith("B_"):
            raw_by_model[name] = baseline_prediction(name, train, test)
        else:
            bundle = (fit_final if fitter is None else fitter)(name)
            raw_by_model[name] = prediction(bundle, test)
            loaded = joblib.load(FINAL / f"{name}_ajuste_2015_2018.joblib")
            assert np.allclose(raw_by_model[name], prediction(loaded, test), atol=1e-12, rtol=0)
            del bundle, loaded
    for name, raw in raw_by_model.items():
        rows.append({"modelo": name, "primario": name == frozen["primario"], **measures(test, raw)})
        grouped.extend(group_rows(test, raw, name))
        calibrated.append(calibration(test, raw, name))
        pred = test[["_fila_csv", "_fila", "cod_mod", "anexo", YEAR, "dsc_grado", "total_alumnos", TARGET]].copy()
        pred["modelo"] = name
        pred["prediccion_sin_recorte"] = raw
        pred["prediccion"] = np.clip(raw, 0, 1)
        predictions.append(pred)
    table = pd.DataFrame(rows)
    # Reproducir los dos modelos de referencia, sin cambiar las reglas guardadas.
    expected31 = pd.read_csv(BASE / "evaluacion_2019.csv", sep=";")
    expected31 = expected31.loc[expected31["modelo"].eq("M2_CatBoost_depth6")].iloc[0]
    expected20 = pd.read_csv(BASE / "seleccion_variables/evaluacion_2019.csv", sep=";")
    expected20 = expected20.loc[expected20["modelo"].eq("rfe_20")].iloc[0]
    for name, expected in [("Control_CatBoost_31", expected31), ("Control_CatBoost_20", expected20)]:
        actual = table.loc[table["modelo"].eq(name)].iloc[0]
        for m in ["R2", "MAE_pp", "RMSE_pp"]:
            assert abs(actual[m] - expected[m]) < 1e-8, (name, m, actual[m], expected[m])
    table.to_csv(FINAL / "evaluacion_2019.csv", sep=";", encoding="utf-8-sig", index=False)
    pd.DataFrame(grouped).to_csv(FINAL / "metricas_por_grupo_2019.csv", sep=";", encoding="utf-8-sig", index=False)
    pd.concat(calibrated).to_csv(FINAL / "calibracion_2019.csv", sep=";", encoding="utf-8-sig", index=False)
    pd.concat(predictions).to_csv(FINAL / "predicciones_2019.csv.gz", sep=";", index=False, compression="gzip")
    primary = table.loc[table["modelo"].eq(frozen["primario"])].iloc[0]
    control = table.loc[table["modelo"].eq("Control_CatBoost_20")].iloc[0]
    uncertainty = bootstrap(test, raw_by_model["Control_CatBoost_20"], raw_by_model[frozen["primario"]])
    write_json(FINAL / "bootstrap_pareado_2019.json", uncertainty)
    result = {"primario_congelado": frozen["primario"], "control": "Control_CatBoost_20", "n_test": len(test),
              "delta_R2": float(primary["R2"] - control["R2"]),
              "ganancia_RMSE_pct": float(100 * (control["RMSE_pp"] - primary["RMSE_pp"]) / control["RMSE_pp"]),
              "ganancia_MAE_pct": float(100 * (control["MAE_pp"] - primary["MAE_pp"]) / control["MAE_pp"]),
              "mejora_las_tres": bool(primary["R2"] > control["R2"] and primary["MAE_pp"] < control["MAE_pp"] and primary["RMSE_pp"] < control["RMSE_pp"]),
              "controles_reproducidos": True, "recarga_verificada": True, "test_independiente": False,
              "no_reseleccion_por_2019": True}
    write_json(FINAL / "resultado_mejora.json", result)
    text = ["MEJORA CON HISTORIAL: EVALUACIÓN RETROSPECTIVA DE 2019", "",
            "Selección: cortes 2017 y 2018; ajuste final con 2015-2018; sin ajustar parámetros con 2019.",
            "Primario fijado antes de evaluar: " + frozen["primario"], "",
            table[["modelo", "R2", "MAE_pp", "RMSE_pp", "sesgo_pp", "RMSE_altas_pp", "RMSE_ceros_pp"]].round(6).to_string(index=False), "",
            f"Cambio de R2: {result['delta_R2']:+.6f}; reducción relativa de RMSE: {result['ganancia_RMSE_pct']:.3f}%; de MAE: {result['ganancia_MAE_pct']:.3f}%.",
            "Los errores se expresan en puntos porcentuales. Una reducción negativa indica empeoramiento.",
            "R2 expresa variación explicada; no es porcentaje de aciertos de alumnos.", "",
            "La definición del target y el uso de variables contemporáneas se detallan en AUDITORIA_TARGET_Y_TIEMPO.txt.",
            "2019 ya fue observado en trabajos anteriores. El resultado sigue siendo exploratorio; se requiere otro periodo independiente y comprobar fechas de publicación.",
            "El bootstrap mantiene juntos los grados de cada servicio y, por separado, los servicios de cada departamento. Describe variación dentro de 2019 y no estabilidad entre años.", "",
            "FUENTES Y ALCANCE DE SU APLICACIÓN"]
    for key, ref in frozen["referencias"].items():
        text.append(f"{key}: {ref['titulo']}. {ref['url']}\n  {ref['sustenta']}")
    (FINAL / "INFORME_MEJORA.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(table[["modelo", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main():
    global FINAL
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=["congelar", "evaluar", "preajustar"], default="congelar")
    parser.add_argument("--modelo", help="Candidato de desarrollo para adelantar su reajuste sin consultar el test.")
    parser.add_argument("--familias", nargs="+", help="Subconjunto explícito para una ronda intermedia; la búsqueda general sigue pendiente.")
    parser.add_argument("--ronda", default="completa", help="Nombre de la ronda; cada selección queda en una carpeta independiente.")
    args = parser.parse_args()
    if not args.ronda.replace("_", "").isalnum() or args.ronda.lower() != args.ronda:
        parser.error("Usa letras minúsculas, números y guiones bajos para --ronda")
    if args.ronda != "completa":
        FINAL = EXPERIMENT / ("evaluacion_congelada_2019_" + args.ronda)
        FINAL.mkdir(parents=True, exist_ok=True)
    if args.fase == "congelar":
        freeze(set(args.familias) if args.familias else None)
    elif args.fase == "preajustar":
        if not args.modelo:
            parser.error("--modelo es obligatorio para preajustar")
        fit_final(args.modelo)
    else:
        evaluate()


if __name__ == "__main__":
    main()
