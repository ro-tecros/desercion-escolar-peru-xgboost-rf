"""Contraste fijo en 2020–2023; cada ajuste usa exclusivamente años anteriores.

Los parámetros e iteraciones se copian de desarrollo 2017–2018. No se elige
otro modelo a partir de estos resultados. Los periodos no son una prueba externa.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gc
import json
import shutil
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from historial_desercion import (ROOT, OUT, SOURCE, KEY_SOURCE, YEAR, TARGET, load_panel,
                                 build_history, verify_temporal_invariance, sha256)
from mejorar_modelo_con_historial import (EXPERIMENT, THREADS, prepared, imputation_rules,
                                         feature_frame, measures)
from evaluar_historial_matricula import add_repeaters

RESULTS = OUT / "estabilidad_temporal_v1"
MODELS = RESULTS / "modelos"
MODELS.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def protocol(years):
    development, _, _ = prepared()
    levels = sorted(development["d_niv_mod"].unique().tolist())
    del development
    narrow = OUT / "validacion_historial_matricula_v1"
    chosen = read(narrow / "evaluacion_congelada_2019/seleccion_fijada_antes_2019.json")
    definitions = [
        ("LGBM_base31_31hojas", EXPERIMENT / "modelos"),
        ("LGBM_historia_31hojas", EXPERIMENT / "modelos"),
        (chosen["mejor_sin_repetidores"], narrow / "modelos"),
        (chosen["primario"], narrow / "modelos"),
    ]
    models = []
    for name, directory in definitions:
        path = directory / f"{name}_val2018.joblib"
        record = read(path.with_suffix(".json"))
        assert record["estado"] == "ok"
        bundle = joblib.load(path)
        assert bundle["especificacion"]["familia"] == "lightgbm"
        models.append({"nombre": name, "modelo2018": str(path.relative_to(ROOT)),
            "modelo2018_sha256": sha256(path), "iteraciones": int(bundle["iteraciones"]),
            "predictores": bundle["predictores"], "categoricas": bundle["categoricas"],
            "especificacion": bundle["especificacion"]})
    record = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "anios_evaluacion": years,
        "modalidades": levels, "inicio_train": 2015, "train_finaliza_en": "año evaluado menos uno",
        "parametros_e_iteraciones": "Fijos en desarrollo 2017–2018; no se utiliza parada con el año evaluado.",
        "modelos": models, "fuente_sha256": sha256(SOURCE), "claves_sha256": sha256(KEY_SOURCE),
        "codigo_historia_sha256": sha256(ROOT / "historial_desercion.py"),
        "sin_mezclar_EBA": True, "seleccion_usa_resultados_2020_2023": False,
        "2019_ya_explorado": True, "test_externo_independiente": False,
        "salvedad_2020_2022": "El diccionario indica promoción guiada en el tratamiento del egreso. Se conservan años separados y no se atribuye toda diferencia a los algoritmos.",
        "vintage": "La entrega es posterior a los años evaluados. Solo las dos versiones de matrícula/historial excluyen padrón, coordenadas, infraestructura y macroeconomía contemporáneas; ninguna acredita fechas originales de publicación.",
        "referencias": chosen["referencias"]}
    path = RESULTS / "protocolo_antes_evaluar.json"
    if path.exists():
        old = read(path)
        for key in ["anios_evaluacion", "modelos", "fuente_sha256", "claves_sha256", "codigo_historia_sha256"]:
            assert old[key] == record[key], "Cambió el protocolo: crear otra revisión explícita."
        return old
    write(path, record)
    return record


def history(panel, year, frozen):
    path = RESULTS / f"historial_hasta_{year}.joblib"
    if path.exists():
        saved = joblib.load(path)
        assert saved["fuente_sha256"] == frozen["fuente_sha256"]
        assert saved["codigo_historia_sha256"] == frozen["codigo_historia_sha256"]
        assert saved["verificacion"]["permutacion_target_ultimo_anio_sin_efecto"]
        return saved["datos"]
    # Ni siquiera se entregan al constructor las filas posteriores al año evaluado.
    past = panel.loc[panel[YEAR] <= year].copy()
    built, features = build_history(past)
    check = verify_temporal_invariance(past, built, features)
    write(RESULTS / f"verificacion_historia_{year}.json", check)
    if shutil.disk_usage(ROOT).free >= 2_000_000_000:
        joblib.dump({"datos": built, "variables_historia": features, "verificacion": check,
                     "fuente_sha256": frozen["fuente_sha256"], "codigo_historia_sha256": frozen["codigo_historia_sha256"]}, path, compress=3)
    return built


def summarize():
    rows = []
    for path in MODELS.glob("*.json"):
        record = read(path)
        if record.get("estado") == "ok":
            rows.append(record["metricas"])
    if not rows:
        return
    table = pd.DataFrame(rows).sort_values(["evaluacion", "RMSE_pp"])
    table.to_csv(RESULTS / "comparacion_por_anio.csv", sep=";", index=False, encoding="utf-8-sig")
    report = ["ESTABILIDAD TEMPORAL CON CONFIGURACIONES FIJAS", "",
              table[["modelo", "evaluacion", "n_train", "n", "R2", "MAE_pp", "RMSE_pp", "sesgo_pp"]].to_string(index=False), "",
              "Los parámetros e iteraciones provienen de desarrollo 2017–2018. El ajuste de cada año utiliza solo años anteriores.",
              "La modalidad se mantiene en secundaria; no se añaden filas de EBA para modificar la varianza del target.",
              "2020–2022 tienen salvedad de promoción guiada. Las métricas se interpretan por año y régimen.",
              "Son contrastes retrospectivos. No acreditan vintages ni una prueba externa independiente. No se vuelve a seleccionar usando estos resultados.", "",
              "Sustento: Roberts et al. (2017), validación con dependencia temporal: https://doi.org/10.1111/ecog.02881",
              "Ke et al. (2017), LightGBM: https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree",
              "Cueto, Felipe y León (2020), antecedentes de repetición: https://grade.org.pe/en/publicaciones/predictors-of-school-dropout-across-ethiopia-india-peru-and-vietnam/"]
    (RESULTS / "INFORME_ESTABILIDAD.txt").write_text("\n".join(report)+"\n", encoding="utf-8")
    print(table[["modelo", "evaluacion", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desde", type=int, choices=[2020, 2021, 2022, 2023], default=2020)
    parser.add_argument("--hasta", type=int, choices=[2020, 2021, 2022, 2023], default=2023)
    args = parser.parse_args()
    assert args.desde <= args.hasta
    years = list(range(args.desde, args.hasta+1))
    frozen = protocol(years)
    print("Configuraciones fijadas antes de cargar 2020–2023.", flush=True)
    pending_years = [year for year in years if not all((MODELS / f"{spec['nombre']}_eval{year}.json").exists() for spec in frozen["modelos"])]
    if not pending_years:
        summarize()
        return
    panel = load_panel(args.hasta)
    panel = panel.loc[panel["d_niv_mod"].isin(frozen["modalidades"])].copy()
    assert set(panel["d_niv_mod"].unique()) == set(frozen["modalidades"])
    for year in years:
        if year not in pending_years:
            continue
        data = add_repeaters(history(panel, year, frozen))
        train, test = data.loc[data[YEAR] < year], data.loc[data[YEAR] == year]
        assert train[YEAR].max() == year-1 and len(test) > 0
        assert set(test["d_niv_mod"].unique()) == set(frozen["modalidades"])
        for spec in frozen["modelos"]:
            stem = f"{spec['nombre']}_eval{year}"
            path = MODELS / (stem + ".json")
            if path.exists() and read(path).get("estado") == "ok":
                assert read(path)["modelo2018_sha256"] == spec["modelo2018_sha256"]
                print("Conservando " + stem, flush=True)
                continue
            previous = joblib.load(ROOT / spec["modelo2018"])
            assert sha256(ROOT / spec["modelo2018"]) == spec["modelo2018_sha256"]
            categorical, features = spec["categoricas"], spec["predictores"]
            rules = imputation_rules(train, categorical)
            vocabulary = {c: sorted(train[c].fillna(rules[c]).astype(str).unique().tolist()) for c in categorical}
            xt = feature_frame(train, features, categorical, rules, vocabulary)
            xv = feature_frame(test, features, categorical, rules, vocabulary)
            model = clone(previous["modelo"]).set_params(n_estimators=spec["iteraciones"])
            print(f"Ajustando {stem}: {len(train)} filas, {spec['iteraciones']} iteraciones fijadas.", flush=True)
            start = time.monotonic()
            with threadpool_limits(limits=THREADS):
                model.fit(xt, train[TARGET].to_numpy(), categorical_feature=categorical)
                raw = np.asarray(model.predict(xv), dtype=float)
            bundle = {"modelo": model, "predictores": features, "categoricas": categorical,
                      "vocabulario": vocabulary, "imputacion": rules, "especificacion": spec["especificacion"],
                      "ajuste": [2015, year-1], "evaluacion": year, "iteraciones_fijas_desde_2018": spec["iteraciones"]}
            joblib.dump(bundle, MODELS / (stem+".joblib"), compress=3)
            exported = test[["_fila_csv", "_fila", YEAR, "cod_mod", "anexo", "dsc_grado", TARGET, "total_alumnos", "hist_tiene_historia"]].copy()
            exported["modelo"] = spec["nombre"]
            exported["prediccion"] = np.clip(raw, 0, 1)
            exported.to_csv(MODELS / (stem+"_pred.csv.gz"), sep=";", index=False, compression="gzip")
            metric = {"modelo": spec["nombre"], "evaluacion": year, "n_train": len(train),
                      "n_predictoras": len(features), "iteraciones": spec["iteraciones"],
                      "segundos": time.monotonic()-start, **measures(test, raw)}
            write(path, {"estado": "ok", "metricas": metric, "modelo2018_sha256": spec["modelo2018_sha256"],
                         "fuente_sha256": frozen["fuente_sha256"], "parada_en_evaluacion": False})
            print(f"  R2 {metric['R2']:.5f}; RMSE {metric['RMSE_pp']:.5f}; MAE {metric['MAE_pp']:.5f} pp", flush=True)
            del xt, xv, model, previous, bundle, exported
            gc.collect()
        summarize()
        del data, train, test
        gc.collect()


if __name__ == "__main__":
    main()
