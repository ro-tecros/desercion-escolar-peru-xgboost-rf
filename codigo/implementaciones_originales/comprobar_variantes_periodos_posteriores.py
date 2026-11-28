"""Contrasta en2020–2023 las variantes elegidas solo con2017–2018.

Se evalúan ambas ganadoras de desarrollo, con independencia del resultado2019.
Se reutiliza la historia ya verificada; no se cambian los16ajustes originales.
"""
from pathlib import Path
from datetime import datetime, timezone
import gc
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from historial_desercion import ROOT, OUT, SOURCE, KEY_SOURCE, YEAR, TARGET, sha256
from mejorar_modelo_con_historial import imputation_rules, feature_frame, measures, THREADS
from evaluar_historial_matricula import add_repeaters
from composicion_matricula import augment

ORIGINAL = OUT / "estabilidad_temporal_v1"
RESULTS = OUT / "estabilidad_variantes_matricula_v1"
MODELS = RESULTS / "modelos"
MODELS.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def freeze():
    original = read(ORIGINAL / "protocolo_antes_evaluar.json")
    models = []
    for scenario in ["composicion", "fraccional"]:
        directory = OUT / f"validacion_{scenario}_matricula_v1"
        selected = read(directory / "evaluacion_congelada_2019/seleccion_fijada_antes_2019.json")
        name = selected["primario"]
        path = directory / "modelos" / f"{name}_val2018.joblib"
        previous = joblib.load(path)
        models.append({"nombre": name, "escenario": scenario, "modelo2018": str(path.relative_to(ROOT)),
            "modelo2018_sha256": sha256(path), "iteraciones": int(previous["iteraciones"]),
            "predictores": previous["predictores"], "categoricas": previous["categoricas"],
            "especificacion": previous["especificacion"]})
    protocol = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "modelos": models,
        "anios_evaluacion": [2020, 2021, 2022, 2023], "inicio_train": 2015,
        "modalidades": original["modalidades"], "fuente_sha256": sha256(SOURCE), "claves_sha256": sha256(KEY_SOURCE),
        "codigo_historia_sha256": original["codigo_historia_sha256"], "seleccion_usa_2019": False,
        "regla": "Evaluar ambas variantes ganadoras de2017–2018 aunque2019no confirme. Parámetros e iteraciones fijos; ajuste hasta el año previo sin parada con el año evaluado.",
        "historia_reutilizada": str(ORIGINAL.relative_to(ROOT)),
        "control_reutilizado": "Los cuatro modelos anteriores se comparan con sus exportaciones sin volver a entrenarlos.",
        "limites": "Contraste retrospectivo.2020–2022tienen salvedad de promoción guiada. No se acreditan vintages ni disponibilidad histórica de las publicaciones.",
        "bibliografia": {"Roberts2017": "https://doi.org/10.1111/ecog.02881",
                        "PapkeWooldridge1996": "https://doi.org/10.1002/(SICI)1099-1255(199611)11:6%3C619::AID-JAE418%3E3.0.CO;2-1",
                        "MINEDU2024": "https://repositorio.minedu.gob.pe/handle/20.500.12799/10990"}}
    path = RESULTS / "protocolo_antes_evaluar.json"
    if path.exists():
        saved = read(path)
        for key in ["modelos", "anios_evaluacion", "fuente_sha256", "claves_sha256", "codigo_historia_sha256"]:
            assert saved[key] == protocol[key]
        return saved
    write(path, protocol)
    return protocol


def summarize():
    records = []
    for path in MODELS.glob("*.json"):
        record = read(path)
        if record.get("estado") == "ok":
            records.append(record["metricas"])
    if not records:
        return
    extra = pd.DataFrame(records)
    extra.to_csv(RESULTS / "resultados_variantes.csv", sep=";", index=False, encoding="utf-8-sig")
    controls = pd.read_csv(ORIGINAL / "comparacion_por_anio.csv", sep=";")
    combined = pd.concat([controls, extra], ignore_index=True).sort_values(["evaluacion", "RMSE_pp"])
    combined.to_csv(RESULTS / "comparacion_por_anio.csv", sep=";", index=False, encoding="utf-8-sig")
    lines = ["VARIANTES DE MATRÍCULA EN PERIODOS POSTERIORES", "",
        combined[["modelo", "evaluacion", "n", "R2", "MAE_pp", "RMSE_pp"]].round(6).to_string(index=False), "",
        "Las dos variantes se eligieron con2017–2018. El resultado2019no determina qué variante se evalúa en años posteriores.",
        "Cada ajuste usa años previos y mantiene iteraciones y parámetros. El objetivo, la modalidad y las cohortes se conservan.",
        "La historia procede de las cachés temporales verificadas. Los controles originales no se vuelven a ajustar.",
        "La respuesta fraccional usa la misma potencia de matrícula elegida en desarrollo, normalizada a media1 al ajustar. Las métricas principales siguen sin ponderar.",
        "Las diferencias por año y las salvedades de publicación/promoción guiada se mantienen. No se elige con estos periodos un nuevo hiperparámetro.",
        "https://doi.org/10.1111/ecog.02881", "https://repositorio.minedu.gob.pe/handle/20.500.12799/10990"]
    (RESULTS / "INFORME_ESTABILIDAD_VARIANTES.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(extra[["modelo", "evaluacion", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    protocol = freeze()
    print("Fijadas ambas variantes antes de medir sus resultados posteriores.", flush=True)
    for year in protocol["anios_evaluacion"]:
        if all((MODELS / f"{spec['nombre']}_eval{year}.json").exists() for spec in protocol["modelos"]):
            continue
        cached = joblib.load(ORIGINAL / f"historial_hasta_{year}.joblib")
        assert cached["fuente_sha256"] == protocol["fuente_sha256"]
        assert cached["codigo_historia_sha256"] == protocol["codigo_historia_sha256"]
        assert cached["verificacion"]["permutacion_target_ultimo_anio_sin_efecto"]
        data = cached["datos"]
        original_index, original_y = data.index.copy(), data[TARGET].to_numpy(copy=True)
        data = augment(add_repeaters(data))
        assert data.index.equals(original_index) and np.array_equal(data[TARGET], original_y)
        assert data[YEAR].max() == year and set(data["d_niv_mod"].unique()) == set(protocol["modalidades"])
        train, test = data.loc[data[YEAR] < year], data.loc[data[YEAR] == year]
        assert train[YEAR].max() == year-1 and test.index.is_unique
        for spec in protocol["modelos"]:
            stem = f"{spec['nombre']}_eval{year}"
            path = MODELS / (stem+".json")
            if path.exists() and read(path).get("estado") == "ok":
                assert read(path)["modelo2018_sha256"] == spec["modelo2018_sha256"]
                print("Conservando " + stem, flush=True)
                continue
            previous = joblib.load(ROOT / spec["modelo2018"])
            assert sha256(ROOT / spec["modelo2018"]) == spec["modelo2018_sha256"]
            features, categorical = spec["predictores"], spec["categoricas"]
            assert not set(features) & {TARGET, "desertores", "retiro", "repetidor", "cod_mod", "anexo", "d_estado", "d_gestion", "d_dpto"}
            rules = imputation_rules(train, categorical)
            vocabulary = {c: sorted(train[c].fillna(rules[c]).astype(str).unique().tolist()) for c in categorical}
            xt, xv = feature_frame(train, features, categorical, rules, vocabulary), feature_frame(test, features, categorical, rules, vocabulary)
            model = clone(previous["modelo"]).set_params(n_estimators=spec["iteraciones"])
            kwargs = {"categorical_feature": categorical}
            if "alpha_matricula" in spec["especificacion"]:
                weights = np.power(train["total_alumnos"].to_numpy(dtype=float), spec["especificacion"]["alpha_matricula"])
                kwargs["sample_weight"] = weights/weights.mean()
            print(f"Ajustando {stem}: {len(train)} filas, {spec['iteraciones']} iteraciones fijas.", flush=True)
            start = time.monotonic()
            with threadpool_limits(limits=THREADS):
                model.fit(xt, train[TARGET].to_numpy(), **kwargs)
                raw = np.asarray(model.predict(xv), dtype=float)
            bundle = {"modelo": model, "predictores": features, "categoricas": categorical, "imputacion": rules,
                "vocabulario": vocabulary, "especificacion": spec["especificacion"], "ajuste": [2015, year-1],
                "evaluacion": year, "iteraciones_fijas_desde2018": spec["iteraciones"]}
            joblib.dump(bundle, MODELS / (stem+".joblib"), compress=3)
            export = test[["_fila_csv", "_fila", YEAR, "cod_mod", "anexo", "dsc_grado", TARGET, "total_alumnos", "hist_tiene_historia"]].copy()
            export["modelo"] = spec["nombre"]
            export["prediccion"] = np.clip(raw, 0, 1)
            export.to_csv(MODELS / (stem+"_pred.csv.gz"), sep=";", index=False, compression="gzip")
            metric = {"modelo": spec["nombre"], "evaluacion": year, "n_train": len(train), "n_predictoras": len(features),
                "iteraciones": spec["iteraciones"], "segundos": time.monotonic()-start, **measures(test, raw)}
            write(path, {"estado": "ok", "metricas": metric, "fuente_sha256": protocol["fuente_sha256"],
                         "modelo2018_sha256": spec["modelo2018_sha256"], "parada_en_evaluacion": False})
            print(f"  R2 {metric['R2']:.5f}; RMSE {metric['RMSE_pp']:.5f}; MAE {metric['MAE_pp']:.5f} pp", flush=True)
            del xt, xv, previous, bundle, model, export
            gc.collect()
        summarize()
        del data, train, test, cached
        gc.collect()
    summarize()


if __name__ == "__main__":
    main()
