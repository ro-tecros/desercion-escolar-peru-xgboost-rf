"""Ciclos reproducibles y reanudables, sin volver a ajustar experimentos completos."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from familias_solicitadas_tesis import RESULTS, ROOT, OLD, FOLDS, REFERENCES, THREADS, load_development, specs, fit_candidate, predict, sha256, measures, YEAR


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def freeze():
    RESULTS.mkdir(parents=True, exist_ok=True)
    protocol = {"version": 1, "candidatos": specs(), "cortes": FOLDS,
                "eda_sha256": sha256(ROOT / "resultados_exploracion_20261126/manifest_exploracion_actual.json"),
                "respuesta_y_unidad_preservadas": True, "todas_las_filas_validacion": True,
                "2019_2023_ya_explorados": True, "seleccion_solo_desarrollo_2017_2018": True,
                "criterio_mejora": "Menor RMSE y MAE no mayor que LGBM_fraccional_matricula_peso0.5 en idénticas filas OOF; R2 convencional; estabilidad de los dos cortes y remuestreo por servicio aparte.",
                "control": "LGBM_fraccional_matricula_peso0.5", "referencias": REFERENCES,
                "aislamiento": "Detectores ajustados solo con X de entrenamiento. No se eliminan filas de validación ni se identifica como error una tasa alta válida.",
                "interpretacion_sbm": "SVM; SVR para respuesta continua y OneClassSVM como apoyo a regresión.",
                "limitaciones": "No acredita fecha histórica de publicación; SVR exacto y detector OneClassSVM usan representantes uniformes de entrenamiento por coste; Nyström y Twin emplean todas las filas en un mapa finito."}
    path = RESULTS / "protocolo_ronda1_antes_ajustes.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        assert {k:v for k,v in existing.items() if k != "fecha_utc"} == protocol
    else:
        write(path, dict(protocol, fecha_utc=datetime.now(timezone.utc).isoformat()))
    return path


def summarize():
    rows, pooled = [], []
    for spec in specs():
        frames = []
        for year in FOLDS:
            stem = RESULTS / "modelos" / f"{spec['nombre']}_val{year}"
            path = stem.parent / (stem.name + ".json")
            if path.exists():
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("estado") == "ok":
                    rows.append(record["metricas"])
                    frames.append(pd.read_csv(stem.parent / (stem.name + "_pred.csv.gz"), sep=";"))
        if len(frames) == len(FOLDS):
            pred = pd.concat(frames, ignore_index=True)
            pooled.append({"modelo": spec["nombre"], "familia": spec["familia"], **measures(pred, pred.prediccion)})
    if rows:
        pd.DataFrame(rows).sort_values(["validacion", "RMSE_pp"]).to_csv(RESULTS / "comparacion_por_corte.csv", sep=";", index=False, encoding="utf-8-sig")
    if pooled:
        control = []
        for year in FOLDS:
            control.append(pd.read_csv(OLD / f"validacion_fraccional_matricula_v1/modelos/LGBM_fraccional_matricula_peso0.5_val{year}_pred.csv.gz", sep=";"))
        control = pd.concat(control, ignore_index=True)
        pooled.append({"modelo": "LGBM_fraccional_matricula_peso0.5", "familia": "control", **measures(control, control.prediccion)})
        ranking = pd.DataFrame(pooled).sort_values("RMSE_pp")
        ranking.to_csv(RESULTS / "comparacion_oof.csv", sep=";", index=False, encoding="utf-8-sig")
        print(ranking[["modelo", "R2", "RMSE_pp", "MAE_pp"]].head(12).to_string(index=False), flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--familias", default="rf,extra,svr_lineal,svr_exacto,svr_nystroem,twin,anomalias")
    parser.add_argument("--resumir", action="store_true")
    args = parser.parse_args()
    protocol = freeze()
    (RESULTS / "modelos").mkdir(exist_ok=True)
    if args.resumir:
        summarize()
        return
    data, features, config = load_development()
    selected = [s for s in specs() if s["familia"] in args.familias.split(",")]
    for spec in selected:
        for year in FOLDS:
            stem = RESULTS / "modelos" / f"{spec['nombre']}_val{year}"
            path = stem.parent / (stem.name + ".json")
            if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("estado") == "ok":
                print("Conservando " + stem.name, flush=True)
                continue
            print("Ajustando " + stem.name, flush=True)
            start = time.monotonic()
            try:
                with threadpool_limits(limits=THREADS):
                    bundle, prediction, metric = fit_candidate(data, features, spec, year)
                    bundle["sha256_fuente"] = config["sha256_entrada"]
                    bundle["sha256_protocolo"] = sha256(protocol)
                    bundle_path = stem.parent / (stem.name + ".joblib")
                    joblib.dump(bundle, bundle_path, compress=3)
                    actual = predict(joblib.load(bundle_path), data.loc[data[YEAR].eq(year)])
                difference = float(np.max(np.abs(actual-prediction.prediccion)))
                assert difference < 1e-10, difference
                prediction.to_csv(stem.parent / (stem.name + "_pred.csv.gz"), sep=";", index=False, compression="gzip")
                metric.update({"modelo": spec["nombre"], "familia": spec["familia"], "validacion": year, "segundos": time.monotonic()-start})
                write(path, {"estado": "ok", "especificacion": spec, "metricas": metric, "recarga_max_diferencia": difference,
                             "protocolo_sha256": sha256(protocol)})
                print(f"  R2 {metric['R2']:.6f}; RMSE {metric['RMSE_pp']:.6f}; MAE {metric['MAE_pp']:.6f}; segundos {metric['segundos']:.1f}", flush=True)
                del bundle, actual, prediction
            except Exception as exc:
                write(path, {"estado": "error", "especificacion": spec, "error": str(exc), "detalle": traceback.format_exc()})
                raise
            gc.collect()
        # Solo la instancia que termina una familia escribe el resumen bajo
        # petición explícita; dos procesos no reescriben simultáneamente tablas.
    print("Bloque terminado; checkpoints guardados.", flush=True)


if __name__ == "__main__":
    main()
