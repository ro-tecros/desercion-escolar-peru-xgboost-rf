"""Ablación de composición de matrícula: mismos cortes, LightGBM15 e historial."""
from pathlib import Path
import gc
import json
import sys
import traceback

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from mejorar_modelo_con_historial import prepared, fit_one, measures, FOLDS, THREADS
from evaluar_historial_matricula import add_repeaters
from composicion_matricula import augment, prepare, FEATURES
from historial_desercion import OUT, YEAR

RESULTS = OUT / "validacion_composicion_matricula_v1"
MODELS = RESULTS / "modelos"
MODELS.mkdir(parents=True, exist_ok=True)
CONTROL = "LGBM_historial_matricula_15hojas_repetidores"
CONTROL_DIR = OUT / "validacion_historial_matricula_v1/modelos"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    data, history, original = prepared()
    data = augment(add_repeaters(data))
    evidence = {k: v for k, v in prepare(2018).items() if k != "datos"}
    specs = [
        {"nombre": "LGBM_matricula_composicion15", "familia": "lightgbm", "historia": True,
         "params": {"num_leaves": 15, "objective": "regression"}, "variables_nuevas": FEATURES[:1]},
        {"nombre": "LGBM_matricula_desglose15", "familia": "lightgbm", "historia": True,
         "params": {"num_leaves": 15, "objective": "regression"}, "variables_nuevas": FEATURES},
    ]
    protocol = {"control": CONTROL, "cortes": FOLDS, "especificaciones": specs,
                "historia": history, "seleccion_usa_2019": False, "fuente_composicion": evidence,
                "regla": "Mantener algoritmo, regla de parada, 15 hojas y cohortes del control; cambiar solo las entradas de composición.",
                "alcance": "Desarrollo retrospectivo con composición contemporánea de matrícula y repetición. El desglose por sexo es una adaptación local que debe probarse; no acredita disponibilidad histórica ni causalidad."}
    (RESULTS / "protocolo_antes_evaluacion.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    for spec in specs:
        config = {**original, "categoricas": ["d_niv_mod", "dsc_grado"]}
        config["predictores"] = config["categoricas"]+[YEAR, "total_alumnos", "repetidores_fraccion_actual", "repetidores_inconsistentes"]+spec["variables_nuevas"]
        for year in FOLDS:
            stem = f"{spec['nombre']}_val{year}"
            path = MODELS / (stem+".json")
            if path.exists():
                old = json.loads(path.read_text(encoding="utf-8"))
                if old.get("estado") == "ok":
                    assert old["especificacion"] == spec
                    print("Conservando " + stem, flush=True)
                    continue
            print("Ajustando " + stem, flush=True)
            try:
                with threadpool_limits(limits=THREADS):
                    bundle, metric, pred = fit_one(spec, year, data, history, config)
                assert len(bundle["predictores"]) in [48, 51]
                bundle["fuente_composicion"] = evidence
                joblib.dump(bundle, MODELS / (stem+".joblib"), compress=3)
                pred.to_csv(MODELS / (stem+"_pred.csv.gz"), sep=";", index=False, compression="gzip")
                path.write_text(json.dumps({"estado": "ok", "especificacion": spec, "metricas": metric}, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"  R2 {metric['R2']:.5f}; RMSE {metric['RMSE_pp']:.5f}; MAE {metric['MAE_pp']:.5f} pp", flush=True)
                del bundle, pred
            except Exception as exc:
                path.write_text(json.dumps({"estado": "error", "error": str(exc), "detalle": traceback.format_exc(), "especificacion": spec}, ensure_ascii=False, indent=2), encoding="utf-8")
                raise
            gc.collect()
    rows, pooled = [], []
    all_names = [(CONTROL, CONTROL_DIR)]+[(s["nombre"], MODELS) for s in specs]
    for name, directory in all_names:
        frames = []
        for year in FOLDS:
            record = json.loads((directory / f"{name}_val{year}.json").read_text(encoding="utf-8"))
            assert record["estado"] == "ok"
            rows.append(record["metricas"])
            frames.append(pd.read_csv(directory / f"{name}_val{year}_pred.csv.gz", sep=";"))
        frame = pd.concat(frames, ignore_index=True)
        pooled.append({"modelo": name, **measures(frame, frame["prediccion"])})
    pd.DataFrame(rows).sort_values(["validacion", "RMSE_pp"]).to_csv(RESULTS / "comparacion_por_corte.csv", sep=";", index=False, encoding="utf-8-sig")
    ranking = pd.DataFrame(pooled).sort_values(["RMSE_pp", "MAE_pp"])
    ranking.to_csv(RESULTS / "comparacion_oof.csv", sep=";", index=False, encoding="utf-8-sig")
    print(ranking[["modelo", "R2", "RMSE_pp", "MAE_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
