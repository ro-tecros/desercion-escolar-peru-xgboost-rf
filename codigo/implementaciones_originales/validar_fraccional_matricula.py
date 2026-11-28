"""Contraste de CrossEntropy con tasas continuas, manteniendo matrícula e historial."""
from pathlib import Path
import gc
import json
import sys
import traceback

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from mejorar_modelo_con_historial import prepared, fit_one, measures, FOLDS, THREADS, ALGORITHM_REFERENCES
from evaluar_historial_matricula import add_repeaters
from historial_desercion import OUT, YEAR

RESULTS = OUT / "validacion_fraccional_matricula_v1"
MODELS = RESULTS / "modelos"
MODELS.mkdir(parents=True, exist_ok=True)
CONTROL = "LGBM_historial_matricula_15hojas_repetidores"
CONTROL_DIR = OUT / "validacion_historial_matricula_v1/modelos"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    data, history, original = prepared()
    data = add_repeaters(data)
    config = {**original, "categoricas": ["d_niv_mod", "dsc_grado"]}
    config["predictores"] = config["categoricas"]+[YEAR, "total_alumnos", "repetidores_fraccion_actual", "repetidores_inconsistentes"]
    specs = [{"nombre": f"LGBM_fraccional_matricula_peso{alpha}", "familia": "lightgbm", "historia": True,
              "params": {"num_leaves": 15, "objective": "cross_entropy"},
              "alpha_matricula": alpha, "parada_solo_rmse": True} for alpha in [0., .5, 1.]]
    protocol = {"control": CONTROL, "cortes": FOLDS, "especificaciones": specs,
        "predictores_actuales": config["predictores"], "historia": history,
        "seleccion_usa_2019": False, "validacion_no_ponderada": True,
        "ponderacion_ajuste": "total_alumnos ** alpha; normalizada a media1; no se pondera la métrica de selección.",
        "objetivo_original_preservado": True, "no_binarizar_etiquetas": True,
        "regla": "Mismos15hojas, learning_rate, min_child_samples y regularización del control; se cambia pérdida y se contrastan tres ponderaciones.",
        "parada": "Solo RMSE del año de desarrollo; la entropía se conserva como diagnóstico.",
        "fuente_sha256": original["sha256_entrada"],
        "bibliografia": {"PapkeWooldridge1996": ALGORITHM_REFERENCES["fraccional"],
            "LightGBM_soft_labels": {"titulo": "LightGBM4.7.0 Parameters: cross_entropy", "url": "https://lightgbm.readthedocs.io/en/stable/Parameters.html#objective",
                "sustenta": "La función cross_entropy admite etiquetas continuas en0-1. No se utiliza la función binary, que exige0/1."}},
        "alcance": "Adaptación de cuasi-verosimilitud fraccional a boosting; no es el estimador lineal del artículo. Con alpha1 se favorecen matrículas grandes en el ajuste, manteniendo métricas por grupo y ponderadas separadas."}
    (RESULTS / "protocolo_antes_evaluacion.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    for spec in specs:
        for year in FOLDS:
            stem = f"{spec['nombre']}_val{year}"
            path = MODELS / (stem+".json")
            if path.exists():
                old = json.loads(path.read_text(encoding="utf-8"))
                if old.get("estado") == "ok":
                    assert old["especificacion"] == spec
                    print("Conservando " + stem, flush=True)
                    continue
                archive = MODELS / (stem+"_error_original.json")
                if not archive.exists():
                    archive.write_text(json.dumps({"estado": "error_original_archivado", "registro": old}, ensure_ascii=False, indent=2), encoding="utf-8")
            print("Ajustando " + stem, flush=True)
            try:
                with threadpool_limits(limits=THREADS):
                    bundle, metric, pred = fit_one(spec, year, data, history, config)
                assert len(bundle["predictores"]) == 47 and pred["prediccion"].between(0, 1).all()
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
    for name, directory in [(CONTROL, CONTROL_DIR)]+[(spec["nombre"], MODELS) for spec in specs]:
        frames = []
        for year in FOLDS:
            record = json.loads((directory / f"{name}_val{year}.json").read_text(encoding="utf-8"))
            assert record["estado"] == "ok"
            rows.append(record["metricas"])
            frames.append(pd.read_csv(directory / f"{name}_val{year}_pred.csv.gz", sep=";"))
        combined = pd.concat(frames, ignore_index=True)
        pooled.append({"modelo": name, **measures(combined, combined["prediccion"])})
    pd.DataFrame(rows).sort_values(["validacion", "RMSE_pp"]).to_csv(RESULTS / "comparacion_por_corte.csv", sep=";", index=False, encoding="utf-8-sig")
    ranking = pd.DataFrame(pooled).sort_values(["RMSE_pp", "MAE_pp"])
    ranking.to_csv(RESULTS / "comparacion_oof.csv", sep=";", index=False, encoding="utf-8-sig")
    print(ranking[["modelo", "R2", "RMSE_pp", "MAE_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
