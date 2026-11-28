"""Contraste sin padrón posterior, infraestructura contemporánea ni macro contemporánea.

Emisión simulada al cierre de t, antes de conocer la matrícula de t+1.
Mantiene las limitaciones de vintage de la entrega y no certifica un sistema ex ante.
"""

from pathlib import Path
import gc
import json
import sys
import traceback

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from mejorar_modelo_con_historial import prepared, fit_one, measures, FOLDS, THREADS, ALGORITHM_REFERENCES
from historial_desercion import OUT, ROOT, REFERENCES


RESULTS = OUT / "validacion_historial_matricula_v1"
MODELS = RESULTS / "modelos"
MODELS.mkdir(parents=True, exist_ok=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    data, history, original = prepared()
    data["repetidores_fraccion_actual"] = data["repetidor"] / data["total_alumnos"]
    inconsistent = data["repetidores_fraccion_actual"].gt(1)
    # Una incoherencia se señala y queda ausente en la variable; no se elimina la fila.
    data.loc[inconsistent, "repetidores_fraccion_actual"] = float("nan")
    data["repetidores_inconsistentes"] = inconsistent.astype("int8")
    variants = []
    for current_repeat in [False, True]:
        for leaves in [15, 31]:
            name = f"LGBM_historial_matricula_{leaves}hojas" + ("_repetidores" if current_repeat else "")
            variants.append({"nombre": name, "familia": "lightgbm", "historia": True,
                             "params": {"num_leaves": leaves, "objective": "regression"},
                             "repetidores_actuales": current_repeat})
    protocol = {
        "emision_simulada": "Cierre del año t; antes de observar matrícula de t+1.",
        "categoricas": ["d_niv_mod", "dsc_grado"], "numericas_actuales": ["año", "total_alumnos"],
        "historia": history, "cortes": FOLDS, "test2019_para_seleccionar": False,
        "variantes": variants, "filas_repetidores_inconsistentes": int(inconsistent.sum()),
        "exclusiones": "Se excluyen los atributos administrativos del padrón, las coordenadas, las variables nacionales y la infraestructura contemporánea.",
        "repetidores_actuales": "Experimento separado: la definición B54 y B59 del diccionario describe repetición del grado actual; se infiere que el hecho puede conocerse al matricular. Su publicación histórica no está acreditada.",
        "no_usar_actuales": ["desertores", "tasa_desercion", "hubo_desercion", "retiro"],
        "limite": "La entrega se extrajo después de los años estudiados y no incluye vintages originales. El contraste reduce dependencia de información posterior, pero no demuestra disponibilidad de publicaciones en cada fecha histórica.",
        "fuente_definiciones": {"archivo": "Hoja de cálculo sin título.xlsx", "hoja": "Hoja 1", "celdas": "B54,B59",
                                "sha256": "7d9c86ba91ae21a28df9af26eb7637a54201ab3fd156961d82ae2dccea1c509f"},
        "bibliografia": {**REFERENCES, **ALGORITHM_REFERENCES,
            "CuetoFelipeLeon2020": {"titulo": "Predictors of school dropout across Ethiopia, India, Peru and Vietnam",
                "autores": "Cueto, S.; Felipe, C.; León, J.", "anio": 2020,
                "url": "https://grade.org.pe/en/publicaciones/predictors-of-school-dropout-across-ethiopia-india-peru-and-vietnam/",
                "sustenta": "Antecedente longitudinal de asociación entre repetición de grado y deserción en Perú; motiva el contraste separado, pero no demuestra causalidad, disponibilidad histórica de la entrega ni mejora de predicción de tasas agregadas."},
            "KapoorNarayanan2023": {"titulo": "Leakage and the reproducibility crisis in machine-learning-based science",
                                    "autores": "Kapoor, S.; Narayanan, A.", "anio": 2023,
                                    "url": "https://doi.org/10.1016/j.patter.2023.100804",
                                    "sustenta": "Revisar fugas más allá de la partición, documentar procedencia y disponibilidad de las entradas."}},
    }
    (RESULTS / "protocolo_antes_evaluacion.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    for spec in variants:
        config = original.copy()
        config["categoricas"] = ["d_niv_mod", "dsc_grado"]
        config["predictores"] = config["categoricas"] + ["año", "total_alumnos"]
        if spec["repetidores_actuales"]:
            config["predictores"] += ["repetidores_fraccion_actual", "repetidores_inconsistentes"]
        for year in FOLDS:
            stem = f"{spec['nombre']}_val{year}"
            path = MODELS / (stem + ".json")
            if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("estado") == "ok":
                print("Conservando " + stem, flush=True)
                continue
            print("Ajustando " + stem, flush=True)
            try:
                with threadpool_limits(limits=THREADS):
                    bundle, metric, pred = fit_one(spec, year, data, history, config)
                expected = set(config["predictores"] + history)
                assert set(bundle["predictores"]) == expected
                assert not expected & {"d_estado", "d_gestion", "d_dpto", "nlat_ie", "nlong_ie", "retiro", "desertores", "tasa_desercion", "cod_mod", "anexo"}
                bundle["escenario"] = protocol["emision_simulada"]
                bundle["vintage_historico_acreditado"] = False
                joblib.dump(bundle, MODELS / (stem + ".joblib"), compress=3)
                pred.to_csv(MODELS / (stem + "_pred.csv.gz"), sep=";", index=False, compression="gzip")
                path.write_text(json.dumps({"estado": "ok", "especificacion": spec, "metricas": metric},
                                           ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
                print(f"  R2 {metric['R2']:.5f}; RMSE {metric['RMSE_pp']:.5f}; MAE {metric['MAE_pp']:.5f} pp", flush=True)
                del bundle, pred
            except Exception as exc:
                path.write_text(json.dumps({"estado": "error", "especificacion": spec, "error": str(exc),
                                           "detalle": traceback.format_exc()}, ensure_ascii=False, indent=2), encoding="utf-8")
                print("Error guardado para corregir: " + str(exc), flush=True)
            gc.collect()
    records = []
    for path in MODELS.glob("*.json"):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r.get("estado") == "ok":
            records.append(r["metricas"])
    if records:
        table = pd.DataFrame(records).sort_values(["validacion", "RMSE_pp"])
        table.to_csv(RESULTS / "comparacion_por_corte.csv", sep=";", encoding="utf-8-sig", index=False)
        pooled = []
        for name, group in table.groupby("modelo", sort=False):
            if set(group["validacion"]) == set(FOLDS):
                pred = pd.concat([pd.read_csv(MODELS / f"{name}_val{year}_pred.csv.gz", sep=";") for year in FOLDS])
                pooled.append({"modelo": name, **measures(pred, pred["prediccion"])})
        if pooled:
            pd.DataFrame(pooled).sort_values("RMSE_pp").to_csv(RESULTS / "comparacion_oof.csv", sep=";", encoding="utf-8-sig", index=False)
        print(table[["modelo", "validacion", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
