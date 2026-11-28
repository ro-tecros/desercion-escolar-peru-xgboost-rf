"""Contrasta mezclas convexas fijas con el control, solo en desarrollo."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from familias_solicitadas_tesis import RESULTS, OLD, FOLDS, sha256, measures

WEIGHTS = [.1, .25, .5, .75]
CONTROL = "LGBM_fraccional_matricula_peso0.5"


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    root_protocol = json.loads((RESULTS / "protocolo_ronda1_antes_ajustes.json").read_text(encoding="utf-8"))
    candidates = root_protocol["candidatos"]
    folder = RESULTS / "mezclas_fijas"
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {"candidatos": [s["nombre"] for s in candidates], "pesos_candidato": WEIGHTS,
                "peso_control": "1-peso_candidato", "control": CONTROL, "cortes": FOLDS,
                "mezclas_predefinidas_antes_medicion": True, "no_usa_2019": True,
                "metrica_primaria": "RMSE por registro; exigir también MAE no mayor al control para elegibilidad",
                "referencia": "https://doi.org/10.1007/BF00117832",
                "alcance": "Combinaciones convexas fijas como candidatos; la selección se hace en desarrollo. No son pesos aprendidos fuera de muestra ni una evaluación externa independiente."}
    path = folder / "protocolo_antes_medir_mezclas.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        assert {k:v for k,v in previous.items() if k != "fecha_utc"} == protocol
    else:
        write(path, dict(protocol, fecha_utc=datetime.now(timezone.utc).isoformat()))
    controls = {}
    for year in FOLDS:
        controls[year] = pd.read_csv(OLD / f"validacion_fraccional_matricula_v1/modelos/{CONTROL}_val{year}_pred.csv.gz", sep=";")
    control_pooled = pd.concat(list(controls.values()), ignore_index=True)
    control_metrics = measures(control_pooled, control_pooled.prediccion)
    rows = [{"modelo": CONTROL, "familia": "control", "componente": CONTROL, "peso_candidato": 0.,
             "elegible_frente_control": True, **control_metrics}]
    cut_rows = []
    for spec in candidates:
        frames = {}
        for year in FOLDS:
            stem = RESULTS / "modelos" / f"{spec['nombre']}_val{year}"
            record = stem.parent / (stem.name + ".json")
            if record.exists() and json.loads(record.read_text(encoding="utf-8")).get("estado") == "ok":
                frame = pd.read_csv(stem.parent / (stem.name + "_pred.csv.gz"), sep=";")
                control = controls[year]
                assert np.array_equal(frame.fila_csv, control.fila_csv)
                assert np.allclose(frame.tasa_desercion, control.tasa_desercion, atol=1e-14, rtol=0)
                assert np.array_equal(frame.total_alumnos, control.total_alumnos)
                frames[year] = frame
        if len(frames) != len(FOLDS):
            continue
        for weight in [1.] + WEIGHTS:
            name = spec["nombre"] if weight == 1 else f"Mezcla_{spec['nombre']}_peso{weight}"
            pooled = []
            stable_rmse, stable_mae = True, True
            for year in FOLDS:
                frame = frames[year].copy()
                frame["prediccion"] = weight*frame.prediccion + (1-weight)*controls[year].prediccion
                frame["modelo"] = name
                metric = measures(frame, frame.prediccion)
                baseline = measures(controls[year], controls[year].prediccion)
                stable_rmse &= metric["RMSE_pp"] <= baseline["RMSE_pp"]
                stable_mae &= metric["MAE_pp"] <= baseline["MAE_pp"]
                cut_rows.append({"modelo": name, "validacion": year, **metric})
                pooled.append(frame)
            pooled = pd.concat(pooled, ignore_index=True)
            metric = measures(pooled, pooled.prediccion)
            eligible = metric["RMSE_pp"] < control_metrics["RMSE_pp"] and metric["MAE_pp"] <= control_metrics["MAE_pp"]
            rows.append({"modelo": name, "familia": spec["familia"] if weight == 1 else "mezcla",
                         "componente": spec["nombre"], "peso_candidato": weight,
                         "elegible_frente_control": eligible, "mejora_RMSE_ambos_cortes": stable_rmse,
                         "mejora_MAE_ambos_cortes": stable_mae, **metric})
            # Guardar las mezclas elegibles; las demás conservan sus métricas.
            if eligible and weight != 1:
                pooled.to_csv(folder / f"{name}_pred.csv.gz", sep=";", index=False, compression="gzip")
    ranking = pd.DataFrame(rows).sort_values(["RMSE_pp", "MAE_pp"])
    ranking.to_csv(folder / "comparacion_oof.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(cut_rows).to_csv(folder / "comparacion_por_corte.csv", sep=";", index=False, encoding="utf-8-sig")
    valid = ranking.loc[ranking.elegible_frente_control & ~ranking.modelo.eq(CONTROL)]
    write(folder / "estado_mejora_desarrollo.json", {"fecha_utc": datetime.now(timezone.utc).isoformat(),
              "candidatos_terminados": sum(r["peso_candidato"] == 1 for r in rows),
              "combinaciones_elegibles": len(valid), "hay_mejora_conjunta": not valid.empty,
              "mejor_elegible": valid.iloc[0].dropna().to_dict() if not valid.empty else None,
              "control": control_metrics, "limite": "Selección exploratoria dentro de desarrollo; no prueba nueva en 2019."})
    print(ranking[["modelo", "R2", "RMSE_pp", "MAE_pp", "elegible_frente_control"]].head(12).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
