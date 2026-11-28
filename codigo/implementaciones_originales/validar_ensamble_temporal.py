"""Pesos convexos con predicciones temporales guardadas, sin reentrenar ni leer 2019."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CV = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126/validacion_historial_v1"
OUT = CV.parent / "ensamble_temporal_v1"
OUT.mkdir(parents=True, exist_ok=True)
COMPONENTS = ["LGBM_historia_31hojas", "XGB_historia_d4", "HistGBM_historia_31hojas"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(year):
    xs, hashes = [], {}
    y, cohort = None, None
    for name in COMPONENTS:
        path = CV / "modelos" / f"{name}_val{year}_pred.csv.gz"
        record = json.loads(path.with_name(f"{name}_val{year}.json").read_text(encoding="utf-8"))
        assert record["estado"] == "ok"
        frame = pd.read_csv(path, sep=";").sort_values("fila_csv").set_index("fila_csv")
        assert frame.index.is_unique and frame["año"].eq(year).all()
        if y is None:
            y, cohort = frame["tasa_desercion"].to_numpy(), frame[["año", "tasa_desercion", "total_alumnos"]]
        else:
            assert frame.index.equals(cohort.index)
            assert np.array_equal(y, frame["tasa_desercion"].to_numpy())
        xs.append(frame["prediccion"].to_numpy())
        hashes[name] = sha(path)
    matrix = np.column_stack(xs)
    assert np.isfinite(matrix).all() and np.all((matrix >= 0) & (matrix <= 1))
    return cohort, y, matrix, hashes


def metrics(y, p):
    e = p - y
    return {"R2": float(1 - np.sum(e*e)/np.sum((y-y.mean())**2)), "RMSE_pp": float(100*np.sqrt(np.mean(e*e))),
            "MAE_pp": float(100*np.mean(np.abs(e))), "sesgo_pp": float(100*e.mean())}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a17, y17, x17, hashes17 = load(2017)
    rows = []
    for first in range(5):
        for second in range(5-first):
            w = np.array([first, second, 4-first-second], dtype=float)/4
            rows.append({**dict(zip(COMPONENTS, w)), **metrics(y17, x17 @ w)})
    candidates = pd.DataFrame(rows).sort_values(["RMSE_pp", "MAE_pp"])
    baseline17 = metrics(y17, x17[:, 0])
    chosen = candidates.loc[candidates["MAE_pp"] <= baseline17["MAE_pp"] + 1e-12].iloc[0]
    weights = chosen[COMPONENTS].to_numpy(dtype=float)
    assert np.all(weights >= 0) and weights.sum() == 1
    selection = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "pesos": dict(zip(COMPONENTS, weights.tolist())),
        "criterio": "Menor RMSE en 2017 sujeto a MAE no peor que LGBM31; rejilla de 15 pesos convexos en pasos de 0,25.",
        "predicciones2017_sha256": hashes17, "usa_2019": False,
        "2018_ya_explorado": True, "alcance": "Contraste de desarrollo. Las arquitecturas ya se estudiaron en 2018; los pesos nuevos se calculan solo con 2017, y no constituyen una validación externa.",
        "bibliografia": {"Breiman1996": {"titulo": "Stacked regressions", "doi": "10.1007/BF00117832",
            "url": "https://statistics.berkeley.edu/sites/default/files/tech-reports/367.pdf",
            "sustenta": "Combinar predicciones de validación con coeficientes no negativos; aquí se agrega suma uno y selección cronológica."}}}
    path = OUT / "pesos_elegidos_solo_2017.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        assert old["pesos"] == selection["pesos"] and old["predicciones2017_sha256"] == hashes17
    else:
        path.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    candidates.to_csv(OUT / "rejilla_2017.csv", sep=";", index=False, encoding="utf-8-sig")
    a18, y18, x18, hashes18 = load(2018)
    records = []
    for year, cohort, y, matrix in [(2017, a17, y17, x17), (2018, a18, y18, x18)]:
        for name, p in [(COMPONENTS[0], matrix[:, 0]), ("Ensamble_pesos2017", matrix @ weights)]:
            records.append({"modelo": name, "validacion": year, "n": len(y), **metrics(y, p)})
        exported = cohort.copy()
        exported["prediccion"] = matrix @ weights
        exported.to_csv(OUT / f"predicciones_ensamble_{year}.csv.gz", sep=";", compression="gzip")
    table = pd.DataFrame(records)
    table.to_csv(OUT / "comparacion_por_corte.csv", sep=";", index=False, encoding="utf-8-sig")
    control18, mixed18 = table.loc[table["validacion"].eq(2018)].to_dict("records")
    decision = {"pesos": selection["pesos"], "metricas": records,
               "mejora_2018_RMSE_y_MAE": mixed18["RMSE_pp"] < control18["RMSE_pp"] and mixed18["MAE_pp"] <= control18["MAE_pp"],
               "delta_R2_2018": mixed18["R2"]-control18["R2"],
               "ganancia_RMSE_2018_pp": control18["RMSE_pp"]-mixed18["RMSE_pp"],
               "predicciones2018_sha256": hashes18, "ningun_ajuste_nuevo": True, "2019_leido": False}
    (OUT / "resultado_ensamble_desarrollo.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    report = ["CONTRASTE DE ENSAMBLE TEMPORAL", "", json.dumps(selection["pesos"], ensure_ascii=False),
              table.to_string(index=False), "", selection["alcance"],
              "Se conserva el resultado aunque no mejore. No se consultó 2019 y no se cambió el objetivo.",
              "Sustento: Breiman (1996), https://doi.org/10.1007/BF00117832"]
    (OUT / "INFORME_ENSAMBLE.txt").write_text("\n".join(report)+"\n", encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    print(json.dumps({k: v for k, v in decision.items() if k not in {"metricas", "predicciones2018_sha256"}}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
