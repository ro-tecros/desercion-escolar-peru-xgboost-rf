"""Verificación independiente de exportaciones y bootstrap pareado, sin ajustar modelos.

No importa helpers de modelado. Los intervalos condicionan en modelos y año 2019.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "resultados_modelamiento_s2/train_2015_2018_test_2019"
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
FINAL = OUT / "validacion_historial_v1/evaluacion_congelada_2019_piloto_boosting"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    global FINAL
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--escenario", choices=["boosting", "matricula", "completa", "composicion", "fraccional"], default="boosting")
    args = parser.parse_args()
    if args.escenario == "matricula":
        FINAL = OUT / "validacion_historial_matricula_v1/evaluacion_congelada_2019"
    elif args.escenario == "completa":
        FINAL = OUT / "validacion_historial_v1/evaluacion_congelada_2019"
    elif args.escenario in {"composicion", "fraccional"}:
        FINAL = OUT / ("validacion_"+args.escenario+"_matricula_v1/evaluacion_congelada_2019")
    result = json.loads((FINAL / "resultado_mejora.json").read_text(encoding="utf-8"))
    selected = json.loads((FINAL / "seleccion_fijada_antes_2019.json").read_text(encoding="utf-8"))
    protected = json.loads((BASE / "evaluacion_alternativas_20261126/seleccion_congelada_antes_test.json").read_text(encoding="utf-8"))["protegidos"]
    assert digest(ROOT / "df_combined_2015_2023.csv") == protected["datos"] == selected["fuente_sha256"]
    assert digest(ROOT / "modelamiento S2.ipynb") == protected["notebook"]
    assert digest(ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv") == selected["claves_sha256"]
    pred = pd.read_csv(FINAL / "predicciones_2019.csv.gz", sep=";", dtype={"cod_mod": "string", "anexo": "string"})
    table = pd.read_csv(FINAL / "evaluacion_2019.csv", sep=";").set_index("modelo")
    raw = pd.read_csv(ROOT / "df_combined_2015_2023.csv", sep=";",
                      usecols=["año", "total_alumnos", "desertores", "tasa_desercion"])
    recalculated = []
    for name, rows in pred.groupby("modelo", sort=False):
        assert len(rows) == 71792 and rows["_fila_csv"].is_unique
        assert rows["año"].eq(2019).all()
        aligned = raw.loc[rows["_fila_csv"]]
        assert aligned["año"].eq(2019).all()
        assert np.array_equal(rows["total_alumnos"].to_numpy(), aligned["total_alumnos"].to_numpy())
        assert np.allclose(rows["tasa_desercion"], aligned["desertores"].to_numpy() / aligned["total_alumnos"].to_numpy(), rtol=0, atol=1e-12)
        assert np.allclose(rows["tasa_desercion"], aligned["tasa_desercion"], rtol=0, atol=1e-12)
        y = rows["tasa_desercion"].to_numpy()
        p = rows["prediccion"].to_numpy()
        assert np.isfinite(p).all() and np.isfinite(y).all() and np.all((p >= 0) & (p <= 1))
        error = p - y
        m = {"modelo": name, "n": len(y), "R2": float(1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)),
             "MAE_pp": float(100 * np.mean(np.abs(error))), "RMSE_pp": float(100 * np.sqrt(np.mean(error ** 2))),
             "sesgo_pp": float(100 * error.mean())}
        for key in ["R2", "MAE_pp", "RMSE_pp", "sesgo_pp"]:
            assert abs(m[key] - table.loc[name, key]) < 1e-10, (name, key)
        recalculated.append(m)
    new_name, old_name = result["primario_congelado"], result["control"]
    old = pred.loc[pred["modelo"].eq(old_name)].set_index("_fila_csv").sort_index()
    new = pred.loc[pred["modelo"].eq(new_name)].set_index("_fila_csv").loc[old.index]
    assert np.array_equal(old["tasa_desercion"], new["tasa_desercion"])
    assert np.array_equal(old["_fila"], new["_fila"])
    geography = pd.read_csv(BASE / "seleccion_variables/geografia_registros_2019.csv.gz", sep=";", usecols=["fila_csv", "d_dpto"])
    joint = old[["cod_mod", "anexo"]].join(geography.set_index("fila_csv"), validate="one_to_one")
    assert not joint.isna().any().any()
    y = old["tasa_desercion"].to_numpy()
    e0 = old["prediccion"].to_numpy() - y
    e1 = new["prediccion"].to_numpy() - y
    joint = joint.assign(y=y, y2=y*y, se0=e0*e0, se1=e1*e1, ae0=np.abs(e0), ae1=np.abs(e1))
    bootstrap = []
    with threadpool_limits(limits=1):
        for keys in [["cod_mod", "anexo"], ["d_dpto"]]:
            grouped = joint.groupby(keys, observed=True).agg(n=("y", "size"), y=("y", "sum"), y2=("y2", "sum"),
                        se0=("se0", "sum"), se1=("se1", "sum"), ae0=("ae0", "sum"), ae1=("ae1", "sum"))
            a = grouped[["n", "y", "y2", "se0", "se1", "ae0", "ae1"]].to_numpy(dtype=float)
            groups = len(a)
            rng = np.random.default_rng(42)
            changes = []
            for _ in range(1000):
                counts = rng.multinomial(groups, np.full(groups, 1 / groups))
                n, sy, sy2, se0, se1, ae0, ae1 = counts @ a
                sst = sy2 - sy*sy/n
                changes.append([100 * (np.sqrt(se0/n)-np.sqrt(se1/n)), 100*(ae0-ae1)/n, (se0-se1)/sst])
            changes = np.asarray(changes)
            bootstrap.append({"agrupacion": keys, "bloques": groups, "replicas": len(changes),
                "ganancia_RMSE_pp_ic95": np.quantile(changes[:, 0], [.025, .975]).tolist(),
                "ganancia_MAE_pp_ic95": np.quantile(changes[:, 1], [.025, .975]).tolist(),
                "delta_R2_ic95": np.quantile(changes[:, 2], [.025, .975]).tolist()})
    groups = pd.read_csv(FINAL / "metricas_por_grupo_2019.csv", sep=";")
    before = groups.loc[groups["modelo"].eq(old_name)].set_index(["dimension", "grupo"])
    after = groups.loc[groups["modelo"].eq(new_name)].set_index(["dimension", "grupo"])
    assert before.index.is_unique and after.index.is_unique
    after = after.loc[before.index]
    assert np.array_equal(before["n"], after["n"])
    delta = before[["n", "RMSE_pp", "MAE_pp"]].copy()
    delta["ganancia_RMSE_pp"] = before["RMSE_pp"] - after["RMSE_pp"]
    delta["ganancia_MAE_pp"] = before["MAE_pp"] - after["MAE_pp"]
    delta = delta.drop(columns=["RMSE_pp", "MAE_pp"]).reset_index()
    delta.to_csv(FINAL / "cambios_por_grupo_verificados.csv", sep=";", encoding="utf-8-sig", index=False)
    check = {"sin_reentrenar": True, "metricas_recalculadas_desde_exportaciones": recalculated,
             "fuentes_y_notebook_original_sin_cambios": True, "cohortes_alineadas_a_csv_original": True,
             "control": old_name, "nuevo": new_name, "semilla_bootstrap": 42, "bootstrap": bootstrap,
             "limite": "Intervalos pareados condicionados a los modelos ajustados y a 2019; no incluyen selección de modelos, variación temporal ni incertidumbre de ajuste.",
             "no_mejora_todos_subgrupos": bool((delta["ganancia_RMSE_pp"] < 0).any()),
             "predicciones_sha256": digest(FINAL / "predicciones_2019.csv.gz")}
    (FINAL / "verificacion_independiente.json").write_text(json.dumps(check, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    report = ["VERIFICACIÓN INDEPENDIENTE DE LA MEJORA", "", "No se reentrenó ningún modelo. Se leyeron las predicciones exportadas y la fuente original.",
              pd.DataFrame(recalculated).to_string(index=False), "", "Intervalos percentiles pareados (ganancias positivas favorecen el nuevo modelo):"]
    for row in bootstrap:
        report.append(json.dumps(row, ensure_ascii=False))
    report += [check["limite"], "", "Grupos por matrícula e historial:",
               delta.loc[delta["dimension"].isin(["matricula", "historia_servicio_grado"])].to_string(index=False),
               "", "La mejora agregada no implica mejora en cada subgrupo. El R2 continúa bajo y requiere más evidencia temporal."]
    (FINAL / "VERIFICACION_INDEPENDIENTE.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(check, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
