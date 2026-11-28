"""Comprobación independiente contra la fuente y los modelos guardados."""
from pathlib import Path
import hashlib
import json
import sys

sys.dont_write_bytecode = True

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "04_resultados/estudio_eba_avanzado_20261127"
ROW, YEAR, Y, N, D = "_fila_csv", "año", "tasa_desercion", "total_alumnos", "desertores"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def run():
    protocol = json.loads((OUT / "protocolo_antes_modelar.json").read_text(encoding="utf-8"))
    selection = json.loads((OUT / "seleccion_fijada_antes_2023.json").read_text(encoding="utf-8"))
    for filename, expected in protocol["proteccion_originales"].items():
        assert digest(ROOT / filename) == expected, filename
    print("Fuentes y modelos originales intactos.", flush=True)
    cols = [ROW, "cod_mod", "anexo", "dsc_grado", "d_niv_mod", YEAR, Y, N, D, "alumno1", "alumno2", "desercion_solo1", "desercion_solo2", "retiro_y_desercion1", "retiro_y_desercion2"]
    parts = []
    for chunk in pd.read_csv(ROOT / protocol["fuente"], sep=";", encoding="utf-8-sig", usecols=cols,
                             dtype={"cod_mod":"string", "anexo":"string"}, chunksize=100000):
        parts.append(chunk.loc[chunk.d_niv_mod.eq("Básica Alternativa-Avanzado")])
    raw = pd.concat(parts).set_index(ROW)
    assert len(raw) == 20450 and set(raw[YEAR]) == {2020, 2021, 2022, 2023}
    assert np.array_equal(raw[N], raw.alumno1 + raw.alumno2)
    assert np.array_equal(raw[D], raw.desercion_solo1 + raw.desercion_solo2 + raw.retiro_y_desercion1 + raw.retiro_y_desercion2)
    assert np.allclose(raw[Y], raw[D]/raw[N], rtol=0, atol=1e-12)
    scores = pd.read_csv(OUT / "comparacion_desarrollo_2021_2022.csv", sep=";")
    ordered = scores.sort_values(["RMSE_pp", "MAE_pp", "modelo"], kind="stable")
    assert selection["ganador_global"] == ordered.iloc[0].modelo
    assert selection["referencia_seleccionada"] == ordered.loc[ordered.familia.eq("Referencia")].iloc[0].modelo
    for family, name in selection["mejores_por_familia"].items():
        assert ordered.loc[ordered.familia.eq(family)].iloc[0].modelo == name
    pred = pd.read_csv(OUT / "predicciones_2023_todos.csv.gz", sep=";")
    table = pd.read_csv(OUT / "metricas_evaluacion_2023.csv", sep=";").set_index("modelo")
    valid_ids = set(raw.loc[raw[YEAR].eq(2023)].index)
    assert len(pred) == 5138*12 and not pred.duplicated(["modelo", ROW]).any()
    errors = []
    for name, f in pred.groupby("modelo"):
        assert len(f) == 5138 and set(f[ROW]) == valid_ids
        truth = raw.loc[f[ROW]]
        for c in [Y, N, D]:
            assert np.allclose(f[c].to_numpy(), truth[c].to_numpy(), rtol=0, atol=1e-12)
        y, p, n = truth[Y].to_numpy(float), f.prediccion.to_numpy(float), truth[N].to_numpy(float)
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        assert np.allclose(f.porcentaje_predicho, 100*p, rtol=0, atol=1e-12)
        residual = p-y
        check = {"R2": 1-np.sum(residual**2)/np.sum((y-y.mean())**2),
                 "RMSE_pp": 100*np.linalg.norm(residual)/np.sqrt(len(y)),
                 "MAE_pp": 100*np.sum(np.abs(residual))/len(y),
                 "tasa_real_agregada_pct": 100*np.dot(n,y)/n.sum(),
                 "tasa_predicha_agregada_pct": 100*np.dot(n,p)/n.sum()}
        errors.extend(abs(float(v)-float(table.loc[name,k])) for k,v in check.items())
    assert max(errors)<1e-10, max(errors)
    # Rehacer la referencia ganadora desde los conteos crudos, sin leer las X.
    past = raw.loc[raw[YEAR] < 2023]
    group_keys = ["cod_mod", "anexo", "dsc_grado"]
    totals = past.groupby(group_keys)[[D, N]].sum().rename(columns={D:"past_D", N:"past_N"})
    grade = past.groupby("dsc_grado")[[D, N]].sum()
    reference = raw.loc[raw[YEAR].eq(2023)].reset_index().merge(totals.reset_index(),on=group_keys,how="left",validate="one_to_one")
    reference[["past_D", "past_N"]] = reference[["past_D", "past_N"]].fillna(0)
    prior = reference.dsc_grado.map(grade[D]/grade[N])
    expected_reference = (reference.past_D + 50*prior)/(reference.past_N+50)
    expected_reference = pd.Series(expected_reference.to_numpy(),index=reference[ROW])
    saved_reference = pred.loc[pred.modelo.eq("R5_historia_suavizada50")].set_index(ROW)
    expected_reference = expected_reference.loc[saved_reference.index].to_numpy()
    saved_values = saved_reference.prediccion.to_numpy()
    assert np.array_equal(expected_reference.astype("float32"),saved_values.astype("float32"))
    baseline_delta = float(np.max(np.abs(expected_reference-saved_values)))
    assert baseline_delta<1e-7
    matrix = pd.read_csv(OUT / "matriz_eba_2020_2023.csv.gz", sep=";", dtype={"cod_mod":"string", "anexo":"string"}).set_index(ROW)
    model_errors = []
    for recipe in selection["recetas_evaluacion"]:
        bundle = joblib.load(OUT / f"modelos/evaluacion_2023/{recipe['id']}.joblib")
        f = pred.loc[pred.modelo.eq(recipe["id"])]
        features = bundle["bloques"][recipe["block"]]
        x = matrix.loc[f[ROW], features].copy()
        for c in set(features).intersection(bundle["categoricas"]):
            x[c] = x[c].astype("string").fillna("SIN_DATO").astype(str)
        with threadpool_limits(limits=2):
            p = np.clip(bundle["modelo"].predict(x), 0, 1)
        delta = float(np.max(np.abs(p-f.prediccion.to_numpy())))
        assert delta<1e-12, (recipe["id"],delta)
        model_errors.append(delta)
        print("Recarga verificada:",recipe["id"],flush=True)
    result = {"correcto":True,"filas_fuente_EBA":len(raw),"recetas_comparadas_desarrollo":len(scores),
              "referencias_y_modelos_evaluados":len(table),"filas_evaluacion_por_receta":5138,
              "max_error_metricas_independientes":max(errors),"max_error_recarga_modelos":max(model_errors),
              "referencia_historia_recalculada_desde_fuente":True,
              "max_delta_referencia_por_precision_float32":baseline_delta,
              "originales_intactos":True,"seleccion_reproducida_desde_desarrollo":True,
              "numeradores_y_denominadores_reconstruidos_desde_componentes":True}
    path = OUT / "verificacion_independiente.json"
    path.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    manifest_path = OUT / "manifest_sha256.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["archivos"][path.name] = {"bytes":path.stat().st_size,"sha256":digest(path)}
    manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    run()
