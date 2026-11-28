"""Contexto de matrícula del mismo servicio y año, sin respuestas contemporáneas.

La unidad predicha sigue siendo servicio × grado × año. Se agregan conteos
del conjunto de grados del servicio como contexto conocido en t, sin agregar sus etiquetas.
MINEDU (2024), Alerta Escuela, tabla 12, motiva el uso de composición y tamaño
del servicio; las fórmulas por grado de este módulo son una adaptación local.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from familias_solicitadas_tesis import ROOT, OLD, RESULTS, sha256, YEAR, N, TARGET
from composicion_matricula import prepare as prepare_composition

SERVICE_YEAR = ["cod_mod", "anexo", "d_niv_mod", YEAR]
FEATURES = ["matricula_fraccion_mujeres", "ctx_log1p_matricula_servicio",
            "ctx_repetidores_fraccion_servicio", "ctx_mujeres_fraccion_servicio",
            "ctx_fraccion_matricula_grado", "ctx_numero_grados_observados",
            "ctx_cv_matricula_grados", "ctx_delta_log_matricula_servicio"]


def derive(data, female_fraction):
    work = data[SERVICE_YEAR + [N, "repetidor", "hist_servicio_total_alumnos_lag1"]].copy()
    female = female_fraction.reindex(data.index).to_numpy(dtype=float)*data[N].to_numpy()
    assert np.allclose(female, np.rint(female), atol=1e-8, rtol=0)
    work["_matricula_mujeres"] = np.rint(female)
    work["_matricula_cuadrado"] = work[N].astype(float)**2
    groups = work.groupby(SERVICE_YEAR, observed=True, sort=False)
    enrollment = groups[N].transform("sum")
    count = groups[N].transform("size")
    mean = enrollment/count
    variance = (groups["_matricula_cuadrado"].transform("mean")-mean**2).clip(lower=0)
    out = pd.DataFrame(index=data.index)
    out[FEATURES[0]] = female/data[N]
    out[FEATURES[1]] = np.log1p(enrollment)
    out[FEATURES[2]] = groups.repetidor.transform("sum")/enrollment
    out[FEATURES[3]] = groups["_matricula_mujeres"].transform("sum")/enrollment
    out[FEATURES[4]] = work[N]/enrollment
    out[FEATURES[5]] = count.astype(float)
    out[FEATURES[6]] = np.sqrt(variance)/mean
    out[FEATURES[7]] = np.log1p(enrollment)-np.log1p(work.hist_servicio_total_alumnos_lag1)
    assert not np.isinf(out.to_numpy()).any()
    assert out[FEATURES[:-1]].notna().all().all()
    assert out[FEATURES[5]].between(1, 5).all()
    for col in [FEATURES[0], FEATURES[2], FEATURES[3], FEATURES[4]]:
        assert out[col].between(0, 1).all(), col
    return out


def prepare(last_year=2018):
    path = RESULTS / f"contexto_actual_servicio_hasta_{last_year}.joblib"
    history_path = OLD / f"historial_hasta_{last_year}.joblib"
    composition = prepare_composition(last_year)
    history_hash = sha256(history_path)
    if path.exists():
        cached = joblib.load(path)
        assert cached["historia_sha256"] == history_hash and cached["version"] == 1
        assert cached["composicion_raw_sha256"] == composition["fuente_raw_sha256"]
        assert cached["variables"] == FEATURES
        return cached
    history = joblib.load(history_path)
    data = history["datos"]
    assert data["d_niv_mod"].eq("Secundaria").all() and data[YEAR].max() == last_year
    female = composition["datos"][FEATURES[0]]
    derived = derive(data, female)
    modified = data.copy(deep=False)
    modified[TARGET] = np.random.default_rng(42).permutation(modified[TARGET])
    for col in ["desertores", "retiro", "hubo_desercion"]:
        if col in modified:
            modified[col] = -9999
    independent = derive(modified, female)
    assert np.allclose(derived, independent, equal_nan=True, atol=0, rtol=0)
    earlier = data.loc[data[YEAR] < last_year]
    subset = derive(earlier, female)
    assert np.allclose(derived.loc[earlier.index], subset, equal_nan=True, atol=0, rtol=0)
    cached = {"version": 1, "hasta": last_year, "datos": derived, "variables": FEATURES,
              "filas": len(derived), "historia_sha256": history_hash,
              "composicion_raw_sha256": composition["fuente_raw_sha256"],
              "columnas_usadas": SERVICE_YEAR+[N, "repetidor", "matricula_fraccion_mujeres", "hist_servicio_total_alumnos_lag1"],
              "usa_respuesta_contemporanea": False, "cambiar_respuestas_no_cambia_contexto": True,
              "retirar_futuro_no_cambia_contexto_previo": True,
              "referencia": "https://repositorio.minedu.gob.pe/handle/20.500.12799/10990",
              "limite": "Conteos del año t después de matrícula; las fechas históricas de publicación no están acreditadas. No son alumnos individuales ni efectos causales."}
    RESULTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(cached, path, compress=3)
    summary = {k:v for k,v in cached.items() if k != "datos"}
    (RESULTS / f"verificacion_contexto_actual_hasta_{last_year}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return cached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hasta", type=int, default=2018)
    args = parser.parse_args()
    saved = prepare(args.hasta)
    print(json.dumps({"filas": saved["filas"], "variables_nuevas": len(FEATURES), "sin_respuesta_contemporanea": True,
                      "invariancia_verificada": saved["cambiar_respuestas_no_cambia_contexto"]}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
