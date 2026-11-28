"""Recupera composición de matrícula sin leer respuestas ni datos de contacto.

Fuente: cuatro conteos de matrícula/repetición de Data_alumnos.csv. No modifica
las exportaciones originales. La tabla 12 de MINEDU (2024) motiva probar contexto
de alumnos hombres/mujeres; el desglose por grado es una adaptación local.
"""
from pathlib import Path
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

from historial_desercion import ROOT, OUT, SOURCE, KEY_SOURCE, KEY, YEAR, sha256

RAW = ROOT / "Data_alumnos.csv"
RAW_COUNTS = ["alumno1", "alumno2", "repetidor1", "repetidor2"]
FEATURES = ["matricula_fraccion_mujeres", "repetidores_tasa_hombres",
            "repetidores_tasa_mujeres", "repetidores_incoherentes_por_sexo"]


def prepare(last_year):
    meta = json.loads((ROOT / "exploracion_correlacion/metodologia.json").read_text(encoding="utf-8"))
    assert sha256(RAW) == meta["fuentes_entrada"][RAW.name]
    assert sha256(SOURCE) == meta["exportaciones"][SOURCE.name]
    assert sha256(KEY_SOURCE) == meta["exportaciones"][KEY_SOURCE.name]
    path = OUT / f"matricula_composicion_hasta_{last_year}.joblib"
    if path.exists():
        saved = joblib.load(path)
        assert saved["fuente_raw_sha256"] == meta["fuentes_entrada"][RAW.name]
        assert saved["fuente_modelo_sha256"] == meta["exportaciones"][SOURCE.name]
        assert saved["fuente_claves_sha256"] == meta["exportaciones"][KEY_SOURCE.name]
        assert saved["hasta"] == last_year
        assert saved["variables"] == FEATURES and saved["version_variables"] == "v1"
        return saved
    types = {c: "string" for c in KEY}
    types[YEAR] = "int32"
    keys = []
    for part in pd.read_csv(KEY_SOURCE, sep=";", usecols=KEY+[YEAR], dtype=types, chunksize=100000):
        part = part.loc[part[YEAR].between(2015, last_year)].copy()
        part["_fila_csv"] = part.index
        keys.append(part)
    keys = pd.concat(keys, ignore_index=True)
    assert keys["_fila_csv"].is_unique and not keys.duplicated(KEY+[YEAR]).any()
    raw_parts = []
    count_types = {**types, **{c: "float64" for c in RAW_COUNTS}}
    for part in pd.read_csv(RAW, sep=";", usecols=KEY+[YEAR]+RAW_COUNTS, dtype=count_types,
                            encoding="utf-8-sig", chunksize=100000):
        part = part.loc[part[YEAR].between(2015, last_year)]
        raw_parts.append(part)
    counts = pd.concat(raw_parts, ignore_index=True)
    assert not counts.duplicated(KEY+[YEAR]).any(), "Ambigüedad de claves en fuente de composición."
    assert counts[RAW_COUNTS].notna().all().all()
    assert (counts[RAW_COUNTS] >= 0).all().all()
    assert np.equal(counts[RAW_COUNTS], np.floor(counts[RAW_COUNTS])).all().all()
    joined = keys.merge(counts, on=KEY+[YEAR], how="left", validate="one_to_one", sort=False)
    assert len(joined) == len(keys) and joined[RAW_COUNTS].notna().all().all()
    totals = pd.read_csv(SOURCE, sep=";", usecols=[YEAR, "total_alumnos", "repetidor"])
    aligned = totals.loc[joined["_fila_csv"]]
    assert np.array_equal(joined[YEAR].to_numpy(), aligned[YEAR].to_numpy())
    assert np.array_equal((joined["alumno1"]+joined["alumno2"]).to_numpy(), aligned["total_alumnos"].to_numpy())
    assert np.array_equal((joined["repetidor1"]+joined["repetidor2"]).to_numpy(), aligned["repetidor"].to_numpy())
    assert aligned["total_alumnos"].gt(0).all()
    joined[FEATURES[0]] = joined["alumno2"]/(joined["alumno1"]+joined["alumno2"])
    inconsistent = pd.Series(False, index=joined.index)
    for suffix, feature in [(1, FEATURES[1]), (2, FEATURES[2])]:
        denom, events = joined[f"alumno{suffix}"], joined[f"repetidor{suffix}"]
        bad = events.gt(denom)
        inconsistent |= bad
        joined[feature] = events/denom.where(denom.gt(0))
        joined.loc[bad, feature] = np.nan
    joined[FEATURES[3]] = inconsistent.astype("int8")
    assert not np.isinf(joined[FEATURES].to_numpy(dtype=float)).any()
    assert joined[FEATURES[0]].between(0, 1).all()
    for c in FEATURES[1:3]:
        assert (joined[c].isna() | joined[c].between(0, 1)).all()
    saved = {"datos": joined.set_index("_fila_csv")[FEATURES], "variables": FEATURES,
        "version_variables": "v1", "fuente_raw_sha256": meta["fuentes_entrada"][RAW.name],
        "fuente_modelo_sha256": meta["exportaciones"][SOURCE.name], "fuente_claves_sha256": sha256(KEY_SOURCE),
        "filas": len(joined), "hasta": last_year, "matriculas_y_repetidores_reproducidos": True,
        "registros_incoherentes_por_sexo": int(inconsistent.sum()),
        "columnas_leidas_en_fuente_raw": KEY+[YEAR]+RAW_COUNTS,
        "respuestas_contemporaneas_leidas_de_raw": False,
        "limite": "Conteos contemporáneos de matrícula/repetición. La fecha histórica de publicación de la entrega no está acreditada.",
        "bibliografia": {"MINEDU2024": {"titulo": "Alerta Escuela: metodología para el cálculo del riesgo de deserción interanual en el Perú con Machine Learning",
            "url": "https://repositorio.minedu.gob.pe/handle/20.500.12799/10990", "localizacion": "Anexo 2, tabla 12, p. 69",
            "sustenta": "El antecedente incorpora conteos de alumnos hombres y mujeres como contexto del servicio. Motiva la proporción por grado; no garantiza mejora ni presenta el desglose local de repetidores como método propio."}}}
    joblib.dump(saved, path, compress=3)
    audit = {k: v for k, v in saved.items() if k != "datos"}
    (OUT / f"verificacion_composicion_hasta_{last_year}.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return saved


def augment(data):
    saved = prepare(int(data[YEAR].max()))
    extra = saved["datos"].loc[data.index]
    assert extra.index.equals(data.index)
    for c in FEATURES:
        data[c] = extra[c].to_numpy()
    return data


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hasta", type=int, choices=[2018, 2019], default=2018)
    result = prepare(parser.parse_args().hasta)
    print(json.dumps({k: v for k, v in result.items() if k != "datos"}, ensure_ascii=False, indent=2), flush=True)
