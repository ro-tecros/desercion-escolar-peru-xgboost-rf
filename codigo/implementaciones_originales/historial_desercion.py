"""Historia estrictamente anterior por servicio educativo y grado.

No usa identificadores como variables numéricas ni imputa la respuesta.
La adaptación de historia agregada se apoya en MINEDU (2024), Papke y
Wooldridge (2008), Hyndman y Athanasopoulos y Efron y Morris (1975).
Estos trabajos no garantizan una mejora para esta base: se mide por tiempo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "df_combined_2015_2023.csv"
KEY_SOURCE = ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv"
BASE = ROOT / "resultados_modelamiento_s2/train_2015_2018_test_2019"
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
YEAR, TARGET = "año", "tasa_desercion"
SERVICE = ["cod_mod", "anexo", "d_niv_mod"]
KEY = SERVICE + ["dsc_grado"]
COUNTS = ["desertores", "total_alumnos", "retiro", "repetidor"]
REFERENCES = {
    "MINEDU2024": {
        "autores": "Candela Rojas, E. C.; Centeno Guzmán, C. D.; Aquino Baldeón, S. A.",
        "anio": 2024,
        "titulo": "Alerta Escuela: metodología para el cálculo del riesgo de deserción interanual en el Perú con Machine Learning",
        "url": "https://repositorio.minedu.gob.pe/handle/20.500.12799/10990",
        "sustenta": "Antecedente peruano de información administrativa histórica. Su clasificación individual difiere de esta regresión agregada.",
    },
    "PapkeWooldridge2008": {
        "autores": "Papke, L. E.; Wooldridge, J. M.", "anio": 2008,
        "titulo": "Panel data methods for fractional response variables with an application to test pass rates",
        "url": "https://doi.org/10.1016/j.jeconom.2008.05.009",
        "sustenta": "Respuesta acotada y estructura de panel en tasas educativas. No convierte los árboles evaluados en estimadores causales de panel.",
    },
    "HyndmanAthanasopoulos": {
        "autores": "Hyndman, R. J.; Athanasopoulos, G.", "anio": 2021,
        "titulo": "Forecasting: Principles and Practice, 3rd edition",
        "url": "https://otexts.com/fpp3/simple-methods.html",
        "sustenta": "Referencias de último valor y tendencia con datos anteriores; evaluación de pronósticos por origen temporal.",
    },
    "EfronMorris1975": {
        "autores": "Efron, B.; Morris, C.", "anio": 1975,
        "titulo": "Data Analysis Using Stein's Estimator and its Generalizations",
        "url": "https://doi.org/10.1080/01621459.1975.10479864",
        "sustenta": "Motiva estabilizar tasas pequeñas hacia una referencia compartida. La fórmula de pseudoconteos usada aquí es una adaptación beta-binomial, no la regla normal de James-Stein del artículo.",
    },
    "Brown2008": {
        "autores": "Brown, L. D.", "anio": 2008,
        "titulo": "In-season prediction of batting averages: A field test of empirical Bayes and Bayes methodologies",
        "url": "https://doi.org/10.1214/07-AOAS138",
        "sustenta": "Predicción de proporciones con denominadores observados usando solo el pasado y estabilización bayesiana; adaptación estadística entre dominios, no evidencia de rendimiento educativo.",
    },
    "Roberts2017": {
        "autores": "Roberts, D. R. et al.", "anio": 2017,
        "titulo": "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure",
        "url": "https://doi.org/10.1111/ecog.02881",
        "sustenta": "Cortes temporales y respeto a la dependencia entre unidades.",
    },
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_panel(last_year):
    meta = json.loads((ROOT / "exploracion_correlacion/metodologia.json").read_text(encoding="utf-8"))
    config = json.loads((BASE / "configuracion_modelamiento.json").read_text(encoding="utf-8"))
    assert sha256(SOURCE) == config["sha256_entrada"]
    assert sha256(SOURCE) == meta["exportaciones"][SOURCE.name]
    assert sha256(KEY_SOURCE) == meta["exportaciones"][KEY_SOURCE.name]
    keys = pd.read_csv(KEY_SOURCE, sep=";", encoding="utf-8-sig",
                       dtype={c: "string" for c in ["_fila", "cod_mod", "anexo", "d_niv_mod", "dsc_grado"]},
                       usecols=["_fila"] + KEY + [YEAR])
    assert len(keys) == meta["filas"] and keys["_fila"].is_unique
    keep_columns = config["predictores"] + [TARGET, "desertores", "retiro", "repetidor"]
    blocks = []
    total = 0
    for block in pd.read_csv(SOURCE, sep=";", encoding="utf-8-sig", dtype=meta["tipos_csv"],
                             usecols=keep_columns, chunksize=100000):
        k = keys.iloc[block.index]
        for c in [YEAR, "d_niv_mod", "dsc_grado"]:
            assert np.array_equal(block[c].astype(str).to_numpy(), k[c].astype(str).to_numpy()), c
        eligible = block.loc[block[YEAR].between(2015, last_year)].copy()
        for c in ["_fila", "cod_mod", "anexo"]:
            eligible[c] = keys.loc[eligible.index, c].to_numpy()
        eligible["_fila_csv"] = eligible.index
        blocks.append(eligible)
        total += len(block)
    assert total == len(keys)
    panel = pd.concat(blocks)
    assert not panel.duplicated(KEY + [YEAR]).any()
    assert not panel[KEY].isna().any().any()
    assert panel["total_alumnos"].gt(0).all() and panel[TARGET].between(0, 1).all()
    assert np.allclose(panel[TARGET], panel["desertores"] / panel["total_alumnos"], atol=1e-12, rtol=0)
    return panel


def merge_prior(data, lookup, on):
    n = len(data)
    result = data.merge(lookup, how="left", on=on, sort=False, validate="many_to_one")
    assert len(result) == n and result["_fila_csv"].is_unique
    return result


def build_history(panel):
    d = panel.sort_values(KEY + [YEAR], kind="stable").copy()
    assert not d.duplicated(KEY + [YEAR]).any()
    group = d.groupby(KEY, observed=True, sort=False)
    prior_n = group.cumcount()
    d["hist_n_anios"] = prior_n
    d["hist_ultimo_anio"] = group[YEAR].shift(1)
    d["hist_brecha_anios"] = d[YEAR] - d["hist_ultimo_anio"]
    d["hist_tasa_ultima_observada"] = group[TARGET].shift(1)
    last_year = d["hist_ultimo_anio"]
    assert (last_year.isna() | (last_year < d[YEAR])).all()
    for count in COUNTS:
        d["hist_acum_" + count] = group[count].cumsum() - d[count]
    d["hist_tasa_acum_ponderada"] = d["hist_acum_desertores"] / d["hist_acum_total_alumnos"].replace(0, np.nan)
    past_rate_sum = group[TARGET].cumsum() - d[TARGET]
    d["hist_tasa_acum_media"] = past_rate_sum / prior_n.replace(0, np.nan)
    previous = [group[TARGET].shift(i) for i in [1, 2, 3]]
    d["hist_tasa_media_ultimas3_obs"] = pd.concat(previous, axis=1).mean(axis=1)
    d["hist_tasa_tendencia_ultima"] = previous[0] - previous[1]
    for count in ["desertores", "total_alumnos"]:
        lag_counts = [group[count].shift(i) for i in [1, 2, 3]]
        d["hist_sum3_" + count] = pd.concat(lag_counts, axis=1).sum(axis=1, min_count=1)
    d["hist_tasa_ultimas3_ponderada"] = d["hist_sum3_desertores"] / d["hist_sum3_total_alumnos"]

    # Enlace exacto con t-1; una observación t-2 no se hace pasar por t-1.
    lag_columns = [TARGET] + COUNTS
    lag = panel[KEY + [YEAR] + lag_columns].copy()
    lag[YEAR] += 1
    lag = lag.rename(columns={c: "hist_lag1_" + c for c in lag_columns})
    d = merge_prior(d, lag, KEY + [YEAR])
    d["hist_tiene_lag1"] = d["hist_lag1_total_alumnos"].notna().astype("int8")
    d["hist_retiro_tasa_lag1"] = d["hist_lag1_retiro"] / d["hist_lag1_total_alumnos"]
    d["hist_repetidor_tasa_lag1"] = d["hist_lag1_repetidor"] / d["hist_lag1_total_alumnos"]
    d["hist_delta_log_matricula"] = np.log1p(d["total_alumnos"]) - np.log1p(d["hist_lag1_total_alumnos"])

    # Historia del servicio completo: todos sus grados en un año anterior.
    service = panel.groupby(SERVICE + [YEAR], observed=True, as_index=False)[COUNTS].sum()
    service["hist_servicio_tasa_lag1"] = service["desertores"] / service["total_alumnos"]
    service = service.rename(columns={c: "hist_servicio_" + c + "_lag1" for c in COUNTS})
    service[YEAR] += 1
    d = merge_prior(d, service, SERVICE + [YEAR])

    # Referencia compartida estimada exclusivamente con años anteriores a cada fila.
    grade_keys = ["d_niv_mod", "dsc_grado"]
    grade = panel.groupby(grade_keys + [YEAR], observed=True, as_index=False).agg(
        n=(TARGET, "size"), suma_tasa=(TARGET, "sum"), desertores=("desertores", "sum"), matricula=("total_alumnos", "sum"))
    grade = grade.sort_values(grade_keys + [YEAR])
    gg = grade.groupby(grade_keys, observed=True, sort=False)
    past_des = gg["desertores"].cumsum() - grade["desertores"]
    past_mat = gg["matricula"].cumsum() - grade["matricula"]
    past_n = gg["n"].cumsum() - grade["n"]
    past_y = gg["suma_tasa"].cumsum() - grade["suma_tasa"]
    grade["hist_prior_grado_ponderado"] = past_des / past_mat.replace(0, np.nan)
    grade["hist_prior_grado_media"] = past_y / past_n.replace(0, np.nan)
    mean_current = grade["suma_tasa"] / grade["n"]
    grade["_media_actual"] = mean_current
    gg = grade.groupby(grade_keys, observed=True, sort=False)
    grade["hist_grado_tasa_ultimo_anio"] = gg["_media_actual"].shift(1)
    grade["hist_grado_tendencia_previa"] = gg["_media_actual"].shift(1) - gg["_media_actual"].shift(2)
    prior_features = [c for c in grade if c.startswith("hist_")]
    d = merge_prior(d, grade[grade_keys + [YEAR] + prior_features], grade_keys + [YEAR])
    for pseudo in [20, 50]:
        prior = d["hist_prior_grado_ponderado"]
        d[f"hist_lag1_suavizada_{pseudo}"] = (
            d["hist_lag1_desertores"] + pseudo * prior
        ) / (d["hist_lag1_total_alumnos"] + pseudo)
        d[f"hist_acum_suavizada_{pseudo}"] = (
            d["hist_acum_desertores"] + pseudo * prior
        ) / (d["hist_acum_total_alumnos"] + pseudo)

    # Trayectoria agregada del grado anterior; no identifica alumnos individuales.
    d["_grado_num"] = d["dsc_grado"].str.extract(r"^\s*(\d+)", expand=False).astype("int64")
    cohort = panel[SERVICE + ["dsc_grado", YEAR, TARGET, "total_alumnos"]].copy()
    cohort["_grado_num"] = cohort["dsc_grado"].str.extract(r"^\s*(\d+)", expand=False).astype("int64") + 1
    cohort[YEAR] += 1
    cohort = cohort.drop(columns="dsc_grado").rename(columns={
        TARGET: "hist_cohorte_grado_previo_tasa", "total_alumnos": "hist_cohorte_grado_previo_matricula"})
    d = merge_prior(d, cohort, SERVICE + ["_grado_num", YEAR])
    d["hist_delta_log_cohorte"] = np.log1p(d["total_alumnos"]) - np.log1p(d["hist_cohorte_grado_previo_matricula"])
    d["hist_tiene_historia"] = d["hist_n_anios"].gt(0).astype("int8")
    d = d.drop(columns="_grado_num").sort_values("_fila_csv").set_index("_fila_csv", drop=False)
    features = [c for c in d if c.startswith("hist_")]
    assert not np.isinf(d[features].to_numpy(dtype=float)).any()
    assert np.array_equal(d.index.to_numpy(), np.sort(panel["_fila_csv"].to_numpy()))
    assert np.array_equal(d[TARGET], panel.loc[d.index, TARGET])
    return d, features


def verify_temporal_invariance(panel, built, features):
    last = int(panel[YEAR].max())
    changed = panel.copy()
    mask = changed[YEAR].eq(last)
    idx = changed.index[mask]
    rng = np.random.default_rng(42)
    # Cambiar las respuestas del año que se predice no puede cambiar sus entradas históricas.
    for c in [TARGET, "desertores", "retiro", "repetidor"]:
        changed.loc[idx, c] = rng.permutation(changed.loc[idx, c].to_numpy())
    alternative, _ = build_history(changed)
    for year in sorted(panel[YEAR].unique()):
        rows = built[YEAR].eq(year)
        assert np.allclose(built.loc[rows, features], alternative.loc[rows, features],
                           equal_nan=True, rtol=0, atol=1e-12), f"Fuga desde {last} hacia {year}"
    # Rehacer sin el último año reproduce todas las entradas de los años anteriores.
    earlier, earlier_features = build_history(panel.loc[panel[YEAR] < last])
    assert earlier_features == features
    assert np.allclose(built.loc[earlier.index, features], earlier[features], equal_nan=True, atol=1e-12, rtol=0)
    return {"permutacion_target_ultimo_anio_sin_efecto": True,
            "anios_anteriores_invariantes_al_retirar_futuro": True,
            "identificadores_fuera_de_X": True, "max_anio": last}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hasta", type=int, choices=[2018, 2019, 2022, 2023], default=2018)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Construyendo historial hasta {args.hasta}; rezagos por servicio y grado.", flush=True)
    panel = load_panel(args.hasta)
    built, features = build_history(panel)
    check = verify_temporal_invariance(panel, built, features)
    check.update({"filas": len(built), "predictores_historia": len(features),
                  "sha256_datos": sha256(SOURCE), "sha256_claves": sha256(KEY_SOURCE)})
    joblib.dump({"datos": built, "variables_historia": features, "verificacion": check},
                OUT / f"historial_hasta_{args.hasta}.joblib", compress=3)
    (OUT / f"verificacion_historia_{args.hasta}.json").write_text(json.dumps(check, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "bibliografia_historial.json").write_text(json.dumps(REFERENCES, indent=2, ensure_ascii=False), encoding="utf-8")
    coverage = built.groupby(YEAR, observed=True).agg(
        registros=(TARGET, "size"), con_historia=("hist_tiene_historia", "sum"), con_lag1=("hist_tiene_lag1", "sum"))
    coverage.to_csv(OUT / f"cobertura_historial_{args.hasta}.csv", sep=";", encoding="utf-8-sig")
    print(coverage.to_string(), flush=True)
    print(json.dumps(check, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
