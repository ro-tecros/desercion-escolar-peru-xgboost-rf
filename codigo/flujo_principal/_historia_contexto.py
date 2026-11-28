"""Funciones aplicadas para historia estrictamente previa y composición de matrícula.
Extraídas de historial_desercion.py y contexto_actual_servicio.py; sin rutas externas.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
YEAR,TARGET,N="año","tasa_desercion","total_alumnos"
SERVICE=["cod_mod","anexo","d_niv_mod"]
KEY=SERVICE+["dsc_grado"]
SERVICE_YEAR=SERVICE+[YEAR]
COUNTS=["desertores","total_alumnos","retiro","repetidor"]
FEATURES=['matricula_fraccion_mujeres', 'ctx_log1p_matricula_servicio', 'ctx_repetidores_fraccion_servicio', 'ctx_mujeres_fraccion_servicio', 'ctx_fraccion_matricula_grado', 'ctx_numero_grados_observados', 'ctx_cv_matricula_grados', 'ctx_delta_log_matricula_servicio']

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
