"""Datos, variables y estimadores del estudio separado de EBA avanzado.

Los identificadores enlazan el panel; nunca se entregan al estimador.
La historia utiliza años estrictamente anteriores a cada observación.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "02_bases_procesadas/base_auditada_2015_2023.csv.gz"
OUT = ROOT / "04_resultados/estudio_eba_avanzado_20261127"
LEVEL = "Básica Alternativa-Avanzado"
YEAR, Y, N, D, ROW = "año", "tasa_desercion", "total_alumnos", "desertores", "_fila_csv"
SERVICE = ["cod_mod", "anexo"]
KEY = SERVICE + ["grado_eba"]
INFRA = ["san_fis_fiscal", "acceso_internet", "tiene_3_servbasicos", "sshh_estado",
         "carpeta", "pizarra", "tipodeabastecimientodeagua",
         "tipodeabastecimientodeenergíaelé", "tipodeconexiónadesagüe", "conectividad"]
GRADES = {"1-2. Avanzado PRIMERO": 1, "3. Avanzado SEGUNDO": 2,
          "4. Avanzado TERCERO": 3, "5. Avanzado CUARTO": 4}
BASELINES = ["R0_cero", "R1_media_entrenamiento", "R2_grado_ultimo_anio",
             "R3_ultimo_grupo", "R4_historia_suavizada20", "R5_historia_suavizada50",
             "R6_media_ponderada_ultimo_anio", "R7_grado_ponderado_ultimo_anio"]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def save_csv(frame, path):
    path = Path(path)
    kw = {"compression": {"method": "gzip", "compresslevel": 3, "mtime": 0}} if path.suffix == ".gz" else {}
    frame.to_csv(path, sep=";", index=False, encoding="utf-8-sig", **kw)


def load_eba():
    parts = []
    types = {c: "string" for c in ["cod_mod", "anexo", "codlocal", "_fila", "dsc_grado"]}
    for chunk in pd.read_csv(SOURCE, sep=";", encoding="utf-8-sig", dtype=types, chunksize=100000):
        parts.append(chunk.loc[chunk.d_niv_mod.eq(LEVEL)].copy())
    b = pd.concat(parts, ignore_index=True).sort_values(ROW).set_index(ROW, drop=False)
    b.index.name = None
    assert len(b) == 20450 and b[YEAR].between(2020, 2023).all()
    assert set(b.dsc_grado.unique()) == set(GRADES)
    b["grado_eba"] = b.dsc_grado.map(GRADES).astype("int64")
    assert b[ROW].is_unique and not b.duplicated(KEY + [YEAR]).any()
    assert b[N].gt(0).all() and b[Y].between(0, 1).all()
    assert b[D].between(0, b[N]).all()
    assert np.array_equal(b[N], b.alumno1 + b.alumno2)
    assert np.array_equal(b[D], b.desercion_solo1 + b.desercion_solo2 + b.retiro_y_desercion1 + b.retiro_y_desercion2)
    assert np.array_equal(b.repetidor, b.repetidor1 + b.repetidor2)
    assert np.allclose(b[Y], b[D] / b[N], rtol=0, atol=1e-12)
    assert b.repetidor.between(0, b[N]).all()
    return b


def lookup_values(base, lookup, on, columns):
    left = base[[ROW] + on].reset_index(drop=True)
    result = left.merge(lookup[on + columns], on=on, how="left", validate="many_to_one", sort=False)
    assert len(result) == len(base) and result[ROW].is_unique
    return result.set_index(ROW).reindex(base.index)[columns]


def make_features(b):
    """Construye tres bloques sin usar desenlaces del mismo año ni futuros."""
    out = b[[ROW] + SERVICE + ["dsc_grado", "grado_eba", YEAR, N, D, Y]].copy()
    out["anio"] = b[YEAR]
    out["log1p_matricula"] = np.log1p(b[N])
    out["repetidores_fraccion_actual"] = b.repetidor / b[N]
    out["matricula_fraccion_mujeres"] = b.alumno2 / b[N]
    sy = b.groupby(SERVICE + [YEAR], observed=True, sort=False)
    sn = sy[N].transform("sum")
    ng = sy[N].transform("size")
    mean = sn / ng
    variance = (sy[N].transform(lambda s: np.mean(s.to_numpy(float) ** 2)) - mean**2).clip(lower=0)
    out["ctx_log1p_matricula_servicio"] = np.log1p(sn)
    out["ctx_fraccion_matricula_grado"] = b[N] / sn
    out["ctx_mujeres_fraccion_servicio"] = sy.alumno2.transform("sum") / sn
    out["ctx_repetidores_fraccion_servicio"] = sy.repetidor.transform("sum") / sn
    out["ctx_numero_grados_observados"] = ng
    out["ctx_cv_matricula_grados"] = np.sqrt(variance) / mean
    core = ["grado_eba", "anio", N, "log1p_matricula", "repetidores_fraccion_actual",
            "matricula_fraccion_mujeres", "ctx_log1p_matricula_servicio",
            "ctx_fraccion_matricula_grado", "ctx_mujeres_fraccion_servicio",
            "ctx_repetidores_fraccion_servicio", "ctx_numero_grados_observados", "ctx_cv_matricula_grados"]

    s = b.sort_values(KEY + [YEAR], kind="stable")
    group = s.groupby(KEY, observed=True, sort=False)
    out["hist_n_anios"] = group.cumcount()
    out["hist_ultimo_anio"] = group[YEAR].shift(1)
    out["hist_brecha_anios"] = b[YEAR] - out.hist_ultimo_anio
    out["hist_tasa_ultima_observada"] = group[Y].shift(1)
    for col in [D, N, "retiro", "repetidor"]:
        out["hist_acum_" + col] = group[col].cumsum() - s[col]
    out["hist_tasa_acum_ponderada"] = out.hist_acum_desertores / out.hist_acum_total_alumnos.replace(0, np.nan)
    # Acumular una serie desplazada evita dependencia numérica del valor contemporáneo.
    past_y = s[KEY].copy()
    past_y["lag_y"] = group[Y].shift(1).fillna(0)
    out["hist_tasa_acum_media"] = past_y.groupby(KEY, observed=True).lag_y.cumsum() / out.hist_n_anios.replace(0, np.nan)
    prior_rates = [group[Y].shift(k) for k in [1, 2, 3]]
    out["hist_tasa_media_ultimas3"] = pd.concat(prior_rates, axis=1).mean(axis=1)
    out["hist_tasa_tendencia_ultima"] = prior_rates[0] - prior_rates[1]
    for col in [D, N]:
        out["hist_sum3_" + col] = pd.concat([group[col].shift(k) for k in [1, 2, 3]], axis=1).sum(axis=1, min_count=1)
    out["hist_tasa_ultimas3_ponderada"] = out.hist_sum3_desertores / out.hist_sum3_total_alumnos

    lagcols = [Y, D, N, "retiro", "repetidor"]
    lag = b[KEY + [YEAR] + lagcols].copy()
    lag[YEAR] += 1
    rename = {c: "hist_lag1_" + c for c in lagcols}
    lag = lag.rename(columns=rename)
    for c, values in lookup_values(b, lag, KEY + [YEAR], list(rename.values())).items():
        out[c] = values
    out["hist_tiene_lag1"] = out.hist_lag1_total_alumnos.notna().astype("int8")
    out["hist_retiro_tasa_lag1"] = out.hist_lag1_retiro / out.hist_lag1_total_alumnos
    out["hist_repetidor_tasa_lag1"] = out.hist_lag1_repetidor / out.hist_lag1_total_alumnos
    out["hist_delta_log_matricula"] = np.log1p(b[N]) - np.log1p(out.hist_lag1_total_alumnos)
    service = b.groupby(SERVICE + [YEAR], observed=True, as_index=False)[[D, N, "retiro", "repetidor"]].sum()
    service["tasa"] = service[D] / service[N]
    service[YEAR] += 1
    rename = {c: "hist_servicio_" + c + "_lag1" for c in [D, N, "retiro", "repetidor", "tasa"]}
    service = service.rename(columns=rename)
    for c, values in lookup_values(b, service, SERVICE + [YEAR], list(rename.values())).items():
        out[c] = values
    out["hist_delta_log_matricula_servicio"] = np.log1p(sn) - np.log1p(out.hist_servicio_total_alumnos_lag1)

    grade = b.groupby(["grado_eba", YEAR], observed=True, as_index=False).agg(
        n=(Y, "size"), sy=(Y, "sum"), sd=(D, "sum"), sn=(N, "sum"))
    grade = grade.sort_values(["grado_eba", YEAR])
    gg = grade.groupby("grado_eba", observed=True)
    grade["hist_prior_grado_media"] = (gg.sy.cumsum() - grade.sy) / (gg.n.cumsum() - grade.n).replace(0, np.nan)
    grade["hist_prior_grado_ponderado"] = (gg.sd.cumsum() - grade.sd) / (gg.sn.cumsum() - grade.sn).replace(0, np.nan)
    grade["_media"] = grade.sy / grade.n
    grade["hist_grado_tasa_ultimo_anio"] = grade.groupby("grado_eba")._media.shift(1)
    gc = [c for c in grade if c.startswith("hist_")]
    for c, values in lookup_values(b, grade, ["grado_eba", YEAR], gc).items():
        out[c] = values
    for pseudo in [20, 50]:
        out[f"hist_acum_suavizada_{pseudo}"] = (out.hist_acum_desertores + pseudo * out.hist_prior_grado_ponderado) / (out.hist_acum_total_alumnos + pseudo)
        out[f"hist_lag1_suavizada_{pseudo}"] = (out.hist_lag1_desertores + pseudo * out.hist_prior_grado_ponderado) / (out.hist_lag1_total_alumnos + pseudo)

    # Usar el orden real 1..4, no el prefijo 1-2/3/4/5 de las etiquetas fuente.
    cohort = b[KEY + [YEAR, Y, N]].copy()
    cohort["grado_eba"] += 1
    cohort[YEAR] += 1
    cohort = cohort.rename(columns={Y: "hist_grado_anterior_tasa", N: "hist_grado_anterior_matricula"})
    for c, values in lookup_values(b, cohort, KEY + [YEAR], ["hist_grado_anterior_tasa", "hist_grado_anterior_matricula"]).items():
        out[c] = values
    out["hist_delta_log_cohorte"] = np.log1p(b[N]) - np.log1p(out.hist_grado_anterior_matricula)
    history = [c for c in out if c.startswith("hist_")]

    census = b[SERVICE + [YEAR] + INFRA].drop_duplicates()
    assert not census.duplicated(SERVICE + [YEAR]).any(), "Infraestructura contradictoria dentro de servicio/año"
    census["infra_anio_fuente"] = census[YEAR]
    census[YEAR] += 1
    mapping = {c: f"infra_previa_{i+1:02d}" for i, c in enumerate(INFRA)}
    census = census.rename(columns=mapping)
    infra_cats = list(mapping.values())
    past = lookup_values(b, census, SERVICE + [YEAR], infra_cats + ["infra_anio_fuente"])
    for c in infra_cats:
        out[c] = past[c].astype("string").fillna("SIN_HISTORIA_CENSAL")
    out["infra_tiene_lag1"] = past.infra_anio_fuente.notna().astype("int8")
    blocks = {"matricula": core, "historia": core + history,
              "historia_infra_previa": core + history + infra_cats + ["infra_tiene_lag1"]}
    categories = ["grado_eba"] + infra_cats
    full = blocks["historia_infra_previa"]
    for c in set(full) - set(categories):
        out[c] = out[c].astype("float32")
    assert out[ROW].equals(b[ROW]) and out[Y].equals(b[Y])
    assert not np.isinf(out[list(set(full) - set(categories))].to_numpy(float)).any()
    assert not set(full).intersection({ROW, Y, D, "retiro", "alumno1", "alumno2", *SERVICE})
    assert (out.hist_ultimo_anio.isna() | out.hist_ultimo_anio.lt(out[YEAR])).all()
    assert out.ctx_numero_grados_observados.between(1, 4).all()
    return out, blocks, categories, mapping


class FractionalLogit(RegressorMixin, BaseEstimator):
    """Media fraccional logística con L2; admite etiquetas exactas 0 y 1."""
    def __init__(self, alpha=0.01, max_iter=1500):
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w = w / w.sum()
        initial = np.zeros(X.shape[1] + 1)
        mu = np.clip(np.dot(w, y), 1e-7, 1 - 1e-7)
        initial[0] = np.log(mu / (1 - mu))

        def objective(beta):
            z = beta[0] + X @ beta[1:]
            loss = np.dot(w, np.logaddexp(0, z) - y * z) + 0.5 * self.alpha * np.dot(beta[1:], beta[1:])
            residual = w * (expit(z) - y)
            grad = np.r_[residual.sum(), X.T @ residual + self.alpha * beta[1:]]
            return loss, grad

        result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": self.max_iter, "ftol": 1e-11, "gtol": 1e-7})
        if not result.success:
            raise RuntimeError(f"Logit fraccional no convergió: {result.message}")
        self.intercept_, self.coef_ = result.x[0], result.x[1:]
        self.n_features_in_, self.n_iter_ = X.shape[1], result.nit
        self.optimization_message_ = str(result.message)
        return self

    def predict(self, X):
        return expit(self.intercept_ + np.asarray(X, dtype=float) @ self.coef_)


def candidate_recipes(blocks):
    recipes = []
    for block in blocks:
        for alpha in [0.001, 0.01]:
            recipes.append(dict(id=f"Logit_{block}_L2{alpha}", family="Logit_fraccional", block=block,
                                params={"alpha": alpha}, weight_power=0.0))
        for leaf in [10, 30]:
            recipes.append(dict(id=f"RF_{block}_hoja{leaf}", family="RandomForest", block=block,
                                params={"n_estimators": 300, "min_samples_leaf": leaf, "max_features": 0.8,
                                        "max_depth": 18, "random_state": 42, "n_jobs": 2}, weight_power=0.0))
        for tag, leaves, trees, minimum, reg in [("compacto", 7, 200, 50, 10), ("regularizado", 15, 425, 100, 20)]:
            for family, objective in [("LightGBM_L2", "regression"), ("LightGBM_fraccional", "cross_entropy")]:
                params = dict(num_leaves=leaves, n_estimators=trees, min_child_samples=minimum,
                              reg_lambda=reg, learning_rate=0.04, colsample_bytree=0.8,
                              random_state=42, n_jobs=2, verbosity=-1, objective=objective, metric="None")
                recipes.append(dict(id=f"{family}_{block}_{tag}", family=family, block=block,
                                    params=params, weight_power=0.0))
                if family == "LightGBM_fraccional" and tag == "regularizado":
                    recipes.append(dict(id=f"{family}_{block}_{tag}_raizN", family=family, block=block,
                                        params=params.copy(), weight_power=0.5))
    assert len(recipes) == 27 and len({r["id"] for r in recipes}) == 27
    return recipes


def build_pipeline(recipe, blocks, categories):
    features = blocks[recipe["block"]]
    cats = [c for c in features if c in categories]
    nums = [c for c in features if c not in cats]
    numeric = [("imputar", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if recipe["family"] == "Logit_fraccional":
        numeric.append(("escalar", StandardScaler()))
        model = FractionalLogit(**recipe["params"])
    elif recipe["family"] == "RandomForest":
        model = RandomForestRegressor(**recipe["params"])
    else:
        model = LGBMRegressor(**recipe["params"])
    pre = ColumnTransformer([
        ("numericas", Pipeline(numeric), nums),
        ("categoricas", Pipeline([("imputar", SimpleImputer(strategy="constant", fill_value="SIN_DATO")),
                                   ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cats)
    ], sparse_threshold=0)
    return Pipeline([("preparar", pre), ("modelo", model)])


def model_input(frame, features, categories):
    result = frame[features].copy()
    for c in set(features).intersection(categories):
        result[c] = result[c].astype("string").fillna("SIN_DATO").astype(str)
    return result


def fit_recipe(recipe, train, blocks, categories):
    model = build_pipeline(recipe, blocks, categories)
    weights = train[N].to_numpy(float) ** recipe["weight_power"]
    weights /= weights.mean()
    model.fit(model_input(train, blocks[recipe["block"]], categories), train[Y], modelo__sample_weight=weights)
    return model


def predict_recipe(model, recipe, frame, blocks, categories):
    # El promedio paralelo del bosque puede cambiar en ~1e-16 por el orden
    # de suma. Predecir sus árboles en un hilo hace la recarga bit a bit.
    estimator = model.named_steps["modelo"]
    jobs = estimator.n_jobs if isinstance(estimator, RandomForestRegressor) else None
    try:
        if jobs is not None:
            estimator.n_jobs = 1
        raw = model.predict(model_input(frame, blocks[recipe["block"]], categories))
    finally:
        if jobs is not None:
            estimator.n_jobs = jobs
    assert np.isfinite(raw).all()
    return np.clip(raw, 0, 1), int(((raw < 0) | (raw > 1)).sum())


def baseline_predict(name, train, val):
    mu = float(train[Y].mean())
    previous = train.loc[train[YEAR].eq(int(train[YEAR].max()))]
    grade_mean = previous.groupby("grado_eba")[Y].mean()
    fallback = val.grado_eba.map(grade_mean).fillna(mu).to_numpy(float)
    if name == "R0_cero":
        return np.zeros(len(val))
    if name == "R1_media_entrenamiento":
        return np.full(len(val), mu)
    if name == "R2_grado_ultimo_anio":
        return fallback
    if name == "R3_ultimo_grupo":
        return np.where(val.hist_tasa_ultima_observada.notna(), val.hist_tasa_ultima_observada, fallback)
    if name in ["R4_historia_suavizada20", "R5_historia_suavizada50"]:
        pseudo = 20 if name.startswith("R4") else 50
        return val[f"hist_acum_suavizada_{pseudo}"].fillna(pd.Series(fallback, index=val.index)).to_numpy(float)
    if name == "R6_media_ponderada_ultimo_anio":
        return np.full(len(val), float(previous[D].sum() / previous[N].sum()))
    if name == "R7_grado_ponderado_ultimo_anio":
        g = previous.groupby("grado_eba")[[D, N]].sum()
        return val.grado_eba.map(g[D] / g[N]).fillna(mu).to_numpy(float)
    raise ValueError(name)


def metrics(frame, pred):
    y, n, pred = frame[Y].to_numpy(float), frame[N].to_numpy(float), np.asarray(pred, dtype=float)
    assert len(y) == len(pred) and np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
    e, zero = pred - y, y == 0
    return dict(n=len(y), R2=float(r2_score(y, pred)), RMSE_pp=float(100 * np.sqrt(np.mean(e**2))),
                MAE_pp=float(100 * np.mean(np.abs(e))), sesgo_pp=float(100 * np.mean(e)),
                RMSE_ponderado_N_pp=float(100 * np.sqrt(np.average(e**2, weights=n))),
                R2_ponderado_N=float(r2_score(y, pred, sample_weight=n)),
                tasa_real_agregada_pct=float(100 * np.average(y, weights=n)),
                tasa_predicha_agregada_pct=float(100 * np.average(pred, weights=n)),
                sesgo_agregado_pp=float(100 * np.average(e, weights=n)),
                n_ceros=int(zero.sum()),
                RMSE_ceros_pp=float(100 * np.sqrt(np.mean(pred[zero]**2))) if zero.any() else np.nan,
                RMSE_positivos_pp=float(100 * np.sqrt(np.mean(e[~zero]**2))) if (~zero).any() else np.nan)


def predictions_frame(frame, pred, name, split):
    result = frame[[ROW] + SERVICE + ["dsc_grado", "grado_eba", YEAR, N, D, Y]].copy()
    result["modelo"] = name
    result["etapa"] = split
    result["prediccion"] = np.asarray(pred)
    result["porcentaje_predicho"] = 100 * result.prediccion
    result["porcentaje_observado"] = 100 * result[Y]
    result["desertores_esperados"] = result.prediccion * result[N]
    return result
