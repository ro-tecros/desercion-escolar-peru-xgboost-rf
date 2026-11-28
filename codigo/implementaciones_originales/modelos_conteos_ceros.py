"""Conteos beta-binomiales y calibración temporal para la tasa D/N.

La pérdida beta-binomial es una adaptación local al boosting de árboles.
Williams (1982), doi:10.2307/2347977; SciPy betabinom; Brown (2008).
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit, logit, betaln, gammaln, digamma, polygamma
from scipy.optimize import minimize_scalar
from lightgbm import LGBMRegressor, LGBMClassifier, Booster
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from familias_solicitadas_tesis import ROOT, YEAR, TARGET, N, sha256
from validar_ceros_contexto import load_data, prepare_matrices
from contexto_actual_servicio import FEATURES
from mejorar_modelo_con_historial import feature_frame
from trigamma_conteos import trigamma

OUT = ROOT / "resultados_modelamiento_s2/plan_ceros_conteos_20261126"
BASE = ROOT / "resultados_modelamiento_s2/ceros_y_contexto_20261126"
PARAMS = dict(num_leaves=15, n_estimators=300, learning_rate=.04,
              min_child_samples=100, reg_lambda=20, colsample_bytree=.8,
              random_state=42, n_jobs=2, verbosity=-1)
MEANS = ["C55_fijo300", "Binomial_N", "BetaBinomial", "Contexto_EB_estimado",
         "Contexto_ventana2", "Contexto_peso_temporal"]
CALIBRATORS = ["sin_calibrar", "logistica", "isotonica", "logistica_N", "logistica_reciente", "isotonica_reciente"]


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def atomic_model(path, bundle):
    temp = path.with_name(path.name+".tmp")
    joblib.dump(bundle, temp, compress=3)
    temp.replace(path)


def logpmf(d, n, mean, kappa=None):
    mu = np.clip(np.asarray(mean, dtype=float), 1e-9, 1-1e-9)
    d, n = np.asarray(d, dtype=float), np.asarray(n, dtype=float)
    comb = gammaln(n+1)-gammaln(d+1)-gammaln(n-d+1)
    if kappa is None:
        return comb+d*np.log(mu)+(n-d)*np.log1p(-mu)
    return comb+betaln(d+kappa*mu, n-d+kappa*(1-mu))-betaln(kappa*mu, kappa*(1-mu))


def probability_zero(mean, n, kappa=None):
    mu = np.clip(np.asarray(mean, dtype=float), 1e-9, 1-1e-9)
    if kappa is None:
        return np.exp(np.asarray(n)*np.log1p(-mu))
    a, b = kappa*mu, kappa*(1-mu)
    return np.exp(betaln(a, np.asarray(n)+b)-betaln(a, b))


def fit_precision(d, n, mean):
    d, n, mu = np.asarray(d), np.asarray(n), np.clip(np.asarray(mean), 1e-7, 1-1e-7)
    valid = np.isfinite(d) & np.isfinite(n) & np.isfinite(mu)
    d, n, mu = d[valid], n[valid], mu[valid]
    assert len(d) > 0 and (n > 0).all() and (d >= 0).all() and (d <= n).all()
    result = minimize_scalar(lambda v: -float(np.mean(logpmf(d, n, mu, np.exp(v)))),
                             bounds=(np.log(.05), np.log(1e5)), method="bounded",
                             options={"xatol": 1e-4})
    assert result.success and np.isfinite(result.fun)
    k = float(np.exp(result.x))
    return {"kappa": k, "rho": 1/(1+k), "filas_estimacion": len(d),
            "NLL_beta_binomial": float(result.fun), "NLL_binomial": float(-np.mean(logpmf(d, n, mu))),
            "Pearson_sobre_N": float(np.mean((d-n*mu)**2/(n*mu*(1-mu)))),
            "limites_kappa": [.05, 1e5], "convergencia": True}


def beta_derivatives(raw, d, n, kappa):
    mu = np.clip(expit(raw), 1e-7, 1-1e-7)
    a, b = mu*kappa, (1-mu)*kappa
    first = kappa*(digamma(d+a)-digamma(a)-digamma(n-d+b)+digamma(b))
    second = kappa*kappa*(trigamma(d+a)-trigamma(a)+trigamma(n-d+b)-trigamma(b))
    slope = mu*(1-mu)
    return -first*slope, -(second*slope*slope+first*slope*(1-2*mu))


class BetaBinomialObjective:
    def __init__(self, d, n, kappa):
        self.d = np.asarray(d, dtype=float)
        self.n = np.asarray(n, dtype=float)
        self.kappa = kappa

    def __call__(self, y_true, raw_prediction):
        gradient, hessian = beta_derivatives(raw_prediction, self.d, self.n, self.kappa)
        # La verosimilitud puede no ser convexa en el logit. La curvatura se
        # estabiliza explícitamente; el gradiente es el de la pérdida exacta.
        return gradient, np.maximum(hessian, 1e-5)


def add_empirical_bayes(data, strength):
    frame = data.copy(deep=False)
    prior = frame.hist_prior_grado_ponderado
    for kind in ["lag1", "acum"]:
        frame[f"hist_{kind}_EB_estimado"] = (frame[f"hist_{kind}_desertores"]+strength*prior)/(frame[f"hist_{kind}_total_alumnos"]+strength)
    return frame


def mean_predict(bundle, data):
    if bundle.get("kappa_EB") is not None:
        data = add_empirical_bayes(data, bundle["kappa_EB"])
    x = feature_frame(data, bundle["predictores"], bundle["categoricas"], bundle["imputacion"], bundle["vocabulario"])
    raw = bundle["modelo"].predict(x)
    return np.clip(expit(raw+bundle["intercepto"]) if bundle["enlace"] == "logit_personalizado" else raw, 1e-9, 1-1e-9)


def class_predict(bundle, data):
    x = feature_frame(data, bundle["predictores"], bundle["categoricas"], bundle["imputacion"], bundle["vocabulario"])
    return np.clip(bundle["modelo"].predict_proba(x)[:, 0], 1e-9, 1-1e-9)


def fit_mean(name, year, data, features, precision=None):
    train = data.loc[data[YEAR] < year]
    if name == "Contexto_ventana2":
        train = train.loc[train[YEAR] >= year-2]
    k_eb, estimate_eb = None, None
    if name == "Contexto_EB_estimado":
        available = train.hist_prior_grado_ponderado.notna()
        estimate_eb = fit_precision(train.loc[available, "desertores"], train.loc[available, N], train.loc[available, "hist_prior_grado_ponderado"])
        k_eb = estimate_eb["kappa"]
        train = add_empirical_bayes(train, k_eb)
        features = features+["hist_lag1_EB_estimado", "hist_acum_EB_estimado"]
    # Solo entrenamiento define tipos, vocabulario y agregaciones aprendidas.
    transform, x, _ = prepare_matrices(train, train.iloc[:1], features)
    y, n = train[TARGET].to_numpy(), train[N].to_numpy(dtype=float)
    weights = n if name == "Binomial_N" else np.sqrt(n)
    if name == "Contexto_peso_temporal":
        weights = weights*2**(-(year-1-train[YEAR].to_numpy())/2)
    extra, intercept, link = {}, 0., "identidad_acotada"
    if name == "BetaBinomial":
        assert precision is not None
        objective = BetaBinomialObjective(train.desertores, n, precision["kappa"])
        model = LGBMRegressor(**PARAMS, objective=objective, metric="None")
        intercept = float(logit(np.clip(np.mean(y), 1e-6, 1-1e-6)))
        extra["init_score"] = np.full(len(train), intercept)
        weights = np.ones(len(train))
        link = "logit_personalizado"
    else:
        model = LGBMRegressor(**PARAMS, objective="cross_entropy", metric="None")
    with threadpool_limits(limits=2):
        model.fit(x, y, sample_weight=weights/np.mean(weights), categorical_feature=transform["categoricas"], **extra)
    # Evitar serializar D y N de entrenamiento dentro del callable del modelo.
    if name == "BetaBinomial":
        model = Booster(model_str=model.booster_.model_to_string())
    return {**transform, "modelo": model, "nombre": name, "ajuste": [int(train[YEAR].min()), year-1],
            "filas_ajuste": len(train), "enlace": link, "intercepto": intercept,
            "kappa_EB": k_eb, "estimacion_EB": estimate_eb,
            "precision": precision if name == "BetaBinomial" else None,
            "iteraciones_fijas": 300, "sin_eval_set": True, "sin_early_stopping": True}


def fit_classifier(year, data, features):
    train = data.loc[data[YEAR] < year]
    transform, x, _ = prepare_matrices(train, train.iloc[:1], features)
    model = LGBMClassifier(**PARAMS, objective="binary", metric="None")
    with threadpool_limits(limits=2):
        model.fit(x, train[TARGET].gt(0).astype(int), categorical_feature=transform["categoricas"])
    return {**transform, "modelo": model, "ajuste": [2015, year-1], "filas_ajuste": len(train),
            "iteraciones_fijas": 300, "sin_eval_set": True, "sin_early_stopping": True}


def coherence(mean, q0, n):
    return 1-np.clip(1-np.asarray(q0), mean, np.minimum(np.asarray(n)*mean, 1))


def calibration_x(q0, n, kind):
    v = logit(np.clip(np.asarray(q0), 1e-6, 1-1e-6))
    return np.column_stack([v, np.log1p(n)]) if kind == "logistica_N" else v.reshape(-1, 1)


def fit_calibrator(kind, past):
    if kind == "sin_calibrar":
        return None
    if kind.endswith("_reciente"):
        past = past.loc[past[YEAR].eq(past[YEAR].max())]
    z = past[TARGET].eq(0).to_numpy(dtype=int)
    if kind.startswith("isotonica"):
        model = IsotonicRegression(y_min=1e-6, y_max=1-1e-6, out_of_bounds="clip")
        model.fit(past.prob_cero_raw, z)
    else:
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500, random_state=42)
        model.fit(calibration_x(past.prob_cero_raw, past[N], kind), z)
    return {"modelo": model, "tipo": kind, "anios": sorted(past[YEAR].unique().astype(int).tolist()),
            "filas": len(past), "solo_predicciones_fuera_del_tiempo": True}


def calibrate(bundle, q0, n):
    if bundle is None:
        return q0
    if bundle["tipo"].startswith("isotonica"):
        return bundle["modelo"].predict(q0)
    return bundle["modelo"].predict_proba(calibration_x(q0, n, bundle["tipo"]))[:, 1]


def get_data(last_year=2018):
    data, features, _ = load_data(last_year)
    assert np.allclose(data[TARGET], data.desertores/data[N], atol=1e-12, rtol=0)
    assert data.desertores.between(0, data[N]).all()
    return data, features+FEATURES
