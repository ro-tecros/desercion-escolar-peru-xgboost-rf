"""Media con árboles y precisión beta-binomial explicada por covariables.

Adaptación local del principio GAMLSS (Rigby/Stasinopoulos), no ejecución del
paquete R. Mu=expit(F(X)); kappa=exp(Z beta), sigma_GAMLSS=1/kappa.
Todas las entradas de Z son transformaciones de las 55 entradas ya auditadas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import digamma, expit
from lightgbm import Booster, LGBMRegressor
from modelos_conteos_ceros import logpmf, probability_zero, beta_derivatives
from mejorar_modelo_con_historial import feature_frame

KAPPA_LIMITS = (.05, 1e5)
RIDGE = .001
DISP_NUMERIC = ["log1p_N", "bisagra_N5", "bisagra_N20", "bisagra_N100",
    "cambio_absoluto_previo", "desvio_ultimo_vs_media_previa", "log1p_anios_historia",
    "falta_tendencia_previa", "falta_media_previa"]
DISP_INPUTS = ["total_alumnos", "dsc_grado", "hist_tasa_tendencia_ultima",
    "hist_tasa_ultima_observada", "hist_tasa_acum_media", "hist_n_anios"]


def raw_dispersion_features(data):
    size = np.log1p(data.total_alumnos.to_numpy(dtype=float))
    trend = np.abs(data.hist_tasa_tendencia_ultima.to_numpy(dtype=float))
    gap = np.abs(data.hist_tasa_ultima_observada.to_numpy(dtype=float)-data.hist_tasa_acum_media.to_numpy(dtype=float))
    return np.column_stack([size, *[np.maximum(size-np.log1p(k),0) for k in [5,20,100]],
        np.nan_to_num(trend,nan=0), np.nan_to_num(gap,nan=0),
        np.log1p(data.hist_n_anios.to_numpy(dtype=float)), np.isnan(trend), np.isnan(gap)])


def fit_basis(data):
    x = raw_dispersion_features(data)
    center = np.mean(x,axis=0)
    scale = np.maximum(np.std(x,axis=0), .05)
    # Los indicadores se conservan en su escala 0/1.
    center[-2:], scale[-2:] = 0., 1.
    grades = sorted(data.dsc_grado.astype(str).unique().tolist())
    return {"centro":center,"escala":scale,"grados":grades,
            "nombres":["intercepto",*DISP_NUMERIC,*["grado_"+g for g in grades[1:]]],
            "entradas":DISP_INPUTS,"recorte_covariables_estandarizadas":10.}


def design(data, basis):
    x = np.clip((raw_dispersion_features(data)-basis["centro"])/basis["escala"], -10,10)
    grade = data.dsc_grado.astype(str).to_numpy()
    z = np.column_stack([np.ones(len(data)), x, *[(grade == g).astype(float) for g in basis["grados"][1:]]])
    assert z.shape[1] == len(basis["nombres"]) and np.isfinite(z).all()
    return z


def kappa_from_eta(eta):
    return np.exp(np.clip(eta, *np.log(KAPPA_LIMITS)))


def precision_score(d, n, mu, kappa):
    """Derivada de NLL respecto a log(kappa), con mu fija."""
    a, b = kappa*mu, kappa*(1-mu)
    derivative = (digamma(kappa)-digamma(n+kappa)
        +mu*(digamma(d+a)-digamma(a))+(1-mu)*(digamma(n-d+b)-digamma(b)))
    score = -kappa*derivative
    return np.where(n == 1, 0., score)


def fit_dispersion(data, mu, initial_kappa, initial=None, maxiter=80):
    """MLE penalizada; ningún dato de evaluación entra en esta función."""
    n, d = data.total_alumnos.to_numpy(dtype=float), data.desertores.to_numpy(dtype=float)
    mu = np.clip(np.asarray(mu,dtype=float),1e-7,1-1e-7)
    assert len(mu) == len(n) and np.isfinite(mu).all() and (n >= 1).all()
    basis = fit_basis(data) if initial is None else initial["base"]
    z = design(data,basis)
    start = np.zeros(z.shape[1]) if initial is None else initial["coeficientes"].copy()
    if initial is None:
        start[0] = np.log(initial_kappa)
    low, high = np.log(KAPPA_LIMITS)
    penalty = np.ones(len(start)); penalty[0] = 0
    def objective(beta):
        eta = z @ beta
        kappa = kappa_from_eta(eta)
        loss = -np.mean(logpmf(d,n,mu,kappa)) + .5*RIDGE*np.sum(penalty*beta**2)
        score = precision_score(d,n,mu,kappa)*((eta > low)&(eta < high))
        gradient = z.T @ score/len(d)+RIDGE*penalty*beta
        assert np.isfinite(loss) and np.isfinite(gradient).all()
        return float(loss), gradient
    bounds = [(low,high)]+[(-3.,3.)]*(len(start)-1)
    initial_loss = objective(start)[0]
    result = minimize(objective,start,jac=True,method="L-BFGS-B",bounds=bounds,
        options={"maxiter":maxiter,"ftol":1e-9,"gtol":1e-5,"maxls":25})
    extended = False
    if not result.success and result.status == 1:
        result = minimize(objective,result.x,jac=True,method="L-BFGS-B",bounds=bounds,
            options={"maxiter":80,"ftol":1e-9,"gtol":1e-5,"maxls":25})
        extended = True
    accepted = np.isfinite(result.fun) and result.fun <= initial_loss+1e-10
    coefficients = result.x if accepted else start
    kappa = kappa_from_eta(z @ coefficients)
    return {"base":basis,"coeficientes":coefficients,"ridge":RIDGE,"limites_kappa":KAPPA_LIMITS,
        "diagnostico":{"convergencia":bool(result.success),"estado_optimizador":int(result.status),
            "mensaje":str(result.message),"paso_aceptado":bool(accepted),"segunda_pasada":extended,
            "NLL_penalizada_inicial":initial_loss,"NLL_penalizada_final":float(objective(coefficients)[0]),
            "norma_gradiente_max":float(np.max(np.abs(objective(coefficients)[1]))),
            "filas":len(data),"filas_N1":int((n == 1).sum()),"anio_min":int(data["año"].min()),
            "anio_max":int(data["año"].max()),"kappa_min":float(kappa.min()),
            "kappa_mediana":float(np.median(kappa)),"kappa_max":float(kappa.max()),
            "fraccion_limite":float(np.mean((kappa <= KAPPA_LIMITS[0]*(1+1e-6))|(kappa >= KAPPA_LIMITS[1]*(1-1e-6))))}}


def predict_kappa(model, data):
    return kappa_from_eta(design(data,model["base"]) @ model["coeficientes"])


class VariableBBObjective:
    def __init__(self, d, n, kappa):
        self.d, self.n, self.kappa = np.asarray(d,dtype=float), np.asarray(n,dtype=float), np.asarray(kappa,dtype=float)
        self.calls = 0
        self.first_raw = None

    def __call__(self, raw, dataset):
        if self.calls == 0:
            self.first_raw = np.asarray(raw).copy()
        self.calls += 1
        gradient, hessian = beta_derivatives(raw,self.d,self.n,self.kappa)
        return gradient, np.maximum(hessian,1e-5)


def native_params():
    # Equivalentes a PARAMS y a los valores por defecto del control sklearn.
    return {"boosting_type":"gbdt","num_leaves":15,"max_depth":-1,
        "learning_rate":.04,"min_data_in_leaf":100,"min_sum_hessian_in_leaf":.001,
        "lambda_l2":20.,"feature_fraction":.8,"seed":42,"num_threads":2,
        "objective":"none","metric":"None","verbose":-1}


def mean_predict(bundle, data):
    x = feature_frame(data,bundle["predictores"],bundle["categoricas"],bundle["imputacion"],bundle["vocabulario"])
    mu = expit(bundle["modelo"].predict(x,raw_score=True)+bundle["intercepto"])
    return np.clip(mu,1e-9,1-1e-9)


def predict_distribution(bundle, data):
    mu = mean_predict(bundle,data)
    kappa = predict_kappa(bundle["dispersion"],data)
    n = data.total_alumnos.to_numpy(dtype=float)
    q0 = probability_zero(mu,n,kappa)
    q0 = np.where(n == 1,1-mu,q0)
    variance = mu*(1-mu)*(1+(n-1)/(1+kappa))/n
    return mu,kappa,q0,variance
