"""Twin SVR regularizado: dos problemas convexos y promedio de sus funciones.

Basado en TSVR de Peng (2010), doi:10.1016/j.neunet.2009.07.002.
Para cada cota se minimiza, multiplicando la pérdida por n:
  0.5||H u-t||2 + n*ridge/2 ||u||2 + C sum(max(0, signo*(Hu-t))).
t=y-epsilon, signo=+1, para la función inferior; t=y+epsilon,
signo=-1, para la superior. La regularización Tikhonov y el mapa Nyström
de la aplicación son adaptaciones explícitas, no el kernel exacto original.

Se optimiza el dual acotado 0<=alpha<=C sin formar una matriz n por n.
La brecha primal-dual se comprueba sobre todas las filas de entrenamiento.
Las dos funciones no son intervalos de confianza ni de predicción calibrados.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import Bounds, minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class TwinSVRPrimal(RegressorMixin, BaseEstimator):
    def __init__(self, C1=.01, C2=.01, epsilon1=.005, epsilon2=.005,
                 ridge=.001, max_iter=1000, gap_tol=1e-6):
        self.C1 = C1
        self.C2 = C2
        self.epsilon1 = epsilon1
        self.epsilon2 = epsilon2
        self.ridge = ridge
        self.max_iter = max_iter
        self.gap_tol = gap_tol

    def fit(self, X, y):
        x, y = check_X_y(X, y, dtype=np.float64)
        if min(self.C1, self.C2, self.ridge) <= 0 or min(self.epsilon1, self.epsilon2) < 0:
            raise ValueError("C y ridge positivos; epsilon no negativo.")
        self.n_features_in_ = x.shape[1]
        h = np.column_stack([x, np.ones(len(x))])
        n = len(h)
        q = h.T @ h + n*self.ridge*np.eye(h.shape[1])
        chol = np.linalg.cholesky(q)
        z = np.ascontiguousarray(solve_triangular(chol, h.T, lower=True, check_finite=False).T)
        self.coeficientes_ = []
        self.diagnostico_optimizacion_ = []
        for label, epsilon, sign, c in [("inferior", self.epsilon1, 1., self.C1),
                                        ("superior", self.epsilon2, -1., self.C2)]:
            target = y-sign*epsilon
            base = cho_solve((chol, True), h.T @ target, check_finite=False)
            linear = sign*(h @ base-target)

            def objective(alpha):
                projection = z.T @ alpha
                value = .5*np.dot(projection, projection)-np.dot(linear, alpha)
                gradient = z @ projection-linear
                return float(value), gradient

            fit = minimize(objective, np.zeros(n), jac=True, method="L-BFGS-B",
                           bounds=Bounds(np.zeros(n), np.full(n, c)),
                           options={"maxiter": self.max_iter, "maxcor": 10, "ftol": 1e-13, "gtol": 1e-7})
            alpha = fit.x
            u = base-sign*cho_solve((chol, True), h.T @ alpha, check_finite=False)
            residual = h @ u-target
            primal = .5*np.dot(residual, residual) + .5*n*self.ridge*np.dot(u, u) + c*np.maximum(sign*residual, 0).sum()
            constant = .5*np.dot(target, target)-.5*np.dot(target, h @ base)
            dual = constant-float(fit.fun)
            gap = float(primal-dual)
            normalized_gap = max(0., gap)/n
            assert gap >= -1e-7, "Brecha primal-dual negativa incompatible con la formulación."
            if normalized_gap > self.gap_tol:
                raise RuntimeError(f"TSVR {label}: brecha/n={normalized_gap:.3g}, límite={self.gap_tol}; {fit.message}")
            projected = fit.jac.copy()
            projected[(alpha <= 1e-10) & (projected > 0)] = 0
            projected[(alpha >= c-1e-10) & (projected < 0)] = 0
            self.coeficientes_.append(u)
            diagnostic = {"funcion": label, "iteraciones": int(fit.nit), "solver_success": bool(fit.success),
                          "primal": float(primal), "dual": float(dual), "brecha_por_fila": normalized_gap,
                          "kkt_max_abs": float(np.max(np.abs(projected))), "filas": n,
                          "parametros_por_funcion": h.shape[1], "mensaje": str(fit.message)}
            self.diagnostico_optimizacion_.append(diagnostic)
            print(f"  Twin SVR {label}: {fit.nit} iteraciones, brecha/fila {normalized_gap:.3g}", flush=True)
        self.coeficientes_ = np.stack(self.coeficientes_)
        return self

    def predict_functions(self, X):
        check_is_fitted(self, "coeficientes_")
        x = check_array(X, dtype=np.float64)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Cantidad de entradas distinta al entrenamiento.")
        h = np.column_stack([x, np.ones(len(x))])
        return h @ self.coeficientes_.T

    def predict(self, X):
        return self.predict_functions(X).mean(axis=1)
