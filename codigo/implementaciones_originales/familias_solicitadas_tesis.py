"""Implementaciones revisables de las familias solicitadas sobre historia previa."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.ensemble import ExtraTreesRegressor, IsolationForest, RandomForestRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import LinearSVR, OneClassSVM, SVR
from threadpoolctl import threadpool_limits

from explorar_dataset_antes_modelar import ROOT, YEAR, TARGET, N, sha256
from mejorar_modelo_con_historial import prepared, measures, feature_frame
from modelar_despues_exploracion import fit_design, transform

RESULTS = ROOT / "resultados_modelamiento_s2/rondas_solicitadas_20261126"
OLD = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
FOLDS = [2017, 2018]
SEED = 42
THREADS = 2
REFERENCES = {
    "rf": {"autores": "Breiman", "anio": 2001, "titulo": "Random Forests", "url": "https://doi.org/10.1023/A:1010933404324"},
    "extra": {"autores": "Geurts, Ernst y Wehenkel", "anio": 2006, "titulo": "Extremely randomized trees", "url": "https://doi.org/10.1007/s10994-006-6226-1"},
    "svr": {"autores": "Smola y Schölkopf", "anio": 2004, "titulo": "A tutorial on support vector regression", "url": "https://doi.org/10.1023/B:STCO.0000035301.49549.88"},
    "twin": {"autores": "Peng", "anio": 2010, "titulo": "TSVR: An efficient Twin Support Vector Machine for regression", "url": "https://doi.org/10.1016/j.neunet.2009.07.002"},
    "iforest": {"autores": "Liu, Ting y Zhou", "anio": 2008, "titulo": "Isolation Forest", "url": "https://doi.org/10.1109/ICDM.2008.17"},
    "ocsvm": {"autores": "Schölkopf et al.", "anio": 2001, "titulo": "Estimating the Support of a High-Dimensional Distribution", "url": "https://research.google/pubs/estimating-the-support-of-a-high-dimensional-distribution/"},
    "nystroem": {"autores": "Williams y Seeger", "anio": 2001, "titulo": "Using the Nyström Method to Speed Up Kernel Machines", "url": "https://proceedings.neurips.cc/paper/2000/hash/19de10adbaa1b2ee13f77f679fa1483a-Abstract.html"},
    "temporal": {"autores": "Roberts et al.", "anio": 2017, "titulo": "Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure", "url": "https://doi.org/10.1111/ecog.02881"},
    "fraccional": {"autores": "Papke y Wooldridge", "anio": 1996, "titulo": "Econometric methods for fractional response variables", "url": "https://doi.org/10.1002/(SICI)1099-1255(199611)11:6%3C619::AID-JAE418%3E3.0.CO;2-1"},
}


def load_development():
    data, history, config = prepared()
    data["repetidores_fraccion_actual"] = data.repetidor / data[N]
    data["repetidores_inconsistentes"] = data.repetidor.gt(data[N]).astype(int)
    assert data.repetidores_inconsistentes.eq(0).all()
    features = ["d_niv_mod", "dsc_grado", YEAR, N, "repetidores_fraccion_actual", "repetidores_inconsistentes"] + history
    assert len(features) == 47 and data[YEAR].max() == 2018
    assert not set(features) & {TARGET, "desertores", "retiro", "hubo_desercion", "cod_mod", "anexo", "d_estado", "nlat_ie", "nlong_ie"}
    return data, features, config


def design_fit(train, features):
    design = fit_design(train, features)
    matrix, names = transform(train, design)
    keep = np.std(matrix, axis=0) > 1e-12
    design["mantener_columnas"] = keep
    design["nombres_transformados"] = [name for name, good in zip(names, keep) if good]
    return design, np.asarray(matrix[:, keep], dtype=np.float32)


def design_apply(data, design):
    matrix, _ = transform(data, design)
    return np.asarray(matrix[:, design["mantener_columnas"]], dtype=np.float32)


def specs():
    candidates = []
    for leaf, depth, fraction in [(20, 18, .5), (50, 14, .65), (150, 12, .8)]:
        candidates.append({"nombre": f"RF_historia_hoja{leaf}_d{depth}", "familia": "rf",
                           "params": {"n_estimators": 144, "min_samples_leaf": leaf, "max_depth": depth,
                                      "max_features": fraction, "bootstrap": True, "max_samples": .75}})
    for leaf, depth, fraction in [(25, 20, .65), (75, 16, .8), (150, 14, 1.)]:
        candidates.append({"nombre": f"ExtraTrees_historia_hoja{leaf}_d{depth}", "familia": "extra",
                           "params": {"n_estimators": 192, "min_samples_leaf": leaf, "max_depth": depth,
                                      "max_features": fraction, "bootstrap": False}})
    candidates.append({"nombre": "SVR_lineal_historia_eps0.001", "familia": "svr_lineal", "params": {"C": .01, "epsilon": .001}})
    candidates.append({"nombre": "SVR_RBF_exacto_muestra5000", "familia": "svr_exacto", "params": {"C": 1., "epsilon": .005}, "muestra": 5000})
    for factor, quantile in [(1., False), (.25, False), (1., True)]:
        suffix = "_cuantiles" if quantile else ""
        candidates.append({"nombre": f"SVR_Nystroem192_g{factor}{suffix}", "familia": "svr_nystroem",
                           "params": {"C": 1., "epsilon": .001}, "componentes": 192,
                           "factor_gamma": factor, "cuantiles": quantile})
    for c, gamma in [(.01, .25), (.05, 1.)]:
        candidates.append({"nombre": f"TwinSVR_Nystroem128_C{c}_g{gamma}", "familia": "twin",
                           "params": {"C1": c, "C2": c, "epsilon1": .005, "epsilon2": .005, "ridge": .001},
                           "componentes": 128, "factor_gamma": gamma, "cuantiles": True})
    for detector, method in [("iforest", "feature"), ("iforest", "weight"), ("ocsvm", "feature"), ("ocsvm", "weight"), ("ambos", "feature")]:
        candidates.append({"nombre": f"LGBM_historia_{detector}_{method}", "familia": "anomalias",
                           "detector": detector, "metodo": method, "contaminacion": .02,
                           "params": {"num_leaves": 15, "objective": "cross_entropy"}})
    return candidates


def median_gamma(matrix, factor=1.):
    rng = np.random.default_rng(SEED)
    sample = matrix[rng.choice(len(matrix), min(800, len(matrix)), replace=False)]
    distances = pdist(sample, metric="sqeuclidean")
    median = float(np.median(distances[distances > 0]))
    assert median > 0 and np.isfinite(median)
    return factor / median


def kernel_fit(x, xv, spec):
    quantile = None
    if spec.get("cuantiles"):
        quantile = QuantileTransformer(n_quantiles=1000, subsample=30000, output_distribution="normal", random_state=SEED)
        x = quantile.fit_transform(x)
        xv = quantile.transform(xv)
    gamma = median_gamma(x, spec.get("factor_gamma", 1.))
    mapper = Nystroem(kernel="rbf", gamma=gamma, n_components=spec["componentes"], random_state=SEED, n_jobs=THREADS)
    z = mapper.fit_transform(x)
    zv = mapper.transform(xv)
    return z, zv, {"cuantiles": quantile, "mapa": mapper, "gamma": gamma}


def detector_fit(x, xv, name, contamination):
    if name == "iforest":
        model = IsolationForest(n_estimators=192, max_samples=1024, contamination=contamination, random_state=SEED, n_jobs=THREADS)
        model.fit(x)
        train_score, val_score = -model.score_samples(x), -model.score_samples(xv)
        saved = {"modelo": model, "familia": name}
    else:
        # Se ajusta el detector one-class exacto sobre representantes uniformes
        # de X; el regresor posterior sí se ajusta con todos los registros.
        gamma = median_gamma(x)
        indices = np.random.default_rng(SEED).choice(len(x), min(5000, len(x)), replace=False)
        model = OneClassSVM(nu=contamination, gamma=gamma, cache_size=256, tol=1e-3)
        model.fit(x[indices])
        train_score, val_score = -model.score_samples(x), -model.score_samples(xv)
        saved = {"modelo": model, "familia": name, "indices_muestra": indices, "gamma": gamma, "n_ajuste_detector": len(indices)}
    threshold = float(np.quantile(train_score, 1-contamination))
    scale = float(np.std(train_score)) or 1.
    mean = float(np.mean(train_score))
    train_features = np.column_stack([(train_score-mean)/scale, train_score > threshold]).astype(np.float32)
    val_features = np.column_stack([(val_score-mean)/scale, val_score > threshold]).astype(np.float32)
    saved.update({"umbral": threshold, "media": mean, "escala": scale})
    return train_features, val_features, saved


def fit_candidate(data, features, spec, year):
    train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR].eq(year)]
    assert train[YEAR].max() < year
    design, x = design_fit(train, features)
    xv = design_apply(val, design)
    y = train[TARGET].to_numpy(dtype=float)
    family = spec["familia"]
    extra = {}
    if family in ["rf", "extra"]:
        cls = RandomForestRegressor if family == "rf" else ExtraTreesRegressor
        model = cls(**spec["params"], random_state=SEED, n_jobs=THREADS)
        model.fit(x, y)
        pred = model.predict(xv)
    elif family == "svr_lineal":
        model = LinearSVR(**spec["params"], loss="squared_epsilon_insensitive", dual=False, max_iter=10000, tol=1e-5, random_state=SEED)
        model.fit(x, y)
        pred = model.predict(xv)
        assert model.n_iter_ < model.max_iter
    elif family == "svr_exacto":
        indices = np.random.default_rng(SEED).choice(len(x), min(spec["muestra"], len(x)), replace=False)
        model = SVR(**spec["params"], kernel="rbf", gamma=median_gamma(x), cache_size=256)
        model.fit(x[indices], y[indices])
        pred = model.predict(xv)
        extra["indices_muestra"] = indices
    elif family in ["svr_nystroem", "twin"]:
        z, zv, kernel = kernel_fit(x, xv, spec)
        extra["kernel"] = kernel
        if family == "twin":
            from regresion_twin_svr import TwinSVRPrimal
            model = TwinSVRPrimal(**spec["params"])
        else:
            model = LinearSVR(**spec["params"], loss="squared_epsilon_insensitive", dual=False, max_iter=10000, tol=1e-5, random_state=SEED)
        model.fit(z, y)
        pred = model.predict(zv)
        if family != "twin":
            assert model.n_iter_ < model.max_iter
    elif family == "anomalias":
        from lightgbm import LGBMRegressor, early_stopping
        control = joblib.load(OLD / f"validacion_fraccional_matricula_v1/modelos/LGBM_fraccional_matricula_peso0.5_val{year}.joblib")
        native = {c: control[c] for c in ["predictores", "categoricas", "imputacion", "vocabulario"]}
        xt = feature_frame(train, native["predictores"], native["categoricas"], native["imputacion"], native["vocabulario"])
        xvt = feature_frame(val, native["predictores"], native["categoricas"], native["imputacion"], native["vocabulario"])
        detectors = ["iforest", "ocsvm"] if spec["detector"] == "ambos" else [spec["detector"]]
        exclude_detector = {"z_año", "z_hist_ultimo_anio", "z_hist_n_anios"}
        detector_mask = np.array([c not in exclude_detector for c in design["nombres_transformados"]])
        dx, dxv = x[:, detector_mask], xv[:, detector_mask]
        extra["mascara_entradas_detectores"] = detector_mask
        extra["entradas_detectores"] = [c for c, keep in zip(design["nombres_transformados"], detector_mask) if keep]
        weights = np.sqrt(train[N].to_numpy(dtype=float))
        saved_detectors = []
        for name in detectors:
            dt, dv, saved = detector_fit(dx, dxv, name, spec["contaminacion"])
            saved_detectors.append(saved)
            if spec["metodo"] == "feature":
                for i, suffix in enumerate(["score", "flag"]):
                    xt[f"anomalia_{name}_{suffix}"] = dt[:, i]
                    xvt[f"anomalia_{name}_{suffix}"] = dv[:, i]
            else:
                weights *= np.where(dt[:, 1] > 0, .25, 1.)
        weights /= weights.mean()
        params = control["modelo"].get_params()
        # Conservar incluso el número de hilos del control nativo para que el
        # contraste de detectores cambie únicamente las entradas o los pesos.
        params.update({"n_estimators": 600})
        model = LGBMRegressor(**params)
        model.fit(xt, y, sample_weight=weights, eval_set=[(xvt, val[TARGET].to_numpy())], eval_metric="rmse",
                  categorical_feature=native["categoricas"], callbacks=[early_stopping(50, first_metric_only=True, verbose=False)])
        pred = model.predict(xvt)
        extra["preprocesamiento_nativo"] = native
        extra["hiperparametros_control"] = params
        extra["detectores"] = saved_detectors
        extra["iteraciones"] = int(model.best_iteration_)
    else:
        raise ValueError(family)
    bundle = {"modelo": model, "diseno": design, "especificacion": spec, "ajuste": [2015, year-1],
              "validacion": year, "predictores": features, "extra": extra, "recorte": [0., 1.]}
    frame = pd.DataFrame({"fila_csv": val.index, YEAR: year, "modelo": spec["nombre"],
                          TARGET: val[TARGET].to_numpy(), N: val[N].to_numpy(), "prediccion": np.clip(pred, 0, 1)})
    return bundle, frame, measures(frame, pred)


def predict(bundle, data):
    x = design_apply(data, bundle["diseno"])
    spec = bundle["especificacion"]
    native = bundle["extra"].get("preprocesamiento_nativo")
    if native is not None:
        xt = feature_frame(data, native["predictores"], native["categoricas"], native["imputacion"], native["vocabulario"])
    if "kernel" in bundle["extra"]:
        kernel = bundle["extra"]["kernel"]
        if kernel["cuantiles"] is not None:
            x = kernel["cuantiles"].transform(x)
        x = kernel["mapa"].transform(x)
    if spec["familia"] == "anomalias" and spec["metodo"] == "feature":
        for detector in bundle["extra"]["detectores"]:
            score = -detector["modelo"].score_samples(x[:, bundle["extra"]["mascara_entradas_detectores"]])
            dt = np.column_stack([(score-detector["media"])/detector["escala"], score > detector["umbral"]]).astype(np.float32)
            for i, suffix in enumerate(["score", "flag"]):
                xt[f"anomalia_{detector['familia']}_{suffix}"] = dt[:, i]
    if native is not None:
        x = xt
    return np.clip(bundle["modelo"].predict(x), 0, 1)
