# [ASISTENCIA DE IA] Archivo escrito y ejecutado con Claude Code (Anthropic; modelo Claude Opus 5.5),
# 28/11/2026, a partir de las instrucciones de los autores. Prompts utilizados: ver PROMPTS_IA.md en la raíz
# del repositorio. Los autores son responsables de su revisión y validación.
"""Sugerencias del asesor + variables de edad y contexto geográfico.

Mismo protocolo que la clasificación vigente:
  - desarrollo temporal: validar 2021 y 2022 entrenando solo con años anteriores;
  - selección por mayor AP media 2021–2022 (desempate AUC);
  - calibración sigmoide y umbral (máx. F1 macro, sensibilidad >= 0,50) solo con 2022;
  - 2023 (ya examinado antes) solo como comparación retrospectiva; la selección se
    guarda antes de calcular 2023 y no se modifica después.
Los resultados originales no se modifican. Salida: 04_resultados/mejora_asesor_edad_20261128.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "03_codigo/clasificacion_secundaria_eba"))
sys.path.insert(0, str(ROOT / "03_codigo/mejora_clasificacion_20261127"))
from comun_clasificacion import (ROW, YEAR, N, D, RATE, LABEL, SERVICE, LEVELS, metrics, calibrate_fit,  # noqa: E402
                                 calibrated, save_csv, save_json, read_json, sha256, model_input,
                                 fit_model, raw_probability, confusion_metrics)
from estudio_clasificacion import load_matrix  # noqa: E402
from comun_mejora import choose_macro_threshold  # noqa: E402

OLD = ROOT / "04_resultados/clasificacion_secundaria_eba_20261127"
PREV = ROOT / "04_resultados/mejora_clasificacion_correlaciones_20261127"
OUT = ROOT / "04_resultados/mejora_asesor_edad_20261128"
JOBS = max(1, min(12, (os.cpu_count() or 2) - 2))
SEED = 42
MAX_KERNEL_ROWS = 200_000  # SVM/Twin/One-Class: muestra estratificada fija del entrenamiento

EDAD_PREVIA = ["edad_disponible_lag1", "edad_grado_previa_disponible", "edad_grado_brecha_anios",
               "edad_lag1_fraccion_12menos", "edad_lag1_fraccion_16mas", "edad_lag1_fraccion_18mas",
               "edad_lag1_fraccion_20mas", "edad_lag1_fraccion_edad_conocida",
               "edad_grado_previa_fraccion_rezago1", "edad_grado_previa_fraccion_rezago2"]
EDAD_ACTUAL = ["edad_disponible_actual", "edad_actual_fraccion_12menos", "edad_actual_fraccion_16mas",
               "edad_actual_fraccion_18mas", "edad_actual_fraccion_20mas", "edad_actual_fraccion_edad_conocida"]
GEO_CAT = ["geo_departamento_previo", "geo_gestion_previa", "geo_area_fuente_previa"]
GEO_NUM = ["geo_disponible_previo", "geo_brecha_anios"]


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def say(msg):
    print(f"[{now()}] {msg}", flush=True)


# ----------------------------------------------------------------------------- datos
def load(pop):
    data, blocks, cats = load_matrix(pop)
    cats = list(cats)
    base = list(blocks["completo"])
    sets = {"base": base}
    if pop == "secundaria":
        e = pd.read_csv(ROOT / "02_bases_procesadas/insumos/insumos_edad_por_fila.csv.gz", sep=";", encoding="utf-8-sig",
                        usecols=[ROW, "cod_mod", "anexo", YEAR] + EDAD_PREVIA + EDAD_ACTUAL,
                        dtype={"cod_mod": "string", "anexo": "string"}).set_index(ROW)
        g = pd.read_csv(ROOT / "02_bases_procesadas/insumos/insumos_contexto_por_fila.csv.gz", sep=";", encoding="utf-8-sig",
                        usecols=[ROW, "cod_mod", "anexo", YEAR] + GEO_CAT + GEO_NUM,
                        dtype={"cod_mod": "string", "anexo": "string", **{c: "string" for c in GEO_CAT}}).set_index(ROW)
        for t in (e, g):
            assert t.index.is_unique
            t2 = t.reindex(data.index)
            assert t2["cod_mod"].notna().all(), "filas sin insumo"
            # misma fila de origen: claves y año coinciden
            assert (t2["cod_mod"].str.lstrip("0") == data["cod_mod"].astype("string").str.lstrip("0")).all()
            assert (t2["anexo"].astype(str) == data["anexo"].astype(str)).all()
            assert (t2[YEAR].astype(int) == data[YEAR].astype(int)).all()
        for c in EDAD_PREVIA + EDAD_ACTUAL:
            data[c] = e[c].reindex(data.index).astype("float32")
        for c in GEO_NUM:
            data[c] = g[c].reindex(data.index).astype("float32")
        for c in GEO_CAT:
            data[c] = g[c].reindex(data.index).astype("string")
        cats += GEO_CAT
        sets["ampliado"] = base + EDAD_PREVIA + EDAD_ACTUAL + GEO_NUM + GEO_CAT
        sets["ampliado_sin_edad_actual"] = base + EDAD_PREVIA + GEO_NUM + GEO_CAT
    else:
        sets["ampliado"] = base  # EBA: no hay tablas de edad/contexto preparadas
    forbidden = {ROW, D, RATE, LABEL, "hubo_desercion", "retiro", *SERVICE}
    for v in sets.values():
        assert not forbidden.intersection(v)
    return data, sets, cats


# ----------------------------------------------------------------------------- candidatos
def specs(pop):
    sec = pop == "secundaria"
    rf0 = dict(n_estimators=160, max_depth=14, min_samples_leaf=30, max_features="sqrt", bootstrap=True,
               class_weight=None, random_state=SEED, n_jobs=JOBS)
    rf_amp = dict(n_estimators=300, max_depth=None, min_samples_leaf=20, max_features=.3, bootstrap=True,
                  class_weight=None, random_state=SEED, n_jobs=JOBS)
    gb0 = dict(objective="binary", n_estimators=300, num_leaves=15, learning_rate=.04,
               min_child_samples=200 if sec else 50, reg_lambda=20, colsample_bytree=.8,
               random_state=SEED, n_jobs=JOBS, verbosity=-1, metric="None")
    gb_amp = dict(objective="binary", n_estimators=700, num_leaves=63, learning_rate=.03,
                  min_child_samples=100 if sec else 30, reg_lambda=10, colsample_bytree=.7,
                  subsample=.8, subsample_freq=1, random_state=SEED, n_jobs=JOBS, verbosity=-1, metric="None")
    s = []
    if sec:
        s.append(dict(id="RF_con_edad_y_geografia", kind="rf", set="ampliado", params=rf0, max_samples=30000,
                      nota="Mismo RF del control; solo se añaden edad y contexto geográfico previo."))
        s.append(dict(id="RF_con_edad_previa_sin_edad_actual", kind="rf", set="ampliado_sin_edad_actual", params=rf0,
                      max_samples=30000, nota="Sensibilidad: excluye la composición de edad del mismo año."))
    s += [
        dict(id="RF_balanceado", kind="rf", set="ampliado", params={**rf0, "class_weight": "balanced_subsample"},
             max_samples=30000, nota="Variante de Random Forest con pesos balanceados por árbol."),
        dict(id="RF_amplio", kind="rf", set="ampliado", params=rf_amp, max_samples=60000,
             nota="Variante de Random Forest: más árboles, sin límite de profundidad, 30 % de variables por división."),
        dict(id="ExtraTrees", kind="et", set="ampliado",
             params=dict(n_estimators=300, max_depth=None, min_samples_leaf=20, max_features=.3, bootstrap=True,
                         random_state=SEED, n_jobs=JOBS), max_samples=60000,
             nota="Variante aleatorizada de Random Forest (Geurts et al., 2006)."),
        dict(id="RF_con_puntaje_IsolationForest", kind="rf_iffeat", set="ampliado", params=rf_amp, max_samples=60000,
             nota="Outliers: el puntaje de anomalía de Isolation Forest se añade como variable."),
        dict(id="RF_sin_outliers_IsolationForest", kind="rf_ifdrop", set="ampliado", params=rf_amp, max_samples=60000,
             nota="Outliers: se excluye del entrenamiento el 1 % más anómalo; la validación no se toca."),
        dict(id="LightGBM", kind="lgbm", set="ampliado", params=gb0, nota="Boosting con los parámetros del estudio original."),
        dict(id="LightGBM_amplio", kind="lgbm", set="ampliado", params=gb_amp, nota="Boosting con más capacidad y submuestreo."),
        dict(id="SVM_RBF_Nystroem", kind="svm", set="ampliado", params=dict(C=.1, componentes=300),
             nota="SVM con kernel RBF aproximado (Nyström) y LinearSVC."),
        dict(id="TwinSVM_LS_Nystroem", kind="twin", set="ampliado", params=dict(c1=1., c2=1., componentes=300),
             nota="Twin SVM de mínimos cuadrados (Kumar y Gopal, 2009) sobre el mismo kernel aproximado."),
        dict(id="IsolationForest_detector", kind="if_solo", set="ampliado", params={},
             nota="Detector de anomalías entrenado solo con grupos sin deserción."),
        dict(id="OneClassSVM_detector", kind="ocsvm", set="ampliado", params=dict(nu=.1, componentes=300),
             nota="One-Class SVM (SGD + Nyström) entrenado solo con grupos sin deserción."),
    ]
    return s


ENSEMBLE = dict(id="Promedio_RF_amplio_LightGBM_amplio", parts=["RF_amplio", "LightGBM_amplio"],
                nota="Promedio simple de probabilidades, fijado antes de ver resultados.")


def make_prep(features, cats, scale):
    cat = [c for c in features if c in cats]
    num = [c for c in features if c not in cats]
    steps = [("imputar", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if scale:
        steps.append(("escalar", StandardScaler()))
    return ColumnTransformer([("num", Pipeline(steps), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32,
                                                    min_frequency=20), cat)], sparse_threshold=0)


def kernel_sample(y, rng):
    idx = np.arange(len(y))
    if len(y) <= MAX_KERNEL_ROWS:
        return idx
    keep = []
    for cls in (0, 1):
        members = idx[y == cls]
        k = int(round(MAX_KERNEL_ROWS * len(members) / len(y)))
        keep.append(rng.choice(members, size=k, replace=False))
    return np.sort(np.concatenate(keep))


def twin_fit(Z, y, c1, c2, eps=1e-6):
    E = np.c_[Z[y == 1], np.ones((y == 1).sum())]
    F = np.c_[Z[y == 0], np.ones((y == 0).sum())]
    EtE, FtF = E.T @ E, F.T @ F
    I = np.eye(EtE.shape[0]) * eps * np.trace(EtE + FtF) / EtE.shape[0]
    u1 = -np.linalg.solve(FtF + EtE / c1 + I, F.T @ np.ones(len(F)))
    u2 = np.linalg.solve(EtE + FtF / c2 + I, E.T @ np.ones(len(E)))
    return u1, u2


def twin_score(Z, u1, u2):
    d1 = np.abs(Z @ u1[:-1] + u1[-1]) / np.linalg.norm(u1[:-1])
    d2 = np.abs(Z @ u2[:-1] + u2[-1]) / np.linalg.norm(u2[:-1])
    return d2 - d1  # mayor = más cerca del plano de la clase con deserción


class Candidate:
    def __init__(self, spec, sets, cats):
        self.spec, self.features, self.cats = spec, sets[spec["set"]], cats

    def _x(self, frame):
        return model_input(frame, self.features, self.cats)

    def fit(self, train):
        k, p = self.spec["kind"], self.spec["params"]
        y = train[LABEL].to_numpy(int)
        rng = np.random.default_rng(SEED)
        self.n_train = len(train)
        if k == "lgbm":
            recipe = dict(id=self.spec["id"], family="LightGBM", block="x", params=p)
            self.bundle = fit_model(recipe, train, {"x": self.features}, self.cats)
            return self
        scale = k in ("svm", "twin", "ocsvm")
        self.prep = make_prep(self.features, self.cats, scale)
        X = self.prep.fit_transform(self._x(train)).astype(np.float32)
        if k in ("rf", "et", "rf_iffeat", "rf_ifdrop"):
            params = dict(p, max_samples=min(len(train), self.spec["max_samples"]))
            if k in ("rf_iffeat", "rf_ifdrop"):
                self.iforest = IsolationForest(n_estimators=200, max_samples=4096, random_state=SEED, n_jobs=JOBS).fit(X)
                a = -self.iforest.score_samples(X)
                if k == "rf_iffeat":
                    X = np.c_[X, a]
                else:
                    keep = a <= np.quantile(a, .99)
                    self.removed = int((~keep).sum())
                    X, y = X[keep], y[keep]
                    params["max_samples"] = min(len(y), self.spec["max_samples"])
            cls = ExtraTreesClassifier if k == "et" else RandomForestClassifier
            self.model = cls(**params).fit(X, y)
        elif k == "if_solo":
            self.model = IsolationForest(n_estimators=300, max_samples=4096, random_state=SEED, n_jobs=JOBS).fit(X[y == 0])
        else:
            ix = kernel_sample(y, rng)
            Xs, ys = X[ix], y[ix]
            self.n_kernel = len(ix)
            self.nys = Nystroem(kernel="rbf", gamma=1.0 / X.shape[1], n_components=p["componentes"],
                                random_state=SEED).fit(Xs[rng.choice(len(Xs), size=min(5000, len(Xs)), replace=False)])
            Z = self.nys.transform(Xs).astype(np.float64)
            if k == "svm":
                self.model = LinearSVC(C=p["C"], dual=False, max_iter=5000).fit(Z, ys)
                s = self.model.decision_function(Z)
            elif k == "twin":
                self.u1, self.u2 = twin_fit(Z, ys, p["c1"], p["c2"])
                s = twin_score(Z, self.u1, self.u2)
            else:  # ocsvm
                self.model = SGDOneClassSVM(nu=p["nu"], random_state=SEED, max_iter=2000, tol=1e-5).fit(Z[ys == 0])
                s = -self.model.decision_function(Z)
            self.center, self.sd = float(np.median(s)), float(np.std(s) or 1.)
        return self

    def score(self, frame):
        k = self.spec["kind"]
        if k == "lgbm":
            return raw_probability(self.bundle, frame)
        X = self.prep.transform(self._x(frame)).astype(np.float32)
        if k in ("rf", "et", "rf_ifdrop"):
            return self.model.predict_proba(X)[:, 1]
        if k == "rf_iffeat":
            return self.model.predict_proba(np.c_[X, -self.iforest.score_samples(X)])[:, 1]
        if k == "if_solo":
            s = -self.model.score_samples(X)
            return expit((s - np.median(s)) / (np.std(s) or 1.))
        out = []
        for start in range(0, len(X), 50000):
            Z = self.nys.transform(X[start:start + 50000]).astype(np.float64)
            if k == "svm":
                s = self.model.decision_function(Z)
            elif k == "twin":
                s = twin_score(Z, self.u1, self.u2)
            else:
                s = -self.model.decision_function(Z)
            out.append(s)
        s = np.concatenate(out)
        return expit((s - self.center) / self.sd)


# ----------------------------------------------------------------------------- utilidades
def pred_path(pop, name, year):
    return OUT / pop / "predicciones" / f"{name}_{year}.csv.gz"


def save_pred(pop, name, year, frame, p):
    f = frame[[ROW, *SERVICE, "grado_num", YEAR, N, LABEL]].copy()
    f["prob_sin_calibrar"] = p
    save_csv(f, pred_path(pop, name, year))


def read_pred(pop, name, year):
    return pd.read_csv(pred_path(pop, name, year), sep=";", encoding="utf-8-sig",
                       dtype={"cod_mod": "string", "anexo": "string"}).set_index(ROW)


def control_raw(pop, frame, year):
    path = (OLD / pop / f"predicciones/desarrollo/RandomForest_natural_{year}.csv.gz" if year < 2023
            else OLD / pop / "predicciones_modelo_principal_2023.csv.gz")
    f = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype={"cod_mod": "string", "anexo": "string"}).set_index(ROW)
    f = f.loc[frame.index]
    assert np.array_equal(f[LABEL].to_numpy(), frame[LABEL].to_numpy())
    return f.prob_sin_calibrar.to_numpy(float)


def run_year(pop, data, sets, cats, year, names=None):
    train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR].eq(year)]
    assert not set(train.index).intersection(val.index)
    if not pred_path(pop, "Control_RF", year).exists():
        save_pred(pop, "Control_RF", year, val, control_raw(pop, val, year))
    info = {}
    for spec in specs(pop):
        name = spec["id"]
        if names is not None and name not in names:
            continue
        if pred_path(pop, name, year).exists():
            continue
        start = time.monotonic()
        model = Candidate(spec, sets, cats).fit(train)
        p = model.score(val)
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        save_pred(pop, name, year, val, p)
        extra = {k: getattr(model, k) for k in ("removed", "n_kernel") if hasattr(model, k)}
        info[name] = dict(segundos=round(time.monotonic() - start, 1), n_entrenamiento=len(train), **extra)
        say(f"{pop} {year} {name}: AP={average_precision_score(val[LABEL], p):.4f} "
            f"AUC={roc_auc_score(val[LABEL], p):.4f} ({time.monotonic() - start:.0f}s)")
        del model
        gc.collect()
    parts = [read_pred(pop, n, year).prob_sin_calibrar for n in ENSEMBLE["parts"]]
    save_pred(pop, ENSEMBLE["id"], year, val, (parts[0] + parts[1]).loc[val.index].to_numpy() / 2)
    log = OUT / pop / f"tiempos_{year}.json"
    old = read_json(log) if log.exists() else {}
    save_json(log, {**old, **info})


def all_names(pop):
    return ["Control_RF"] + [s["id"] for s in specs(pop)] + [ENSEMBLE["id"]]


# ----------------------------------------------------------------------------- etapas
def protocol():
    path = OUT / "protocolo.json"
    if path.exists():
        return
    protected = [OLD / p / "modelo_principal.joblib" for p in LEVELS] + \
                [OLD / p / "predicciones_modelo_principal_2023.csv.gz" for p in LEVELS] + \
                [PREV / p / "comparacion_2023.csv" for p in LEVELS]
    save_json(path, dict(
        creado_utc=now(),
        objetivo="Probar sugerencias del asesor (outliers, variantes de RF, SVM, Twin SVM, Isolation Forest, One-Class SVM) "
                 "y variables de edad/contexto geográfico, con el mismo protocolo temporal de la clasificación vigente.",
        etiqueta="1 si el grupo servicio×grado×año registra al menos un desertor; mismas filas y etiquetas.",
        candidatos={p: specs(p) for p in LEVELS}, promedio=ENSEMBLE,
        desarrollo="Validación 2021 y 2022; cada ajuste usa solo años anteriores.",
        seleccion="Mayor AP media 2021–2022; desempate AUC media. Incluye el control (RF original).",
        calibracion_umbral="Sigmoide sobre 2022 de cada modelo; umbral de máximo F1 macro con sensibilidad >= 0,50 en 2022.",
        evaluacion="2023 ya examinado: comparación retrospectiva. La selección se guarda antes y no cambia.",
        kernel=f"SVM/Twin/One-Class: muestra estratificada fija de hasta {MAX_KERNEL_ROWS} filas de entrenamiento; Nyström 300 componentes.",
        edad="Solo Secundaria. edad_actual = composición de edad del censo del mismo año (misma fuente y momento que la matrícula usada como predictor). "
             "Se reporta una sensibilidad sin ella.",
        originales_sha256={str(p.relative_to(ROOT)): sha256(p) for p in protected},
        codigo_sha256=sha256(Path(__file__))))


def select(pop):
    path = OUT / pop / "seleccion_antes_de_2023.json"
    if path.exists():
        return read_json(path)
    rows = []
    for name in all_names(pop):
        for year in (2021, 2022):
            f = read_pred(pop, name, year)
            rows.append(dict(modelo=name, anio=year, **metrics(f[LABEL], f.prob_sin_calibrar)))
    dev = pd.DataFrame(rows)
    save_csv(dev, OUT / pop / "metricas_desarrollo_por_anio.csv")
    table = dev.groupby("modelo", as_index=False).agg(AP_media=("AP", "mean"), AUC_media=("ROC_AUC", "mean"),
                                                      AP_2021=("AP", "first"), AP_2022=("AP", "last"))
    table = table.sort_values(["AP_media", "AUC_media", "modelo"], ascending=[False, False, True], kind="stable")
    save_csv(table, OUT / pop / "comparacion_desarrollo.csv")
    cal, thr = {}, {}
    for name in all_names(pop):
        f = read_pred(pop, name, 2022)
        cal[name] = calibrate_fit(f[LABEL], f.prob_sin_calibrar)
        thr[name] = choose_macro_threshold(f[LABEL], calibrated(f.prob_sin_calibrar, cal[name]))
    sel = dict(fijado_utc=now(), seleccionado=str(table.iloc[0].modelo), criterio="AP media 2021–2022",
               calibradores=cal, umbrales=thr, evaluacion_2023_iniciada=False)
    save_json(path, sel)
    say(f"{pop}: seleccionado en desarrollo -> {sel['seleccionado']}")
    return sel


def final(pop, data, sets, cats, sel):
    train, test = data.loc[data[YEAR] < 2023], data.loc[data[YEAR].eq(2023)]
    if not pred_path(pop, "Control_RF", 2023).exists():
        save_pred(pop, "Control_RF", 2023, test, control_raw(pop, test, 2023))
    for spec in specs(pop):
        name = spec["id"]
        if pred_path(pop, name, 2023).exists():
            continue
        start = time.monotonic()
        model = Candidate(spec, sets, cats).fit(train)
        p = model.score(test)
        save_pred(pop, name, 2023, test, p)
        if name == sel["seleccionado"] or name in ENSEMBLE["parts"]:
            joblib.dump(model, OUT / pop / f"modelo_{name}.joblib", compress=3)
        say(f"{pop} 2023 {name}: listo ({time.monotonic() - start:.0f}s)")
        del model
        gc.collect()
    parts = [read_pred(pop, n, 2023).prob_sin_calibrar for n in ENSEMBLE["parts"]]
    save_pred(pop, ENSEMBLE["id"], 2023, test, (parts[0] + parts[1]).loc[test.index].to_numpy() / 2)
    original = pd.read_csv(OLD / pop / "predicciones_modelo_principal_2023.csv.gz", sep=";", encoding="utf-8-sig",
                           dtype={"cod_mod": "string", "anexo": "string"}).set_index(ROW).loc[test.index]
    rows = [dict(modelo="Original_publicado", seleccionado_en_desarrollo=False,
                 **metrics(test[LABEL], original.prob_grupo_con_desercion, float(original.umbral.iloc[0])))]
    for name in all_names(pop):
        f = read_pred(pop, name, 2023)
        p = calibrated(f.prob_sin_calibrar, sel["calibradores"][name])
        rows.append(dict(modelo=name, seleccionado_en_desarrollo=name == sel["seleccionado"],
                         **metrics(f[LABEL], p, sel["umbrales"][name])))
    table = pd.DataFrame(rows)
    save_csv(table, OUT / pop / "comparacion_2023.csv")
    return table


def bootstrap(pop, sel, reps=1000):
    """Diferencia seleccionado − original publicado, remuestreando servicios (cod_mod+anexo)."""
    name = sel["seleccionado"]
    new = read_pred(pop, name, 2023).sort_index()
    pn = np.asarray(calibrated(new.prob_sin_calibrar, sel["calibradores"][name]), float)
    org = pd.read_csv(OLD / pop / "predicciones_modelo_principal_2023.csv.gz", sep=";", encoding="utf-8-sig",
                      dtype={"cod_mod": "string", "anexo": "string"}).set_index(ROW).loc[new.index]
    po, to = org.prob_grupo_con_desercion.to_numpy(float), float(org.umbral.iloc[0])
    y = new[LABEL].to_numpy(int)
    codes, svc = pd.factorize(new.cod_mod.astype(str) + ":" + new.anexo.astype(str))
    rng = np.random.default_rng(SEED)
    rec = []
    for _ in range(reps):
        w = rng.multinomial(len(svc), np.full(len(svc), 1 / len(svc)))[codes].astype(float)
        r = {}
        for tag, p, t in (("nuevo", pn, sel["umbrales"][name]), ("original", po, to)):
            pred = p >= t
            tn, fp = np.sum(w * ((y == 0) & ~pred)), np.sum(w * ((y == 0) & pred))
            fn, tp = np.sum(w * ((y == 1) & ~pred)), np.sum(w * ((y == 1) & pred))
            m = confusion_metrics(tn, fp, fn, tp)
            r[tag] = dict(AP=average_precision_score(y, p, sample_weight=w), ROC_AUC=roc_auc_score(y, p, sample_weight=w),
                          F1_macro=m["F1_macro"], precision=m["precision"], sensibilidad=m["sensibilidad"],
                          exactitud=m["exactitud"])
        rec.append({k: r["nuevo"][k] - r["original"][k] for k in r["nuevo"]})
    b = pd.DataFrame(rec)
    out = pd.DataFrame([dict(metrica=k, IC95_inferior=b[k].quantile(.025), IC95_superior=b[k].quantile(.975),
                             replicas=reps, servicios=len(svc)) for k in b])
    save_csv(out, OUT / pop / "bootstrap_seleccionado_vs_original.csv")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--poblacion", choices=["secundaria", "eba", "ambas"], default="ambas")
    a = ap.parse_args()
    pops = ["eba", "secundaria"] if a.poblacion == "ambas" else [a.poblacion]
    for pop in pops:
        (OUT / pop / "predicciones").mkdir(parents=True, exist_ok=True)
    protocol()
    with threadpool_limits(limits=JOBS):
        for pop in pops:
            say(f"=== {pop}: cargando datos")
            data, sets, cats = load(pop)
            say(f"{pop}: {len(data):,} filas; variables base={len(sets['base'])}, ampliado={len(sets['ampliado'])}")
            for year in (2021, 2022):
                run_year(pop, data, sets, cats, year)
            sel = select(pop)
            table = final(pop, data, sets, cats, sel)
            say(f"{pop} 2023:\n" + table[["modelo", "seleccionado_en_desarrollo", "ROC_AUC", "AP", "precision",
                                          "sensibilidad", "F1_macro", "exactitud"]].to_string(index=False))
            say(f"{pop} bootstrap:\n" + bootstrap(pop, sel).to_string(index=False))
            del data
            gc.collect()
    say("TERMINADO")


if __name__ == "__main__":
    main()
