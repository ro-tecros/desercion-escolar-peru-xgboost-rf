"""Clasificación binaria de grupos educativos; preparación desde la base auditada."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, confusion_matrix,
                             roc_curve, brier_score_loss, log_loss)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "02_bases_procesadas/base_auditada_2015_2023.csv.gz"
OUT = ROOT / "04_resultados/clasificacion_secundaria_eba_20261127"
ROW, YEAR, N, D, RATE, LABEL = "_fila_csv", "año", "total_alumnos", "desertores", "tasa_desercion", "clase_desercion"
SERVICE = ["cod_mod", "anexo"]
KEY = SERVICE + ["grado_num"]
LEVELS = {"secundaria":"Secundaria", "eba":"Básica Alternativa-Avanzado"}
GRADE_MAP = {"PRIMERO":1, "SEGUNDO":2, "TERCERO":3, "CUARTO":4, "QUINTO":5}
INFRA = ["san_fis_fiscal", "acceso_internet", "tiene_3_servbasicos", "sshh_estado", "carpeta", "pizarra",
         "tipodeabastecimientodeagua", "tipodeabastecimientodeenergíaelé", "tipodeconexiónadesagüe", "conectividad"]
BASELINES = ["B0_mayoritaria", "B1_prevalencia", "B2_grado_previo", "B3_ultimo_grupo",
             "B4_frecuencia_suavizada5", "B5_grado_matricula"]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_csv(frame, path):
    path = Path(path)
    options = {"compression":{"method":"gzip", "compresslevel":2, "mtime":0}} if path.suffix == ".gz" else {}
    frame.to_csv(path, sep=";", index=False, encoding="utf-8-sig", **options)


def load_source():
    components = ["alumno1", "alumno2", "repetidor1", "repetidor2", "desercion_solo1", "desercion_solo2", "retiro_y_desercion1", "retiro_y_desercion2"]
    cols = [ROW] + SERVICE + ["d_niv_mod", "dsc_grado", YEAR, N, D, RATE, "hubo_desercion", "retiro", "repetidor"] + components + INFRA
    types = {c:"category" for c in INFRA + ["d_niv_mod", "dsc_grado"]}
    types.update({c:"string" for c in SERVICE})
    b = pd.read_csv(SOURCE, sep=";", encoding="utf-8-sig", usecols=cols, dtype=types)
    b = b.sort_values(ROW).set_index(ROW, drop=False)
    b.index.name = None
    assert len(b) == 660154 and b[ROW].is_unique
    assert set(b.d_niv_mod.unique()) == set(LEVELS.values())
    assert b[YEAR].between(2015, 2023).all() and b[N].gt(0).all()
    assert np.array_equal(b[N], b.alumno1+b.alumno2)
    assert np.array_equal(b[D], b.desercion_solo1+b.desercion_solo2+b.retiro_y_desercion1+b.retiro_y_desercion2)
    assert np.array_equal(b.repetidor, b.repetidor1+b.repetidor2)
    assert np.allclose(b[RATE], b[D]/b[N], rtol=0, atol=1e-12)
    assert b[D].between(0,b[N]).all() and b.repetidor.between(0,b[N]).all()
    b[LABEL] = b[D].gt(0).astype("int8")
    assert np.array_equal(b[LABEL], b.hubo_desercion)
    words = b.dsc_grado.astype("string").str.extract(r"(PRIMERO|SEGUNDO|TERCERO|CUARTO|QUINTO)$", expand=False)
    b["grado_num"] = words.map(GRADE_MAP).astype("int8")
    assert not b.duplicated(["d_niv_mod"]+KEY+[YEAR]).any()
    return b


def lookup(base, right, on, columns):
    merged = base[[ROW]+on].reset_index(drop=True).merge(right[on+columns], how="left", on=on, sort=False, validate="many_to_one")
    assert len(merged)==len(base) and merged[ROW].is_unique
    return merged.set_index(ROW).reindex(base.index)[columns]


def make_features(b):
    """Historia desplazada: ningún conteo contemporáneo del desenlace entra en X."""
    assert b.d_niv_mod.nunique()==1 and not b.duplicated(KEY+[YEAR]).any()
    max_grade = 4 if str(b.d_niv_mod.iloc[0])==LEVELS["eba"] else 5
    out = b[[ROW]+SERVICE+["dsc_grado", "grado_num", YEAR, N, D, RATE, LABEL]].copy()
    out["grado"] = b.grado_num.astype(str)
    out["anio"] = b[YEAR].astype("float32")
    out["log_matricula"] = np.log1p(b[N])
    out["fraccion_mujeres"] = b.alumno2/b[N]
    out["fraccion_repetidores"] = b.repetidor/b[N]
    sy = b.groupby(SERVICE+[YEAR], sort=False, observed=True)
    sn, ng = sy[N].transform("sum"), sy[N].transform("size")
    out["ctx_log_matricula"] = np.log1p(sn)
    out["ctx_fraccion_grado"] = b[N]/sn
    out["ctx_fraccion_mujeres"] = sy.alumno2.transform("sum")/sn
    out["ctx_fraccion_repetidores"] = sy.repetidor.transform("sum")/sn
    out["ctx_n_grados"] = ng
    out["ctx_cv"] = sy[N].transform("std", ddof=0)/(sn/ng)
    core = ["grado", "anio", N, "log_matricula", "fraccion_mujeres", "fraccion_repetidores",
            "ctx_log_matricula", "ctx_fraccion_grado", "ctx_fraccion_mujeres", "ctx_fraccion_repetidores", "ctx_n_grados", "ctx_cv"]

    s = b[[ROW]+KEY+[YEAR, N, D, RATE, LABEL, "retiro", "repetidor"]].sort_values(KEY+[YEAR], kind="stable")
    g = s.groupby(KEY, sort=False, observed=True)
    out["hist_n_obs"] = g.cumcount()
    out["hist_ultimo_anio"] = g[YEAR].shift(1)
    out["hist_brecha"] = b[YEAR]-out.hist_ultimo_anio
    out["hist_ultima_clase"] = g[LABEL].shift(1)
    out["hist_ultima_tasa"] = g[RATE].shift(1)
    for original, new in [(D,"D"),(N,"N"),("retiro","retiro"),("repetidor","repetidor"),(LABEL,"eventos")]:
        temp = s[KEY].copy()
        temp["lag"] = g[original].shift(1).fillna(0)
        out["hist_acum_"+new] = temp.groupby(KEY, observed=True, sort=False).lag.cumsum()
    out["hist_tasa_ponderada"] = out.hist_acum_D/out.hist_acum_N.replace(0,np.nan)
    out["hist_frecuencia"] = out.hist_acum_eventos/out.hist_n_obs.replace(0,np.nan)
    rates = [g[RATE].shift(k) for k in [1,2,3]]
    classes = [g[LABEL].shift(k) for k in [1,2,3]]
    out["hist_media_tasa3"] = pd.concat(rates,axis=1).mean(axis=1)
    out["hist_media_clase3"] = pd.concat(classes,axis=1).mean(axis=1)
    out["hist_delta_tasa"] = rates[0]-rates[1]
    lag = s[KEY+[YEAR,LABEL,RATE,N]].copy()
    lag[YEAR] += 1
    mapping = {LABEL:"hist_lag1_clase", RATE:"hist_lag1_tasa", N:"hist_lag1_N"}
    lag = lag.rename(columns=mapping)
    for c,v in lookup(b,lag,KEY+[YEAR],list(mapping.values())).items():
        out[c] = v
    out["hist_tiene_lag1"] = out.hist_lag1_N.notna().astype("int8")
    out["hist_delta_log_N"] = np.log1p(b[N])-np.log1p(out.hist_lag1_N)
    svc = b.groupby(SERVICE+[YEAR], observed=True, as_index=False).agg(sd=(D,"sum"),sn=(N,"sum"),eventos=(LABEL,"mean"))
    svc["hist_servicio_tasa_lag1"] = svc.sd/svc.sn
    svc = svc.rename(columns={"sn":"hist_servicio_N_lag1","eventos":"hist_servicio_eventos_lag1"})
    svc[YEAR] += 1
    names = ["hist_servicio_tasa_lag1","hist_servicio_N_lag1","hist_servicio_eventos_lag1"]
    for c,v in lookup(b,svc,SERVICE+[YEAR],names).items():
        out[c] = v
    grade = b.groupby(["grado_num",YEAR], observed=True, as_index=False).agg(n=(LABEL,"size"),ep=(LABEL,"sum"),sd=(D,"sum"),sn=(N,"sum"))
    grade = grade.sort_values(["grado_num",YEAR])
    gg = grade.groupby("grado_num",observed=True)
    grade["hist_grado_prob"] = (gg.ep.cumsum()-grade.ep)/(gg.n.cumsum()-grade.n).replace(0,np.nan)
    grade["hist_grado_tasa"] = (gg.sd.cumsum()-grade.sd)/(gg.sn.cumsum()-grade.sn).replace(0,np.nan)
    grade["media"] = grade.ep/grade.n
    grade["hist_grado_prob_ultimo"] = grade.groupby("grado_num",observed=True).media.shift(1)
    names = ["hist_grado_prob","hist_grado_tasa","hist_grado_prob_ultimo"]
    for c,v in lookup(b,grade,["grado_num",YEAR],names).items():
        out[c] = v
    out["hist_frecuencia_suavizada5"] = (out.hist_acum_eventos+5*out.hist_grado_prob)/(out.hist_n_obs+5)
    out["hist_tasa_suavizada50"] = (out.hist_acum_D+50*out.hist_grado_tasa)/(out.hist_acum_N+50)
    cohort = b[KEY+[YEAR,LABEL,RATE,N]].copy()
    cohort.grado_num += 1
    cohort[YEAR] += 1
    mapping = {LABEL:"hist_cohorte_clase",RATE:"hist_cohorte_tasa",N:"hist_cohorte_N"}
    cohort = cohort.rename(columns=mapping)
    for c,v in lookup(b,cohort,KEY+[YEAR],list(mapping.values())).items():
        out[c] = v
    history = [c for c in out if c.startswith("hist_")]
    census = b[SERVICE+[YEAR]+INFRA].drop_duplicates()
    assert not census.duplicated(SERVICE+[YEAR]).any()
    census["fuente"] = census[YEAR]
    census[YEAR] += 1
    mapping = {c:f"infra_previa_{i+1:02d}" for i,c in enumerate(INFRA)}
    census = census.rename(columns=mapping)
    past = lookup(b,census,SERVICE+[YEAR],list(mapping.values())+["fuente"])
    for c in mapping.values():
        out[c] = past[c].astype("string").fillna("SIN_HISTORIA_CENSAL")
    out["infra_tiene_lag1"] = past.fuente.notna().astype("int8")
    blocks = {"matricula":core, "completo":core+history+list(mapping.values())+["infra_tiene_lag1"]}
    cats = ["grado"]+list(mapping.values())
    for c in set(blocks["completo"])-set(cats):
        out[c] = out[c].astype("float32")
    assert not set(blocks["completo"]).intersection({ROW,D,RATE,LABEL,"hubo_desercion","retiro",*SERVICE})
    assert not np.isinf(out[list(set(blocks["completo"])-set(cats))].to_numpy(float)).any()
    assert (out.hist_ultimo_anio.isna()|out.hist_ultimo_anio.lt(out[YEAR])).all()
    assert out.ctx_n_grados.between(1,max_grade).all()
    assert out[LABEL].equals(b[LABEL])
    return out, blocks, cats, mapping


def recipes(population):
    result = []
    for balanced in [False,True]:
        suffix = "balanceada" if balanced else "natural"
        result.append(dict(id=f"Logistica_{suffix}", family="Logistica",block="completo",
                           params=dict(C=0.1, l1_ratio=0, solver="lbfgs",max_iter=1000,tol=1e-5,
                                       class_weight="balanced" if balanced else None,random_state=42)))
        result.append(dict(id=f"RandomForest_{suffix}",family="RandomForest",block="completo",
                           params=dict(n_estimators=160,max_depth=14,min_samples_leaf=30,max_features="sqrt",
                                       bootstrap=True,class_weight="balanced_subsample" if balanced else None,
                                       random_state=42,n_jobs=2), max_samples_per_tree=30000))
        params = dict(objective="binary",n_estimators=300,num_leaves=15,learning_rate=0.04,
                      min_child_samples=200 if population=="secundaria" else 50,reg_lambda=20,
                      colsample_bytree=0.8,random_state=42,n_jobs=2,verbosity=-1,metric="None",
                      class_weight="balanced" if balanced else None)
        result.append(dict(id=f"LightGBM_{suffix}",family="LightGBM",block="completo",params=params))
    core = next(r for r in result if r["id"]=="LightGBM_natural")
    result.append(dict(id="LightGBM_solo_matricula",family="LightGBM",block="matricula",params=core["params"].copy()))
    return result


def model_input(frame, features, cats):
    x = frame[features].copy()
    for c in set(features).intersection(cats):
        x[c] = x[c].astype("string").fillna("SIN_DATO").astype(str)
    for c in set(features)-set(cats):
        x[c] = x[c].astype("float32")
    return x


def native_input(frame, features, vocab):
    x = frame[features].copy()
    for c in features:
        if c in vocab:
            s = x[c].astype("string").fillna("SIN_DATO").astype(str)
            x[c] = pd.Categorical(s.where(s.isin(vocab[c]),pd.NA),categories=vocab[c])
        else:
            x[c] = x[c].astype("float32")
    return x


def fit_model(recipe, train, blocks, cats):
    features = blocks[recipe["block"]]
    categorical = [c for c in features if c in cats]
    bundle = dict(receta=recipe,predictores=features,categoricas=categorical,
                  ajuste_anios=sorted(int(y) for y in train[YEAR].unique()),n_ajuste=len(train),
                  objetivo="1 si desertores>0 en servicio×grado×año; 0 si desertores=0")
    if recipe["family"]=="LightGBM":
        vocab = {c:sorted(train[c].astype("string").fillna("SIN_DATO").astype(str).unique().tolist()) for c in categorical}
        model = LGBMClassifier(**recipe["params"])
        model.fit(native_input(train,features,vocab),train[LABEL],categorical_feature=categorical)
        bundle.update(modelo=model,vocabulario=vocab)
    else:
        numeric = [c for c in features if c not in categorical]
        num_steps = [("imputar",SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True))]
        if recipe["family"]=="Logistica":
            num_steps.append(("escalar",StandardScaler()))
            model = LogisticRegression(**recipe["params"])
        else:
            params = recipe["params"].copy()
            params["max_samples"] = min(len(train),recipe["max_samples_per_tree"])
            model = RandomForestClassifier(**params)
        prep = ColumnTransformer([
            ("numericas",Pipeline(num_steps),numeric),
            ("categoricas",OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32),categorical)
        ],sparse_threshold=0)
        pipeline = Pipeline([("preparar",prep),("clasificador",model)])
        pipeline.fit(model_input(train,features,cats),train[LABEL])
        bundle.update(modelo=pipeline,vocabulario=None)
    return bundle


def raw_probability(bundle, frame):
    recipe, features = bundle["receta"],bundle["predictores"]
    model = bundle["modelo"]
    if recipe["family"]=="LightGBM":
        p = model.predict_proba(native_input(frame,features,bundle["vocabulario"]))[:,1]
    else:
        estimator = model.named_steps["clasificador"]
        jobs = estimator.n_jobs if isinstance(estimator,RandomForestClassifier) else None
        try:
            if jobs is not None:
                estimator.n_jobs=1
            p = model.predict_proba(model_input(frame,features,bundle["categoricas"]))[:,1]
        finally:
            if jobs is not None:
                estimator.n_jobs=jobs
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p


def calibrate_fit(y,p):
    score = logit(np.clip(np.asarray(p,float),1e-12,1-1e-12))
    y = np.asarray(y,float)
    def objective(theta):
        z = theta[0]*score+theta[1]
        residual = expit(z)-y
        return float(np.mean(np.logaddexp(0,z)-y*z)), np.array([np.mean(residual*score),np.mean(residual)])
    fit = minimize(objective,[1.,0.],jac=True,method="L-BFGS-B",bounds=[(1e-4,20),(-20,20)],
                   options={"maxiter":500,"ftol":1e-12,"gtol":1e-8})
    assert fit.success,str(fit.message)
    return dict(a=float(fit.x[0]),b=float(fit.x[1]),metodo="Sigmoide monótona sobre logit de probabilidades OOF 2021–2022")


def calibrated(p,calibration):
    if calibration is None:
        return np.asarray(p,float)
    return expit(calibration["a"]*logit(np.clip(np.asarray(p,float),1e-12,1-1e-12))+calibration["b"])


def choose_threshold(y,p):
    fpr,tpr,thresholds = roc_curve(y,p,drop_intermediate=False)
    valid = np.isfinite(thresholds)&(thresholds>=0)&(thresholds<=1)
    score = .5*(tpr+1-fpr)
    positions = np.flatnonzero(valid & np.isclose(score,np.max(score[valid]),rtol=0,atol=1e-12))
    # Elegir un punto entre scores evita que el redondeo CSV cambie un empate.
    choices=[]
    for i in positions:
        lower=thresholds[i+1] if i+1<len(thresholds) and np.isfinite(thresholds[i+1]) else 0.
        choices.append(float((thresholds[i]+lower)/2))
    return choices[int(np.argmin(np.abs(np.asarray(choices)-.5)))]


def confusion_metrics(tn,fp,fn,tp):
    div = lambda a,b:float(a/b) if b else 0.
    precision,recall,specificity = div(tp,tp+fp),div(tp,tp+fn),div(tn,tn+fp)
    return dict(exactitud=div(tp+tn,tn+fp+fn+tp),exactitud_balanceada=.5*(recall+specificity),
                precision=precision,sensibilidad=recall,especificidad=specificity,
                F1=div(2*tp,2*tp+fp+fn),F1_macro=.5*(div(2*tp,2*tp+fp+fn)+div(2*tn,2*tn+fp+fn)),
                TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))


def metrics(y,p,threshold=.5):
    y,p = np.asarray(y,int),np.asarray(p,float)
    tn,fp,fn,tp = confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
    return dict(n=len(y),positivos=int(y.sum()),prevalencia=float(y.mean()),umbral=float(threshold),
                ROC_AUC=float(roc_auc_score(y,p)),AP=float(average_precision_score(y,p)),
                Brier=float(brier_score_loss(y,p)),LogLoss=float(log_loss(y,p,labels=[0,1])),
                alertas_pct=100*float(np.mean(p>=threshold)),probabilidad_media_pct=100*float(p.mean()),
                **confusion_metrics(tn,fp,fn,tp))


def enrollment_bin(n):
    return pd.cut(n,[0,5,10,20,50,100,np.inf],labels=["1–5","6–10","11–20","21–50","51–100",">100"]).astype("string")


def baseline_predict(name,train,val):
    prevalence = float(train[LABEL].mean())
    previous = train.loc[train[YEAR].eq(train[YEAR].max())]
    g = previous.groupby("grado_num")[LABEL].mean()
    fallback = val.grado_num.map(g).fillna(prevalence).to_numpy(float)
    if name=="B0_mayoritaria":
        return np.full(len(val),float(prevalence>=.5))
    if name=="B1_prevalencia":
        return np.full(len(val),prevalence)
    if name=="B2_grado_previo":
        return fallback
    if name=="B3_ultimo_grupo":
        return np.where(val.hist_ultima_clase.notna(),val.hist_ultima_clase,fallback)
    if name=="B4_frecuencia_suavizada5":
        return val.hist_frecuencia_suavizada5.fillna(pd.Series(fallback,index=val.index)).to_numpy(float)
    if name=="B5_grado_matricula":
        t = train[["grado_num",N,LABEL]].copy()
        t["estrato"] = enrollment_bin(t[N])
        grouped = t.groupby(["grado_num","estrato"],observed=True)[LABEL].agg(["sum","size"])
        prior = t.groupby("grado_num")[LABEL].mean()
        grouped["p"] = (grouped["sum"]+20*grouped.index.get_level_values("grado_num").map(prior))/(grouped["size"]+20)
        v = val[[ROW,"grado_num",N]].copy()
        v["estrato"] = enrollment_bin(v[N])
        values = lookup(v,grouped.reset_index(),["grado_num","estrato"],["p"])["p"]
        return values.fillna(pd.Series(fallback,index=val.index)).to_numpy(float)
    raise ValueError(name)


def prediction_frame(frame,p_raw,p,threshold,name,stage):
    keep = [c for c in [ROW,*SERVICE,"dsc_grado","grado_num",YEAR,N,D,RATE,LABEL] if c in frame]
    result = frame[keep].copy()
    result["modelo"] = name
    result["etapa"] = stage
    result["prob_sin_calibrar"] = p_raw
    result["prob_grupo_con_desercion"] = p
    result["prob_grupo_con_desercion_pct"] = 100*np.asarray(p)
    result["umbral"] = threshold
    result["clase_predicha"] = (np.asarray(p)>=threshold).astype("int8")
    return result
