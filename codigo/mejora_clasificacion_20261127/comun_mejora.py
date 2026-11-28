"""Mejora y explicación de clasificadores agregados; no modifica la versión inicial."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"03_codigo/clasificacion_secundaria_eba"))
from comun_clasificacion import (ROW,YEAR,N,D,RATE,LABEL,SERVICE,LEVELS,save_json,read_json,
    save_csv,sha256,fit_model,native_input,raw_probability,calibrated,calibrate_fit,metrics,prediction_frame)
from estudio_clasificacion import load_matrix,row_digest

OLD=ROOT/"04_resultados/clasificacion_secundaria_eba_20261127"
OUT=ROOT/"04_resultados/mejora_clasificacion_correlaciones_20261127"
COMPACT=["grado",N,"fraccion_mujeres","fraccion_repetidores","ctx_log_matricula","ctx_fraccion_grado","ctx_cv",
         "hist_ultima_clase","hist_frecuencia_suavizada5","hist_lag1_tasa","hist_tasa_ponderada",
         "hist_cohorte_tasa","hist_delta_log_N","hist_servicio_eventos_lag1","hist_servicio_tasa_lag1",
         "hist_n_obs","hist_brecha","hist_tiene_lag1","infra_previa_02","infra_previa_03"]
CANONICAL=[N,"ctx_log_matricula","fraccion_mujeres","fraccion_repetidores","hist_ultima_clase",
           "hist_frecuencia","hist_lag1_tasa","hist_tasa_ponderada","hist_cohorte_tasa",
           "hist_delta_log_N","hist_servicio_eventos_lag1"]
LABELS={
    N:"Matrícula del grupo","ctx_log_matricula":"Matrícula del servicio (log)","log_matricula":"Matrícula del grupo (log)",
    "fraccion_mujeres":"Proporción de mujeres","fraccion_repetidores":"Proporción de repetidores",
    "ctx_fraccion_grado":"Peso del grado en el servicio","ctx_cv":"Variación de matrícula entre grados",
    "ctx_fraccion_mujeres":"Mujeres del servicio","ctx_fraccion_repetidores":"Repetidores del servicio",
    "ctx_n_grados":"Número de grados observados","grado":"Grado educativo","anio":"Año",
    "hist_ultima_clase":"Deserción en la última observación","hist_frecuencia":"Frecuencia histórica de deserción",
    "hist_frecuencia_suavizada5":"Frecuencia histórica suavizada","hist_lag1_tasa":"Tasa de deserción del año previo",
    "hist_tasa_ponderada":"Tasa histórica ponderada","hist_tasa_suavizada50":"Tasa histórica suavizada",
    "hist_cohorte_tasa":"Tasa previa del grado anterior","hist_delta_log_N":"Cambio de matrícula del grupo",
    "hist_servicio_eventos_lag1":"Grados con deserción del servicio previo",
    "hist_servicio_tasa_lag1":"Tasa previa del servicio","hist_ultima_tasa":"Última tasa observada",
    "hist_n_obs":"Número de años de historia","hist_brecha":"Brecha de historia","hist_tiene_lag1":"Disponibilidad del año previo",
    "hist_ultimo_anio":"Último año histórico","hist_acum_D":"Desertores históricos acumulados",
    "hist_acum_N":"Matrícula histórica acumulada","hist_acum_eventos":"Años históricos con deserción",
    "hist_acum_retiro":"Retiros históricos acumulados","hist_acum_repetidor":"Repetidores históricos acumulados",
    "hist_media_tasa3":"Tasa media de últimas 3 observaciones","hist_media_clase3":"Eventos en últimas 3 observaciones",
    "hist_delta_tasa":"Cambio de la última tasa","hist_lag1_clase":"Deserción en el año previo",
    "hist_lag1_N":"Matrícula del año previo","hist_servicio_N_lag1":"Matrícula previa del servicio",
    "hist_grado_prob":"Frecuencia histórica del grado","hist_grado_tasa":"Tasa histórica del grado",
    "hist_grado_prob_ultimo":"Frecuencia del grado en el año previo","hist_cohorte_clase":"Deserción previa del grado anterior",
    "hist_cohorte_N":"Matrícula previa del grado anterior","infra_tiene_lag1":"Disponibilidad de infraestructura previa",
    "infra_previa_01":"Saneamiento físico previo","infra_previa_02":"Internet previo","infra_previa_03":"Servicios básicos previos",
    "infra_previa_04":"Estado de servicios higiénicos previo","infra_previa_05":"Carpetas previas","infra_previa_06":"Pizarras previas",
    "infra_previa_07":"Abastecimiento de agua previo","infra_previa_08":"Energía eléctrica previa",
    "infra_previa_09":"Desagüe previo","infra_previa_10":"Conectividad previa",LABEL:"Grupo con deserción (0/1)"}


def label(name):
    return LABELS.get(name,name)


def recipes(pop):
    rf=dict(n_estimators=160,max_depth=16,min_samples_leaf=20,max_features=.5,bootstrap=True,
            class_weight=None,random_state=42,n_jobs=2)
    gb=dict(objective="binary",n_estimators=220,num_leaves=15,learning_rate=.04,
            min_child_samples=200 if pop=="secundaria" else 40,reg_lambda=20,colsample_bytree=.8,
            random_state=42,n_jobs=2,verbosity=-1,metric="None",class_weight=None)
    return [dict(id="RF_compacto",family="RandomForest",block="compacto",params=rf.copy(),max_samples_per_tree=20000,window=None,half_life=None),
            dict(id="RF_reciente" if pop=="secundaria" else "RF_compacto_suave",family="RandomForest",block="compacto",
                 params={**rf,"min_samples_leaf":20 if pop=="secundaria" else 40},max_samples_per_tree=20000,
                 window=4 if pop=="secundaria" else None,half_life=None),
            dict(id="GBM_reciente",family="LightGBM",block="completo",params=gb.copy(),window=4,half_life=None),
            dict(id="GBM_compacto_decaimiento",family="LightGBM",block="compacto",params=gb.copy(),window=None,half_life=2)]


def fit_candidate(recipe,train,blocks,cats):
    original=train
    if recipe["window"] is not None:
        maximum=int(train[YEAR].max())
        train=train.loc[train[YEAR]>=maximum-recipe["window"]+1]
    if recipe["half_life"] is None:
        bundle=fit_model(recipe,train,blocks,cats)
    else:
        from lightgbm import LGBMClassifier
        features=blocks[recipe["block"]]
        categorical=[c for c in features if c in cats]
        vocab={c:sorted(train[c].astype("string").fillna("SIN_DATO").astype(str).unique().tolist()) for c in categorical}
        age=int(train[YEAR].max())-train[YEAR].to_numpy(float)
        weights=2.**(-age/recipe["half_life"])
        weights/=weights.mean()
        model=LGBMClassifier(**recipe["params"])
        model.fit(native_input(train,features,vocab),train[LABEL],sample_weight=weights,categorical_feature=categorical)
        bundle=dict(receta=recipe,modelo=model,vocabulario=vocab,predictores=features,categoricas=categorical,
                    ajuste_anios=sorted(int(y) for y in train[YEAR].unique()),n_ajuste=len(train),
                    objetivo="1 si D>0 en servicio×grado×año")
    bundle.update(ids_ajuste_sha256=row_digest(train),n_disponibles=len(original),receta=recipe)
    return bundle


def raw_score(bundle,frame):
    if bundle["tipo"]=="simple":
        return raw_probability(bundle["componente"],frame)
    weights=bundle["pesos"]
    return sum(w*raw_probability(b,frame) for w,b in zip(weights,bundle["componentes"]))


def choose_macro_threshold(y,p,minimum_recall=.5):
    y=np.asarray(y,int);p=np.asarray(p,float)
    order=np.argsort(-p,kind="stable")
    ys=y[order];ps=p[order]
    ends=np.flatnonzero(np.r_[ps[1:]!=ps[:-1],True])
    tp=np.cumsum(ys)[ends].astype(float);fp=ends+1-tp
    fn=y.sum()-tp;tn=(len(y)-y.sum())-fp
    fpos=np.divide(2*tp,2*tp+fp+fn,out=np.zeros_like(tp),where=2*tp+fp+fn>0)
    fneg=np.divide(2*tn,2*tn+fp+fn,out=np.zeros_like(tp),where=2*tn+fp+fn>0)
    score=(fpos+fneg)/2
    recall=tp/y.sum()
    valid=recall>=minimum_recall
    best=np.flatnonzero(valid&np.isclose(score,np.max(score[valid]),rtol=0,atol=1e-12))
    candidates=[]
    for i in best:
        lower=ps[ends[i]+1] if ends[i]+1<len(ps) else 0.
        candidates.append(float((ps[ends[i]]+lower)/2))
    return candidates[int(np.argmin(np.abs(np.asarray(candidates)-.5)))]


def groups(features):
    sets={
      "Tamaño actual del grupo y servicio":[N,"log_matricula","ctx_log_matricula","ctx_fraccion_grado","ctx_n_grados","ctx_cv"],
      "Grado y referencias del grado":["grado","hist_grado_prob","hist_grado_tasa","hist_grado_prob_ultimo"],
      "Composición por sexo":["fraccion_mujeres","ctx_fraccion_mujeres"],
      "Repetición actual y anterior":["fraccion_repetidores","ctx_fraccion_repetidores","hist_acum_repetidor"],
      "Historia de deserción del grupo":["hist_ultima_clase","hist_ultima_tasa","hist_acum_D","hist_acum_eventos","hist_tasa_ponderada",
             "hist_frecuencia","hist_media_tasa3","hist_media_clase3","hist_delta_tasa","hist_lag1_clase","hist_lag1_tasa","hist_frecuencia_suavizada5","hist_tasa_suavizada50"],
      "Matrícula histórica y cambios":["hist_acum_N","hist_lag1_N","hist_delta_log_N"],
      "Historia de deserción del servicio":["hist_servicio_tasa_lag1","hist_servicio_eventos_lag1","hist_servicio_N_lag1"],
      "Grado anterior":["hist_cohorte_clase","hist_cohorte_tasa","hist_cohorte_N"],
      "Cobertura y antigüedad de historia":["hist_n_obs","hist_ultimo_anio","hist_brecha","hist_tiene_lag1","anio"],
      "Retiros históricos":["hist_acum_retiro"],
      "Infraestructura previa":[c for c in features if c.startswith("infra_")]}
    sets={k:[c for c in v if c in features] for k,v in sets.items()}
    sets={k:v for k,v in sets.items() if v}
    flat=[c for v in sets.values() for c in v]
    assert len(flat)==len(set(flat)) and set(flat)==set(features),(set(features)-set(flat))
    return sets
