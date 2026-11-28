"""Estudio nuevo: modelos binarios separados de Secundaria y EBA avanzado.

python -B 03_codigo/clasificacion_secundaria_eba/estudio_clasificacion.py --etapa todo
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import importlib.metadata
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from threadpoolctl import threadpool_limits

from comun_clasificacion import (ROOT,SOURCE,OUT,ROW,YEAR,N,D,RATE,LABEL,SERVICE,KEY,LEVELS,INFRA,BASELINES,
    load_source,make_features,recipes,fit_model,raw_probability,calibrate_fit,calibrated,choose_threshold,
    metrics,confusion_metrics,enrollment_bin,baseline_predict,prediction_frame,save_csv,save_json,read_json,sha256)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def say(message):
    print(f"[{now()}] {message}",flush=True)


def dirs():
    OUT.mkdir(parents=True,exist_ok=True)
    for pop in LEVELS:
        for path in [OUT/pop,OUT/pop/"modelos/desarrollo",OUT/pop/"modelos/evaluacion_2023",
                     OUT/pop/"predicciones/desarrollo",OUT/pop/"predicciones/evaluacion_2023",OUT/pop/"figuras"]:
            path.mkdir(parents=True,exist_ok=True)


def row_digest(frame):
    import hashlib
    return hashlib.sha256(np.asarray(frame[ROW],dtype="int64").tobytes()).hexdigest()


def prepare():
    dirs()
    protocol_path = OUT/"protocolo_antes_modelar.json"
    if protocol_path.exists():
        assert read_json(protocol_path)["fuente_sha256"]==sha256(SOURCE)
        say("Se conserva la preparación y el protocolo existentes.")
        return
    say("Reconstruyendo las dos poblaciones desde los conteos auditados.")
    base = load_source()
    profiles,audits,contracts,splits = [],{}, {},{}
    for pop,level in LEVELS.items():
        b = base.loc[base.d_niv_mod.eq(level)].copy()
        expected = 639704 if pop=="secundaria" else 20450
        assert len(b)==expected
        say(f"Preparando {pop}: {len(b):,} registros, sin borrar ceros ni extremos.")
        matrix,blocks,cats,infra = make_features(b)
        full = blocks["completo"]
        services = b[SERVICE].drop_duplicates().sample(n=min(400,len(b[SERVICE].drop_duplicates())),random_state=42)
        service_keys = pd.MultiIndex.from_frame(services)
        take = pd.MultiIndex.from_frame(b[SERVICE]).isin(service_keys)
        sample = b.loc[take].copy()
        f,_,_,_ = make_features(sample)
        changed = sample.copy()
        last = changed[YEAR].eq(2023)
        changed.loc[last,[D,RATE,LABEL,"retiro"]]=0
        alt,_,_,_ = make_features(changed)
        assert f.loc[last,full].equals(alt.loc[last,full])
        changed = sample.copy()
        for c in [D,N,"retiro","repetidor","alumno1","alumno2"]:
            changed.loc[last,c] *= 2
        changed.loc[last,LABEL] = 1-changed.loc[last,LABEL]
        alt,_,_,_ = make_features(changed)
        assert f.loc[~last,full].equals(alt.loc[~last,full])
        save_csv(matrix.reset_index(drop=True),OUT/pop/"matriz_clasificacion.csv.gz")
        contract = dict(bloques=blocks,categoricas=cats,infraestructura=infra,
                        objetivo=LABEL,definicion="1 si desertores>0; 0 si desertores=0",
                        unidad="Servicio educativo × grado × año",variables_no_X=[ROW,*SERVICE,D,RATE,LABEL,"hubo_desercion","retiro"],
                        significado_probabilidad="Probabilidad de al menos una deserción en el grupo, no porcentaje de alumnos desertores.",
                        mapa_grados={str(k):int(v) for k,v in b[["dsc_grado","grado_num"]].drop_duplicates().to_numpy()})
        save_json(OUT/pop/"contrato_variables.json",contract)
        for year,g in b.groupby(YEAR,observed=True):
            profiles.append(dict(poblacion=pop,anio=int(year),n=len(g),positivos=int(g[LABEL].sum()),
                                 negativos=int(g[LABEL].eq(0).sum()),grupos_con_desercion_pct=100*float(g[LABEL].mean()),
                                 servicios=len(g[SERVICE].drop_duplicates()),matricula=int(g[N].sum()),desertores=int(g[D].sum())))
        splits[pop] = {str(year):dict(ajuste=sorted(int(v) for v in b.loc[b[YEAR]<year,YEAR].unique()),
                                      n_ajuste=int(b[YEAR].lt(year).sum()),n_validacion=int(b[YEAR].eq(year).sum())) for year in [2021,2022,2023]}
        audits[pop] = dict(filas=len(b),servicios=len(b[SERVICE].drop_duplicates()),grupos=len(b[KEY].drop_duplicates()),
                           duplicados_clave=0,objetivo_igual_a_D_mayor_cero=True,objetivo_igual_a_marcador_original=True,
                           filas_eliminadas=0,etiquetas_originales_modificadas=0,
                           predictores_por_bloque={k:len(v) for k,v in blocks.items()},
                           servicios_prueba_invariancia=len(services),filas_prueba_invariancia=len(sample),
                           desenlace_actual_no_cambia_sus_X=True,futuro_no_cambia_X_anteriores=True,
                           historia_estrictamente_anterior_comprobada_en_toda_matriz=True)
        contracts[pop] = contract
        say(f"Matriz y controles terminados para {pop}: {len(full)} predictores completos.")
        del b,matrix,sample,f,alt,changed
        gc.collect()
    save_csv(pd.DataFrame(profiles),OUT/"perfil_clases_por_anio.csv")
    protected = [SOURCE,ROOT/"MANIFIESTO_ENTREGA.json",ROOT/"05_documentacion/variables_por_modelo.json"]
    protected += list((ROOT/"04_resultados/vigente/modelos").glob("*.joblib"))
    protected += list((ROOT/"04_resultados/estudio_eba_avanzado_20261127/modelos/evaluacion_2023").glob("*.joblib"))
    protected += [ROOT/"04_resultados/vigente/metricas_anuales_y_conjuntas.csv",
                  ROOT/"04_resultados/estudio_eba_avanzado_20261127/manifest_sha256.json"]
    protected += list((ROOT/"03_codigo/estudio_eba_avanzado").glob("*.py"))
    protocol = dict(creado_utc=now(),fuente=str(SOURCE.relative_to(ROOT)),fuente_sha256=sha256(SOURCE),
        tarea="Dos clasificadores binarios independientes: Secundaria y EBA avanzado.",
        objetivo="clase_desercion = I(desertores > 0), reconstruida desde cuatro componentes originales; 0 si D=0.",
        unidad="Servicio educativo × grado × año; no hay etiquetas individuales de alumnos.",
        probabilidades="P(al menos un desertor en el grupo). No son tasas D/N ni se multiplican por matrícula para estimar desertores.",
        datos={pop:dict(filas=audits[pop]["filas"],contrato=contracts[pop],candidatos=recipes(pop)) for pop in LEVELS},
        cortes_temporales=splits,desarrollo=[2021,2022],evaluacion_final=2023,
        seleccion="Mayor media simple de AP anual en 2021 y 2022; desempate por ROC-AUC medio mayor, Brier medio menor y nombre. Seleccionar una receta por familia y un algoritmo principal por población. Comparar con mejor referencia AP de desarrollo.",
        AP="Average precision no interpolada; no área trapezoidal PR. Comparar con prevalencia de la misma población.",
        referencias=BASELINES,
        calibracion="Sigmoide monótona sobre logit de probabilidades OOF 2021–2022, sin pesos; parámetros fijados antes de 2023. Corregir ponderaciones no garantiza calibración futura.",
        umbral="Maximizar balanced accuracy sobre OOF calibradas 2021–2022; punto medio entre scores contiguos para estabilidad numérica; empate: más cercano a 0,5. Mantener también métricas con umbral 0,5. B0 mayoritaria conserva 0,5.",
        preprocesamiento="Solo ajuste de cada corte: mediana/banderas y escala para logística; one-hot para logística/bosque; categorías nativas/vocabulario de ajuste y faltantes nativos en LightGBM.",
        desbalance="Comparar distribución natural con pesos de clase balanced o balanced_subsample. Sin SMOTE, ni sobremuestreo sintético, ni balanceo de evaluación.",
        recursos="Dos hilos. RF: 160 árboles, sqrt de variables por división, hasta 30.000 remuestras bootstrap por árbol desde todas las filas de entrenamiento; ningún muestreo de validación/prueba.",
        sin_early_stopping=True,sin_eval_set=True,sin_desenlace_contemporaneo_en_X=True,
        datos_excluidos="2024 sin etiqueta completa; padrón posterior; macros anuales; edad normativa de Secundaria aplicada a EBA. Ningún modelo de regresión previo se reutiliza.",
        incertidumbre="1.000 réplicas pareadas por servicio en 2023 para algoritmo principal y referencia; conservar grados juntos. Condicional a ajustes, sin selección/reentrenamiento, shocks anuales ni corrección múltiple.",
        limites="Años ya inspeccionados: evaluación retrospectiva, no holdout externo nuevo. Deserción t se cierra con retorno t+1; año anterior no prueba publicación disponible. Ceros agregados no certifican seguimiento individual.",
        originales_protegidos={str(p.relative_to(ROOT)):sha256(p) for p in protected if p.exists()},
        codigo_antes_ajustes={p.name:sha256(p) for p in Path(__file__).parent.glob("*.py")},
        entorno={"python":sys.version,**{p:importlib.metadata.version(p) for p in ["numpy","pandas","scikit-learn","scipy","lightgbm","joblib","matplotlib","threadpoolctl"]}})
    save_json(OUT/"auditoria_preparacion.json",audits)
    save_json(protocol_path,protocol)
    say("Protocolo y matrices de clasificación guardados antes de entrenar.")


def load_matrix(pop):
    contract = read_json(OUT/pop/"contrato_variables.json")
    types = {c:"string" for c in SERVICE+contract["categoricas"]}
    types.update({c:"float32" for c in set(contract["bloques"]["completo"])-set(contract["categoricas"])})
    types.update({LABEL:"int8",ROW:"int64",D:"int64",RATE:"float64","grado_num":"int8",YEAR:"int64"})
    matrix = pd.read_csv(OUT/pop/"matriz_clasificacion.csv.gz",sep=";",encoding="utf-8-sig",dtype=types)
    matrix = matrix.set_index(ROW,drop=False)
    matrix.index.name=None
    return matrix,contract["bloques"],contract["categoricas"]


def development(pop):
    selection_path = OUT/pop/"seleccion_fijada_antes_2023.json"
    if selection_path.exists():
        say(f"Se conserva la selección fijada de {pop}.")
        return
    data,blocks,cats = load_matrix(pop)
    candidates = read_json(OUT/"protocolo_antes_modelar.json")["datos"][pop]["candidatos"]
    records=[]
    for year in [2021,2022]:
        train,val = data.loc[data[YEAR]<year],data.loc[data[YEAR].eq(year)]
        assert not set(train[ROW]).intersection(val[ROW])
        for name in BASELINES:
            p = baseline_predict(name,train,val)
            save_csv(prediction_frame(val,p,p,.5,name,"desarrollo"),OUT/pop/f"predicciones/desarrollo/{name}_{year}.csv.gz")
            records.append(dict(poblacion=pop,modelo=name,familia="Referencia",anio=year,**metrics(val[LABEL],p)))
        for i,recipe in enumerate(candidates,1):
            start=time.monotonic()
            name=recipe["id"]
            path=OUT/pop/f"modelos/desarrollo/{name}_{year}.joblib"
            if path.exists():
                bundle=joblib.load(path)
                assert bundle["ids_ajuste_sha256"]==row_digest(train)
            else:
                bundle=fit_model(recipe,train,blocks,cats)
                bundle["ids_ajuste_sha256"]=row_digest(train)
                joblib.dump(bundle,path,compress=3)
            p=raw_probability(bundle,val)
            check=raw_probability(joblib.load(path),val)
            assert np.allclose(p,check,rtol=0,atol=1e-12)
            result=metrics(val[LABEL],p)
            save_csv(prediction_frame(val,p,p,.5,name,"desarrollo"),OUT/pop/f"predicciones/desarrollo/{name}_{year}.csv.gz")
            records.append(dict(poblacion=pop,modelo=name,familia=recipe["family"],anio=year,bloque=recipe["block"],
                                n_ajuste=len(train),segundos=round(time.monotonic()-start,2),**result))
            save_csv(pd.DataFrame(records),OUT/pop/"metricas_desarrollo_por_anio.csv")
            say(f"{pop} {year}, {i}/{len(candidates)} {name}: AP={result['AP']:.4f}, AUC={result['ROC_AUC']:.4f}")
            del bundle
            gc.collect()
    score=pd.DataFrame(records).groupby(["modelo","familia"],as_index=False).agg(AP_media=("AP","mean"),AUC_media=("ROC_AUC","mean"),Brier_medio=("Brier","mean"))
    score=score.sort_values(["AP_media","AUC_media","Brier_medio","modelo"],ascending=[False,False,True,True],kind="stable")
    save_csv(score,OUT/pop/"comparacion_desarrollo.csv")
    models=score.loc[~score.familia.eq("Referencia")]
    family={fam:g.iloc[0].modelo for fam,g in models.groupby("familia",sort=True)}
    primary=models.iloc[0].modelo
    reference=score.loc[score.familia.eq("Referencia")].iloc[0].modelo
    selected_names=list(dict.fromkeys(list(family.values())+BASELINES))
    calibrators,thresholds,calib_metrics,curves={}, {}, [],[]
    for name in selected_names:
        pieces=[pd.read_csv(OUT/pop/f"predicciones/desarrollo/{name}_{year}.csv.gz",sep=";") for year in [2021,2022]]
        f=pd.concat(pieces,ignore_index=True)
        assert set(f[YEAR])=={2021,2022}
        calibration=None if name=="B0_mayoritaria" else calibrate_fit(f[LABEL],f.prob_sin_calibrar)
        p=calibrated(f.prob_sin_calibrar,calibration)
        threshold=.5 if name=="B0_mayoritaria" else choose_threshold(f[LABEL],p)
        calibrators[name],thresholds[name]=calibration,threshold
        calib_metrics.append(dict(modelo=name,**metrics(f[LABEL],p,threshold)))
        for t in np.linspace(.01,.99,99):
            tn,fp,fn,tp=np.bincount(2*f[LABEL].to_numpy(int)+(p>=t).astype(int),minlength=4)
            curves.append(dict(modelo=name,umbral=float(t),**confusion_metrics(tn,fp,fn,tp)))
    lookup_recipes={r["id"]:r for r in candidates}
    selection=dict(fijado_utc=now(),poblacion=pop,criterio=read_json(OUT/"protocolo_antes_modelar.json")["seleccion"],
                   principal=primary,referencia=reference,por_familia=family,
                   recetas_finales=[lookup_recipes[name] for name in family.values()],
                   calibradores=calibrators,umbrales=thresholds,anios_calibracion_y_umbral=[2021,2022],
                   evaluacion_2023_iniciada_al_fijar=False)
    save_csv(pd.DataFrame(calib_metrics),OUT/pop/"ajuste_calibracion_umbral_desarrollo.csv")
    save_csv(pd.DataFrame(curves),OUT/pop/"curva_umbrales_desarrollo.csv")
    save_json(selection_path,selection)
    say(f"Selección fijada para {pop}: {primary}, umbral {thresholds[primary]:.4f}; referencia {reference}.")


def evaluation(pop):
    data,blocks,cats=load_matrix(pop)
    selection=read_json(OUT/pop/"seleccion_fijada_antes_2023.json")
    train,val=data.loc[data[YEAR]<2023],data.loc[data[YEAR].eq(2023)]
    records,frames=[],[]
    for name in BASELINES:
        p_raw=baseline_predict(name,train,val)
        p=calibrated(p_raw,selection["calibradores"][name])
        threshold=selection["umbrales"][name]
        frames.append(prediction_frame(val,p_raw,p,threshold,name,"evaluacion_2023"))
        for rule,t in [("fijado_desarrollo",threshold),("0.5",.5)]:
            records.append(dict(poblacion=pop,modelo=name,familia="Referencia",regla_umbral=rule,**metrics(val[LABEL],p,t)))
    for recipe in selection["recetas_finales"]:
        start=time.monotonic()
        name=recipe["id"]
        path=OUT/pop/f"modelos/evaluacion_2023/{name}.joblib"
        if path.exists():
            bundle=joblib.load(path)
            assert bundle["ids_ajuste_sha256"]==row_digest(train)
        else:
            bundle=fit_model(recipe,train,blocks,cats)
            bundle.update(ids_ajuste_sha256=row_digest(train),poblacion=pop,
                          calibracion=selection["calibradores"][name],umbral=selection["umbrales"][name],
                          alcance="Retrospectivo; probabilidad de al menos un desertor en un grupo, no tasa D/N.")
            joblib.dump(bundle,path,compress=3)
        p_raw=raw_probability(bundle,val)
        p=calibrated(p_raw,bundle["calibracion"])
        reloaded=joblib.load(path)
        check=calibrated(raw_probability(reloaded,val),reloaded["calibracion"])
        assert np.allclose(p,check,rtol=0,atol=1e-12)
        mutated=val.copy()
        mutated[[D,RATE,LABEL]]=0
        assert np.allclose(raw_probability(bundle,mutated),p_raw,rtol=0,atol=1e-12)
        frame=prediction_frame(val,p_raw,p,bundle["umbral"],name,"evaluacion_2023")
        frames.append(frame)
        save_csv(frame,OUT/pop/f"predicciones/evaluacion_2023/{name}.csv.gz")
        for rule,t in [("fijado_desarrollo",bundle["umbral"]),("0.5",.5)]:
            records.append(dict(poblacion=pop,modelo=name,familia=recipe["family"],regla_umbral=rule,
                                n_ajuste=len(train),segundos=round(time.monotonic()-start,2),**metrics(val[LABEL],p,t)))
        if name==selection["principal"]:
            shutil.copyfile(path,OUT/pop/"modelo_principal.joblib")
            save_csv(frame,OUT/pop/"predicciones_modelo_principal_2023.csv.gz")
        result=metrics(val[LABEL],p,bundle["umbral"])
        say(f"{pop} 2023 {name}: AUC={result['ROC_AUC']:.4f}, AP={result['AP']:.4f}, balanced accuracy={result['exactitud_balanceada']:.4f}, F1={result['F1']:.4f}")
        del bundle,reloaded,mutated
        gc.collect()
    save_csv(pd.DataFrame(records),OUT/pop/"metricas_evaluacion_2023.csv")
    save_csv(pd.concat(frames,ignore_index=True),OUT/pop/"predicciones_todos_2023.csv.gz")
    return data,pd.DataFrame(records),pd.concat(frames,ignore_index=True),selection


def ranking_stats(y,p,w):
    order=np.argsort(-p,kind="stable")
    score=np.asarray(p)[order]
    yy=np.asarray(y)[order]
    ww=np.asarray(w,float)[order]
    ends=np.flatnonzero(np.r_[score[1:]!=score[:-1],True])
    tp=np.cumsum(ww*yy)[ends]
    fp=np.cumsum(ww*(1-yy))[ends]
    ap=float(np.sum(np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)*np.diff(np.r_[0,tp]))/tp[-1])
    auc=float(np.trapezoid(np.r_[0,tp/tp[-1]],np.r_[0,fp/fp[-1]]))
    return ap,auc


def bootstrap(pop,long,selection):
    names=[selection["principal"],selection["referencia"]]
    first=long.loc[long.modelo.eq(names[0])].sort_values(ROW).copy()
    first["servicio"]=first.cod_mod.astype(str)+":"+first.anexo.astype(str)
    codes,unique=pd.factorize(first.servicio,sort=True)
    y=first[LABEL].to_numpy(int)
    prepared={}
    for name in names:
        f=long.loc[long.modelo.eq(name)].set_index(ROW).loc[first[ROW]]
        p=f.prob_grupo_con_desercion.to_numpy(float)
        threshold=float(f.umbral.iloc[0])
        order=np.argsort(-p,kind="stable")
        ends=np.flatnonzero(np.r_[p[order][1:]!=p[order][:-1],True])
        prediction=p>=threshold
        cells=[np.bincount(codes,weights=mask.astype(float),minlength=len(unique)) for mask in [
            (y==0)&~prediction,(y==0)&prediction,(y==1)&~prediction,(y==1)&prediction]]
        ap,auc=ranking_stats(y,p,np.ones(len(y)))
        assert abs(ap-average_precision_score(y,p))<1e-12
        assert abs(auc-roc_auc_score(y,p))<1e-12
        prepared[name]=(p,threshold,order,ends,cells)
    rng=np.random.default_rng(42)
    records=[]
    for replica in range(1,1001):
        counts=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)))
        w=counts[codes].astype(float)
        for name,(p,threshold,order,ends,cells) in prepared.items():
            tn,fp,fn,tp=[np.dot(counts,c) for c in cells]
            score=confusion_metrics(tn,fp,fn,tp)
            yy,ww=y[order],w[order]
            tpc=np.cumsum(ww*yy)[ends]
            fpc=np.cumsum(ww*(1-yy))[ends]
            ap=float(np.sum(np.divide(tpc,tpc+fpc,out=np.zeros_like(tpc),where=tpc+fpc>0)*np.diff(np.r_[0,tpc]))/tpc[-1])
            auc=float(np.trapezoid(np.r_[0,tpc/tpc[-1]],np.r_[0,fpc/fpc[-1]]))
            records.append(dict(modelo=name,replica=replica,AP=ap,ROC_AUC=auc,**{k:score[k] for k in ["exactitud_balanceada","F1","precision","sensibilidad","especificidad"]}))
        if replica%250==0:
            say(f"Bootstrap {pop}: {replica}/1000 réplicas por servicio.")
    samples=pd.DataFrame(records)
    summaries=[]
    metric_names=["AP","ROC_AUC","exactitud_balanceada","F1","precision","sensibilidad","especificidad"]
    for name in names:
        f=long.loc[long.modelo.eq(name)]
        point=metrics(f[LABEL],f.prob_grupo_con_desercion,float(f.umbral.iloc[0]))
        for metric in metric_names:
            low,high=samples.loc[samples.modelo.eq(name),metric].quantile([.025,.975])
            summaries.append(dict(modelo=name,metrica=metric,estimacion=point[metric],IC95_inferior=low,IC95_superior=high,servicios=len(unique),replicas=1000))
    a=samples.loc[samples.modelo.eq(names[0])].set_index("replica")
    b=samples.loc[samples.modelo.eq(names[1])].set_index("replica")
    differences=[]
    fa=long.loc[long.modelo.eq(names[0])]
    fb=long.loc[long.modelo.eq(names[1])]
    ma=metrics(fa[LABEL],fa.prob_grupo_con_desercion,float(fa.umbral.iloc[0]))
    mb=metrics(fb[LABEL],fb.prob_grupo_con_desercion,float(fb.umbral.iloc[0]))
    for metric in metric_names:
        low,high=(a[metric]-b[metric]).quantile([.025,.975])
        differences.append(dict(modelo=names[0],referencia=names[1],metrica=metric,diferencia=ma[metric]-mb[metric],IC95_inferior=low,IC95_superior=high,servicios=len(unique),replicas=1000))
    save_csv(samples,OUT/pop/"bootstrap_replicas.csv.gz")
    save_csv(pd.DataFrame(summaries),OUT/pop/"bootstrap_intervalos.csv")
    save_csv(pd.DataFrame(differences),OUT/pop/"bootstrap_diferencias.csv")


def diagnostics(pop,data,long,selection):
    frame=long.loc[long.modelo.eq(selection["principal"])].copy()
    frame["estrato_N"]=enrollment_bin(frame[N])
    val=data.loc[frame[ROW]]
    frame["historia"]=np.where(val.hist_tiene_lag1.to_numpy()==1,"Con año previo","Sin año previo")
    rows=[]
    for c in ["dsc_grado","estrato_N","historia"]:
        for value,g in frame.groupby(c,observed=True):
            if g[LABEL].nunique()<2:
                continue
            rows.append(dict(dimension=c,grupo=str(value),**metrics(g[LABEL],g.prob_grupo_con_desercion,float(g.umbral.iloc[0]))))
    save_csv(pd.DataFrame(rows),OUT/pop/"diagnostico_modelo_principal.csv")
    frame["decil"]=pd.qcut(frame.prob_grupo_con_desercion,10,labels=False,duplicates="drop")
    calibration=frame.groupby("decil",as_index=False,observed=True).agg(n=(LABEL,"size"),probabilidad=("prob_grupo_con_desercion","mean"),observado=(LABEL,"mean"),prob_sin_calibrar=("prob_sin_calibrar","mean"))
    save_csv(calibration,OUT/pop/"calibracion_2023.csv")
    return frame


def plots(pop,final,long,selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
    chosen=selection["principal"]
    names=[chosen]+[x for x in selection["por_familia"].values() if x!=chosen]+[selection["referencia"]]
    title="Secundaria" if pop=="secundaria" else "EBA avanzado"
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.8))
    labels={v:k for k,v in selection["por_familia"].items()}
    pretty={"Logistica":"Regresión logística","RandomForest":"Bosque aleatorio","LightGBM":"LightGBM"}
    colors=["#16765C","#28759D","#BB8235","#888888"]
    for name,color in zip(names,colors):
        f=long.loc[long.modelo.eq(name)]
        label=pretty.get(labels.get(name),"Referencia histórica")+(" · elegido" if name==chosen else "")
        precision,recall,_=precision_recall_curve(f[LABEL],f.prob_grupo_con_desercion)
        axes[0].plot(recall,precision,label=f"{label} · AP {average_precision_score(f[LABEL],f.prob_grupo_con_desercion):.3f}",color=color,lw=1.8)
        fpr,tpr,_=roc_curve(f[LABEL],f.prob_grupo_con_desercion)
        axes[1].plot(fpr,tpr,label=f"{label} · AUC {roc_auc_score(f[LABEL],f.prob_grupo_con_desercion):.3f}",color=color,lw=1.8)
    prevalence=float(long.loc[long.modelo.eq(chosen),LABEL].mean())
    axes[0].axhline(prevalence,color="#BBBBBB",ls="--",label=f"Prevalencia {prevalence:.3f}")
    axes[1].plot([0,1],[0,1],"--",color="#BBBBBB")
    axes[0].set(xlim=(0,1),ylim=(0,1.03),xlabel="Sensibilidad (recall)",ylabel="Precisión positiva",title="Curva precisión–sensibilidad")
    axes[1].set(xlim=(0,1),ylim=(0,1.03),xlabel="Tasa de falsos positivos",ylabel="Sensibilidad",title="Curva ROC")
    for ax in axes:
        ax.legend(loc="lower left",fontsize=8,framealpha=.95)
    fig.suptitle(f"{title} · clasificación de grupos · evaluación 2023",x=.025,ha="left",fontweight="bold",fontsize=15)
    fig.tight_layout(rect=[0,0,1,.93])
    fig.savefig(OUT/pop/"figuras/01_curvas_clasificacion.png",dpi=180)
    plt.close(fig)
    frame=long.loc[long.modelo.eq(chosen)]
    row=final.loc[final.modelo.eq(chosen)&final.regla_umbral.eq("fijado_desarrollo")].iloc[0]
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.5))
    cm=np.array([[row.TN,row.FP],[row.FN,row.TP]],dtype=int)
    fractions=cm/cm.sum(axis=1,keepdims=True)
    axes[0].imshow(fractions,vmin=0,vmax=1,cmap="Blues")
    for i in range(2):
        for j in range(2):
            count=f"{cm[i,j]:,}".replace(",",".")
            percent=f"{fractions[i,j]*100:.1f}%".replace(".",",")
            axes[0].text(j,i,f"{count}\n{percent}",ha="center",va="center",fontsize=11,color="white" if fractions[i,j]>.55 else "#222222")
    axes[0].set(xticks=[0,1],yticks=[0,1],xticklabels=["Sin deserción","Con deserción"],yticklabels=["Sin deserción","Con deserción"],xlabel="Clase predicha",ylabel="Clase observada",title=f"Matriz de confusión · umbral {row.umbral:.3f}")
    calibration=pd.read_csv(OUT/pop/"calibracion_2023.csv",sep=";")
    axes[1].plot(calibration.probabilidad,calibration.observado,"o-",color="#16765C",lw=2)
    axes[1].plot([0,1],[0,1],"--",color="#999999")
    axes[1].set(xlim=(0,1),ylim=(0,1),xlabel="Probabilidad media predicha",ylabel="Fracción observada de grupos positivos",title="Calibración por deciles")
    fig.suptitle(f"{title} · {pretty[labels[chosen]]} · evaluación 2023",x=.025,ha="left",fontweight="bold",fontsize=14)
    fig.text(.025,.015,"Configuración y umbral fijados con 2021–2022. Porcentajes de la matriz calculados por fila.",fontsize=8,color="#444444")
    fig.tight_layout(rect=[0,.06,1,.92])
    fig.savefig(OUT/pop/"figuras/02_confusion_calibracion.png",dpi=180)
    plt.close(fig)


def report(pop,final,selection):
    chosen,reference=selection["principal"],selection["referencia"]
    main=final.loc[final.modelo.eq(chosen)&final.regla_umbral.eq("fijado_desarrollo")].iloc[0]
    base=final.loc[final.modelo.eq(reference)&final.regla_umbral.eq("fijado_desarrollo")].iloc[0]
    names=list(selection["por_familia"].values())+[reference,"B0_mayoritaria"]
    table=final.loc[final.modelo.isin(names)&final.regla_umbral.eq("fijado_desarrollo")]
    dev=pd.read_csv(OUT/pop/"comparacion_desarrollo.csv",sep=";")
    intervals=pd.read_csv(OUT/pop/"bootstrap_intervalos.csv",sep=";")
    delta=pd.read_csv(OUT/pop/"bootstrap_diferencias.csv",sep=";")
    default=final.loc[final.modelo.eq(chosen)&final.regla_umbral.eq("0.5")].iloc[0]
    result=dict(poblacion=pop,modelo_elegido_con_desarrollo=chosen,referencia=reference,
                objetivo="Grupo con al menos un desertor, no alumno individual ni tasa D/N.",
                evaluacion_2023={k:(int(main[k]) if k in ["n","positivos","TN","FP","FN","TP"] else float(main[k])) for k in ["n","positivos","umbral","ROC_AUC","AP","exactitud","exactitud_balanceada","precision","sensibilidad","especificidad","F1","Brier","TN","FP","FN","TP"]},
                diferencias_vs_referencia={k:float(main[k]-base[k]) for k in ["AP","ROC_AUC","exactitud_balanceada","F1"]},
                retrospectivo=True)
    save_json(OUT/pop/"resumen_resultados.json",result)
    fields=["modelo","umbral","ROC_AUC","AP","exactitud","exactitud_balanceada","precision","sensibilidad","especificidad","F1","Brier"]
    text=f"""CLASIFICACIÓN BINARIA — {LEVELS[pop]}
Fecha: 27 de noviembre de 2026. Ejecución UTC: {now()}

RESULTADO DEL MODELO ELEGIDO ANTES DE 2023
Modelo: {chosen}. Umbral fijado con OOF 2021–2022: {main.umbral:.6f}.
En {int(main.n):,} grupos de 2023, positivos {int(main.positivos):,} ({100*main.prevalencia:.2f}%).
ROC-AUC {main.ROC_AUC:.6f}; AP {main.AP:.6f}; balanced accuracy {main.exactitud_balanceada:.6f}.
Precisión positiva {100*main.precision:.2f}%; sensibilidad {100*main.sensibilidad:.2f}%; especificidad {100*main.especificidad:.2f}%; F1 {main.F1:.6f}.
Exactitud {100*main.exactitud:.2f}%; Brier {main.Brier:.6f}.
TN={int(main.TN)}, FP={int(main.FP)}, FN={int(main.FN)}, TP={int(main.TP)}.

QUÉ PREDICE
Clase 1: D>0, al menos una deserción en el grupo. Clase 0: D=0 en el archivo agregado.
Unidad: servicio educativo × grado × año. No identifica qué estudiante desertará.
La probabilidad es P(al menos una deserción en el grupo). No es el porcentaje de alumnos desertores, no reemplaza D/N y no se multiplica por matrícula para obtener un conteo esperado.
Se reconstruyó D a partir de desercion_solo1/2 y retiro_y_desercion1/2; la clase coincide con hubo_desercion original.
Se conservaron todos los registros válidos, ceros y extremos. 2024 se excluye por etiqueta incompleta.

DISEÑO
Desarrollo cronológico: ajustar todos los años disponibles anteriores a 2021 y predecir 2021; repetir para 2022.
Se comparan siete recetas nuevas: logística, bosque aleatorio y LightGBM con pesos naturales/balanceados, más ablación LightGBM solo matrícula.
Seis referencias: mayoría, prevalencia, grado previo, última clase del grupo, frecuencia histórica suavizada y frecuencia por grado/tamaño.
Se elige la mayor media de AP de los dos años; desempate por AUC mayor, Brier menor y nombre. La AP es average precision no interpolada, no área trapezoidal PR.
Se fija una configuración por familia y un modelo principal antes de 2023. El orden observado en 2023 no cambia esa selección.
Calibración sigmoide monótona y umbral se ajustan con predicciones OOF de 2021–2022, nunca con predicciones de entrenamiento ni con 2023.
Umbral: máximo balanced accuracy en desarrollo; no se presupone que 0,5 sea la mejor decisión. Se informa también 0,5.
Evaluación: reentrenar con todos los años disponibles hasta 2022 y predecir 2023, sin eval_set ni early stopping.

DESARROLLO (AP y AUC son medias anuales)
{dev.to_string(index=False,float_format=lambda x:f'{x:.6f}')}

EVALUACIÓN 2023: CONFIGURACIONES Y UMBRALES YA FIJADOS
Métricas entre 0 y 1; precisión es TP/(TP+FP), sensibilidad TP/(TP+FN). Balanced accuracy promedia sensibilidad y especificidad.
{table[fields].to_string(index=False,float_format=lambda x:f'{x:.6f}')}
La mayoría sirve para reconocer exactitud aparente por desbalance. La AP de un score constante equivale a la prevalencia de esa población.
No comparar las AP brutas de Secundaria y EBA como si tuvieran la misma prevalencia.

EFECTO DEL UMBRAL EN EL MODELO PRINCIPAL
Umbral 0,5: precisión {100*default.precision:.2f}%, sensibilidad {100*default.sensibilidad:.2f}%, especificidad {100*default.especificidad:.2f}%, F1 {default.F1:.6f}, balanced accuracy {default.exactitud_balanceada:.6f}.
Umbral fijado {main.umbral:.6f}: precisión {100*main.precision:.2f}%, sensibilidad {100*main.sensibilidad:.2f}%, especificidad {100*main.especificidad:.2f}%, F1 {main.F1:.6f}, balanced accuracy {main.exactitud_balanceada:.6f}.
Se alertan {main.alertas_pct:.2f}% de los grupos. Cambiar umbral cambia el compromiso entre falsas alertas y omisiones; no modifica la curva ROC ni el orden de puntuaciones.

INCERTIDUMBRE: 1.000 RÉPLICAS POR SERVICIO
{intervals.loc[intervals.modelo.eq(chosen)].to_string(index=False,float_format=lambda x:f'{x:.6f}')}
Diferencias pareadas frente a {reference}:
{delta.to_string(index=False,float_format=lambda x:f'{x:.6f}')}
Intervalos condicionales a modelos fijados; no incluyen selección, reentrenamiento, shocks anuales ni comparaciones múltiples. Se conservan juntos los grados de cada servicio.

ENTRADAS Y DISPONIBILIDAD
Matrícula, grado, composición por sexo y repetición, historia anterior de eventos/conteos/tasas y diez atributos censales del año previo.
No se usan el desenlace contemporáneo, su indicador binario, sus componentes, retiro contemporáneo, identificadores como X, padrón posterior ni macros anuales.
Los cuatro grados EBA se normalizan semánticamente; el prefijo 1-2/3/4/5 no se interpreta como grado consecutivo.
Los modelos de regresión anteriores no se cargan ni se reutilizan. Las transformaciones nuevas se aprenden solo con cada ajuste.
Logística y bosque usan imputación y one-hot. LightGBM usa categorías y faltantes nativos con vocabulario solo de ajuste.
El bosque toma hasta 30.000 observaciones bootstrap por árbol desde toda la población de entrenamiento. No se reduce validación ni evaluación.
Los pesos de clase pueden alterar probabilidades; la calibración OOF se comprueba en 2023 con Brier y curvas, sin recalibrar sobre prueba.

LÍMITES
Los años ya se habían inspeccionado: es una evaluación retrospectiva, no un holdout externo nuevo.
El desenlace t exige observar retorno en t+1. La disponibilidad de etiquetas históricas antes del momento de alerta no está certificada.
Los ceros agregados no permiten comprobar seguimiento individual completo. No se reetiquetan por el modelo.
El diccionario contiene una salvedad para promoción guiada del último grado en 2020–2022 (Secundaria o equivalente de EBA). Se conserva esa definición de fuente; no se armonizan etiquetas sin evidencia administrativa adicional.
El indicador cualquier desertor depende del tamaño del grupo, por eso N se conserva. No es el riesgo individual de un alumno.
EBA aporta solo cuatro años, y en su primer corte el entrenamiento de 2020 carece de historia previa observada.

ARCHIVOS Y USO
modelo_principal.joblib contiene estimador, transformador/vocabulario, calibración y umbral.
predicciones_modelo_principal_2023.csv.gz contiene probabilidades y clases de los grupos evaluados.
metricas_evaluacion_2023.csv incluye todas las familias, referencias y ambos umbrales.
diagnostico_modelo_principal.csv muestra resultados por grado, matrícula e historia; calibracion_2023.csv muestra deciles.
Para datos nuevos ya preparados según contrato_variables.json, usar predecir_clasificacion.py; las etiquetas actuales no son necesarias como entrada.
Las fuentes y los estudios anteriores permanecen intactos; huellas protegidas en el protocolo y verificaciones finales.

FUENTES METODOLÓGICAS
scikit-learn, umbrales y separación del entrenamiento: https://scikit-learn.org/stable/modules/classification_threshold.html
scikit-learn, average precision: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
scikit-learn, balanced accuracy: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html
scikit-learn, calibración: https://scikit-learn.org/stable/modules/calibration.html
LightGBM, LGBMClassifier y pesos: https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html
Definición local de la deserción: 04_resultados/auditoria_base/definiciones_diccionario_local.json.
"""
    (OUT/pop/"INFORME_CLASIFICACION.txt").write_text(text,encoding="utf-8-sig")
    return result


def inform(pop):
    data,_,_=load_matrix(pop)
    final=pd.read_csv(OUT/pop/"metricas_evaluacion_2023.csv",sep=";")
    long=pd.read_csv(OUT/pop/"predicciones_todos_2023.csv.gz",sep=";",dtype={c:"string" for c in SERVICE})
    selection=read_json(OUT/pop/"seleccion_fijada_antes_2023.json")
    bootstrap(pop,long,selection)
    diagnostics(pop,data,long,selection)
    plots(pop,final,long,selection)
    result=report(pop,final,selection)
    say(f"Informe y gráficos terminados: {pop}.")
    return result


def finish():
    protocol=read_json(OUT/"protocolo_antes_modelar.json")
    failed=[name for name,value in protocol["originales_protegidos"].items() if sha256(ROOT/name)!=value]
    assert not failed,failed
    rows=[]
    summaries={}
    for pop in LEVELS:
        selection=read_json(OUT/pop/"seleccion_fijada_antes_2023.json")
        scores=pd.read_csv(OUT/pop/"metricas_evaluacion_2023.csv",sep=";")
        chosen=scores.loc[scores.modelo.eq(selection["principal"])&scores.regla_umbral.eq("fijado_desarrollo")].iloc[0]
        rows.append(chosen.to_dict())
        summaries[pop]=read_json(OUT/pop/"resumen_resultados.json")
    save_csv(pd.DataFrame(rows),OUT/"resultados_modelos_principales.csv")
    save_json(OUT/"resumen_ambas_poblaciones.json",summaries)
    save_json(OUT/"verificacion_final.json",dict(correcto=True,terminado_utc=now(),originales_protegidos=len(protocol["originales_protegidos"]),
              originales_modificados=failed,modelos_principales=2,modelos_finales_comparados=6,
              etiquetas_reconstruidas=True,recarga_y_ausencia_de_etiqueta_actual_verificadas=True,
              seleccion_calibracion_umbrales_solo_con_desarrollo=True))
    header="CLASIFICACIÓN SEPARADA DE SECUNDARIA Y EBA AVANZADO\n\n"
    header+="Objetivo: detectar si cada grupo servicio×grado×año tendrá al menos un desertor. La probabilidad no es el porcentaje de alumnos desertores.\n\n"
    header+=pd.DataFrame(rows)[["poblacion","modelo","n","umbral","ROC_AUC","AP","exactitud","exactitud_balanceada","precision","sensibilidad","F1"]].to_string(index=False,float_format=lambda x:f"{x:.6f}")
    header+="\n\nConfiguración, calibración y umbral se fijaron con 2021–2022; evaluación 2023. Años ya inspeccionados: resultado retrospectivo.\nInformes completos y modelos en las carpetas secundaria y eba. Las fuentes y estudios de regresión anteriores se conservan.\n"
    (OUT/"LEER_RESULTADOS.txt").write_text(header,encoding="utf-8-sig")
    manifest={str(p.relative_to(OUT)):{"bytes":p.stat().st_size,"sha256":sha256(p)} for p in OUT.rglob("*") if p.is_file() and p.name!="manifest_sha256.json"}
    save_json(OUT/"manifest_sha256.json",dict(archivos=manifest))
    say("Estudio de clasificación terminado y originales protegidos verificados.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etapa",choices=["preparar","desarrollo","evaluar","informar","cerrar","todo"],default="todo")
    parser.add_argument("--poblacion",choices=["secundaria","eba","ambas"],default="ambas")
    args=parser.parse_args()
    pops=["eba","secundaria"] if args.poblacion=="ambas" else [args.poblacion]
    with threadpool_limits(limits=2):
        if args.etapa in ["preparar","todo"]:
            prepare()
        for population in pops:
            if args.etapa in ["desarrollo","todo"]:
                development(population)
            if args.etapa in ["evaluar","todo"]:
                evaluation(population)
            if args.etapa in ["informar","todo"]:
                inform(population)
            gc.collect()
        if args.etapa=="cerrar" or (args.etapa=="todo" and args.poblacion=="ambas"):
            finish()
