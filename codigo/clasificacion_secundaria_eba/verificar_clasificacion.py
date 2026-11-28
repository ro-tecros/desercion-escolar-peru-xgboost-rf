"""Verificar modelos, decisiones y métricas contra la fuente, sin reentrenar."""
import sys
from pathlib import Path

sys.dont_write_bytecode=True

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve
from threadpoolctl import threadpool_limits

from comun_clasificacion import ROOT,SOURCE,OUT,ROW,YEAR,N,D,RATE,LABEL,SERVICE,LEVELS,read_json,save_json,sha256,raw_probability,calibrated
from estudio_clasificacion import load_matrix,row_digest


def run():
    protocol=read_json(OUT/"protocolo_antes_modelar.json")
    assert sha256(Path(__file__).parent/"comun_clasificacion.py")==protocol["codigo_antes_ajustes"]["comun_clasificacion.py"]
    for file,digest in protocol["originales_protegidos"].items():
        assert sha256(ROOT/file)==digest,file
    cols=[ROW,"d_niv_mod",YEAR,N,D,RATE,"hubo_desercion","desercion_solo1","desercion_solo2","retiro_y_desercion1","retiro_y_desercion2"]
    source=pd.read_csv(SOURCE,sep=";",encoding="utf-8-sig",usecols=cols).set_index(ROW)
    reconstructed=source.desercion_solo1+source.desercion_solo2+source.retiro_y_desercion1+source.retiro_y_desercion2
    assert np.array_equal(reconstructed,source[D])
    assert np.array_equal(reconstructed.gt(0),source.hubo_desercion)
    assert np.allclose(source[RATE],source[D]/source[N],rtol=0,atol=1e-12)
    checks={}
    for pop,level in LEVELS.items():
        selection=read_json(OUT/pop/"seleccion_fijada_antes_2023.json")
        dev=pd.read_csv(OUT/pop/"comparacion_desarrollo.csv",sep=";")
        ordered=dev.sort_values(["AP_media","AUC_media","Brier_medio","modelo"],ascending=[False,False,True,True],kind="stable")
        assert ordered.loc[~ordered.familia.eq("Referencia")].iloc[0].modelo==selection["principal"]
        assert ordered.loc[ordered.familia.eq("Referencia")].iloc[0].modelo==selection["referencia"]
        matrix,_,_=load_matrix(pop)
        val=matrix.loc[matrix[YEAR].eq(2023)]
        train=matrix.loc[matrix[YEAR]<2023]
        truth=source.loc[source.d_niv_mod.eq(level)&source[YEAR].eq(2023)]
        scores=pd.read_csv(OUT/pop/"metricas_evaluacion_2023.csv",sep=";")
        long=pd.read_csv(OUT/pop/"predicciones_todos_2023.csv.gz",sep=";",dtype={c:"string" for c in SERVICE})
        assert not long.duplicated(["modelo",ROW]).any()
        errors=[]
        for name,f in long.groupby("modelo"):
            assert len(f)==len(truth) and set(f[ROW])==set(truth.index)
            y=truth.loc[f[ROW],D].gt(0).to_numpy(int)
            assert np.array_equal(y,f[LABEL])
            p=f.prob_grupo_con_desercion.to_numpy(float)
            t=float(f.umbral.iloc[0])
            z=p>=t
            assert np.array_equal(z,f.clase_predicha)
            assert np.allclose(100*p,f.prob_grupo_con_desercion_pct,rtol=0,atol=1e-12)
            tn=int(np.sum((y==0)&~z));fp=int(np.sum((y==0)&z));fn=int(np.sum((y==1)&~z));tp=int(np.sum((y==1)&z))
            point=dict(TN=tn,FP=fp,FN=fn,TP=tp,exactitud=(tp+tn)/len(y),
                       exactitud_balanceada=.5*(tp/(tp+fn)+tn/(tn+fp)),
                       precision=tp/(tp+fp) if tp+fp else 0.,sensibilidad=tp/(tp+fn),
                       F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                       AP=average_precision_score(y,p),ROC_AUC=roc_auc_score(y,p),Brier=float(np.mean((p-y)**2)))
            saved=scores.loc[scores.modelo.eq(name)&scores.regla_umbral.eq("fijado_desarrollo")].iloc[0]
            errors.extend(abs(float(v)-float(saved[k])) for k,v in point.items())
        assert max(errors)<1e-10,max(errors)
        reload_errors=[]
        for recipe in selection["recetas_finales"]:
            bundle=joblib.load(OUT/pop/f"modelos/evaluacion_2023/{recipe['id']}.joblib")
            assert bundle["ids_ajuste_sha256"]==row_digest(train)
            assert bundle["ajuste_anios"]==sorted(int(y) for y in train[YEAR].unique())
            assert bundle["umbral"]==selection["umbrales"][recipe["id"]]
            assert bundle["calibracion"]==selection["calibradores"][recipe["id"]]
            f=long.loc[long.modelo.eq(recipe["id"])].set_index(ROW).loc[val.index]
            without_labels=val.drop(columns=[LABEL,D,RATE])
            with threadpool_limits(limits=2):
                p=calibrated(raw_probability(bundle,without_labels),bundle["calibracion"])
            delta=float(np.max(np.abs(p-f.prob_grupo_con_desercion.to_numpy())))
            assert delta<1e-12,delta
            reload_errors.append(delta)
        for name in [selection["principal"],selection["referencia"]]:
            f=pd.concat([pd.read_csv(OUT/pop/f"predicciones/desarrollo/{name}_{year}.csv.gz",sep=";") for year in [2021,2022]],ignore_index=True)
            assert set(f[YEAR])=={2021,2022}
            c=selection["calibradores"][name]
            p=calibrated(f.prob_sin_calibrar,c)
            t=selection["umbrales"][name]
            y=f[LABEL].to_numpy(int)
            z=p>=t
            actual=.5*(np.sum(z&(y==1))/np.sum(y==1)+np.sum(~z&(y==0))/np.sum(y==0))
            fpr,tpr,_=roc_curve(y,p,drop_intermediate=False)
            assert abs(actual-np.max(.5*(tpr+1-fpr)))<1e-12
            assert c is None or c["a"]>0
        primary_bundle=joblib.load(OUT/pop/"modelo_principal.joblib")
        assert primary_bundle["receta"]["id"]==selection["principal"]
        checks[pop]=dict(filas_fuente=int(source.d_niv_mod.eq(level).sum()),filas_evaluacion=len(truth),
                        recetas_incluyendo_referencias=len(dev),modelos_y_referencias_evaluados=long.modelo.nunique(),
                        max_error_metricas_independientes=float(max(errors)),max_error_recarga=float(max(reload_errors)),
                        etiquetas_reconstruidas_desde_componentes=True,prediccion_sin_etiquetas_actuales=True,
                        umbral_optimo_solo_en_desarrollo_verificado=True,seleccion_y_calibracion_previa_verificadas=True)
        print(pop,checks[pop],flush=True)
        del matrix,train,val,long
    save_json(OUT/"verificacion_independiente.json",dict(correcto=True,poblaciones=checks,originales_intactos=True))
    manifest=read_json(OUT/"manifest_sha256.json")
    p=OUT/"verificacion_independiente.json"
    manifest["archivos"][p.name]={"bytes":p.stat().st_size,"sha256":sha256(p)}
    save_json(OUT/"manifest_sha256.json",manifest)
    print("VERIFICACIÓN INDEPENDIENTE CORRECTA",flush=True)


if __name__=="__main__":
    run()
