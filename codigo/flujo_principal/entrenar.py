"""Reentrenamiento opcional; guarda en otra carpeta y mantiene la entrega."""
import argparse
import gc
import time
import joblib
import numpy as np
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits
from comun import RAIZ,ANIO,Y,N,cargar_base,contrato,transformar


if __name__=='__main__':
    spec=contrato();p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anio',type=int,choices=[2021,2022,2023],required=True)
    p.add_argument('--modelo',choices=list(spec['variables_por_modelo']),required=True)
    a=p.parse_args();data=cargar_base();train=data.loc[data[ANIO]<a.anio]
    features=spec['variables_por_modelo'][a.modelo]
    cats=[c for c in spec['categoricas'] if c in features]
    rules={}
    for c in cats:
        observed=train[c].dropna().astype(str)
        rules[c]='SIN_CONTEXTO_PREVIO' if c in spec['categoricas_territoriales'] else str(observed.mode().iloc[0]) if len(observed) else 'SIN_RESPUESTA'
    vocab={c:sorted(train[c].fillna(rules[c]).astype(str).unique().tolist()) for c in cats}
    bundle={'nombre':a.modelo,'predictores':features,'categoricas':cats,'imputacion':rules,
        'vocabulario':vocab,'enlace':'identidad_acotada','intercepto':0.,'ajuste':[2015,a.anio-1],
        'filas_ajuste':len(train),'iteraciones_fijas':425,'sin_eval_set':True}
    x=transformar(bundle,train);w=np.sqrt(train[N].to_numpy(float));w/=w.mean()
    model=LGBMRegressor(**spec['parametros_modelo']);start=time.monotonic()
    with threadpool_limits(limits=2):model.fit(x,train[Y],sample_weight=w,categorical_feature=cats)
    assert model.booster_.current_iteration()==425
    bundle['modelo']=model
    folder=RAIZ/'04_resultados/reentrenamientos';folder.mkdir(exist_ok=True)
    path=folder/f'{a.modelo}_{a.anio}.joblib';joblib.dump(bundle,path,compress=3)
    print(f'{path}. Tiempo: {time.monotonic()-start:.1f}s')
