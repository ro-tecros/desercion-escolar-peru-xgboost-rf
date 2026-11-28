"""Prueba registrada del aporte de edad y contexto censal anterior, sin 2024."""
from __future__ import annotations
import argparse
import gc
import json
import time
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits
from modelos_conteos_ceros import ROOT,PARAMS,get_data,mean_predict,sha256
from mejorar_modelo_con_historial import imputation_rules,feature_frame
from preparar_aporte_edad_20261127 import OUT as SOURCES,COVERAGE,PAST,CURRENT
from contexto_censal_previo_20261127 import CATS,CONTROL

OUT=ROOT/'resultados_modelamiento_s2/prueba_edad_contexto_20261127'
PREV=ROOT/'resultados_modelamiento_s2/prueba_mezcla_gpboost_2021_2023_20261126'
MODELS=['C62_contexto_previo','C73_edad_y_contexto_previos','C78_edad_actual_y_contexto_previo']
YEARS=[2021,2022,2023]
YEAR,Y,N,D='año','tasa_desercion','total_alumnos','desertores'


def put(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def freeze():
    OUT.mkdir(exist_ok=True)
    for d in ['modelos','predicciones']: (OUT/d).mkdir(exist_ok=True)
    spec={'version':1,'anios_evaluacion':YEARS,'poblacion':'Mismas 219950 filas de Secundaria 2021–2023; no eliminar casos ni cambiar respuestas.',
        'train':{'2021':[2015,2020],'2022':[2015,2021],'2023':[2015,2022]},
        'control':'C55_425 guardado, reproducir sobre mismas filas.',
        'recetas':{
            MODELS[0]:{'X':62,'nuevas':CATS+CONTROL},
            MODELS[1]:{'X':73,'nuevas':CATS+CONTROL+COVERAGE+PAST},
            MODELS[2]:{'X':78,'nuevas':CATS+CONTROL+COVERAGE+PAST+CURRENT}},
        'parametros':{**PARAMS,'n_estimators':425,'objective':'cross_entropy','metric':'None'},
        'pesos':'sqrt(N) normalizada por media del entrenamiento, igual a C55.',
        'categorias':'Territorio, gestión y área se tratan como categorías; faltante explícito. Vocabulario solo de entrenamiento; categorías futuras no vistas quedan ausentes.',
        'sin_early_stopping':True,'sin_eval_set':True,'sin_ajuste_con_test':True,'sin_rebalanceo':True,
        'edad':'Censo2015–2020 y SIAGIE2021–2023, edad al31marzo, agregado del servicio; ≥16,≥18,≥20,≤12,fracción de edad conocida. Sin imputar edad con situación final.',
        'extraedad':'Última composición observada del MISMO grado estrictamente anterior, Censo2015–2021, proporciones con≥1/≥2 años sobre12..16; brecha explícita. No representa estudiantes individuales.',
        'geo':'Último contexto censal de año estrictamente anterior. UBIGEO categórico, prefijos2/4/6. Área preserva nombre del campo fuente para no equiparar mediciones distintas.',
        'advertencia_fuente':'Censo2022–2023 C201 es turno, no edad. SIAGIE es edición2025; prueba retrospectiva, no validación prospectiva de disponibilidad de la versión.',
        'regla_adopcion':'RMSE menor, MAE no mayor y RMSE ceros no mayor que C55 en CADA año. Informar otros compromisos sin cambiar esta regla.',
        'aporte_edad':'Comparar C73 con C62: bloque edad/cobertura. Comparar C78 con C73: composición contemporánea adicional. No atribución causal.',
        'incertidumbre':'1000 réplicas pareadas por servicio, manteniendo grados y años juntos. Condicional a ajustes guardados, no nuevo holdout; no incluye incertidumbre de selección o shocks anuales.',
        'originales':json.loads((ROOT/'base_auditada_20261127/resumen_auditoria.json').read_text(encoding='utf-8'))['fuentes_sha256'],
        'bibliografia':[
            {'titulo':'Alerta Escuela: metodología para el cálculo del riesgo de deserción interanual en el Perú con Machine Learning','anio':2024,'url':'https://repositorio.minedu.gob.pe/handle/20.500.12799/10990','aplica':'Motiva edad e información administrativa y contexto; su unidad individual difiere de la regresión agregada aquí.'},
            {'titulo':'Alumnos con atraso escolar','url':'https://escale.minedu.gob.pe/tendencias-portlet/servlet/tendencias/archivo?idCuadro=143&tipo=meta','aplica':'Edad normativa12–16 y umbral2años. Umbral1año se informa como rezago, no se equipara al indicador oficial.'},
            {'titulo':'Matriculación y Trayectoria Estudiantil 2021–2024: diccionario y metadatos','url':'https://www.datosabiertos.gob.pe/dataset/matriculaci%C3%B3n-y-trayectoria-estudiantil-2021-2024','aplica':'Se usan exclusivamente2021–2023; edades al31marzo. No contiene grado o seguimiento individual, ni permite verificar retorno personal.'},
            {'titulo':'LightGBM: A Highly Efficient Gradient Boosting Decision Tree','anio':2017,'url':'https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html','aplica':'Motor de árboles; la prueba mantiene la receta previa, no implementa un método nuevo del artículo.'},
            {'titulo':'Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure','anio':2017,'url':'https://doi.org/10.1111/ecog.02881','aplica':'Cortes temporales y dependencia de servicios.'},
            {'titulo':'Common pitfalls: data leakage','url':'https://scikit-learn.org/stable/common_pitfalls.html#data-leakage','aplica':'Transformaciones aprendidas solo con entrenamiento y exclusión de desenlaces contemporáneos de X.'}]}
    path=OUT/'protocolo_antes_ajustes.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        assert {k:v for k,v in old.items() if k!='fecha_utc'}==spec
    else:put(path,{'fecha_utc':datetime.now(timezone.utc).isoformat(),**spec})
    return spec


def load_data():
    data,base=get_data(2023)
    assert len(base)==55 and len(data)==639704
    keep=list(dict.fromkeys(base+['cod_mod','anexo',Y,D,'retiro','nlat_ie','nlong_ie']))
    slim=data[keep].copy();del data;gc.collect()
    age=joblib.load(SOURCES/'entradas_edad_2015_2023.joblib')
    geo=joblib.load(SOURCES/'entradas_contexto_previo.joblib')
    assert np.array_equal(slim.index,age['datos'].index) and np.array_equal(slim.index,geo['datos'].index)
    for bundle in [geo,age]:
        for c in bundle['variables']:slim[c]=bundle['datos'][c].to_numpy()
    return slim,base


def feature_names(name,base):
    extra=CATS+CONTROL
    if name!=MODELS[0]:extra=extra+COVERAGE+PAST
    if name==MODELS[2]:extra=extra+CURRENT
    features=base+extra
    assert len(features)==len(set(features))==int(name[1:3])
    assert not set(features)&{Y,D,'retiro','hubo_desercion','cod_mod','anexo','nlat_ie','nlong_ie'}
    return features


def fit(year,data,features,name):
    train=data.loc[data[YEAR]<year]
    cats=['d_niv_mod','dsc_grado']+CATS
    rules=imputation_rules(train,['d_niv_mod','dsc_grado'])
    rules.update({c:'SIN_CONTEXTO_PREVIO' for c in CATS})
    vocab={c:sorted(train[c].fillna(rules[c]).astype(str).unique().tolist()) for c in cats}
    x=feature_frame(train,features,cats,rules,vocab)
    w=np.sqrt(train[N].to_numpy(float));w/=w.mean()
    model=LGBMRegressor(**{**PARAMS,'n_estimators':425},objective='cross_entropy',metric='None')
    with threadpool_limits(limits=2):model.fit(x,train[Y],sample_weight=w,categorical_feature=cats)
    assert model.booster_.current_iteration()==425
    return {'modelo':model,'nombre':name,'predictores':features,'categoricas':cats,
        'imputacion':rules,'vocabulario':vocab,'enlace':'identidad_acotada','intercepto':0.,
        'ajuste':[2015,year-1],'filas_ajuste':len(train),'iteraciones_fijas':425,'sin_eval_set':True}


def run(selected=None):
    protocol=freeze()
    for rel,expected in protocol['originales'].items():assert sha256(ROOT/rel)==expected,rel
    print('Cargando55X verificadas y23 entradas nuevas de edad/contexto.',flush=True)
    data,base=load_data()
    provenance={p.name:sha256(p) for p in [SOURCES/'entradas_edad_2015_2023.joblib',SOURCES/'entradas_contexto_previo.joblib',OUT/'protocolo_antes_ajustes.json']}
    put(OUT/'huellas_entradas.json',provenance)
    for year in YEARS:
        val=data.loc[data[YEAR].eq(year)]
        control=joblib.load(PREV/f'modelos/C55_425_{year}.joblib')
        reference=mean_predict(control,val)
        old=pd.read_csv(PREV/f'predicciones/C55_425_{year}.csv.gz',sep=';')
        assert np.array_equal(old.fila_csv,val.index)
        assert np.allclose(reference,old.prediccion,atol=1e-12,rtol=0)
        frame=pd.DataFrame({'fila_csv':val.index,YEAR:year,Y:val[Y].to_numpy(),N:val[N].to_numpy(),D:val[D].to_numpy(),'prediccion':reference})
        frame.to_csv(OUT/f'predicciones/C55_control_{year}.csv.gz',sep=';',index=False,compression={'method':'gzip','compresslevel':1})
        for name in (selected or MODELS):
            stem=OUT/f'modelos/{name}_{year}'
            if stem.with_suffix('.json').exists():
                meta=json.loads(stem.with_suffix('.json').read_text(encoding='utf-8'))
                if meta.get('estado')=='ok':
                    assert meta['entradas']==provenance
                    print(f'Conservando {name} {year} ya completo.',flush=True);continue
            features=feature_names(name,base)
            print(f'Ajustando {name} para {year}: {len(features)}X,425árboles, años2015–{year-1}.',flush=True)
            started=time.monotonic()
            bundle=fit(year,data,features,name)
            joblib.dump(bundle,stem.with_suffix('.joblib'),compress=3)
            with threadpool_limits(limits=2):
                pred=mean_predict(bundle,val)
                reload=mean_predict(joblib.load(stem.with_suffix('.joblib')),val)
            assert np.allclose(pred,reload,atol=0,rtol=0)
            # Las respuestas del año evaluado no participan en la predicción.
            modified=val.copy(deep=False).assign(**{Y:-999.,D:-999.,'retiro':-999.})
            with threadpool_limits(limits=2):changed=mean_predict(bundle,modified)
            assert np.array_equal(pred,changed)
            frame['prediccion']=pred
            predpath=OUT/f'predicciones/{name}_{year}.csv.gz'
            frame.to_csv(predpath,sep=';',index=False,compression={'method':'gzip','compresslevel':1})
            put(stem.with_suffix('.json'),{'estado':'ok','anio':year,'variables':len(features),
                'ajuste':bundle['ajuste'],'filas_ajuste':bundle['filas_ajuste'],'filas_evaluacion':len(val),
                'segundos':time.monotonic()-started,'entradas':provenance,
                'modelo_sha256':sha256(stem.with_suffix('.joblib')),'predicciones_sha256':sha256(predpath),
                'recarga_exacta':True,'cambiar_respuestas_no_cambia_prediccion':True})
            print(f'Completado {name} {year}, {time.monotonic()-started:.1f}s.',flush=True)
            del bundle,modified,changed;gc.collect()
    put(OUT/'estado_ejecucion.json',{'estado':'ajustes_completos','anios':YEARS,'modelos':selected or MODELS,'sin_2024':True})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fase',choices=['congelar','entrenar'],required=True)
    p.add_argument('--modelo',choices=MODELS)
    args=p.parse_args()
    freeze() if args.fase=='congelar' else run([args.modelo] if args.modelo else None)
