"""Rutas portables, contratos de variables y predicción de la entrega."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

RAIZ=Path(__file__).resolve().parents[2]
BASES=RAIZ/'02_bases_procesadas'
RESULTADOS=RAIZ/'04_resultados/vigente'
DOCUMENTOS=RAIZ/'05_documentacion'
MATRIZ=BASES/'base_modelado_78X_2015_2023.csv.gz'
Y,N,D,ANIO='tasa_desercion','total_alumnos','desertores','año'
ANIOS=[2021,2022,2023]


def contrato():
    return json.loads((DOCUMENTOS/'variables_por_modelo.json').read_text(encoding='utf-8'))


def cargar_base(usecols=None):
    spec=contrato()
    cats=spec['categoricas']+['cod_mod','anexo']
    tipos={c:'string' for c in cats}
    for c in spec['variables_por_modelo']['C78_edad_actual_y_contexto_previo']:
        if c not in cats:tipos[c]='float32'
    tipos.update({'fila_csv':'int64',Y:'float64',D:'int64'})
    frame=pd.read_csv(MATRIZ,sep=';',encoding='utf-8-sig',dtype=tipos,usecols=usecols,float_precision='round_trip')
    assert frame.fila_csv.is_unique and frame[ANIO].between(2015,2023).all()
    if Y in frame and N in frame and D in frame:
        assert np.allclose(frame[Y],frame[D]/frame[N],atol=1e-12,rtol=0)
    return frame.set_index('fila_csv',drop=False)


def transformar(bundle,data):
    features=bundle['predictores'];cats=bundle['categoricas'];rules=bundle['imputacion'];vocab=bundle['vocabulario']
    x=data[features].copy()
    for c in cats:
        s=x[c].fillna(rules[c]).astype(str)
        x[c]=pd.Categorical(s.where(s.isin(vocab[c]),pd.NA),categories=vocab[c])
    for c in set(features)-set(cats):
        s=x[c].fillna(rules[c]) if c in rules else x[c]
        x[c]=s.astype('float32')
    return x


def cargar_modelo(anio,nombre):
    if anio not in ANIOS or nombre not in contrato()['variables_por_modelo']:
        raise ValueError('Elegir una receta de 2021, 2022 o 2023 documentada en esta entrega.')
    bundle=joblib.load(RESULTADOS/f'modelos/{nombre}_{anio}.joblib')
    assert bundle['ajuste']==[2015,anio-1]
    return bundle


def predecir(bundle,data,anio):
    assert data[ANIO].eq(anio).all() and bundle['ajuste'][1]==anio-1
    return np.clip(bundle['modelo'].predict(transformar(bundle,data)),1e-9,1-1e-9)
