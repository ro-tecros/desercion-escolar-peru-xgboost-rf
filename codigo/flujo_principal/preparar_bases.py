"""Reconstruir cruce y matriz desde base auditada e insumos externos incluidos."""
import argparse
import json
import numpy as np
import pandas as pd
from comun import RAIZ,BASES,DOCUMENTOS,Y,N,D,ANIO,contrato
from _historia_contexto import build_history,derive


def guardar(frame,path):
    frame.to_csv(path,sep=';',index=False,encoding='utf-8-sig',
        compression={'method':'gzip','compresslevel':1,'mtime':0})


def construir(guardar_archivos=True):
    spec=contrato();cats=spec['categoricas']+['cod_mod','anexo','_fila']
    base=pd.read_csv(BASES/'base_auditada_2015_2023.csv.gz',sep=';',encoding='utf-8-sig',
        dtype={c:'string' for c in cats if c not in spec['categoricas_territoriales']},float_precision='round_trip')
    base=base.loc[base.d_niv_mod.eq('Secundaria')].set_index('_fila_csv',drop=False)
    assert len(base)==639704 and base[ANIO].between(2015,2023).all()
    for name in ['insumos_edad_por_fila.csv.gz','insumos_contexto_por_fila.csv.gz']:
        extra=pd.read_csv(BASES/'insumos'/name,sep=';',encoding='utf-8-sig',
            dtype={c:'string' for c in cats if c!='_fila'},float_precision='round_trip').set_index('_fila_csv',drop=False)
        assert np.array_equal(base.index,extra.index)
        for c in ['cod_mod','anexo',ANIO,'dsc_grado']:
            assert np.array_equal(base[c].astype(str),extra[c].astype(str)),c
        for c in extra:
            if c not in base:base[c]=extra[c]
    cruce=base.copy()
    cruce['repetidores_fraccion_actual']=cruce.repetidor/cruce[N]
    cruce['repetidores_inconsistentes']=cruce.repetidor.gt(cruce[N]).astype('int64')
    history,_=build_history(cruce)
    context=derive(history,base.alumno2/base[N])
    for c in context:history[c]=context[c]
    features=spec['variables_por_modelo']['C78_edad_actual_y_contexto_previo']
    matrix=history[['cod_mod','anexo']+features+[Y,D]].copy()
    matrix.insert(0,'fila_csv',history.index.to_numpy())
    for c in set(features)-set(spec['categoricas']):matrix[c]=matrix[c].astype('float32')
    assert len(matrix)==639704 and len(matrix.columns)==83
    assert np.allclose(matrix[Y],matrix[D]/matrix[N],atol=1e-12,rtol=0)
    assert not matrix.duplicated(['cod_mod','anexo','d_niv_mod','dsc_grado',ANIO]).any()
    if guardar_archivos:
        guardar(base,BASES/'base_cruzada_edad_contexto_2015_2023.csv.gz')
        guardar(matrix,BASES/'base_modelado_78X_2015_2023.csv.gz')
    return base,matrix


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verificar-sin-guardar',action='store_true')
    a=p.parse_args();cruce,matriz=construir(not a.verificar_sin_guardar)
    print(f'Cruce: {cruce.shape}. Modelado: {matriz.shape}. Sin cohorte 2024 y sin cambios de respuestas.')
