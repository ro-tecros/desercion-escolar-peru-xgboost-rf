"""Contexto territorial categórico obtenido de archivos censales anuales."""
from pathlib import Path
from zipfile import ZipFile
import json
import struct
import joblib
import numpy as np
import pandas as pd
from edad_censal_historica_20261127 import ROOT, OUT, sha

CATS = ['geo_departamento_previo','geo_provincia_previa','geo_distrito_previo',
        'geo_gestion_previa','geo_area_fuente_previa']
CONTROL = ['geo_disponible_previo','geo_brecha_anios']
KEY = ['cod_mod','anexo']
YEAR = 'año'


def read_context(year):
    meta = json.loads((OUT/f'fuentes/{year}/acceso.json').read_text(encoding='utf-8'))
    path = ROOT/meta['archivo']
    assert sha(path) == meta['sha256']
    pieces=[]
    with ZipFile(path) as z:
        name=meta['miembros'][0]['nombre']
        stamp=list(z.getinfo(name).date_time)
        with z.open(name) as f:
            h=f.read(32)
            n,hs,rs=struct.unpack_from('<IHH',h,4)
            desc=f.read(hs-32)
            fields,offset={},1
            for i in range(0,len(desc)-31,32):
                d=desc[i:i+32]
                if d[0]==13:break
                col=d[:11].split(b'\0')[0].decode('ascii').upper()
                fields[col]=(offset,d[16]);offset+=d[16]
            area=next(c for c in ['AREA_CENSO','AREA_MED','AREA_SIG'] if c in fields)
            cols=['COD_MOD','ANEXO','NIV_MOD','CUADRO','CODGEO','GES_DEP',area]
            dt=np.dtype({'names':['_deleted']+cols,'formats':['S1']+[f'S{fields[c][1]}' for c in cols],
                'offsets':[0]+[fields[c][0] for c in cols],'itemsize':rs})
            for start in range(0,n,30000):
                count=min(30000,n-start);data=f.read(count*rs)
                assert len(data)==count*rs
                a=np.frombuffer(data,dtype=dt,count=count)
                mask=(a['_deleted']!=b'*') & (np.char.strip(a['NIV_MOD'])==b'F0')
                mask &= np.char.strip(a['CUADRO'])==(b'201' if year<=2016 else b'C201')
                if mask.any():
                    pieces.append(pd.DataFrame({c:pd.Series(np.char.decode(a[c][mask],'cp1252'),dtype='string').str.strip() for c in cols}))
    d=pd.concat(pieces,ignore_index=True).rename(columns={'COD_MOD':'cod_mod','ANEXO':'anexo'})
    d[KEY]=d[KEY].astype('string')
    assert d.cod_mod.str.fullmatch(r'\d{7}').all() and d.anexo.str.fullmatch(r'\d+').all()
    d['anexo']=d.anexo.str.lstrip('0').replace('','0')
    attrs=['CODGEO','GES_DEP',area]
    for c in attrs:d[c]=d[c].replace('',pd.NA)
    grouped=d.groupby(KEY,sort=False)[attrs]
    unique=grouped.nunique(dropna=True)
    first=grouped.first().mask(unique.gt(1)).reset_index()
    code=first.CODGEO.where(first.CODGEO.str.fullmatch(r'\d{6}',na=False) & first.CODGEO.ne('000000'))
    first[CATS[0]]=code.str[:2];first[CATS[1]]=code.str[:4];first[CATS[2]]=code
    first[CATS[3]]=first.GES_DEP
    # AREA_SIG, AREA_MED y AREA_CENSO no se equiparan sin acreditar su definición.
    first[CATS[4]]=area+':'+first[area]
    first['anio_contexto_censal']=year
    audit={'anio':year,'fecha_interna_miembro_zip':stamp,'servicios':len(first),'campo_area':area,
           'conflictos_por_campo':{c:int(unique[c].gt(1).sum()) for c in attrs},
           'categorias_area':{str(k):int(v) for k,v in first[CATS[4]].value_counts(dropna=False).items()},
           'nota_fecha':'Marca del archivo archivado por la fuente; no certifica por sí sola toda fecha de publicación.'}
    return first[KEY+['anio_contexto_censal']+CATS],audit


def build(keys,source):
    left=keys[['_fila_csv']+KEY+[YEAR]].copy()
    result=pd.merge_asof(left.sort_values(YEAR),source.sort_values('anio_contexto_censal'),
        left_on=YEAR,right_on='anio_contexto_censal',by=KEY,direction='backward',allow_exact_matches=False)
    result['geo_disponible_previo']=result.anio_contexto_censal.notna().astype('int8')
    result['geo_brecha_anios']=result[YEAR]-result.anio_contexto_censal
    result=result.sort_values('_fila_csv').set_index('_fila_csv',drop=False)
    assert (result.anio_contexto_censal.isna() | result.anio_contexto_censal.lt(result[YEAR])).all()
    assert np.array_equal(result.index,keys.index)
    return result


def prepare():
    tables,audits=[],[]
    for year in range(2015,2024):
        frame,audit=read_context(year);tables.append(frame);audits.append(audit)
        print(f'Contexto histórico {year}: {len(frame)} servicios.',flush=True)
    source=pd.concat(tables,ignore_index=True)
    assert not source.duplicated(KEY+['anio_contexto_censal']).any()
    keys=pd.read_csv(ROOT/'exploracion_correlacion/claves_filas_2015_2023.csv',sep=';',
        usecols=KEY+[YEAR,'d_niv_mod'],dtype={c:'string' for c in KEY+['d_niv_mod']})
    keys['_fila_csv']=keys.index
    keys=keys.loc[keys.d_niv_mod.eq('Secundaria')].set_index('_fila_csv',drop=False)
    result=build(keys,source)
    earlier=keys.loc[keys[YEAR]<2023]
    subset=build(earlier,source.loc[source.anio_contexto_censal<2023])
    for c in CATS:
        assert result.loc[earlier.index,c].astype('string').equals(subset[c].astype('string'))
    assert np.allclose(result.loc[earlier.index,CONTROL],subset[CONTROL],equal_nan=True,atol=0,rtol=0)
    joblib.dump({'datos':result[CATS+CONTROL], 'categoricas':CATS,'variables':CATS+CONTROL,
        'solo_fuente_anterior':True,'auditoria':audits},OUT/'entradas_contexto_previo.joblib',compress=3)
    source.to_csv(OUT/'contexto_censal_por_servicio_2015_2023.csv.gz',sep=';',index=False,encoding='utf-8-sig')
    (OUT/'auditoria_contexto_censal.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2),encoding='utf-8')
    result.groupby(YEAR)[CONTROL].agg(['count','mean','median']).to_csv(OUT/'cobertura_contexto_previo.csv',sep=';',encoding='utf-8-sig')
    print('Contexto previo preparado sin etiquetas y sin versiones de años futuros.',flush=True)


if __name__=='__main__':prepare()
