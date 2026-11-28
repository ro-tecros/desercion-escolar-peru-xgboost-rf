"""Concordancia agregada de la cohorte2023; no añade X o etiquetas de2024."""
from pathlib import Path
from urllib.request import urlopen,Request
import json
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SOURCES=ROOT/'ampliacion_fuentes_20261127'
OUT=SOURCES/'validacion_desercion_cohorte2023'
cat=json.loads((SOURCES/'catalogo_validacion_desercion_2023.json').read_text(encoding='utf-8'))
url=next(x['url'] for x in cat['recursos'] if 'Secundaria' in x['nombre'] and x['nombre'].endswith('.csv'))
path=OUT/'desercion_oficial_cohorte2023.csv'
if not path.exists():
    with urlopen(Request(url,headers={'User-Agent':'Tesis-datos-educativos/1.0'}),timeout=25) as r:data=r.read(4*1024*1024)
    assert b'<html' not in data[:1024].lower()
    path.write_bytes(data)
with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
source={'url':url,'archivo':str(path.relative_to(ROOT)),'sha256':digest,
        'cohorte':2023,'anio_observacion_retorno':2024,'uso':'Solo contraste del desenlace2023 ya evaluado. Sin entrenamiento, sin X o cohorte2024.'}
(OUT/'fuente_contraste.json').write_text(json.dumps(source,ensure_ascii=False,indent=2),encoding='utf-8')
official=pd.read_csv(path,encoding='utf-8-sig',dtype={'ubigeo':'string'})
assert {'ubigeo','desertor','denominador','Tasa'}.issubset(official.columns),list(official)
official['ubigeo']=official.ubigeo.str.zfill(6)
assert official.ubigeo.str.fullmatch(r'\d{6}').all() and official.ubigeo.is_unique
for c in ['desertor','denominador','Tasa']:official[c]=pd.to_numeric(official[c],errors='raise')
assert official.desertor.ge(0).all() and official.denominador.ge(0).all()
calculated=100*official.desertor/official.denominador.where(official.denominador.gt(0))
maxdiff=float((official.Tasa-calculated).abs().max())
assert maxdiff<.011,'Porcentaje no reconcilia con conteos publicados'
pred=pd.read_csv(ROOT/'resultados_modelamiento_s2/prueba_mezcla_gpboost_2021_2023_20261126/predicciones/C55_425_2023.csv.gz',sep=';')
keys=pd.read_csv(ROOT/'exploracion_correlacion/claves_filas_2015_2023.csv',sep=';',usecols=['cod_mod','anexo'],dtype='string')
base=pred[['fila_csv','total_alumnos','desertores']].copy()
for c in ['cod_mod','anexo']:base[c]=keys.loc[base.fila_csv,c].to_numpy()
context=pd.read_csv(SOURCES/'contexto_censal_por_servicio_2015_2023.csv.gz',sep=';',
    dtype={'cod_mod':'string','anexo':'string','geo_distrito_previo':'string'})
context=context.loc[context.anio_contexto_censal.eq(2023),['cod_mod','anexo','geo_distrito_previo']]
joined=base.merge(context,on=['cod_mod','anexo'],how='left',validate='many_to_one').rename(columns={'geo_distrito_previo':'ubigeo'})
missing=joined.loc[joined.ubigeo.isna()]
district=joined.groupby('ubigeo',as_index=False).agg(matricula_base=('total_alumnos','sum'),desertores_base=('desertores','sum'))
check=official.merge(district,on='ubigeo',how='outer',validate='one_to_one',indicator=True)
check['delta_matricula']=check.matricula_base-check.denominador
check['delta_desertores']=check.desertores_base-check.desertor
check['cero_oficial']=check.desertor.eq(0)
check['contradiccion_cero_agregado']=check.cero_oficial & check.desertores_base.gt(0)
check.to_csv(OUT/'concordancia_distrital_2023.csv',sep=';',index=False,encoding='utf-8-sig')
both=check.loc[check._merge.eq('both')]
exactn=both.loc[both.delta_matricula.eq(0)]
result={'cohorte':2023,'retorno_observado_en':2024,'fuente_corte':'27 enero2025',
    'matricula_base_total':int(base.total_alumnos.sum()),'desertores_base_total':int(base.desertores.sum()),
    'denominador_oficial_total':int(official.denominador.sum()),'desertores_oficial_total':int(official.desertor.sum()),
    'distritos_oficiales':len(official),'distritos_comparables':len(both),
    'distritos_N_igual':len(exactn),'distritos_N_y_D_iguales':int((both.delta_matricula.eq(0)&both.delta_desertores.eq(0)).sum()),
    'distritos_D_igual':int(both.delta_desertores.eq(0).sum()),'distritos_cero_oficial':int(official.desertor.eq(0).sum()),
    'distritos_cero_oficial_con_Dpositivo_base':int(check.contradiccion_cero_agregado.sum()),
    'distritos_cero_oficial_con_Dpositivo_base_y_Nigual':int((exactn.cero_oficial&exactn.desertores_base.gt(0)).sum()),
    'servicios_sin_geo_censal2023':len(missing[['cod_mod','anexo']].drop_duplicates()),
    'matricula_sin_geo_censal2023':int(missing.total_alumnos.sum()),'desertores_sin_geo_censal2023':int(missing.desertores.sum()),
    'max_error_redondeo_tasa_publicada_pp':maxdiff,
    'alcance':'Concordancia de publicaciones agregadas con origen SIAGIE común; no validación individual independiente. Sin reetiquetado ni cambios de X o evaluación2024.'}
(OUT/'resumen_concordancia_oficial_2023.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True),flush=True)
