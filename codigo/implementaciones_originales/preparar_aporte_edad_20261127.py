"""Armonizar edad escolar agregada, sin reetiquetar deserción ni usar 2024.

Censo 2015–2021: edad × grado × sexo (Secundaria F0).
Censo 2022–2023: turno × grado × sexo; NO se interpreta TIPDATO como edad.
SIAGIE 2021–2023: edad × discapacidad × servicio; no contiene grado ni un
identificador longitudinal individual. No permite verificar retornos personales.
"""
from __future__ import annotations
import gc
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from edad_censal_historica_20261127 import ROOT, OUT, read_secondary, sha

YEAR = 'año'
KEY = ['cod_mod','anexo']
AGE_COLS = ['fraccion_12menos','fraccion_16mas','fraccion_18mas','fraccion_20mas','fraccion_edad_conocida']
GRADE_COLS = ['fraccion_rezago1','fraccion_rezago2']
COVERAGE = ['edad_disponible_actual','edad_disponible_lag1','edad_grado_previa_disponible','edad_grado_brecha_anios']
PAST = ['edad_lag1_'+c for c in AGE_COLS] + ['edad_grado_previa_'+c for c in GRADE_COLS]
CURRENT = ['edad_actual_'+c for c in AGE_COLS]


def put(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def table(name,data):
    data.to_csv(OUT/name,sep=';',index=False,encoding='utf-8-sig',
        compression={'method':'gzip','compresslevel':1,'mtime':0} if name.endswith('.gz') else None)


def normalize_keys(frame):
    d = frame.copy()
    for c,length in [('cod_mod',7),('anexo',3)]:
        s = d[c].astype('string').str.strip()
        assert s.str.fullmatch(r'\d{1,'+str(length)+'}',na=False).all(), c+' no es código numérico del ancho documentado'
        d[c] = s.str.zfill(7) if c == 'cod_mod' else s.str.lstrip('0').replace('','0')
    return d


def censo_year(year):
    raw = read_secondary(year)
    source_is_age = year <= 2021
    form, code = ('03','201') if year <= 2016 else ('3AS','C201')
    d = raw.loc[raw.NROCED.eq(form) & raw.CUADRO.eq(code)].copy()
    assert len(d) > 0
    if 'BLOQUE' in d:
        assert d.BLOQUE.eq('A').all(), 'Continuidad de bloque no armonizada'
    d = d.rename(columns={'COD_MOD':'cod_mod','ANEXO':'anexo'})
    d = normalize_keys(d)
    assert not d.duplicated(KEY+['TIPDATO']).any(), f'{year}: celdas censales ambiguas'
    numerical = [f'D{i:02}' for i in range(1,11)]
    a = d[numerical].to_numpy(float)
    assert np.isfinite(a).all() and (a >= 0).all() and np.equal(a,np.floor(a)).all()
    if source_is_age:
        ages = pd.to_numeric(d.TIPDATO,errors='raise').to_numpy()
        allowed = set(range(5,26)) | {30,35,40,45,50,55,60}
        assert set(ages).issubset(allowed), (year, sorted(set(ages)-allowed))
    else:
        assert d.TIPDATO.isin(['01','02','03']).all(), 'Turno no documentado'
    grade_rows = []
    for grade in range(1,6):
        n = a[:,2*(grade-1)] + a[:,2*(grade-1)+1]
        block = d[KEY].copy()
        block['matricula_censo'] = n
        if source_is_age:
            # Los intervalos 25–29, 30–34, etc. están completamente por encima
            # de todos los umbrales empleados; no se imputan edades puntuales.
            block['n_rezago1'] = n * (ages >= 11+grade+1)
            block['n_rezago2'] = n * (ages >= 11+grade+2)
            for name,mask in [('n_12menos',ages<=12),('n_16mas',ages>=16),
                              ('n_18mas',ages>=18),('n_20mas',ages>=20)]:
                block[name] = n * mask
        aggreg = block.groupby(KEY,as_index=False,sort=False).sum(numeric_only=True)
        aggreg['grado_num'] = grade
        aggreg[YEAR] = year
        grade_rows.append(aggreg)
    grades = pd.concat(grade_rows,ignore_index=True)
    counts = ['matricula_censo'] + (['n_rezago1','n_rezago2','n_12menos','n_16mas','n_18mas','n_20mas'] if source_is_age else [])
    services = grades.groupby(KEY+[YEAR],as_index=False,sort=False)[counts].sum()
    if source_is_age:
        for j in [1,2]:
            grades[f'fraccion_rezago{j}'] = grades[f'n_rezago{j}']/grades.matricula_censo.where(grades.matricula_censo.gt(0))
        for name in ['12menos','16mas','18mas','20mas']:
            services['fraccion_'+name] = services['n_'+name]/services.matricula_censo.where(services.matricula_censo.gt(0))
        services['fraccion_edad_conocida'] = 1.0
        services['matricula_fuente'] = services.matricula_censo
        services['fuente_edad'] = 'Censo'
        grades = grades.loc[grades.matricula_censo.gt(0)].copy()
    table(f'censo_matricula_grados_{year}.csv.gz', grades)
    return services, grades


def siagie_year(year):
    path = OUT/'trayectoria_siagie'/f'Matriculación y Trayectoria Estudiantil {year}.csv'
    fields = KEY + ['id_nivel','dsc_nivel','Edad','TipoDiscaIntegrada','TotalEstudiantes','Mujer','Hombre','Retirado','Fallecido','tot_atraso']
    types = {c:'string' for c in KEY+['id_nivel','dsc_nivel','TipoDiscaIntegrada']}
    parts = []
    levels = {}
    for block in pd.read_csv(path,encoding='utf-8-sig',usecols=fields,dtype=types,chunksize=120000):
        for label,count in block.dsc_nivel.value_counts(dropna=False).items():
            levels[str(label)] = levels.get(str(label),0) + int(count)
        selected = block.loc[block.dsc_nivel.str.strip().str.casefold().eq('secundaria')].copy()
        parts.append(selected)
    d = pd.concat(parts,ignore_index=True)
    assert len(d), ('No se identifica Secundaria', levels)
    d = normalize_keys(d)
    natural_cell = KEY+['id_nivel','Edad','TipoDiscaIntegrada']
    duplicate = int(d.duplicated(natural_cell).sum())
    assert duplicate == 0, f'{year}: celdas SIAGIE duplicadas; no se suman sin comprobar'
    counters = ['TotalEstudiantes','Mujer','Hombre','Retirado','Fallecido','tot_atraso']
    for c in counters:
        d[c] = pd.to_numeric(d[c],errors='raise')
        assert d[c].notna().all() and d[c].ge(0).all() and np.equal(d[c],np.floor(d[c])).all(), (year,c)
    assert d.Mujer.add(d.Hombre).eq(d.TotalEstudiantes).all(), 'Sexo no reconcilia con matrícula'
    assert d.Retirado.le(d.TotalEstudiantes).all() and d.Fallecido.le(d.TotalEstudiantes).all()
    assert d.tot_atraso.le(d.TotalEstudiantes).all()
    age = pd.to_numeric(d.Edad,errors='coerce')
    # Vacío o cero en secundaria: edad no utilizable. Se conserva su matrícula
    # y se informa la cobertura, sin convertirla en alumno de edad cero.
    known = age.notna() & age.ge(1) & age.eq(np.floor(age))
    d['n_edad_conocida'] = d.TotalEstudiantes.where(known,0)
    for name,mask in [('12menos',age.le(12)),('16mas',age.ge(16)),('18mas',age.ge(18)),('20mas',age.ge(20))]:
        d['n_'+name] = d.TotalEstudiantes.where(known & mask,0)
    columns = counters + ['n_edad_conocida','n_12menos','n_16mas','n_18mas','n_20mas']
    result = d.groupby(KEY,as_index=False,sort=False)[columns].sum()
    for name in ['12menos','16mas','18mas','20mas']:
        result['fraccion_'+name] = result['n_'+name]/result.n_edad_conocida.where(result.n_edad_conocida.gt(0))
    result['fraccion_edad_conocida'] = result.n_edad_conocida/result.TotalEstudiantes.where(result.TotalEstudiantes.gt(0))
    result['matricula_fuente'] = result.TotalEstudiantes
    result['fuente_edad'] = 'SIAGIE, edición 2025'
    result[YEAR] = year
    table(f'siagie_servicios_{year}.csv.gz',result)
    put(f'validacion_siagie_{year}.json', {'filas_secundaria':len(d),'servicios':len(result),
        'niveles_originales':levels,'celdas_duplicadas':duplicate,
        'matriculados_edad_desconocida':int(d.loc[~known,'TotalEstudiantes'].sum()),
        'filas_edad_cero':int(age.eq(0).sum()),'sexo_reconcilia':True,
        'anexo_armonizado':'Quitar ceros iniciales según representación numérica del código; no truncar.',
        'nivel_grado':'No hay grado ni identificador individual longitudinal en el esquema publicado.'})
    del d,parts
    gc.collect()
    return result


def build_features(panel,services,grades):
    left = panel[['_fila_csv']+KEY+[YEAR,'dsc_grado']].copy()
    left['grado_num'] = left.dsc_grado.str.extract(r'^\s*(\d+)',expand=False).astype('int64')
    cur = services[KEY+[YEAR]+AGE_COLS+['matricula_fuente']].rename(columns={c:'edad_actual_'+c for c in AGE_COLS})
    result = left.merge(cur,on=KEY+[YEAR],how='left',validate='many_to_one',sort=False)
    result['edad_disponible_actual'] = result.edad_actual_fraccion_edad_conocida.gt(0).astype('int8')
    lag = services[KEY+[YEAR]+AGE_COLS+['matricula_fuente']].copy()
    lag[YEAR] += 1
    lag = lag.rename(columns={c:'edad_lag1_'+c for c in AGE_COLS}|{'matricula_fuente':'matricula_fuente_lag1'})
    result = result.merge(lag,on=KEY+[YEAR],how='left',validate='many_to_one',sort=False)
    result['edad_disponible_lag1'] = result.edad_lag1_fraccion_edad_conocida.gt(0).astype('int8')
    past = grades[KEY+['grado_num',YEAR]+GRADE_COLS].rename(columns={YEAR:'anio_edad_grado_previa',**{c:'edad_grado_previa_'+c for c in GRADE_COLS}})
    assert not past.duplicated(KEY+['grado_num','anio_edad_grado_previa']).any()
    # Última observación estrictamente previa: no llamar lag1 a t−2.
    result = pd.merge_asof(result.sort_values(YEAR),past.sort_values('anio_edad_grado_previa'),
        left_on=YEAR,right_on='anio_edad_grado_previa',by=KEY+['grado_num'],direction='backward',allow_exact_matches=False)
    result['edad_grado_brecha_anios'] = result[YEAR]-result.anio_edad_grado_previa
    result['edad_grado_previa_disponible'] = result.anio_edad_grado_previa.notna().astype('int8')
    result = result.sort_values('_fila_csv').set_index('_fila_csv',drop=False)
    assert np.array_equal(result.index,panel.index)
    assert len(result) == len(panel)
    assert (result.anio_edad_grado_previa.isna() | result.anio_edad_grado_previa.lt(result[YEAR])).all()
    features = COVERAGE + PAST + CURRENT
    assert len(features) == 16 and not np.isinf(result[features].to_numpy(float)).any()
    for c in PAST+CURRENT:
        assert result[c].dropna().between(0,1).all(), c
    return result, features


def prepare():
    print('Armonizando censos; los códigos de turno de 2022–2023 no se tratarán como edades.',flush=True)
    censos, grades = {}, []
    for y in range(2015,2024):
        service, grade = censo_year(y)
        censos[y] = service
        if y <= 2021:
            grades.append(grade)
        print(f'Censo {y}: {len(service)} servicios; edad por grado disponible: {y<=2021}.',flush=True)
    print('Leyendo SIAGIE 2021–2023 por servicio y edad; sin situación final en X.',flush=True)
    siagie = {y:siagie_year(y) for y in [2021,2022,2023]}
    canonical = pd.concat([censos[y][KEY+[YEAR]+AGE_COLS+['matricula_fuente','fuente_edad']] for y in range(2015,2021)]+
                          [siagie[y][KEY+[YEAR]+AGE_COLS+['matricula_fuente','fuente_edad']] for y in [2021,2022,2023]],ignore_index=True)
    prior_grades = pd.concat(grades,ignore_index=True)
    assert not canonical.duplicated(KEY+[YEAR]).any()
    table('edades_servicio_canonicas_2015_2023.csv.gz',canonical)
    table('edad_grado_censo_2015_2021.csv.gz',prior_grades)
    # Solapamiento observado, no calibración con etiquetas ni puente ajustado al test.
    overlap = censos[2021].merge(siagie[2021],on=KEY+[YEAR],how='outer',suffixes=('_censo','_siagie'),validate='one_to_one',indicator=True)
    stats = {'servicios_ambas_fuentes':int(overlap._merge.eq('both').sum()),
             'solo_censo':int(overlap._merge.eq('left_only').sum()),'solo_siagie':int(overlap._merge.eq('right_only').sum())}
    common = overlap.loc[overlap._merge.eq('both')]
    for c in ['matricula_fuente']+AGE_COLS:
        delta = common[c+'_siagie']-common[c+'_censo']
        stats[c] = {'diferencia_absoluta_mediana':float(delta.abs().median()),
                    'diferencia_absoluta_p95':float(delta.abs().quantile(.95)),
                    'coinciden_tolerancia_1e12_pct':float(100*delta.abs().le(1e-12).mean())}
    put('concordancia_censo_siagie_2021.json',stats)
    table('concordancia_censo_siagie_2021.csv.gz',overlap.drop(columns='_merge'))

    fields = ['_fila_csv']+KEY+[YEAR,'dsc_grado','d_niv_mod','total_alumnos','desertores','tasa_desercion',
               'retiro_solo1','retiro_solo2','retiro_y_desercion1','retiro_y_desercion2']
    panel = pd.read_csv(ROOT/'base_auditada_20261127/base_auditada_2015_2023.csv.gz',sep=';',encoding='utf-8-sig',
        usecols=fields,dtype={c:'string' for c in KEY+['dsc_grado','d_niv_mod']},float_precision='round_trip')
    panel = panel.loc[panel.d_niv_mod.eq('Secundaria')].set_index('_fila_csv',drop=False)
    assert len(panel) == 639704 and panel[YEAR].max() == 2023
    features, names = build_features(panel,canonical,prior_grades)
    coverage = features.groupby(YEAR,as_index=False).agg(
        filas=('_fila_csv','size'),con_edad_actual=('edad_disponible_actual','sum'),
        con_edad_lag1=('edad_disponible_lag1','sum'),con_edad_grado_previa=('edad_grado_previa_disponible','sum'),
        mediana_brecha_edad_grado=('edad_grado_brecha_anios','median'))
    table('cobertura_entradas_edad.csv',coverage)
    # Invariancia con respecto al futuro, sin volver a crear respuestas.
    earlier = panel.loc[panel[YEAR]<2023]
    before,_ = build_features(earlier,canonical.loc[canonical[YEAR]<2023],prior_grades)
    assert np.allclose(features.loc[earlier.index,names],before[names],equal_nan=True,atol=0,rtol=0)
    altered = canonical.copy()
    altered.loc[altered[YEAR].eq(2023),AGE_COLS] = .123
    alt,_ = build_features(panel,altered,prior_grades)
    controls_past = [c for c in COVERAGE if c != 'edad_disponible_actual']
    assert np.allclose(features[controls_past+PAST],alt[controls_past+PAST],equal_nan=True,atol=0,rtol=0)
    joblib.dump({'datos':features[names+['anio_edad_grado_previa']], 'variables':names,
                 'cobertura':COVERAGE,'pasadas':PAST,'actuales':CURRENT,
                 'etiquetas_leidas_por_constructor':False,'sin_fuga_anio_futuro':True,
                 'fuentes_publicadas_despues_de_algunos_anios':'Prueba retrospectiva; SIAGIE edición 2025.',
                 'max_anio':2023},OUT/'entradas_edad_2015_2023.joblib',compress=3)
    table('entradas_edad_por_fila.csv.gz',features[['_fila_csv']+KEY+[YEAR,'dsc_grado','anio_edad_grado_previa']+names])
    panel['retiros_totales_ambos_sexos'] = panel.retiro_solo1+panel.retiro_solo2+panel.retiro_y_desercion1+panel.retiro_y_desercion2
    p = panel.groupby(KEY+[YEAR],as_index=False).agg(matricula_base=('total_alumnos','sum'),
        desertores_base=('desertores','sum'),retiros_base=('retiros_totales_ambos_sexos','sum'))
    comparisons = []
    for y in [2021,2022,2023]:
        comp = p.loc[p[YEAR].eq(y)].merge(siagie[y][KEY+['TotalEstudiantes','Retirado','Fallecido','tot_atraso']],on=KEY,
            how='left',validate='one_to_one',indicator=True)
        comp['coincide_matricula'] = comp.matricula_base.eq(comp.TotalEstudiantes)
        comp['diferencia_matricula'] = comp.TotalEstudiantes-comp.matricula_base
        comp['diferencia_retirados'] = comp.Retirado-comp.retiros_base
        comp['cero_desercion_en_base'] = comp.desertores_base.eq(0)
        comp['nota'] = 'Concordancia agregada entre cortes; no prueba del retorno individual en t+1. No corregir etiquetas automáticamente.'
        comparisons.append(comp.drop(columns='_merge'))
    comparisons = pd.concat(comparisons,ignore_index=True)
    table('contraste_matricula_y_retiro_siagie_2021_2023.csv.gz',comparisons)
    review = comparisons.loc[comparisons.cero_desercion_en_base & comparisons.diferencia_matricula.ne(0)].copy()
    review['_magnitud'] = review.diferencia_matricula.abs()
    sample = review.sort_values([YEAR,'_magnitud'],ascending=[True,False]).groupby(YEAR,sort=False).head(20).drop(columns='_magnitud')
    table('casos_ceros_para_contrastar_con_fuente.csv',sample)
    summary = comparisons.groupby(YEAR,as_index=False).agg(servicios=('matricula_base','size'),
        coinciden_matriculas=('coincide_matricula','sum'),servicios_cero_en_base=('cero_desercion_en_base','sum'),
        diferencia_matricula_mediana=('diferencia_matricula','median'),diferencia_retiros_mediana=('diferencia_retirados','median'))
    table('resumen_contraste_siagie.csv',summary)
    put('verificacion_preparacion_edad.json',{'correcto':True,'filas_modelamiento':len(panel),
        'variables_edad_y_cobertura':len(names),'fuentes_no_contienen_seguimiento_individual':True,
        'respuestas_modificadas':0,'filas_modelamiento_eliminadas':0,'nombres_no_leidos':True,
        'constructor_recibe_solo_claves_y_anio':True,'invariancia_futuro_verificada':True,
        'metadata_2022_2023_turnos_no_edades':True,'cambio_fuente_edad_servicio':2021,
        'prueba_requerida':'Comparar disponibilidad, solo edad pasada y edad contemporánea/pasada; mismas filas 2021–2023. Retrospectivo, no prospectivo.'})
    print(coverage.to_string(index=False),flush=True)
    print(json.dumps(stats,ensure_ascii=True),flush=True)
    print(summary.to_string(index=False),flush=True)


if __name__ == '__main__':
    prepare()
