"""Versión trazable de la base y auditoría de ceros, enlaces y cobertura.

Usa los conteos administrativos 2015–2023, sin imputar desenlaces. Las señales
de revisión NO son errores confirmados ni filtros de entrenamiento. No vuelve
a seleccionar modelos a partir de los errores de 2021–2023.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'base_auditada_20261127'
EDA = ROOT / 'resultados_exploracion_20261126'
PREV = ROOT / 'resultados_modelamiento_s2/prueba_mezcla_gpboost_2021_2023_20261126'
BB = ROOT / 'resultados_modelamiento_s2/prueba_beta_binomial_dispersion_variable_20261127'
HISTORY = ROOT / 'resultados_modelamiento_s2/mejora_bibliografica_20261126/historial_hasta_2023.joblib'
Y, N, D, T, L = 'tasa_desercion', 'total_alumnos', 'desertores', 'año', 'd_niv_mod'
SERVICE = ['cod_mod', 'anexo', L]
ENTITY = SERVICE + ['dsc_grado']
KEY = ENTITY + [T]
COUNTS = [f'{c}{s}' for s in (1, 2) for c in
          ('alumno', 'repetidor', 'retiro_solo', 'desercion_solo', 'retiro_y_desercion')]
BASEFILE = OUT / 'base_auditada_2015_2023.csv.gz'
CHECKS = []
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def put(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def table(name, frame):
    frame.to_csv(OUT / name, sep=';', encoding='utf-8-sig', index=False,
                 compression={'method': 'gzip', 'compresslevel': 1, 'mtime': 0} if name.endswith('.gz') else None)


def check(name, passed, **detail):
    CHECKS.append({'regla': name, 'correcto': bool(passed), **detail})
    if not passed:
        put('comprobaciones_fallidas.json', CHECKS)
        raise AssertionError(name)


def original_hashes():
    return json.loads((EDA / 'manifest_exploracion_actual.json').read_text(encoding='utf-8'))['fuentes_sha256']


def verify_sources():
    hashes = original_hashes()
    for rel, expected in hashes.items():
        check('SHA256 original: ' + rel, sha(ROOT / rel) == expected)
    return hashes


def freeze():
    OUT.mkdir(exist_ok=True)
    spec = {
        'version': 1, 'periodo': [2015, 2023], 'evaluacion': [2021, 2022, 2023],
        'unidad': 'servicio (cod_mod + anexo + nivel) × grado × año',
        'regla_correccion': 'Corregir solo campos derivados que difieran de conteos originales válidos y enlazados de forma unívoca. Conservar valores originales y bitácora. Detener si faltan claves o si los conteos fuente son inválidos.',
        'ceros': 'Cero numérico en la fuente no certifica seguimiento individual completo. No recodificar sin evidencia adicional.',
        'cobertura': 'Año previo observado y lag exacto se distinguen. Ausencias y cambios de composición son señales de revisión, no errores ni motivos automáticos de exclusión.',
        'fechas': 'Padrón actual no prueba atributos históricos; codlocal se contrasta entre archivos, no se afirma observar su cambio histórico.',
        'sin_2024': True, 'sin_imputacion_respuesta': True, 'sin_recorte_respuesta': True,
        'sin_exclusion_por_error_modelo': True, 'fuentes_originales_inmutables': True,
        'comparacion': 'Mismas filas y modelos anuales ya guardados. Reconstruir las 55 X desde esta versión y comparar con la receta previa. Solo atribuir mejora si hay cambios reales comprobados.',
        'cambio_de_objetivo': 'Agrupación o suavización de respuesta no forman parte de esta depuración.',
        'fuentes_sha256': original_hashes(),
        'bibliografia': [
            {'autores': 'van der Loo, M. P. J.; de Jonge, E.', 'anio': 2021,
             'titulo': 'Data Validation Infrastructure for R', 'doi': '10.18637/jss.v097.i10',
             'url': 'https://www.jstatsoft.org/article/view/v097i10',
             'aplicacion': 'Reglas explícitas de validez, metadatos y contraste de versiones. Implementación local en Python; no se ejecuta el paquete R.'},
            {'autores': 'scikit-learn developers', 'titulo': 'Common pitfalls and recommended practices: Data leakage',
             'url': 'https://scikit-learn.org/stable/common_pitfalls.html#data-leakage',
             'aplicacion': 'No aprender transformaciones con la prueba ni seleccionar registros por sus errores futuros.'},
            {'autores': 'Roberts, D. R. et al.', 'anio': 2017,
             'titulo': 'Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure',
             'doi': '10.1111/ecog.02881', 'url': 'https://doi.org/10.1111/ecog.02881',
             'aplicacion': 'Conservar el orden temporal y reconocer la dependencia entre registros.'}
        ]
    }
    path = OUT / 'protocolo_depuracion.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        check('Protocolo previo sin cambios', {k: v for k, v in previous.items() if k != 'fecha_utc'} == spec)
    else:
        put(path.name, {'fecha_utc': datetime.now(timezone.utc).isoformat(), **spec})


def dictionary_extract():
    result = []
    with ZipFile(ROOT / 'Hoja de cálculo sin título.xlsx') as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            shared = [''.join(si.itertext()) for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', NS)]
        tree = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        for row in tree.findall('m:sheetData/m:row', NS):
            if not 48 <= int(row.attrib['r']) <= 62:
                continue
            values = {}
            for cell in row.findall('m:c', NS):
                if not cell.attrib['r'].startswith(('A', 'B')):
                    continue
                v = cell.find('m:v', NS)
                inline = cell.find('m:is', NS)
                value = v.text if v is not None else ''.join(inline.itertext()) if inline is not None else ''
                if cell.attrib.get('t') == 's':
                    value = shared[int(value)]
                values[cell.attrib['r']] = value
            result.append(values)
    put('definiciones_diccionario_local.json', {
        'archivo': 'Hoja de cálculo sin título.xlsx', 'hoja': 'Hoja 1', 'celdas': result,
        'lectura': 'La deserción exige no retorno en t+1; retiro_solo implica retorno. Para 2020–2022 existe salvedad sobre promoción guiada de quinto. No se certifica seguimiento individual a partir de esta tabla agregada.'})


def audit_summary(frame, groupers):
    temp = frame.assign(_cero=frame[D].eq(0),
                        _retirodes=frame.retiro_y_desercion1 + frame.retiro_y_desercion2,
                        _culmina=frame.desercion_solo1 + frame.desercion_solo2)
    res = temp.groupby(groupers, observed=True, dropna=False, as_index=False).agg(
        filas=(D, 'size'), matricula=(N, 'sum'), desertores=(D, 'sum'),
        ceros=('_cero', 'sum'), media_tasa=(Y, 'mean'),
        no_retorno_tras_culminar=('_culmina', 'sum'), no_retorno_tras_retiro=('_retirodes', 'sum'))
    res['ceros_pct'] = 100 * res.ceros / res.filas
    res['tasa_ponderada_pp'] = 100 * res.desertores / res.matricula
    res['media_tasa_pp'] = 100 * res.pop('media_tasa')
    return res


def audit():
    freeze()
    print('Verificando fuentes y leyendo únicamente campos de auditoría.', flush=True)
    hashes = verify_sources()
    dictionary_extract()
    meta = json.loads((ROOT / 'exploracion_correlacion/metodologia.json').read_text(encoding='utf-8'))
    types = meta['tipos_csv']
    data = pd.read_csv(ROOT / 'df_combined_2015_2023.csv', sep=';', encoding='utf-8-sig',
                       dtype=types, float_precision='round_trip')
    original_columns = list(data)
    key_types = {c: 'string' for c in ['_fila', 'cod_mod', 'anexo', 'codlocal', L, 'dsc_grado']}
    keys = pd.read_csv(ROOT / 'exploracion_correlacion/claves_filas_2015_2023.csv', sep=';',
                       dtype=key_types, encoding='utf-8-sig')
    check('Mismas filas en base y claves', len(data) == len(keys) == 660154)
    check('Claves completas y unívocas', not keys[KEY].isna().any().any() and not keys.duplicated(KEY).any())
    check('Huella por fila única', keys._fila.is_unique)
    for col in [T, L, 'dsc_grado']:
        check('Alineación con claves: ' + col, np.array_equal(data[col].astype(str), keys[col].astype(str)))
    for col in ['_fila', 'cod_mod', 'anexo', 'codlocal']:
        data[col] = keys[col].to_numpy()
    data['_fila_csv'] = np.arange(len(data))

    raw_types = {c: 'string' for c in ENTITY + ['codlocal', 'fecha_act', 'fechareg']}
    raw_types[T] = 'int64'
    raw_types.update({c: 'float64' for c in COUNTS})
    parts = []
    for chunk in pd.read_csv(ROOT / 'Data_alumnos.csv', sep=';', usecols=list(raw_types),
                             dtype=raw_types, encoding='utf-8-sig', chunksize=100000):
        block = chunk.loc[chunk[T].between(2015, 2023)].copy()
        block['_fila_alumnos_csv'] = block.index
        parts.append(block)
    raw = pd.concat(parts, ignore_index=True)
    del parts
    check('Fuente 2015–2023 sin pérdidas de población', len(raw) == len(data))
    check('Fuente sin duplicaciones naturales', not raw.duplicated(KEY).any())
    check('Conteos fuente completos, no negativos y enteros', raw[COUNTS].notna().all().all()
          and raw[COUNTS].ge(0).all().all() and np.equal(raw[COUNTS], np.floor(raw[COUNTS])).all().all())
    raw['codlocal_fuente'] = raw.pop('codlocal')
    joined = data.merge(raw, on=KEY, how='left', validate='one_to_one', sort=False, indicator=True)
    check('Todas las filas enlazan exactamente una vez', joined._merge.eq('both').all())
    check('Orden y huellas conservados', np.array_equal(joined._fila_csv, data._fila_csv)
          and np.array_equal(joined._fila.astype(str), data._fila.astype(str)))
    check('Codlocal coincide entre fuente y claves', joined.codlocal.eq(joined.codlocal_fuente).all())
    check('Claves no requieren quitar espacios', all(joined[c].astype('string').eq(joined[c].astype('string').str.strip()).all()
                                                   for c in ENTITY + ['codlocal']))

    recomputed = {
        N: joined.alumno1 + joined.alumno2,
        D: joined.desercion_solo1 + joined.desercion_solo2 + joined.retiro_y_desercion1 + joined.retiro_y_desercion2,
        'repetidor': joined.repetidor1 + joined.repetidor2,
        'retiro': joined.retiro_solo1 + joined.retiro_solo2}
    recomputed[Y] = recomputed[D] / recomputed[N]
    recomputed['hubo_desercion'] = recomputed[D].gt(0).astype('int64')
    check('Denominadores y numeradores fuente válidos', recomputed[N].gt(0).all()
          and recomputed[D].between(0, recomputed[N]).all())
    corrections = []
    for col, value in recomputed.items():
        bad = ~np.isclose(joined[col], value, atol=1e-12 if col == Y else 0, rtol=0)
        for index in joined.index[bad]:
            corrections.append({'_fila_csv': int(joined.at[index, '_fila_csv']), '_fila': joined.at[index, '_fila'],
                                'campo': col, 'anterior': float(joined.at[index, col]), 'nuevo': float(value.at[index]),
                                'motivo': 'Reconstrucción de campo derivado con conteos fuente válidos',
                                'fuente': 'Data_alumnos.csv', 'fila_fuente': int(joined.at[index, '_fila_alumnos_csv'])})
        joined.loc[bad, col] = value.loc[bad]
    table('bitacora_correcciones.csv', pd.DataFrame(corrections, columns=[
        '_fila_csv', '_fila', 'campo', 'anterior', 'nuevo', 'motivo', 'fuente', 'fila_fuente']))
    rules = []
    for sex in (1, 2):
        rules.extend([
            {'regla': f'D_sexo{sex}<=N_sexo{sex}', 'filas_incumplen': int((joined[f'desercion_solo{sex}'] + joined[f'retiro_y_desercion{sex}'] > joined[f'alumno{sex}']).sum())},
            {'regla': f'repetidores_sexo{sex}<=N_sexo{sex}', 'filas_incumplen': int((joined[f'repetidor{sex}'] > joined[f'alumno{sex}']).sum())},
            {'regla': f'retiro_y_no_retorno_sexo{sex}<=N_sexo{sex}', 'filas_incumplen': int((joined[f'retiro_solo{sex}'] + joined[f'desercion_solo{sex}'] + joined[f'retiro_y_desercion{sex}'] > joined[f'alumno{sex}']).sum())}])
    table('reglas_de_conteos.csv', pd.DataFrame(rules))
    check('Restricciones por sexo', all(r['filas_incumplen'] == 0 for r in rules))
    for col in COUNTS:
        joined[col] = joined[col].astype('int64')

    # Revisar periodos, nunca tratar señales como errores demostrados.
    panel = joined.sort_values(ENTITY + [T], kind='stable').copy()
    group = panel.groupby(ENTITY, observed=True, sort=False)
    panel['anio_previo_observado'] = group[T].shift()
    panel['brecha_anios'] = panel[T] - panel.anio_previo_observado
    panel['tasa_previa_observada'] = group[Y].shift()
    panel['matricula_previa_observada'] = group[N].shift()
    panel['tiene_lag1_exacto'] = panel.brecha_anios.eq(1)
    panel['sin_historia_previa'] = panel.anio_previo_observado.isna()
    panel['retorno_tras_brecha'] = panel.brecha_anios.gt(1)
    panel['matricula_hasta5'] = panel[N].le(5)
    panel['salto_matricula_mayor_doble_o_menor_mitad'] = panel.tiene_lag1_exacto & (
        panel[N].gt(2 * panel.matricula_previa_observada) | panel[N].lt(.5 * panel.matricula_previa_observada))
    panel['cero_actual'] = panel[D].eq(0)
    panel['cero_tras_positivo'] = panel.tiene_lag1_exacto & panel.cero_actual & panel.tasa_previa_observada.gt(0)
    panel['positivo_tras_cero'] = panel.tiene_lag1_exacto & panel[D].gt(0) & panel.tasa_previa_observada.eq(0)
    panel['salvedad_definicion_quinto_2020_2022'] = panel[L].eq('Secundaria') & panel[T].between(2020, 2022) & panel.dsc_grado.str.match(r'^\s*5')
    flags = ['tiene_lag1_exacto', 'sin_historia_previa', 'retorno_tras_brecha', 'matricula_hasta5',
             'salto_matricula_mayor_doble_o_menor_mitad', 'cero_actual', 'cero_tras_positivo', 'positivo_tras_cero',
             'salvedad_definicion_quinto_2020_2022']
    table('senales_revision_por_fila.csv.gz', panel[['_fila_csv', '_fila'] + KEY + [N, D, Y,
          'anio_previo_observado', 'brecha_anios', 'matricula_previa_observada', 'tasa_previa_observada'] + flags].sort_values('_fila_csv'))
    stats = panel.groupby([L, T], observed=True)[flags].sum().reset_index()
    stats.insert(2, 'filas', panel.groupby([L, T], observed=True).size().to_numpy())
    table('historia_y_senales_por_anio.csv', stats)
    exact = panel.loc[panel.tiene_lag1_exacto].assign(cero_previo=lambda x: x.tasa_previa_observada.eq(0))
    transitions = exact.groupby([L, T, 'cero_previo', 'cero_actual'], observed=True).size().rename('filas').reset_index()
    table('transiciones_ceros_lag_exacto.csv', transitions)
    table('componentes_y_ceros_anio_grado.csv', audit_summary(joined, [L, T, 'dsc_grado']))

    services = joined.groupby(SERVICE + [T], observed=True, as_index=False).agg(
        grados=('dsc_grado', 'nunique'), matricula=(N, 'sum'), desertores=(D, 'sum'))
    services['todos_los_grados_en_cero'] = services.desertores.eq(0)
    prev = services[SERVICE + [T, 'grados']].copy()
    prev[T] += 1
    prev = prev.rename(columns={'grados': 'grados_anio_anterior'})
    services = services.merge(prev, on=SERVICE + [T], how='left', validate='one_to_one')
    services['cambio_numero_grados'] = services.grados_anio_anterior.notna() & services.grados.ne(services.grados_anio_anterior)
    summary = services.groupby([L, T], observed=True, as_index=False).agg(
        servicios=('grados', 'size'), grados_por_servicio_media=('grados', 'mean'),
        servicios_todos_cero=('todos_los_grados_en_cero', 'sum'),
        servicios_cambio_grados=('cambio_numero_grados', 'sum'))
    table('cobertura_servicios_por_anio.csv', summary)
    # El codlocal del archivo es una instantánea: no presentarlo como trayectoria física.
    mapping = joined.groupby(SERVICE, observed=True).codlocal.nunique()
    put('limites_identificacion_y_ceros.json', {
        'servicios_mas_de_un_codlocal_en_archivo': int(mapping.gt(1).sum()),
        'codlocal_es_instantanea_no_historia_certificada': True,
        'faltan_microdatos_seguimiento_individual': True,
        'no_puede_certificarse_que_todo_cero_es_negativo_verificado': True,
        'no_hay_evidencia_suficiente_para_reetiquetar_ceros': True,
        'umbrales_salto_matricula': [0.5, 2],
        'umbrales_son_solo_senales_descriptivas_no_estimados_para_subir_R2': True})
    dates = []
    for field in ['fecha_act', 'fechareg']:
        for value, count in raw[field].value_counts(dropna=False).head(10).items():
            dates.append({'campo': field, 'valor': str(value), 'filas': int(count),
                          'alcance': 'Fecha de padrón, no fecha original de todos los atributos o desenlaces'})
    table('fechas_de_la_entrega.csv', pd.DataFrame(dates))

    # Copia completa del CSV original más claves y componentes fuente; auditoría en archivo aparte.
    ids = ['_fila_csv', '_fila', '_fila_alumnos_csv', 'cod_mod', 'anexo', 'codlocal']
    export = joined[ids + original_columns + COUNTS].copy()
    for col in original_columns:
        expected = data[col].to_numpy()
        actual = export[col].to_numpy()
        if col in recomputed:
            continue
        check('Columna original sin cambios: ' + col, np.array_equal(expected, actual, equal_nan=True)
              if pd.api.types.is_numeric_dtype(data[col]) else data[col].equals(export[col]))
    print(f'Exportando {len(export)} filas; correcciones demostradas: {len(corrections)}.', flush=True)
    table(BASEFILE.name, export)
    check('Ningún año 2024 en versión auditada', export[T].between(2015, 2023).all())
    check('Mismas claves naturales y huellas', not export.duplicated(KEY).any() and export._fila.is_unique)
    zero_count = int(export[D].eq(0).sum())
    summary = {'filas': len(export), 'columnas': len(export.columns),
               'filas_secundaria': int(export[L].eq('Secundaria').sum()),
               'filas_EBA': int(export[L].ne('Secundaria').sum()),
               'correcciones_campos': len(corrections),
               'filas_corregidas': len({x['_fila_csv'] for x in corrections}),
               'tasas_corregidas': sum(x['campo'] == Y for x in corrections),
               'ceros': zero_count, 'filas_eliminadas': 0, 'observaciones_imputadas': 0,
               'columnas_originales': original_columns, 'componentes_agregados': COUNTS,
               'archivo_base': BASEFILE.name, 'base_sha256': sha(BASEFILE),
               'limite': 'Validez aritmética y de enlaces; no certificación individual de etiquetas ni fechas históricas de publicación.',
               'fuentes_sha256': hashes}
    put('resumen_auditoria.json', summary)
    put('comprobaciones_auditoria.json', CHECKS)
    print(json.dumps({k: v for k, v in summary.items() if k not in ['columnas_originales', 'componentes_agregados', 'fuentes_sha256']}, ensure_ascii=True), flush=True)


def read_audited(usecols=None):
    meta = json.loads((ROOT / 'exploracion_correlacion/metodologia.json').read_text(encoding='utf-8'))
    dtype = {**meta['tipos_csv'], **{c: 'string' for c in ['_fila', 'cod_mod', 'anexo', 'codlocal']},
             '_fila_csv': 'int64', '_fila_alumnos_csv': 'int64', **{c: 'int64' for c in COUNTS}}
    return pd.read_csv(BASEFILE, sep=';', encoding='utf-8-sig', dtype=dtype,
                       usecols=usecols, float_precision='round_trip')


def scores(y, pred, n):
    zero = np.asarray(y) == 0
    return {'n': len(y), 'R2': float(r2_score(y, pred)),
            'RMSE_pp': float(np.sqrt(mean_squared_error(y, pred)) * 100),
            'MAE_pp': float(mean_absolute_error(y, pred) * 100),
            'RMSE_ceros_pp': float(np.sqrt(np.mean(np.asarray(pred)[zero] ** 2)) * 100),
            'MAE_ceros_pp': float(np.mean(np.asarray(pred)[zero]) * 100),
            'RMSE_ponderado_N_pp': float(np.sqrt(np.average((np.asarray(y) - pred) ** 2, weights=n)) * 100)}


def cargar_matriz_auditada():
    """Reconstruir X sin incluir señales del desenlace entre los predictores.

    Devuelve (tabla, lista_de_55_X). Las otras columnas de la tabla son contexto
    de auditoría/respuesta y no se seleccionan automáticamente como entradas.
    """
    from historial_desercion import build_history
    from contexto_actual_servicio import derive
    columns = list(dict.fromkeys(KEY + ['_fila_csv', N, D, Y, 'repetidor', 'retiro'] + COUNTS))
    base = read_audited(usecols=columns)
    summary = json.loads((OUT / 'resumen_auditoria.json').read_text(encoding='utf-8'))
    check('SHA de la versión auditada', sha(BASEFILE) == summary['base_sha256'])
    check('Recarga sin pérdida de filas', len(base) == summary['filas'])
    check('Recarga sin pérdida de ceros', int(base[D].eq(0).sum()) == summary['ceros'])
    control = joblib.load(PREV / 'modelos/C55_425_2021.joblib')
    features = control['predictores']
    check('Receta previa tiene 55 entradas', len(features) == 55)
    sec = base.loc[base[L].eq('Secundaria')].set_index('_fila_csv', drop=False).copy()
    sec['repetidores_fraccion_actual'] = sec.repetidor / sec[N]
    sec['repetidores_inconsistentes'] = sec.repetidor.gt(sec[N]).astype('int8')
    built, hist_features = build_history(sec)
    female = sec.alumno2 / sec[N]
    context = derive(built, female)
    for col in context:
        built[col] = context[col]
    check('Disponibles todas las X de la receta', all(c in built for c in features))
    return built, features


def verify_model():
    from contexto_actual_servicio import RESULTS as CONTEXT_RESULTS
    from modelos_conteos_ceros import mean_predict
    from predecir_beta_variable_2021_2023 import load_recipe, predict_recipe

    print('Recargando versión auditada y reconstruyendo las 55 entradas.', flush=True)
    context_path = CONTEXT_RESULTS / 'contexto_actual_servicio_hasta_2023.joblib'
    for path in [HISTORY, context_path, PREV / 'modelos/C55_425_2021.joblib']:
        check('Referencia disponible: ' + path.name, path.is_file())
    verify_sources()
    built, features = cargar_matriz_auditada()
    cached = joblib.load(HISTORY)['datos']
    check('Igual población que historial de referencia', np.array_equal(cached.index, built.index))
    # Las entradas de contexto se contrastan además con su caché específico.
    context_ref = joblib.load(context_path)['datos']
    reference = cached.copy(deep=False)
    reference['repetidores_fraccion_actual'] = reference.repetidor / reference[N]
    reference['repetidores_inconsistentes'] = reference.repetidor.gt(reference[N]).astype('int64')
    for c in context_ref:
        reference[c] = context_ref[c]
    changes = []
    for col in features:
        a, b = reference[col], built[col]
        same = (a.astype(str).to_numpy() == b.astype(str).to_numpy()) if col in [L, 'dsc_grado'] else np.isclose(a, b, atol=1e-12, rtol=0, equal_nan=True)
        changes.append({'variable': col, 'filas_distintas_tolerancia_1e12': int((~same).sum())})
    table('comparacion_55_predictoras.csv', pd.DataFrame(changes))
    no_changes = all(x['filas_distintas_tolerancia_1e12'] == 0 for x in changes)
    check('Mismas 55 X tras reconstrucción', no_changes)
    check('Mismo target tras reconstrucción (tolerancia numérica 1e-12)',
          np.allclose(cached[Y], built[Y], atol=1e-12, rtol=0))
    del cached, reference, context_ref
    gc.collect()
    rows, predframes = [], []
    for year in [2021, 2022, 2023]:
        val = built.loc[built[T].eq(year)]
        for name in ['C55_control', 'BB_media_kappaX_OOF']:
            print(f'Comprobando predicciones guardadas de {name}, {year}.', flush=True)
            if name == 'C55_control':
                bundle = joblib.load(PREV / f'modelos/C55_425_{year}.joblib')
                with threadpool_limits(limits=2):
                    pred = mean_predict(bundle, val)
            else:
                recipe = load_recipe(year, name)
                with threadpool_limits(limits=2):
                    pred = predict_recipe(recipe, val)[0]
            saved = pd.read_csv(BB / f'predicciones/{name}_{year}.csv.gz', sep=';', float_precision='round_trip')
            check(f'Mismas filas evaluadas {name} {year}', np.array_equal(saved.fila_csv, val.index))
            check(f'Mismas etiquetas {name} {year}', np.allclose(saved[Y], val[Y], atol=1e-12, rtol=0))
            maxdiff = float(np.max(np.abs(pred - saved.prediccion.to_numpy())))
            check(f'Predicciones coinciden {name} {year}', maxdiff <= 1e-12, max_diferencia=maxdiff)
            before = scores(saved[Y], saved.prediccion.to_numpy(), val[N])
            after = scores(val[Y], pred, val[N])
            for state, metric in [('antes', before), ('base_auditada', after)]:
                rows.append({'modelo': name, 'periodo': str(year), 'version_base': state, **metric})
            predframes.append(pd.DataFrame({'modelo': name, 'periodo': year, '_fila_csv': val.index,
                                           Y: val[Y].to_numpy(), N: val[N].to_numpy(), 'prediccion': pred}))
    allp = pd.concat(predframes, ignore_index=True)
    for name, g in allp.groupby('modelo', sort=False):
        m = scores(g[Y], g.prediccion.to_numpy(), g[N])
        for state in ['antes', 'base_auditada']:
            rows.append({'modelo': name, 'periodo': '2021–2023 conjunto', 'version_base': state, **m})
    table('metricas_mismas_filas_2021_2023.csv', pd.DataFrame(rows))
    put('contrato_modelamiento.json', {
        'predictores': features, 'unidad': 'Secundaria, servicio × grado × año', 'numero_predictores': len(features),
        'no_usar_como_X': ['_fila_csv', '_fila', '_fila_alumnos_csv', 'cod_mod', 'anexo', 'codlocal', Y, D, 'retiro', 'hubo_desercion']
                           + [c for c in COUNTS if not c.startswith(('alumno', 'repetidor'))],
        'archivo_senales_solo_auditoria_no_X': 'senales_revision_por_fila.csv.gz',
        'advertencia_lectura': 'La base conserva columnas originales y componentes fuente. NO usar todas las columnas como predictores. Reconstruir historia estrictamente previa y aplicar esta lista explícita de 55 X.',
        'entrenamiento_por_anio': {'2021': [2015, 2020], '2022': [2015, 2021], '2023': [2015, 2022]},
        'X_reconstruidas_identicas': no_changes, 'filtros_nuevos': [], 'nuevo_entrenamiento_necesario': False,
        'limites': 'Años ya explorados; comprobación retrospectiva. Disponibilidad histórica de publicación no certificada.'})
    put('comprobaciones_modelamiento.json', CHECKS)
    print('Las 55 entradas, las etiquetas y las predicciones coinciden. No procede atribuir una subida de R2 a esta auditoría.', flush=True)


def deliver():
    verify_sources()
    s = json.loads((OUT / 'resumen_auditoria.json').read_text(encoding='utf-8'))
    metrics = pd.read_csv(OUT / 'metricas_mismas_filas_2021_2023.csv', sep=';')
    signals = pd.read_csv(OUT / 'historia_y_senales_por_anio.csv', sep=';')
    relevant = signals.loc[signals[L].eq('Secundaria') & signals[T].between(2021, 2023)]
    protocol = json.loads((OUT / 'protocolo_depuracion.json').read_text(encoding='utf-8'))
    roles = pd.read_csv(EDA / '26_roles_y_disponibilidad.csv', sep=';').set_index('variable')
    fields = []
    for col in ['_fila_csv', '_fila', '_fila_alumnos_csv', 'cod_mod', 'anexo', 'codlocal'] + s['columnas_originales'] + COUNTS:
        if col in s['columnas_originales']:
            row = roles.loc[col]
            role, treatment, available = row['rol'], row['tratamiento'], row['disponibilidad']
            source = 'df_combined_2015_2023.csv'
        elif col in COUNTS:
            predictor = col.startswith(('alumno', 'repetidor'))
            role = 'Origen de transformaciones de matrícula/repetición' if predictor else 'Conteo que conoce retorno t+1'
            treatment = 'Usar solo en transformaciones documentadas y lista explícita de X' if predictor else 'Excluir de X contemporánea; solo respuesta o historia anterior disponible'
            available = 'Sujeto a fecha de extracción y disponibilidad de matrícula' if predictor else 'Requiere observar el año siguiente'
            source = 'Data_alumnos.csv'
        else:
            role, treatment, available = 'Clave de trazabilidad', 'No usar como predictor numérico', 'Identificador o número de fila original'
            source = 'Data_alumnos.csv' if col == '_fila_alumnos_csv' else 'exploracion_correlacion/claves_filas_2015_2023.csv' if col != '_fila_csv' else 'Posición en df_combined_2015_2023.csv, base cero'
        fields.append({'campo': col, 'rol': role, 'tratamiento': treatment, 'disponibilidad': available, 'fuente': source})
    table('diccionario_version_auditada.csv', pd.DataFrame(fields))
    report = f'''AUDITORÍA Y VERSIÓN DE LA BASE — 27/11/2026

RESULTADO
Se creó una versión trazable con {s['filas']:,} filas, {s['filas_secundaria']:,} de Secundaria y {s['filas_EBA']:,} de EBA.
Las poblaciones permanecen diferenciadas. Se conservaron todas las filas y los ceros.
Correcciones de campos derivados respaldadas por diferencias con la fuente: {s['correcciones_campos']}.
Tasas modificadas: {s['tasas_corregidas']}. Filas eliminadas: {s['filas_eliminadas']}.
La bitácora vacía significa que no se hallaron correcciones demostrables con estos controles, no que se certifique la fuente como libre de todo error.

QUÉ SE COMPROBÓ
Cruce unívoco por servicio, anexo, nivel, grado y año; reconstrucción de N, D, retiro, repetidores e indicador de deserción; límites por sexo; claves sin normalización destructiva; conservación de huellas y orden.
Se reconstruyeron desde esta versión las 55 entradas de la receta previa y se recargaron los modelos anuales de referencia y beta-binomial de dispersión variable OOF para 2021, 2022 y 2023. No se ajustó ni seleccionó otro modelo.

CEROS Y COBERTURA
El diccionario define la deserción mediante no retorno al año siguiente. Los archivos agregados permiten comprobar la aritmética de los ceros, pero no validar el seguimiento de cada estudiante ni distinguir todos los posibles casos de subregistro.
La tasa D/N cambia en 100/N puntos porcentuales por un solo evento. Con cinco alumnos, un desertor representa 20 puntos porcentuales; ese salto no constituye por sí mismo un error de registro.
Se separan ausencia de historia, retorno tras brecha, transición cero/positivo y salto de matrícula. Los umbrales mitad/doble son señales descriptivas, no criterios de exclusión. Tener todos los grados en cero tampoco demuestra falta de reporte.
Codlocal coincide entre archivos, pero el padrón suministrado es una instantánea: no permite certificar traslados históricos, fusiones o cambios de código no documentados. No se fusionan servicios por similitud.
El diccionario indica una salvedad de promoción guiada de quinto para 2020–2022. No se cambia retrospectivamente esa etiqueta ni se excluye quinto; requiere datos originales adicionales para armonizar definiciones.

SEÑALES EN SECUNDARIA 2021–2023 (SOLO REVISIÓN)
{relevant.to_string(index=False)}

COMPARACIÓN SOBRE LAS MISMAS FILAS
Errores en puntos porcentuales; R2 sin unidad. Modelos anuales entrenados únicamente con años anteriores; comparación retrospectiva de años ya explorados.
{metrics.to_string(index=False)}

Las entradas, etiquetas y predicciones reproducidas coinciden. La depuración no ha mejorado el R2 ni solucionado los errores en ceros; no se presenta un resultado nuevo favorable sin cambios demostrados. Por eso no se repiten entrenamientos idénticos.

USO DE LOS ARCHIVOS
base_auditada_2015_2023.csv.gz: CSV separado por punto y coma, UTF-8 con BOM, comprimido gzip. Mantiene las 36 columnas originales, añade claves, fila fuente y los diez componentes de conteos. Se recarga con pandas.read_csv(..., sep=';', compression='gzip', dtype={{'cod_mod':'string','anexo':'string','codlocal':'string'}}).
contrato_modelamiento.json: lista explícita de las 55 X de la receta previa después de construir la historia. NO entrenar usando todas las columnas de la base.
diccionario_version_auditada.csv: origen, rol, tratamiento y límites de disponibilidad de cada columna.
senales_revision_por_fila.csv.gz: resultados de auditoría; incluye información del desenlace y NO debe incorporarse a X.
bitacora_correcciones.csv: anterior, nuevo, causa y fuente para correcciones demostradas; sin registros si no existen.
El original sigue siendo la referencia histórica; esta entrega no sustituye ni modifica las ocho fuentes protegidas o los modelos anteriores.
Para reconstruir la matriz: from auditar_y_versionar_base_20261127 import cargar_matriz_auditada; tabla, predictores = cargar_matriz_auditada(). Seleccionar únicamente tabla[predictores] al preparar X.

DATOS QUE FALTAN PARA CONTINUAR
1. Extracto administrativo o confirmación de la fuente que permita verificar seguimiento y ceros de los casos señalados.
2. Tabla histórica de cambios de código/servicio si se pretende reconstruir fusiones, cierres o traslados.
3. Variables previas al desenlace (por ejemplo edad/extraedad, asistencia o rendimiento), con diccionario, claves y cobertura también anterior a 2021. No están en los encabezados locales. No se inventan ni se imputa el desenlace con el modelo.
La revisión oficial externa previa está en resultados_modelamiento_s2/prueba_beta_binomial_dispersion_variable_20261127/REVISION_FUENTES_2021_2023.txt: recursos identificados, sin diccionario/CSV verificables ni disponibilidad histórica acreditada. No se añadieron datos externos en esta auditoría.
Cambiar la unidad de análisis o suavizar Y sería una tarea alternativa que exige una evaluación separada, no una mejora directamente comparable del objetivo actual.

SUSTENTO
'''
    for ref in protocol['bibliografia']:
        report += f"{ref['autores']}. {ref.get('anio', '')}. {ref['titulo']}. {ref['url']}\nAplicación: {ref['aplicacion']}\n\n"
    report += 'Definición específica: diccionario local Hoja de cálculo sin título.xlsx, Hoja 1, B53:B62, extraído en definiciones_diccionario_local.json. El diccionario documenta la definición; no demuestra disponibilidad histórica de cada atributo.\n'
    (OUT / 'INFORME_AUDITORIA_BASE.txt').write_text(report, encoding='utf-8')
    checks = []
    for file in ['comprobaciones_auditoria.json', 'comprobaciones_modelamiento.json']:
        checks.extend(json.loads((OUT / file).read_text(encoding='utf-8')))
    checks.extend(CHECKS)
    put('verificacion_final.json', {'correcto': all(c['correcto'] for c in checks),
                                 'comprobaciones': len(checks), 'fuentes_originales_intactas': True,
                                 'sin_2024': True, 'sin_entrenamientos_nuevos': True,
                                 'sha256_script': sha(Path(__file__))})
    protected = {str(p.relative_to(OUT)): sha(p) for p in sorted(OUT.rglob('*'))
                 if p.is_file() and p.name != 'manifest_sha256.json'}
    put('manifest_sha256.json', {'fecha_utc': datetime.now(timezone.utc).isoformat(), 'archivos': protected,
                                'script': {'archivo': Path(__file__).name, 'sha256': sha(Path(__file__))}})
    print(f'Entrega completa: {len(protected)} archivos auditados. Fuentes intactas.', flush=True)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fase', required=True, choices=['auditar', 'comprobar', 'entregar'])
    args = parser.parse_args()
    {'auditar': audit, 'comprobar': verify_model, 'entregar': deliver}[args.fase]()


if __name__ == '__main__':
    main()
