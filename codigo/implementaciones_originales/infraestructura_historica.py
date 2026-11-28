"""Fuentes anuales de infraestructura del Censo Educativo de MINEDU (2015-2023).

Las reglas de armonización se basan en los diccionarios conservados junto a las
bases. No se reutiliza la fotografía de infraestructura de 2024 en años previos.
"""
from __future__ import annotations

from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile
import hashlib
import json
import shutil
import struct
import numpy as np
import pandas as pd

ANIOS = tuple(range(2015, 2024))
COLUMNAS_INFRAESTRUCTURA = [
    'san_fis_fiscal', 'acceso_internet', 'tiene_3_servbasicos', 'sshh_estado',
    'carpeta', 'pizarra', 'tipodeabastecimientodeagua',
    'tipodeabastecimientodeenergíaelé', 'tipodeconexiónadesagüe', 'conectividad',
]
NO_RECOGIDO = 'NO_RECOGIDO'
_CONTROL_NUMERICOS = []
_CONTROL_CLAVES = []
_ANIO_ACTUAL = None


def sha256_archivo(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verificar_fuentes(carpeta, descargar=True):
    """Descarga solo fuentes oficiales ausentes y verifica su huella archivada."""
    carpeta = Path(carpeta)
    catalogo = carpeta / 'fuentes_infraestructura' / 'catalogo_descargas.json'
    records = json.loads(catalogo.read_text(encoding='utf-8'))['archivos']
    for entry in records:
        path = carpeta / entry['archivo']
        if not path.is_file():
            if not descargar:
                raise FileNotFoundError(f'Falta la fuente oficial {path}.')
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + '.part')
            with urlopen(Request(entry['url'], headers={'User-Agent': 'Mozilla/5.0'}), timeout=60) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            if sha256_archivo(temporary) != entry['sha256']:
                raise ValueError(f'La versión descargada de {path.name} difiere de la fuente archivada. Revisar la versión antes de usarla.')
            temporary.replace(path)
        if sha256_archivo(path) != entry['sha256']:
            raise ValueError(f'La fuente {path} cambió. No se continúa con una versión sin verificar.')
    return records


def _ruta_tabla(carpeta, anio, nombre):
    """Elige por el nombre real del DBF, independientemente del nombre del ZIP."""
    matches = []
    for path in sorted((Path(carpeta) / 'fuentes_infraestructura' / str(anio)).glob('*.zip')):
        with ZipFile(path) as archive:
            matches.extend((path, name) for name in archive.namelist() if Path(name).name.lower() == nombre.lower())
    if len(matches) != 1:
        raise ValueError(f'Se esperaba una tabla {nombre} para {anio}; encontradas: {matches}')
    return matches[0]


def leer_tabla(carpeta, anio, nombre, columnas=None, filtros=None):
    """Lee únicamente los campos pedidos de DBF de ancho fijo (C y N).

    La lectura vectorizada conserva los ceros de CODLOCAL. No extrae archivos
    ZIP al sistema ni interpreta campos omitidos como teléfonos o direcciones.
    """
    path, member = _ruta_tabla(carpeta, anio, nombre)
    chunks = []
    with ZipFile(path) as archive, archive.open(member) as stream:
        header = stream.read(32)
        n, header_length, record_length = struct.unpack_from('<IHH', header, 4)
        descriptors = stream.read(header_length - 32)
        fields, offset = {}, 1
        for i in range(0, len(descriptors) - 31, 32):
            raw = descriptors[i:i + 32]
            if raw[0] == 13:
                break
            name = raw[:11].split(b'\0')[0].decode('ascii').upper()
            fields[name] = (offset, raw[16], chr(raw[11]))
            offset += raw[16]
        requested = list(fields) if columnas is None else list(dict.fromkeys(['CODLOCAL'] + [c.upper() for c in columnas]))
        filters = {c.upper(): vals for c, vals in (filtros or {}).items()}
        selected = list(dict.fromkeys(requested + list(filters)))
        missing = set(selected) - fields.keys()
        if missing:
            raise KeyError(f'{anio}/{nombre}: faltan los campos {sorted(missing)}.')
        dtype = np.dtype({'names': ['_deleted'] + selected, 'formats': ['S1'] + [f'S{fields[c][1]}' for c in selected], 'offsets': [0] + [fields[c][0] for c in selected], 'itemsize': record_length})
        for start in range(0, n, 20000):
            count = min(20000, n - start)
            data = stream.read(count * record_length)
            if len(data) != count * record_length:
                raise ValueError(f'Tabla DBF truncada: {path.name}/{member}.')
            records = np.frombuffer(data, dtype=dtype, count=count)
            valid = records['_deleted'] != b'*'
            for c, vals in filters.items():
                valid &= np.isin(np.char.strip(records[c]), [v.encode('cp1252') for v in vals])
            if not valid.any():
                continue
            result = {}
            for c in requested:
                if fields[c][2] not in ['C', 'N', 'F', 'D', 'L']:
                    raise ValueError(f'Tipo DBF no soportado para {c}: {fields[c][2]}')
                result[c] = pd.Series(np.char.decode(records[c][valid], 'cp1252'), dtype='string').str.strip().replace('', pd.NA)
            chunks.append(pd.DataFrame(result))
    frame = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame({c: pd.Series(dtype='string') for c in requested})
    frame['CODLOCAL'] = frame['CODLOCAL'].str.zfill(6)
    valid_key = (frame['CODLOCAL'].str.fullmatch(r'\d{6}', na=False) & frame['CODLOCAL'].ne('000000')).fillna(False)
    if not valid_key.all():
        _CONTROL_CLAVES.append({'año': anio, 'tabla': nombre, 'registros_excluidos': int((~valid_key).sum()), 'codigos': frame.loc[~valid_key, 'CODLOCAL'].fillna('<VACIO>').value_counts().to_dict()})
    return frame.loc[valid_key].reset_index(drop=True)


def _si_no(series):
    return series.astype('string').str.upper().map({'1': 'SI', '01': 'SI', 'SI': 'SI', 'SÍ': 'SI', 'S': 'SI', '2': 'NO', '02': 'NO', 'NO': 'NO', 'N': 'NO'}).astype('string')


def _numero(series):
    result = pd.to_numeric(series, errors='coerce')
    invalid = result.lt(0).fillna(False) | (series.notna() & result.isna())
    if invalid.any():
        _CONTROL_NUMERICOS.append({'año': _ANIO_ACTUAL, 'campo': str(series.name), 'registros_invalidos': int(invalid.sum()), 'valores': {str(k): int(v) for k, v in series.loc[invalid].value_counts().items()}, 'tratamiento': 'Faltante; no se convierte en cero.'})
    return result.mask(invalid)


def _consenso(frame, value):
    """Una categoría por local: los conflictos se conservan como desconocidos."""
    work = pd.DataFrame({'CODLOCAL': frame['CODLOCAL'], 'valor': value})
    groups = work.groupby('CODLOCAL', sort=True)['valor']
    unique = groups.nunique(dropna=True)
    result = groups.first().astype('string')
    result.loc[unique > 1] = pd.NA
    return result


def _deficit(frame, columns):
    values = frame[columns].apply(_numero)
    total = values.sum(axis=1, min_count=1)
    result = pd.Series(pd.NA, index=frame.index, dtype='string')
    result.loc[total.gt(0)] = 'CON_DEFICIT'
    result.loc[values.notna().all(axis=1) & total.eq(0)] = 'SIN_DEFICIT'
    grouped = pd.DataFrame({'CODLOCAL': frame['CODLOCAL'], 'dato': result})
    positive = grouped['dato'].eq('CON_DEFICIT').groupby(grouped['CODLOCAL']).any()
    observed = grouped['dato'].notna().groupby(grouped['CODLOCAL']).all()
    out = pd.Series(pd.NA, index=positive.index, dtype='string')
    out.loc[observed] = 'SIN_DEFICIT'
    out.loc[positive] = 'CON_DEFICIT'
    return out


AGUA = {1: 'RED_PUBLICA', 2: 'PILON_PUBLICO', 3: 'CISTERNA', 4: 'POZO', 5: 'RIO_ACEQUIA_MANANTIAL', 6: 'OTRO'}
ENERGIA_ANTIGUA = {1: 'RED_PUBLICA', 2: 'GENERADOR_MUNICIPAL', 3: 'GENERADOR_LOCAL', 4: 'GENERADOR_COMUNIDAD', 5: 'NO_TIENE'}
ENERGIA = {1: 'RED_PUBLICA', 2: 'GENERADOR_MUNICIPAL', 3: 'GENERADOR_COMUNIDAD', 4: 'GENERADOR_LOCAL', 5: 'PANEL_SOLAR', 6: 'EOLICA', 7: 'OTRO', 8: 'NO_TIENE'}
DESAGUE_ANTIGUO = {1: 'RED_PUBLICA', 2: 'TANQUE_SEPTICO', 3: 'POZO_CIEGO', 4: 'RIO_ACEQUIA_CANAL', 5: 'NO_TIENE'}
DESAGUE = {1: 'RED_PUBLICA', 2: 'RIO_ACEQUIA_CANAL', 3: 'TANQUE_SEPTICO', 4: 'POZO_PERCOLADOR', 5: 'ZANJA_FILTRANTE', 6: 'BIODIGESTOR', 7: 'POZO_SIN_TRATAMIENTO', 8: 'OTRO', 9: 'NO_TIENE'}
INTERNET_TIPO = {1: 'RED_CABLEADA', 2: 'RED_CABLEADA', 3: 'RED_CABLEADA', 4: 'RED_CABLEADA', 5: 'SATELITAL', 6: 'WIFI', 7: 'PORTATIL_USB', 8: 'RADIOENLACE', 9: 'OTRO'}
INTERNET_TIPO_ANTIGUO = {1: 'RED_CABLEADA', 2: 'PORTATIL_USB', 3: 'SATELITAL', 4: 'OTRO'}


def _categoria(series, mapping):
    return pd.to_numeric(series, errors='coerce').map(mapping).astype('string')


def _estado_conteos(frame, malos, totales):
    bad_counts = frame[malos].apply(_numero)
    totals = frame[totales].apply(_numero)
    bad_counts.columns = range(len(malos))
    totals.columns = range(len(totales))
    bad = bad_counts.sum(axis=1, min_count=1)
    total = totals.sum(axis=1, min_count=1)
    unknown = (totals.isna() | (totals.gt(0) & bad_counts.isna())).any(axis=1)
    grouped = pd.DataFrame({'CODLOCAL': frame['CODLOCAL'], 'malos': bad, 'total': total, 'incompleto': unknown}).groupby('CODLOCAL', sort=True)
    bad_sum = grouped['malos'].sum(min_count=1)
    total_sum = grouped['total'].sum(min_count=1)
    out = pd.Series(pd.NA, index=bad_sum.index, dtype='string')
    complete = ~grouped['incompleto'].any()
    out.loc[complete & bad_sum.eq(0) & total_sum.gt(0)] = 'SIN_APARATOS_MAL_ESTADO'
    out.loc[complete & total_sum.eq(0)] = 'SIN_INODOROS_O_LETRINAS'
    out.loc[bad_sum.gt(0)] = 'CON_APARATOS_MAL_ESTADO'
    return out


def _estado_matriz(frame, cantidades, orden_malo, orden_total=None):
    values = frame[cantidades].apply(_numero).sum(axis=1, min_count=1)
    work = frame[['CODLOCAL', 'ORDEN']].copy()
    work['valor'] = values
    work['ORDEN'] = pd.to_numeric(work['ORDEN'], errors='coerce')
    table = work.pivot_table(index='CODLOCAL', columns='ORDEN', values='valor', aggfunc=lambda s: s.sum(min_count=1), dropna=False)
    bad = table.get(orden_malo, pd.Series(pd.NA, index=table.index, dtype='Float64'))
    out = pd.Series(pd.NA, index=table.index, dtype='string')
    out.loc[bad.eq(0).fillna(False)] = 'SIN_APARATOS_MAL_ESTADO'
    if orden_total is not None and orden_total in table:
        total = table[orden_total]
        other_columns = [c for c in table if c not in [orden_total, orden_malo]]
        other = table[other_columns].sum(axis=1, min_count=1)
        # Un estado omitido no se convierte en cero; solo se deduce ausencia
        # de aparatos malos cuando el total explícito reconcilia con otros estados.
        out.loc[total.gt(0) & bad.isna() & other.eq(total)] = 'SIN_APARATOS_MAL_ESTADO'
        out.loc[total.eq(0)] = 'SIN_INODOROS_O_LETRINAS'
    out.loc[bad.gt(0).fillna(False)] = 'CON_APARATOS_MAL_ESTADO'
    return out


def _predominante(frame, pregunta, mapping):
    selected = frame.loc[frame['CUADRO'].str.upper().eq(pregunta)].copy()
    marked = selected['TIPO'].str.upper().eq('X').fillna(False)
    counts = marked.groupby(selected['CODLOCAL']).sum()
    # No se escoge arbitrariamente la primera fila de una matriz.
    selected = selected.loc[marked].copy()
    values = _categoria(selected['NUMERO'], mapping)
    out = _consenso(selected, values)
    out.loc[counts.reindex(out.index).gt(1)] = pd.NA
    return out


def _todos_terrenos(frame, column):
    values = _si_no(frame[column])
    work = pd.DataFrame({'CODLOCAL': frame['CODLOCAL'], 'dato': values})
    no = work['dato'].eq('NO').groupby(work['CODLOCAL']).any()
    complete = work['dato'].notna().groupby(work['CODLOCAL']).all()
    out = pd.Series(pd.NA, index=no.index, dtype='string')
    out.loc[complete] = 'SI'
    out.loc[no] = 'NO'
    return out


def _pizarras_aulas(frame, tiene, cantidad, reparacion, sustitucion):
    yes_no = _si_no(frame[tiene]) if tiene else None
    number = _numero(frame[cantidad])
    bad = frame[[c for c in [reparacion, sustitucion] if c is not None]].apply(_numero).sum(axis=1, min_count=1)
    row = pd.Series(pd.NA, index=frame.index, dtype='string')
    row.loc[number.gt(0) & bad.eq(0)] = 'SIN_DEFICIT'
    row.loc[number.eq(0) | bad.gt(0)] = 'CON_DEFICIT'
    if yes_no is not None:
        row.loc[yes_no.eq('NO')] = 'CON_DEFICIT'
    work = pd.DataFrame({'CODLOCAL': frame['CODLOCAL'], 'dato': row})
    bad_group = work['dato'].eq('CON_DEFICIT').groupby(work['CODLOCAL']).any()
    complete = work['dato'].notna().groupby(work['CODLOCAL']).all()
    out = pd.Series(pd.NA, index=bad_group.index, dtype='string')
    out.loc[complete] = 'SIN_DEFICIT'
    out.loc[bad_group] = 'CON_DEFICIT'
    return out


def _panel_anual(carpeta, anio):
    main_names = {2015: 'Plocal_c11.dbf', 2016: 'Plocal2016.dbf', 2017: 'Plocal_2017.dbf', 2018: 'pLocal_2018.dbf', 2019: 'Local_Lineal.dbf', 2020: 'Local_lineal.dbf', 2021: 'Local_lineal.dbf', 2022: 'local_lineal_01.dbf', 2023: 'Loc_Lineal_1.dbf'}
    basic_fields = {2015: ('P215', 'P214', 'P217'), 2016: ('P223', 'P222', 'P225'), 2017: ('P416', 'P414', 'P419'), 2018: ('P511', 'P507', 'P517'), 2019: ('P711', 'P708', 'P716'), 2020: ('P712', 'P708', 'P716')}
    deficit_fields = {2015: ['P212_INI', 'P212_1Y2P', 'P212_3A6P', 'P212_SCCS'], 2016: [f'P220_{i}' for i in range(1, 5)], 2017: [f'P411_{i}' for i in range(1, 5)]}
    board_fields = {2015: 'P213', 2016: 'P221', 2017: 'P412', 2018: 'P504'}
    internet_fields = {2017: 'P409', 2018: 'P521', 2019: 'P702', 2020: 'P702'}
    type_fields = {2018: 'P522', 2019: 'P703', 2020: 'P703'}
    columns = list(basic_fields.get(anio, ())) + deficit_fields.get(anio, [])
    columns += [d[anio] for d in [board_fields, internet_fields, type_fields] if anio in d]
    if anio == 2015:
        columns += [f'P218_{state}{i}' for state in [0, 3] for i in range(1, 6)]
    main = leer_tabla(carpeta, anio, main_names[anio], columns)
    locals_index = pd.Index(sorted(main['CODLOCAL'].unique()), name='CODLOCAL')
    panel = pd.DataFrame(index=locals_index)
    for c in COLUMNAS_INFRAESTRUCTURA:
        panel[c] = pd.Series(pd.NA, index=locals_index, dtype='string')
    panel['san_fis_fiscal'] = NO_RECOGIDO if anio <= 2020 else pd.NA
    if anio <= 2016:
        # Computadoras conectadas no equivale a una pregunta directa de acceso.
        panel['acceso_internet'] = NO_RECOGIDO
    if anio <= 2017:
        panel['conectividad'] = NO_RECOGIDO
    if anio == 2020:
        panel[['sshh_estado', 'carpeta', 'pizarra']] = NO_RECOGIDO
    if anio in basic_fields:
        water, energy, drainage = basic_fields[anio]
        energy_map = ENERGIA_ANTIGUA if anio <= 2016 else ({1: 'RED_PUBLICA', 2: 'GENERADOR_MUNICIPAL', 3: 'GENERADOR_LOCAL', 4: 'GENERADOR_COMUNIDAD', 5: 'PANEL_SOLAR', 6: 'NO_TIENE'} if anio == 2017 else ENERGIA)
        if anio in [2019, 2020]:
            energy_map = dict(ENERGIA, **{})
            energy_map[7] = 'NO_TIENE'
        drainage_map = DESAGUE_ANTIGUO.copy()
        if anio in [2019, 2020]:
            drainage_map[5] = 'BANO_PORTATIL'
        for column, field, mapping in [('tipodeabastecimientodeagua', water, AGUA), ('tipodeabastecimientodeenergíaelé', energy, energy_map), ('tipodeconexiónadesagüe', drainage, drainage_map)]:
            panel[column] = _consenso(main, _categoria(main[field], mapping))
    if anio in internet_fields:
        panel['acceso_internet'] = _consenso(main, _si_no(main[internet_fields[anio]]))
    if anio in type_fields:
        panel['conectividad'] = _consenso(main, _categoria(main[type_fields[anio]], INTERNET_TIPO_ANTIGUO))
    if anio in deficit_fields:
        panel['carpeta'] = _deficit(main, deficit_fields[anio])
    if anio in board_fields:
        panel['pizarra'] = _deficit(main, [board_fields[anio]])
    if anio == 2015:
        panel['sshh_estado'] = _estado_conteos(main, [f'P218_3{i}' for i in range(1, 6)], [f'P218_0{i}' for i in range(1, 6)])
    elif anio == 2016:
        d = leer_tabla(carpeta, anio, 'Plocal_s200.dbf', ['ORDEN'] + [f'D0{i}' for i in range(1, 6)], {'PREGUNTA': ['P226']})
        panel['sshh_estado'] = _estado_matriz(d, [f'D0{i}' for i in range(1, 6)], 4, 1)
    elif anio == 2017:
        d = leer_tabla(carpeta, anio, 'Plocal_s400.dbf', ['ORDEN'] + [f'DATO0{i}' for i in range(1, 6)], {'PREGUNTA': ['P420']})
        panel['sshh_estado'] = _estado_matriz(d, [f'DATO0{i}' for i in range(1, 6)], 3, 0)
    elif anio == 2018:
        quantities = ['TOTAL'] + [f'P500_{i}' for i in range(1, 9)]
        furniture = leer_tabla(carpeta, anio, 'Plocal_sec500.dbf', quantities, {'PREGUNTA': ['P503']})
        panel['carpeta'] = _deficit(furniture, quantities)
        sanitary = leer_tabla(carpeta, anio, 'Plocal_sec500.dbf', ['ORDEN', 'TOTAL'] + [f'P500_{i}' for i in range(1, 8)], {'PREGUNTA': ['P519']})
        panel['sshh_estado'] = _estado_matriz(sanitary, ['TOTAL'] + [f'P500_{i}' for i in range(1, 8)], 4, 1)
    elif anio == 2019:
        furniture = leer_tabla(carpeta, anio, 'Local_sec300.dbf', ['P300_105MM', 'P300_105MU', 'P300_105SI', 'P300_101PI', 'P300_102PI', 'P300_103PI', 'P300_104PI'])
        panel['carpeta'] = _deficit(furniture, ['P300_105MM', 'P300_105MU', 'P300_105SI'])
        panel['pizarra'] = _pizarras_aulas(furniture, 'P300_101PI', 'P300_102PI', 'P300_103PI', 'P300_104PI')
        sanitary = leer_tabla(carpeta, anio, 'Local_Sec700.dbf', ['ORDEN'] + [f'P700_{i}' for i in range(2, 9)], {'CUADRO': ['C719']})
        panel['sshh_estado'] = _estado_matriz(sanitary, [f'P700_{i}' for i in range(2, 9)], 3)
    if anio >= 2021:
        modern = 'Local_Sec200.dbf' if anio == 2021 else ('local_lineal_02.dbf' if anio == 2022 else 'Loc_Lineal_2.dbf')
        internet_field = 'P225' if anio == 2021 else 'P222'
        columns = ['P202', 'P207', 'P209', internet_field] if anio == 2021 else [internet_field]
        services = leer_tabla(carpeta, anio, modern, columns)
        panel['acceso_internet'] = _consenso(services, _si_no(services[internet_field]))
        if anio == 2021:
            for c, field, mapping in [('tipodeabastecimientodeagua', 'P202', AGUA), ('tipodeabastecimientodeenergíaelé', 'P209', ENERGIA), ('tipodeconexiónadesagüe', 'P207', DESAGUE)]:
                panel[c] = _consenso(services, _categoria(services[field], mapping))
        else:
            basics = leer_tabla(carpeta, anio, 'Local_Servicios_Basicos.dbf' if anio == 2022 else 'Loc_P200_ServBa.dbf', ['CUADRO', 'NUMERO', 'TIPO'])
            water_map = dict(AGUA, **{})
            if anio == 2022:
                water_map[7] = 'NO_TIENE'
                drain_map = DESAGUE
            else:
                water_map = {1: 'RED_PUBLICA', 2: 'PILON_PUBLICO', 3: 'CISTERNA', 4: 'POZO', 5: 'AGUA_LLUVIA', 6: 'RIO_ACEQUIA_MANANTIAL', 7: 'OTRO', 8: 'NO_TIENE'}
                drain_map = {1: 'RED_PUBLICA', 2: 'RIO_ACEQUIA_CANAL', 3: 'TANQUE_SEPTICO', 4: 'BIODIGESTOR', 5: 'POZO_SIN_TRATAMIENTO', 6: 'COMPOSTERA', 7: 'OTRO', 8: 'NO_TIENE'}
            for c, question, mapping in [('tipodeabastecimientodeagua', 'C202', water_map), ('tipodeabastecimientodeenergíaelé', 'C207', ENERGIA), ('tipodeconexiónadesagüe', 'C206', drain_map)]:
                panel[c] = _predominante(basics, question, mapping)
        legal_name = 'Loc_P108_Safile.dbf' if anio == 2023 else 'Local_Topog.dbf'
        legal_field = 'P108_2' if anio == 2023 else 'P107_10'
        tenure_field = 'P108_1' if anio == 2023 else 'P107_9'
        legal = leer_tabla(carpeta, anio, legal_name, [legal_field, tenure_field])
        legal = legal.loc[legal[tenure_field].notna()].copy()
        panel['san_fis_fiscal'] = _todos_terrenos(legal, legal_field)
        internet_table = 'Local_internet.dbf' if anio <= 2022 else 'Loc_P222_Inter.dbf'
        internet_type = 'P225_3_3' if anio == 2021 else 'P222_3_3'
        lines = leer_tabla(carpeta, anio, internet_table, [internet_type])
        types = _categoria(lines[internet_type], INTERNET_TIPO)
        panel['conectividad'] = pd.DataFrame({'CODLOCAL': lines['CODLOCAL'], 'tipo': types}).dropna().groupby('CODLOCAL')['tipo'].agg(lambda s: '|'.join(sorted(set(s)))).astype('string')
        seat_fields = ['P501_18_5', 'P501_20_5', 'P501_22_5'] if anio == 2021 else ['P501_18_5', 'P501_19_5', 'P501_22_5']
        furniture = leer_tabla(carpeta, anio, 'Local_sec500.dbf' if anio <= 2022 else 'Loc_P501_Aulas.dbf', seat_fields + ['P501_23_1', 'P501_23_3', 'P501_23_4'])
        panel['carpeta'] = _deficit(furniture, seat_fields)
        # El mantenimiento (23_3) no se confunde con sustitución/mal estado.
        panel['pizarra'] = _pizarras_aulas(furniture, None, 'P501_23_1', None, 'P501_23_4')
        sanitary_fields = ['P701_8_1', 'P701_9_1', 'P701_8_5', 'P701_9_5'] if anio == 2021 else ['P701_11_1', 'P701_12_2', 'P701_11_5', 'P701_12_6']
        sanitary = leer_tabla(carpeta, anio, 'Local_Sec700.dbf' if anio <= 2022 else 'Loc_P701_SsHh.dbf', sanitary_fields)
        panel['sshh_estado'] = _estado_conteos(sanitary, sanitary_fields[2:], sanitary_fields[:2])
    no_internet = panel['acceso_internet'].eq('NO').fillna(False)
    panel.loc[no_internet, 'conectividad'] = 'NO_TIENE'
    service_columns = ['tipodeabastecimientodeagua', 'tipodeabastecimientodeenergíaelé', 'tipodeconexiónadesagüe']
    complete = panel[service_columns].notna().all(axis=1)
    connected = panel[service_columns].eq('RED_PUBLICA').all(axis=1)
    panel.loc[complete & connected, 'tiene_3_servbasicos'] = 'SI'
    panel.loc[complete & ~connected, 'tiene_3_servbasicos'] = 'NO'
    panel = panel.reset_index().rename(columns={'CODLOCAL': 'codlocal'})
    panel.insert(1, 'año', anio)
    panel['infra_anio_fuente'] = anio
    assert not panel.duplicated(['codlocal', 'año']).any()
    return panel


def preparar_infraestructura_historica(carpeta, descargar=True, reconstruir=False):
    """Devuelve un panel local-año y su auditoría. No modifica datos de alumnos."""
    global _ANIO_ACTUAL
    _CONTROL_NUMERICOS.clear()
    _CONTROL_CLAVES.clear()
    carpeta = Path(carpeta).resolve()
    sources = verificar_fuentes(carpeta, descargar=descargar)
    directory = carpeta / 'fuentes_infraestructura'
    dest = directory / 'infraestructura_2015_2023.csv'
    audit_path = directory / 'auditoria_infraestructura.json'
    fingerprint = hashlib.sha256((sha256_archivo(__file__) + json.dumps([(s['archivo'], s['sha256']) for s in sources], ensure_ascii=False)).encode('utf-8')).hexdigest()
    if dest.is_file() and audit_path.is_file() and not reconstruir:
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        if audit.get('firma_proceso') == fingerprint and audit.get('sha256_panel') == sha256_archivo(dest):
            return dest, audit
    panels = []
    for year in ANIOS:
        _ANIO_ACTUAL = year
        panel = _panel_anual(carpeta, year)
        panels.append(panel)
        print(f'Infraestructura {year}: {len(panel):,} locales únicos.', flush=True)
    combined = pd.concat(panels, ignore_index=True).sort_values(['año', 'codlocal']).reset_index(drop=True)
    assert set(combined['año']) == set(ANIOS)
    assert combined['año'].eq(combined['infra_anio_fuente']).all()
    assert not combined.duplicated(['codlocal', 'año']).any()
    temporary = dest.with_suffix('.csv.tmp')
    combined.to_csv(temporary, sep=';', encoding='utf-8-sig', index=False)
    temporary.replace(dest)
    rows = []
    for year, group in combined.groupby('año'):
        for variable in COLUMNAS_INFRAESTRUCTURA:
            rows.append({'año': int(year), 'variable': variable, 'locales': len(group), 'observados': int((group[variable].notna() & group[variable].ne(NO_RECOGIDO)).sum()), 'no_recogidos': int(group[variable].eq(NO_RECOGIDO).sum()), 'faltantes_respuesta': int(group[variable].isna().sum())})
    pd.DataFrame(rows).to_csv(directory / 'disponibilidad_variables_por_anio.csv', sep=';', encoding='utf-8-sig', index=False)
    audit = {'anios': list(ANIOS), 'locales_anio': len(combined), 'duplicados_local_anio': 0, 'filas_por_anio': {str(y): len(g) for y, g in combined.groupby('año')}, 'columnas_categoricas': COLUMNAS_INFRAESTRUCTURA, 'archivos_oficiales': len(sources), 'firma_proceso': fingerprint, 'sha256_panel': sha256_archivo(dest), 'union': ['codlocal', 'año'], 'relleno_con_2024': False, 'precauciones': ['Coincidencia del año de medición; revisar por separado fecha de levantamiento y publicación para cada momento de pronóstico.', 'San_fis_fiscal se utiliza solo donde hay pregunta directa de SFL (2021-2023). Inscripción registral de años previos no se equipara automáticamente con SFL.', 'Internet 2015-2016: la matriz de computadoras conectadas no se equipara a una pregunta directa de disponibilidad del servicio.', 'NO_RECOGIDO identifica ausencia de pregunta comparable; no se imputa como falta de respuesta.', 'SSHH: indicador derivado de inodoros/wáter o letrinas con reparación/sustitución o mal estado reportados; no es una inspección física del edificio.', 'Carpeta: déficit reportado de sillas, mesas o carpetas. Pizarra: ausencia, reparación o sustitución reportada según el instrumento anual.', 'Las series nacionales y los atributos administrativos del archivo de alumnos mantienen su propia revisión de disponibilidad temporal.']}
    audit['conteos_invalidos'] = list(_CONTROL_NUMERICOS)
    audit['claves_invalidas_excluidas'] = list(_CONTROL_CLAVES)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    return dest, audit
