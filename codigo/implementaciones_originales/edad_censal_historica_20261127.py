"""Lectura selectiva de archivos públicos DBF de matrícula por edades."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import struct

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'ampliacion_fuentes_20261127'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_secondary(year):
    folder = OUT / 'fuentes' / str(year)
    meta = json.loads((folder / 'acceso.json').read_text(encoding='utf-8'))
    path = ROOT / meta['archivo']
    assert sha(path) == meta['sha256']
    cache = OUT / 'intermedios' / f'secundaria_raw_{year}.joblib'
    cache.parent.mkdir(exist_ok=True)
    if cache.exists():
        saved = joblib.load(cache)
        assert saved['sha256_fuente'] == meta['sha256']
        return saved['datos']
    blocks = []
    with ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith('.dbf')]
        assert len(names) == 1
        with archive.open(names[0]) as f:
            header = f.read(32)
            n, hsize, rsize = struct.unpack_from('<IHH', header, 4)
            desc = f.read(hsize - 32)
            fields, offset = {}, 1
            for i in range(0, len(desc) - 31, 32):
                d = desc[i:i + 32]
                if d[0] == 13:
                    break
                name = d[:11].split(b'\0')[0].decode('ascii').upper()
                fields[name] = (offset, d[16], chr(d[11]))
                offset += d[16]
            columns = [c for c in fields if c in ['COD_MOD','ANEXO','NIV_MOD','NROCED','CUADRO','TIPDATO',
                        'IMPUTADO','BLOQUE','MODALIDAD','PERIODO','FTE_DATO','PARTICION'] or (c.startswith('D') and c[1:].isdigit())]
            dtype = np.dtype({'names': ['_deleted'] + columns,
                              'formats': ['S1'] + [f'S{fields[c][1]}' for c in columns],
                              'offsets': [0] + [fields[c][0] for c in columns], 'itemsize': rsize})
            for start in range(0, n, 30000):
                count = min(n - start, 30000)
                data = f.read(count * rsize)
                assert len(data) == count * rsize
                records = np.frombuffer(data, dtype=dtype, count=count)
                mask = (records['_deleted'] != b'*') & (np.char.strip(records['NIV_MOD']) == b'F0')
                if mask.any():
                    blocks.append(pd.DataFrame({c: pd.Series(np.char.decode(records[c][mask], 'cp1252'), dtype='string').str.strip() for c in columns}))
    frame = pd.concat(blocks, ignore_index=True)
    for c in frame:
        if c.startswith('D') and c[1:].isdigit():
            blank = frame[c].eq('')
            parsed = pd.to_numeric(frame[c].mask(blank), errors='coerce')
            assert not (parsed.isna() & ~blank).any(), (year, c, 'Texto no numérico')
            frame[c] = parsed.astype('float64')
    joblib.dump({'datos': frame, 'sha256_fuente': meta['sha256'], 'nivel': 'F0',
                 'columnas_leidas': columns}, cache, compress=3)
    return frame


def diagnose(year):
    frame = read_secondary(year)
    key = ['NROCED', 'CUADRO']
    groups = []
    for (form, table), g in frame.groupby(key, observed=True, sort=True):
        item = {'NROCED': form, 'CUADRO': table, 'filas': len(g),
                'codigos_tipdato': g.TIPDATO.value_counts(dropna=False).to_dict(),
                'servicios': len(g[['COD_MOD', 'ANEXO']].drop_duplicates()),
                'imputado': g.IMPUTADO.value_counts(dropna=False).to_dict() if 'IMPUTADO' in g else {},
                'blancos_D01_D10': int(g[[f'D{i:02}' for i in range(1, 11)]].isna().sum().sum())}
        for c in ['BLOQUE', 'MODALIDAD', 'PERIODO', 'FTE_DATO', 'PARTICION']:
            if c in g:
                item[c] = g[c].value_counts(dropna=False).to_dict()
        groups.append(item)
    obj = {'anio': year, 'filas_secundaria': len(frame), 'grupos': groups}
    (OUT / f'perfil_codigos_{year}.json').write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(obj, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anios', type=int, nargs='+', default=list(range(2015, 2024)))
    for y in p.parse_args().anios:
        assert 2015 <= y <= 2023
        diagnose(y)
