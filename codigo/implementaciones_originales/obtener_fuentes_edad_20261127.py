"""Descarga verificable de archivos públicos del Censo Educativo, sin 2024.

Solo accede a enlaces públicos documentados. Una respuesta HTML de seguridad
se registra como no utilizable: no modifica cabeceras para eludir controles.
"""
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError
from zipfile import ZipFile, BadZipFile
from datetime import datetime, timezone
import argparse
import hashlib
import json
import struct

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'ampliacion_fuentes_20261127'
FILES = {
    2015: ('02%20Mat2100.dbf.zip', 'https://escale.minedu.gob.pe/uee/-/document_library_display/GMv7/view/2400783'),
    2016: ('02%20Matricula.dbf.zip', 'https://escale.minedu.gob.pe/uee/-/document_library_display/GMv7/view/2979785'),
    2017: ('01%20Matricula_01.zip', 'https://escale.minedu.gob.pe/uee/-/document_library_display/GMv7/view/4028089'),
    2018: ('03%20Matricula_01.zip', 'https://escale.minedu.gob.pe/censo-escolar/-/document_library_display/oJ44/view/4594303'),
    2019: ('02%20Matricula_01.zip', 'https://escale.minedu.gob.pe/listadosrie/-/document_library_display/0SeF/view/5336482'),
    2020: ('02%20Matricula_01.zip', 'https://escale.minedu.gob.pe/es_ES/uee/-/document_library_display/GMv7/view/6226837/44704'),
    2021: ('M01_edades.zip', 'https://escale.minedu.gob.pe/uee/-/document_library_display/GMv7/view/7019130'),
    2022: ('01_Matricula01.zip', 'https://escale.minedu.gob.pe/uee/-/document_library_display/GMv7/view/7802615'),
    2023: ('01_Matricula01.zip', 'https://escale.minedu.gob.pe/uee/-/document_library_display/GMv7/view/8520583'),
}


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(year):
    OUT.mkdir(exist_ok=True)
    protocol = OUT / 'protocolo_adquisicion.json'
    if not protocol.exists():
        save(protocol, {'fecha_utc': datetime.now(timezone.utc).isoformat(),
            'objetivo': 'Obtener predictores de edad/extraedad históricos y contrastar fuentes del seguimiento sin modificar etiquetas sin evidencia.',
            'periodo_permitido': [2015, 2023], 'sin_2024': True,
            'reglas': ['Archivos oficiales con diccionario y SHA256.', 'Sin eludir verificaciones de seguridad.',
                       'No utilizar situación final contemporánea como predictor.',
                       'Cruce por servicio-anexo-nivel-grado-año cuando el esquema lo permita.',
                       'Distinguir cortes censales de matrícula SIAGIE; diferencias no se corrigen automáticamente.',
                       'El análisis es retrospectivo; no acredita disponibilidad prospectiva de una versión actualizada.',
                       'Protocolo de modelado se fijará antes de entrenar, tras comprobar esquema y cobertura histórica.']})
    filename, listing = FILES[year]
    url = f'https://escale.minedu.gob.pe/documents/inicio/Bases%20de%20datos/A.%20Censo%20Educativo/{year}/{filename}'
    folder = OUT / 'fuentes' / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'matricula_01.zip'
    record = {'anio': year, 'url': url, 'listado_oficial': listing, 'fecha_utc': datetime.now(timezone.utc).isoformat()}
    if not path.exists():
        temporary = path.with_suffix('.part')
        try:
            with urlopen(Request(url, headers={'User-Agent': 'Tesis-datos-educativos/1.0'}), timeout=30) as r:
                record.update({'http': r.status, 'tipo_respuesta': r.headers.get('Content-Type'), 'url_final': r.url})
                first = r.read(1024)
                if not first.startswith(b'PK'):
                    record.update({'estado': 'respuesta_no_zip', 'nota': 'No se intenta eludir páginas de seguridad o verificar CAPTCHA.'})
                    save(folder / 'acceso.json', record)
                    print(json.dumps(record, ensure_ascii=True), flush=True)
                    return
                total = len(first)
                with temporary.open('wb') as target:
                    target.write(first)
                    while data := r.read(1024 * 1024):
                        total += len(data)
                        if total > 100 * 1024 * 1024:
                            raise ValueError('Tamaño inesperado: límite de esta adquisición 100 MiB')
                        target.write(data)
            with ZipFile(temporary) as z:
                bad = z.testzip()
                if bad:
                    raise BadZipFile('CRC incorrecto: ' + bad)
            temporary.replace(path)
        except (HTTPError, URLError, ValueError, BadZipFile, TimeoutError) as e:
            record.update({'estado': 'no_descargado', 'detalle': str(e)})
            save(folder / 'acceso.json', record)
            print(json.dumps(record, ensure_ascii=True), flush=True)
            return
    members = []
    with ZipFile(path) as z:
        for name in z.namelist():
            row = {'nombre': name, 'bytes': z.getinfo(name).file_size}
            if name.lower().endswith('.dbf'):
                with z.open(name) as f:
                    header = f.read(32)
                    count, header_size, record_size = struct.unpack_from('<IHH', header, 4)
                    descriptors = f.read(header_size - 32)
                    fields = []
                    for i in range(0, len(descriptors) - 31, 32):
                        d = descriptors[i:i + 32]
                        if d[0] == 13:
                            break
                        fields.append({'campo': d[:11].split(b'\0')[0].decode('ascii'),
                                       'tipo': chr(d[11]), 'ancho': d[16], 'decimales': d[17]})
                    row.update({'filas': count, 'bytes_por_fila': record_size, 'campos': fields})
            members.append(row)
    record.update({'estado': 'descargado_y_validado_zip', 'archivo': str(path.relative_to(ROOT)),
                   'bytes': path.stat().st_size, 'sha256': digest(path), 'miembros': members})
    save(folder / 'acceso.json', record)
    print(json.dumps({k: v for k, v in record.items() if k != 'miembros'}, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anio', type=int, choices=list(FILES), required=True)
    fetch(p.parse_args().anio)
