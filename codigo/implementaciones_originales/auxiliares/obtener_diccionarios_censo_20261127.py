from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ampliacion_fuentes_20261127'
ITEMS = {
  2019: '00 Diccionario de datos_Censo educativo 2019_V6_20191231.pdf',
  2022: '00_Diccionario de Datos CE 2022.pdf',
  2023: '00_Diccionario de Datos CE 2023.pdf',
}


def fetch(item):
    year, filename = item
    path = OUT / 'fuentes' / str(year) / 'diccionario_matricula.pdf'
    url = f'https://escale.minedu.gob.pe/documents/inicio/Bases%20de%20datos/A.%20Censo%20Educativo/{year}/' + quote(filename)
    result = {'anio': year, 'url': url}
    try:
        if not path.exists():
            with urlopen(Request(url, headers={'User-Agent':'Tesis-datos-educativos/1.0'}), timeout=30) as r:
                data = r.read(35 * 1024 * 1024)
            assert data.startswith(b'%PDF-'), 'La respuesta no es PDF; no se eluden controles.'
            path.write_bytes(data)
        with path.open('rb') as f:
            result['sha256'] = hashlib.file_digest(f, 'sha256').hexdigest()
        result.update({'estado':'pdf_descargado', 'archivo':str(path.relative_to(ROOT)), 'bytes':path.stat().st_size})
    except Exception as e:
        result.update({'estado':'no_descargado','detalle':str(e)})
    (path.parent/'acceso_diccionario.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


with ThreadPoolExecutor(max_workers=3) as pool:
    for record in pool.map(fetch, ITEMS.items()):
        print(json.dumps(record, ensure_ascii=True), flush=True)

# Normalizar enlaces públicos del catálogo; las sesiones anónimas no son parte de la procedencia.
for path in OUT.glob('catalogo_publico_*.json'):
    record = json.loads(path.read_text(encoding='utf-8'))
    for link in record.get('enlaces', []):
        link['href'] = re.sub(r';jsessionid=[^?]*', '', link['href']).split('?')[0]
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
p = OUT/'fuentes/2021/acceso.json'
record = json.loads(p.read_text(encoding='utf-8'))
record['listado_oficial'] = 'https://escale.minedu.gob.pe/uee/-/document_library_display/GMv7/view/7019130'
p.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
