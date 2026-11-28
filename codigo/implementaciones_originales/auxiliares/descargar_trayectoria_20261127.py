from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import unquote
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ampliacion_fuentes_20261127'
record = json.loads((OUT/'acceso_trayectoria.json').read_text(encoding='utf-8'))
urls = [u for u in record['recursos'] if '/sites/default/files/' in u and
        (u.endswith('/Diccionario_6.xlsx') or u.endswith('/Metadatos_77.docx') or
         (u.endswith('.csv') and any(str(y) + '.csv' in u for y in [2021,2022,2023])))]


def get(url):
    folder = OUT/'trayectoria_siagie'
    folder.mkdir(exist_ok=True)
    name = unquote(url.rsplit('/',1)[1])
    assert '2024.csv' not in name
    path = folder/name
    item = {'url':url,'archivo':str(path.relative_to(ROOT))}
    try:
        if not path.exists():
            temp = path.with_suffix(path.suffix+'.part')
            with urlopen(Request(url, headers={'User-Agent':'Tesis-datos-educativos/1.0'}),timeout=40) as r, temp.open('wb') as f:
                item['http'] = r.status
                first = r.read(2048)
                if name.endswith(('.docx','.xlsx')):
                    assert first.startswith(b'PK'), 'Respuesta no es Office Open XML'
                else:
                    assert b'<html' not in first.lower(), 'Respuesta HTML en vez de CSV'
                f.write(first)
                total = len(first)
                while data := r.read(1024*1024):
                    total += len(data)
                    assert total <= 140*1024*1024, 'Tamaño inesperado en esta descarga'
                    f.write(data)
            temp.replace(path)
        with path.open('rb') as f:
            item['sha256'] = hashlib.file_digest(f,'sha256').hexdigest()
        item.update({'estado':'descargado','bytes':path.stat().st_size})
        if name.endswith('.csv'):
            with path.open('rb') as f:
                item['encabezado'] = f.readline().decode('utf-8-sig', errors='replace').strip()
    except Exception as e:
        item.update({'estado':'no_descargado','detalle':str(e)})
    return item


with ThreadPoolExecutor(max_workers=3) as pool:
    results = list(pool.map(get,urls))
(OUT/'manifest_trayectoria_descargas.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
for result in results:
    print(json.dumps(result,ensure_ascii=True),flush=True)
