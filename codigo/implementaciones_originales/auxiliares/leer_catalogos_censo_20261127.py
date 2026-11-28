from pathlib import Path
from urllib.request import urlopen, Request
from html.parser import HTMLParser
from urllib.parse import urljoin
import json
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ampliacion_fuentes_20261127'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.active = None
    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.active = [dict(attrs).get('href', ''), '']
    def handle_data(self, data):
        if self.active is not None:
            self.active[1] += data
    def handle_endtag(self, tag):
        if tag == 'a' and self.active is not None:
            if any(t in self.active[1].lower() for t in ['diccionario', 'matricula', 'matrícula', 'edades']):
                self.links.append({'texto': self.active[1].strip(), 'href': self.active[0]})
            self.active = None


def get(item):
    year, folder = item
    url = f'https://escale.minedu.gob.pe/uee/-/document_library_display/GMv7/view/{folder}'
    result = {'anio': year, 'url': url}
    try:
        with urlopen(Request(url, headers={'User-Agent': 'Tesis-datos-educativos/1.0'}), timeout=25) as response:
            html = response.read(4 * 1024 * 1024).decode('utf-8', errors='replace')
            result['http'] = response.status
        if any(s in html.lower() for s in ['verify you are human', 'cloudguard', 'realizando verificación de seguridad']):
            result['estado'] = 'verificacion_seguridad_no_se_elude'
        else:
            parser = Links()
            parser.feed(html)
            result['enlaces'] = [{**x, 'href': urljoin(url, x['href'])} for x in parser.links]
            result['estado'] = 'catalogo_publico_leido'
    except Exception as e:
        result.update({'estado': 'no_accesible', 'detalle': str(e)})
    (OUT / f'catalogo_publico_{year}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


with ThreadPoolExecutor(max_workers=3) as pool:
    for item in pool.map(get, [(2019,5336482),(2020,6226837),(2021,7019130)]):
        print(json.dumps(item, ensure_ascii=True), flush=True)
