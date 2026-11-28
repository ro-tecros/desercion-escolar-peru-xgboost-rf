from pathlib import Path
from urllib.request import urlopen, Request
from html.parser import HTMLParser
from urllib.parse import urljoin
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ampliacion_fuentes_20261127'
url = 'https://www.datosabiertos.gob.pe/dataset/matriculaci%C3%B3n-y-trayectoria-estudiantil-2021-2024'
result = {'url': url, 'uso': 'Buscar documentación/recursos 2021–2023; no descargar 2024'}


class Parser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            d = dict(attrs)
            href = d.get('href', '')
            if '/resource/' in href or '/sites/default/files/' in href:
                self.links.append(urljoin(url, href))


try:
    with urlopen(Request(url, headers={'User-Agent':'Tesis-datos-educativos/1.0'}), timeout=25) as r:
        html = r.read(3 * 1024 * 1024).decode('utf-8', errors='replace')
        result['http'] = r.status
    if any(s in html.lower() for s in ['verify you are human','cloudguard','captcha']):
        result['estado'] = 'verificacion_seguridad_no_se_elude'
    else:
        parser = Parser()
        parser.feed(html)
        result.update({'estado':'pagina_publica_leida','recursos':sorted(set(parser.links))})
        (OUT / 'trayectoria_catalogo.html').write_text(html, encoding='utf-8')
except Exception as e:
    result.update({'estado':'no_accesible','detalle':str(e)})
(OUT/'acceso_trayectoria.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=True), flush=True)
