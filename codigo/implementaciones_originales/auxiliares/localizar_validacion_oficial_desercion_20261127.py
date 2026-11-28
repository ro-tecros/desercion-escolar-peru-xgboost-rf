"""Localiza documentación del indicador2023 (retorno2024), solo para auditoría."""
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.parse import urljoin,unquote
from html.parser import HTMLParser
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'ampliacion_fuentes_20261127'
URL='https://www.datosabiertos.gob.pe/dataset/tasa-y-n%C3%BAmero-de-desertores-en-educaci%C3%B3n-primaria-y-secundaria-20232024'


class Parser(HTMLParser):
    def __init__(self):super().__init__();self.urls=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':
            h=dict(attrs).get('href','')
            if '/sites/default/files/' in h:self.urls.append(urljoin(URL,h))


r={'url':URL,'alcance':'Documentación del desenlace de la cohorte2023. No observaciones de cohorte2024, no variables predictoras ni cambios de etiquetas.'}
try:
    with urlopen(Request(URL,headers={'User-Agent':'Tesis-datos-educativos/1.0'}),timeout=25) as response:
        html=response.read(2*1024*1024).decode('utf-8',errors='replace')
    p=Parser();p.feed(html)
    r['recursos']=[{'url':u,'nombre':unquote(u.rsplit('/',1)[-1])} for u in sorted(set(p.urls))]
    r['estado']='catalogo_leido'
except Exception as e:r.update({'estado':'no_accesible','detalle':str(e)})
(OUT/'catalogo_validacion_desercion_2023.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(r,ensure_ascii=True),flush=True)
