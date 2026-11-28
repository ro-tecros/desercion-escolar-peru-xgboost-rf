from pathlib import Path
from urllib.request import urlopen,Request
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import json
import hashlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'ampliacion_fuentes_20261127/validacion_desercion_cohorte2023'
OUT.mkdir(exist_ok=True)
records=[];texts={}
for name in ['Diccionario_0.xlsx','Metadatos_74.docx']:
    path=OUT/name;url='https://www.datosabiertos.gob.pe/sites/default/files/'+name
    if not path.exists():
        with urlopen(Request(url,headers={'User-Agent':'Tesis-datos-educativos/1.0'}),timeout=25) as f:data=f.read(2*1024*1024)
        assert data.startswith(b'PK')
        path.write_bytes(data)
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    records.append({'url':url,'archivo':str(path.relative_to(ROOT)),'sha256':digest})
    with ZipFile(path) as z:
        if name.endswith('.docx'):
            n={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
            doc=ET.fromstring(z.read('word/document.xml'))
            texts[name]='\n'.join(''.join(p.itertext()) for p in doc.findall('.//w:p',n))
        else:
            n={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            strings=[''.join(s.itertext()) for s in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',n)] if 'xl/sharedStrings.xml' in z.namelist() else []
            rows=[]
            for sheet in [x for x in z.namelist() if x.startswith('xl/worksheets/sheet') and x.endswith('.xml')]:
                for row in ET.fromstring(z.read(sheet)).findall('m:sheetData/m:row',n):
                    values=[]
                    for cell in row.findall('m:c',n):
                        v,inline=cell.find('m:v',n),cell.find('m:is',n)
                        val=v.text if v is not None else ''.join(inline.itertext()) if inline is not None else ''
                        if cell.attrib.get('t')=='s':val=strings[int(val)]
                        if val:values.append(cell.attrib['r']+': '+val)
                    if values:rows.append(' | '.join(values))
            texts[name]='\n'.join(rows)
obj={'fuentes':records,'documentacion':texts}
(OUT/'documentacion_extraida.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(obj,ensure_ascii=True),flush=True)
