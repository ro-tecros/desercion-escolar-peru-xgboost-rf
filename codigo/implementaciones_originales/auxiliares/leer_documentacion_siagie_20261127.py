from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'ampliacion_fuentes_20261127'
folder = OUT/'trayectoria_siagie'
ns = {'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
records = []
with ZipFile(folder/'Diccionario_6.xlsx') as z:
    shared = [''.join(s.itertext()) for s in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',ns)] if 'xl/sharedStrings.xml' in z.namelist() else []
    for name in [n for n in z.namelist() if n.startswith('xl/worksheets/sheet') and n.endswith('.xml')]:
        for row in ET.fromstring(z.read(name)).findall('m:sheetData/m:row',ns):
            cells = {}
            for cell in row.findall('m:c',ns):
                v,inline = cell.find('m:v',ns),cell.find('m:is',ns)
                val = v.text if v is not None else ''.join(inline.itertext()) if inline is not None else ''
                if cell.attrib.get('t') == 's':
                    val = shared[int(val)]
                if val:
                    cells[cell.attrib['r']] = val
            if cells:
                records.append(cells)
with ZipFile(folder/'Metadatos_77.docx') as z:
    root = ET.fromstring(z.read('word/document.xml'))
    w = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    text = '\n'.join(''.join(n.itertext()) for n in root.findall('.//w:p',w))
(OUT/'documentacion_siagie_extraida.json').write_text(json.dumps({'diccionario':records,'metadatos':text},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'diccionario':records,'metadatos':text},ensure_ascii=True))
