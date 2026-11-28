from pathlib import Path
import json
import re
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'ampliacion_fuentes_20261127/diccionarios'
for year in [2019,2022,2023]:
    src = ROOT/'ampliacion_fuentes_20261127/fuentes'/str(year)/'diccionario_matricula.pdf'
    matches = []
    with pymupdf.open(src) as doc:
        for i, page in enumerate(doc):
            text = page.get_text(sort=True)
            if ('3AS' in text or 'F0:' in text or 'F0 :' in text) and 'D01' in text and re.search('edad',text,re.I) and re.search('MATR[IÍ]CULA_01',text,re.I):
                for j in range(max(0,i-1),min(len(doc),i+3)):
                    matches.append({'pagina_pdf':j+1,'texto':doc[j].get_text(sort=True)})
                (OUT/f'pagina_edad_{year}.png').write_bytes(page.get_pixmap(matrix=pymupdf.Matrix(1.2,1.2)).tobytes('png'))
                break
        result = {'archivo':str(src.relative_to(ROOT)),'paginas_totales':len(doc),'paginas_relevantes':matches}
    (OUT/f'edad_campos_{year}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'anio':year,'paginas':[x['pagina_pdf'] for x in matches],'fragmentos':[x['texto'][-500:] for x in matches]},ensure_ascii=True),flush=True)
