from pathlib import Path
import json
import re
import fitz

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'ampliacion_fuentes_20261127/diccionarios'
OUT.mkdir(parents=True, exist_ok=True)
for year in [2015, 2016, 2017, 2018]:
    source = next((ROOT / 'fuentes_infraestructura' / str(year)).glob('*.pdf'))
    with fitz.open(source) as doc:
        rows = [{'pagina_pdf': i + 1, 'texto': page.get_text(sort=True)} for i, page in enumerate(doc)]
    (OUT / f'diccionario_{year}_paginas.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
    (OUT / f'diccionario_{year}.txt').write_text('\n'.join(f'\n=== PAGINA PDF {x["pagina_pdf"]} ===\n{x["texto"]}' for x in rows), encoding='utf-8')
    matches = [x['pagina_pdf'] for x in rows if re.search(r'301\.|MATR[IÍ]CULA TOTAL|201\.', x['texto'], re.I) and re.search(r'Secundaria|3AS|03', x['texto'], re.I)]
    print(json.dumps({'anio': year, 'paginas': len(rows), 'candidatas_secundaria': matches}), flush=True)
