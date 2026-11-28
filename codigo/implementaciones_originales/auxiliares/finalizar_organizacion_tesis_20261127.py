"""Cerrar la documentación y contrastar métricas de la entrega local."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import crear_entrega_limpia_tesis_20261127 as entrega

entrega.documentar_bases()
entrega.escribir_leeme()
entrega.copy_file(ROOT/'crear_entrega_limpia_tesis_20261127.py',
    entrega.PACK/'03_codigo/implementaciones_originales/crear_entrega_limpia_tesis_20261127.py')
entrega.copy_file(Path(__file__),
    entrega.PACK/'03_codigo/implementaciones_originales/auxiliares'/Path(__file__).name)


def leer(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter=';'))


def clave(row):
    period=row['periodo'] if row['periodo'].isdigit() else 'conjunto'
    return row['modelo'],period


original=leer(entrega.PACK/'04_resultados/vigente/metricas_anuales_y_conjuntas.csv')
recalculated=leer(entrega.PACK/'04_resultados/recalculados/metricas_recalculadas.csv')
reference={clave(x):x for x in original}
assert len(original)==len(recalculated)==len(reference)==16
columns=['R2','RMSE_pp','MAE_pp','RMSE_ceros_pp']
max_delta=0.
for row in recalculated:
    other=reference[clave(row)]
    assert int(row['n'])==int(other['n'])
    for c in columns:
        difference=abs(float(row[c])-float(other[c]))
        assert difference<=1e-12,(clave(row),c,difference)
        max_delta=max(max_delta,difference)
entrega.put(entrega.PACK/'05_documentacion/verificacion_metricas_recalculadas.json',
    {'correcto':True,'filas_metricas':16,'metricas_contrastadas':columns,
     'max_diferencia':max_delta,'ejecutado_desde_carpeta_entrega':True})
assert len(leer(entrega.PACK/'05_documentacion/diccionario_base_modelado.csv'))==83

# Únicamente cachés creadas al importar el código nuevo de esta entrega.
# No se elimina ningún árbol ni archivo de las carpetas originales.
cache=(entrega.PACK/'03_codigo/flujo_principal/__pycache__').resolve()
assert cache.is_relative_to(entrega.PACK.resolve())
if cache.is_dir():
    for p in cache.glob('*.pyc'):
        assert p.resolve().is_relative_to(cache)
        p.unlink()
    if not any(cache.iterdir()):cache.rmdir()
print(json.dumps({'documentacion_completa':True,'metricas_recalculadas_iguales':16,
    'columnas_documentadas':83},ensure_ascii=False))
