"""Reunir la investigación en una entrega nueva sin mover ni borrar fuentes."""
from __future__ import annotations
import argparse
import ast
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True

import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PACK=ROOT/'TESIS_ENTREGA_LIMPIA_20261127'
ACTIVE=ROOT/'resultados_modelamiento_s2/prueba_edad_contexto_20261127'
SOURCES=ROOT/'ampliacion_fuentes_20261127'


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def initialize():
    assert PACK.resolve().is_relative_to(ROOT.resolve()) and PACK!=ROOT
    marker=PACK/'05_documentacion/IDENTIFICACION_ENTREGA.json'
    if PACK.exists() and any(PACK.iterdir()) and not marker.exists():
        raise RuntimeError('La carpeta ya tiene contenido que no pertenece a esta entrega; no se sobrescribe.')
    for name in ['01_bases_originales','02_bases_procesadas/insumos','02_bases_procesadas/cruce_original',
                 '03_codigo/flujo_principal','03_codigo/implementaciones_originales','03_codigo/notebooks_originales',
                 '04_resultados/vigente','04_resultados/historico','04_resultados/auditoria_base',
                 '04_resultados/exploracion_datos','04_resultados/recalculados','05_documentacion']:
        (PACK/name).mkdir(parents=True,exist_ok=True)
    if not marker.exists():put(marker,{'proyecto':'Tesis deserción','version':'20261127','origen':str(ROOT),
        'sin_mover_ni_borrar_originales':True,'alcance':'Investigación de modelos de deserción; excluye otros proyectos del equipo.'})


def copy_file(src,dest):
    src,dest=Path(src),Path(dest)
    assert src.resolve().is_relative_to(ROOT.resolve()) and dest.resolve().is_relative_to(PACK.resolve())
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size==src.stat().st_size and digest(dest)==digest(src):return
    shutil.copy2(src,dest)


def copy_tree(src,dest,exclude=()):
    exclude=set(exclude)|{'__pycache__','.ipynb_checkpoints'}
    for p in sorted(Path(src).rglob('*')):
        if p.is_file() and p.suffix!='.part' and not any(part in exclude for part in p.relative_to(src).parts):
            copy_file(p,Path(dest)/p.relative_to(src))


def code_and_contract():
    initialize()
    from preparar_aporte_edad_20261127 import COVERAGE,PAST,CURRENT
    from contexto_censal_previo_20261127 import CATS,CONTROL
    from modelos_conteos_ceros import PARAMS
    previous=ROOT/'resultados_modelamiento_s2/prueba_mezcla_gpboost_2021_2023_20261126'
    bundles={'C55_control':joblib.load(previous/'modelos/C55_425_2021.joblib')}
    for name in ['C62_contexto_previo','C73_edad_y_contexto_previos','C78_edad_actual_y_contexto_previo']:
        bundles[name]=joblib.load(ACTIVE/f'modelos/{name}_2021.joblib')
    variables={name:b['predictores'] for name,b in bundles.items()}
    spec={'variables_por_modelo':variables,'categoricas':['d_niv_mod','dsc_grado']+CATS,
        'categoricas_territoriales':CATS,'columna_objetivo':'tasa_desercion','objetivo_unidad':'Proporción entre0y1, D/N',
        'claves_no_predictoras':['fila_csv','cod_mod','anexo'],'conteo_auditoria_no_predictor':'desertores',
        'poblacion':'639704 filas de Secundaria, servicio×grado×año,2015–2023',
        'periodos_evaluacion':[2021,2022,2023],'variables_nuevas':CATS+CONTROL+COVERAGE+PAST+CURRENT,
        'parametros_modelo':{**PARAMS,'n_estimators':425,'objective':'cross_entropy','metric':'None'},
        'X_numericas':'float32, igual que en feature_frame durante el ajuste; categorías conservadas como etiquetas.',
        'advertencia':'No usar todas las columnas como X. Elegir exclusivamente la lista de la receta. Las claves, D y el objetivo no son predictores.'}
    put(PACK/'05_documentacion/variables_por_modelo.json',spec)
    templates=ROOT/'tmp/entrega_tesis_codigo_20261127'
    for src in templates.glob('*.py'):copy_file(src,PACK/'03_codigo/flujo_principal'/src.name)
    # Funciones puras exactas del código aplicado: sin rutas al proyecto anterior.
    functions=[]
    for filename,names in [('historial_desercion.py',['merge_prior','build_history']),('contexto_actual_servicio.py',['derive'])]:
        text=(ROOT/filename).read_text(encoding='utf-8');tree=ast.parse(text)
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in names:functions.append(ast.get_source_segment(text,node))
        if filename=='contexto_actual_servicio.py':
            context_names=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FEATURES' for t in n.targets))
    pure='''"""Funciones aplicadas para historia estrictamente previa y composición de matrícula.
Extraídas de historial_desercion.py y contexto_actual_servicio.py; sin rutas externas.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
YEAR,TARGET,N="año","tasa_desercion","total_alumnos"
SERVICE=["cod_mod","anexo","d_niv_mod"]
KEY=SERVICE+["dsc_grado"]
SERVICE_YEAR=SERVICE+[YEAR]
COUNTS=["desertores","total_alumnos","retiro","repetidor"]
'''+f'FEATURES={context_names!r}\n\n'+'\n\n'.join(functions)+'\n'
    (PACK/'03_codigo/flujo_principal/_historia_contexto.py').write_text(pure,encoding='utf-8')
    packages=['numpy','pandas','scipy','scikit-learn','lightgbm','joblib','threadpoolctl','matplotlib']
    requirements='\n'.join(p+'=='+importlib.metadata.version(p) for p in packages)+'\n'
    (PACK/'03_codigo/flujo_principal/requirements_modelado.txt').write_text(requirements,encoding='utf-8')
    put(PACK/'05_documentacion/entorno_aplicado.json',{'python':sys.version,'paquetes':{p:importlib.metadata.version(p) for p in packages}})
    return spec


def bases():
    spec=code_and_contract()
    from probar_edad_contexto_2021_2023 import load_data
    print('Cargando la matriz usada en los nueve ajustes para comprobar la reconstrucción portable.',flush=True)
    data,base_names=load_data()
    minimal=data[['cod_mod','anexo','dsc_grado','d_niv_mod','año']].copy()
    minimal.insert(0,'_fila_csv',data.index)
    geo=joblib.load(SOURCES/'entradas_contexto_previo.joblib')['datos']
    for c in geo:minimal[c]=geo[c].to_numpy()
    minimal['geo_anio_fuente_previo']=minimal['año']-minimal.geo_brecha_anios
    minimal.to_csv(PACK/'02_bases_procesadas/insumos/insumos_contexto_por_fila.csv.gz',sep=';',index=False,encoding='utf-8-sig',compression={'method':'gzip','compresslevel':1,'mtime':0})
    copy_file(SOURCES/'entradas_edad_por_fila.csv.gz',PACK/'02_bases_procesadas/insumos/insumos_edad_por_fila.csv.gz')
    copy_file(ROOT/'base_auditada_20261127/base_auditada_2015_2023.csv.gz',PACK/'02_bases_procesadas/base_auditada_2015_2023.csv.gz')
    sys.path.insert(0,str(PACK/'03_codigo/flujo_principal'))
    from preparar_bases import construir
    print('Generando la base después del cruce y la matriz final de78entradas.',flush=True)
    cross,matrix=construir(True)
    features=spec['variables_por_modelo']['C78_edad_actual_y_contexto_previo']
    assert np.array_equal(matrix.fila_csv,data.index)
    differences=[]
    for c in features:
        if c in spec['categoricas']:
            same=data[c].astype('string').fillna('<NULO>').to_numpy()==matrix[c].astype('string').fillna('<NULO>').to_numpy()
        else:same=np.isclose(data[c].to_numpy('float32'),matrix[c].to_numpy('float32'),equal_nan=True,atol=0,rtol=0)
        differences.append({'variable':c,'filas_distintas_float32_o_etiqueta':int((~same).sum())})
    assert all(r['filas_distintas_float32_o_etiqueta']==0 for r in differences),[r for r in differences if r['filas_distintas_float32_o_etiqueta']]
    assert np.allclose(matrix.tasa_desercion,data.tasa_desercion,atol=1e-12,rtol=0)
    assert np.array_equal(matrix.desertores,data.desertores)
    put(PACK/'05_documentacion/verificacion_reconstruccion_matriz.json',{'correcto':True,
        'filas':len(matrix),'columnas_cruce':len(cross.columns),'columnas_modelado':len(matrix.columns),
        'X':78,'X_reconstruidas_iguales_a_las_usadas_en_ajustes':True,'comparacion_variables':differences,
        'respuestas_conservadas':True,'sin_cohorte2024':True})
    fichas=[{'archivo':'02_bases_procesadas/base_auditada_2015_2023.csv.gz','filas':660154,'columnas':52,'unidad':'Servicio-grado-año; Secundaria y EBA','uso':'Fuente auditada sin cambios de etiquetas.'},
        {'archivo':'02_bases_procesadas/base_cruzada_edad_contexto_2015_2023.csv.gz','filas':len(cross),'columnas':len(cross.columns),'unidad':'Servicio-grado-año; Secundaria','uso':'Base auditada con cruces y sus fechas, antes de seleccionar X.'},
        {'archivo':'02_bases_procesadas/base_modelado_78X_2015_2023.csv.gz','filas':len(matrix),'columnas':len(matrix.columns),'unidad':'Servicio-grado-año; Secundaria','uso':'78X, objetivo, D y3claves. Subconjuntos55/62/73 según receta.'}]
    pd.DataFrame(fichas).to_csv(PACK/'05_documentacion/indice_bases.csv',sep=';',index=False,encoding='utf-8-sig')
    documentar_bases()
    print(json.dumps({'cruce':cross.shape,'modelado':matrix.shape,'78X_exactas':True},ensure_ascii=True),flush=True)


def documentar_bases():
    spec=json.loads((PACK/'05_documentacion/variables_por_modelo.json').read_text(encoding='utf-8'))
    recipes=spec['variables_por_modelo']
    features=recipes['C78_edad_actual_y_contexto_previo']
    records=[]
    for c in ['fila_csv','cod_mod','anexo']+features+['tasa_desercion','desertores']:
        if c in spec['claves_no_predictoras']:
            role='Clave; excluir de X'
            kind='int64' if c=='fila_csv' else 'texto'
            note='Fila de origen, índice base cero del cruce original.' if c=='fila_csv' else 'Identificador conservado como texto.'
        elif c=='tasa_desercion':
            role='Objetivo Y; excluir de X';kind='float64';note='Proporción D/N, entre 0 y 1.'
        elif c=='desertores':
            role='Conteo D para auditoría; excluir de X';kind='int64';note='Numerador de Y; no es predictor.'
        else:
            role='Predictor';kind='categoría' if c in spec['categoricas'] else 'float32'
            if c.startswith('geo_'):note='Contexto censal estrictamente anterior; brecha y disponibilidad explícitas.'
            elif c.startswith('edad_actual_'):note='Composición de edad del servicio en el año de referencia; prueba retrospectiva.'
            elif c.startswith('edad_'):note='Edad, composición anterior o indicador de disponibilidad; ver informe y código de preparación.'
            elif c=='año':note='Año de la cohorte, 2015–2023; las evaluaciones son 2021, 2022 y 2023.'
            elif c=='total_alumnos':note='Matrícula N, denominador de Y; conteo representado como float32 en X.'
            else:note='Variable del control C55; transformación exacta en preparar_bases.py y _historia_contexto.py.'
        records.append({'columna':c,'rol':role,'tipo_al_cargar':kind,'nota':note,
            **{f'X_en_{name}':int(c in names) for name,names in recipes.items()}})
    pd.DataFrame(records).to_csv(PACK/'05_documentacion/diccionario_base_modelado.csv',sep=';',index=False,encoding='utf-8-sig')
    index_path=PACK/'05_documentacion/indice_bases.csv'
    current=pd.read_csv(index_path,sep=';',encoding='utf-8-sig')
    additions=[
        {'archivo':'01_bases_originales/Data_alumnos.csv','filas':None,'columnas':None,'unidad':'Fuente original de alumnos','uso':'Fuente de los conteos; conserva registros 2024 que no entran al modelado.'},
        {'archivo':'01_bases_originales/Hoja de cálculo sin título.xlsx','filas':None,'columnas':None,'unidad':'Libro original de referencia','uso':'Referencia conservada sin cambios.'},
        {'archivo':'01_bases_originales/fuentes_infraestructura/infraestructura_2015_2023.csv','filas':None,'columnas':None,'unidad':'Infraestructura histórica','uso':'Insumo del cruce original; fuentes y diccionarios en la misma carpeta.'},
        {'archivo':'01_bases_originales/variables_nacionales_2015_2023.csv','filas':None,'columnas':None,'unidad':'Año; contexto nacional','uso':'Insumo del cruce original; los modelos usan solo su lista explícita de X.'},
        {'archivo':'01_bases_originales/ampliacion_edad_contexto/','filas':None,'columnas':None,'unidad':'Varias fuentes oficiales y tablas de preparación','uso':'Censo y SIAGIE; diccionarios, URL, metadatos, cruces de edad y contexto.'},
        {'archivo':'02_bases_procesadas/cruce_original/df_combined_2015_2023.csv','filas':660154,'columnas':36,'unidad':'Servicio-grado-año; Secundaria y EBA','uso':'Primer cruce, conservado exactamente; claves externas en cruce_original/claves_filas_2015_2023.csv.'}]
    combined=pd.concat([pd.DataFrame(additions),current],ignore_index=True).drop_duplicates('archivo',keep='first')
    for c in ['filas','columnas']:combined[c]=combined[c].astype('Int64')
    combined.to_csv(index_path,sep=';',index=False,encoding='utf-8-sig')


def copy_all():
    initialize()
    originals={
        'Data_alumnos.csv':'01_bases_originales/Data_alumnos.csv',
        'Hoja de cálculo sin título.xlsx':'01_bases_originales/Hoja de cálculo sin título.xlsx',
        'variables_nacionales_2015_2023.csv':'01_bases_originales/variables_nacionales_2015_2023.csv',
        'df_combined_2015_2023.csv':'02_bases_procesadas/cruce_original/df_combined_2015_2023.csv',
        'exploracion_correlacion/claves_filas_2015_2023.csv':'02_bases_procesadas/cruce_original/claves_filas_2015_2023.csv',
        'Preprocesamiento S2.ipynb':'03_codigo/notebooks_originales/Preprocesamiento S2.ipynb',
        'modelamiento S2.ipynb':'03_codigo/notebooks_originales/modelamiento S2.ipynb',
        'fuentes_infraestructura/infraestructura_2015_2023.csv':'01_bases_originales/fuentes_infraestructura/infraestructura_2015_2023.csv'}
    for src,dest in originals.items():copy_file(ROOT/src,PACK/dest)
    copy_file(ROOT/'exploracion_correlacion/metodologia.json',PACK/'02_bases_procesadas/cruce_original/metodologia.json')
    print('Copiando fuentes oficiales, diccionarios y controles del cruce.',flush=True)
    copy_tree(ROOT/'fuentes_infraestructura',PACK/'01_bases_originales/fuentes_infraestructura')
    copy_tree(ROOT/'fuentes_nacionales',PACK/'01_bases_originales/fuentes_nacionales')
    copy_tree(SOURCES,PACK/'01_bases_originales/ampliacion_edad_contexto',exclude=('.part',))
    for p in ROOT.glob('*.py'):copy_file(p,PACK/'03_codigo/implementaciones_originales'/p.name)
    for p in ROOT.glob('*.ipynb'):copy_file(p,PACK/'03_codigo/notebooks_originales'/p.name)
    for p in (ROOT/'tmp').glob('*.py'):
        if any(k in p.name.lower() for k in ['edad_20261127','censo_20261127','siagie_20261127','trayectoria_20261127','base_auditada_20261127','validacion_oficial','desercion_oficial','documentar_validacion_oficial','finalizar_informe_edad']):
            copy_file(p,PACK/'03_codigo/implementaciones_originales/auxiliares'/p.name)
    print('Copiando resultados completos de la investigación y la prueba vigente.',flush=True)
    copy_tree(ROOT/'resultados_modelamiento_s2',PACK/'04_resultados/historico',exclude=('prueba_edad_contexto_20261127',))
    copy_tree(ACTIVE,PACK/'04_resultados/vigente')
    previous=ROOT/'resultados_modelamiento_s2/prueba_mezcla_gpboost_2021_2023_20261126'
    for y in [2021,2022,2023]:copy_file(previous/f'modelos/C55_425_{y}.joblib',PACK/f'04_resultados/vigente/modelos/C55_control_{y}.joblib')
    copy_tree(ROOT/'resultados_exploracion_20261126',PACK/'04_resultados/exploracion_datos')
    copy_tree(ROOT/'base_auditada_20261127',PACK/'04_resultados/auditoria_base',exclude=('base_auditada_2015_2023.csv.gz',))
    copy_tree(ROOT/'exploracion_correlacion',PACK/'04_resultados/exploracion_inicial',exclude=('claves_filas_2015_2023.csv',))
    copy_tree(ROOT/'papers_regresion',PACK/'05_documentacion/bibliografia/papers_regresion')
    for p in ROOT.glob('PLAN_*.txt'):copy_file(p,PACK/'05_documentacion/planes_originales'/p.name)
    for p in ROOT.glob('*.md'):copy_file(p,PACK/'05_documentacion/antecedentes_lectura'/p.name)
    for name in ['Data_infraestructura.csv','datos_nacionales_peru_2015_2023.zip']:
        if (ROOT/name).exists():copy_file(ROOT/name,PACK/'01_bases_originales/antecedentes_no_usados_en_X_actual'/name)
    expected=json.loads((ROOT/'base_auditada_20261127/resumen_auditoria.json').read_text(encoding='utf-8'))['fuentes_sha256']
    mapping=[]
    for source,dest in originals.items():
        original_key=source.replace('/',chr(92)) if '/' in source else source
        assert digest(ROOT/source)==expected[original_key]
        assert digest(PACK/dest)==expected[original_key]
        mapping.append({'archivo_original':source,'archivo_entrega':dest,'sha256':expected[original_key]})
    put(PACK/'05_documentacion/fuentes_originales_y_ubicaciones.json',mapping)
    escribir_leeme()
    print('Copias de fuentes, códigos, cuadernos y resultados terminadas.',flush=True)


def escribir_leeme():
    docs='''TESIS: ENTREGA ORGANIZADA DEL 27/11/2026

ABRIR PRIMERO
05_documentacion/indice_bases.csv identifica las fuentes, la base después del cruce y la matriz de modelado. 05_documentacion/variables_por_modelo.json contiene las listas exactas de 55, 62, 73 y 78 predictores. El diccionario_base_modelado.csv explica el papel y el tipo de cada una de las 83 columnas. No usar todas las columnas como X.

01_bases_originales
Fuentes originales, diccionarios, archivos censales y SIAGIE, metadatos, URL y huellas. El archivo original Data_alumnos.csv contiene también filas2024sin etiqueta completa; se conservó intacto como fuente y esas filas NO se usan en las bases de modelado ni en evaluaciones.

02_bases_procesadas
- cruce_original/df_combined_2015_2023.csv: primer cruce de alumnos, infraestructura y contexto nacional, conservado exactamente.
- base_auditada_2015_2023.csv.gz: 660154 registros conservados y 52 columnas; Secundaria y EBA separados en análisis.
- base_cruzada_edad_contexto_2015_2023.csv.gz: base de Secundaria después de incorporar edad, contexto e indicadores de fecha/disponibilidad; 639704 filas.
- base_modelado_78X_2015_2023.csv.gz: matriz final que reproduce las entradas de los modelos; 639704 filas y 83 columnas = 78 X + objetivo + D + 3 claves. X numéricas float32; Y entre 0 y 1; los errores se reportan en puntos porcentuales.
- insumos/: tablas externas por fila que permiten reconstruir las etapas finales sin redescargar.
Los CSV usan punto y coma y UTF-8 con BOM. Los .csv.gz están comprimidos gzip y pandas los lee directamente.

03_codigo
flujo_principal/: código PORTABLE de esta entrega. Resuelve rutas desde la carpeta y no requiere la ubicación del proyecto anterior. Contiene preparación de cruce/matriz, entrenamiento opcional, predicción y evaluación.
implementaciones_originales/: todos los .py de la investigación, más los auxiliares relevantes de adquisición/auditoría. Se conservaron sin modificar como trazabilidad: mantienen sus rutas y estructura originales. No son el punto de entrada del paquete organizado.
notebooks_originales/: los ocho cuadernos de la investigación, con sus salidas originales. Para continuar en esta carpeta use el flujo principal.

04_resultados
vigente/: comparación C55/C62/C73/C78, predicciones de 2021–2023, 12 modelos anuales, métricas, bootstrap, figuras e informe con bibliografía. Los nueve modelos nuevos y tres controles ya están ajustados.
historico/: todos los resultados anteriores, incluidas beta-binomial, GPBoost, variantes, modelos, predicciones y diagnósticos. Se conservan para consulta, no se mezclan con la prueba vigente.
auditoria_base/ y exploracion_datos/: controles, tablas, señales de revisión y exploración anterior al modelado.
recalculados/: salidas de repetir los cálculos sin sobrescribir los resultados entregados.

05_documentacion
Contratos, índice de bases, entorno, verificación y bibliografía. Los manifiestos antiguos conservan sus rutas originales; para verificar esta carpeta utilice MANIFIESTO_ENTREGA.json.

EJECUCIÓN DESDE ESTA CARPETA
No necesita reentrenar para revisar resultados. Con el entorno Python documentado:
python 03_codigo/flujo_principal/evaluar.py
python 03_codigo/flujo_principal/predecir.py --anio2023 --modelo C78_edad_actual_y_contexto_previo
python 03_codigo/flujo_principal/preparar_bases.py
python 03_codigo/flujo_principal/entrenar.py --anio2023 --modelo C78_edad_actual_y_contexto_previo
Si utiliza otro entorno, las versiones aplicadas están en 05_documentacion/entorno_aplicado.json. Puede instalar las dependencias con:
python -m pip install -r 03_codigo/flujo_principal/requirements_modelado.txt
El entrenamiento opcional guarda en reentrenamientos y conserva los modelos entregados.

ESTADO DEL RESULTADO
El mayor R² conjunto de esta comparación es0,038153(C78); sigue siendo bajo. C55tiene0,026465. El error total baja ligeramente, pero el RMSE en ceros sube de2,122741a2,297495puntos porcentuales. Ninguna variante cumple el criterio conjunto anual fijado. El informe conserva estos resultados sin presentar una mejora suficiente.
El contraste es retrospectivo. Los datos SIAGIE son edición2025; no se certifica disponibilidad prospectiva de esa versión. No se modificaron respuestas ni se eliminaron casos por el error de los modelos.
La publicación distrital del objetivo de la cohorte2023 observa el retorno en2024; se usa solo como contraste de esa etiqueta ya existente. No añade una cohorte de modelado2024. El seguimiento individual de los ceros requiere información adicional; hay casos y una solicitud preparada, sin enviar.

CONSERVACIÓN
La carpeta es una copia nueva y verificada. Los originales y las versiones anteriores permanecen en su lugar.
'''
    docs=docs.replace('--anio2023','--anio 2023')
    # Espaciado de párrafos de lectura, sin cambiar códigos, rutas ni nombres de archivo.
    for a,b in [('de55,62,73y78predictores','de 55, 62, 73 y 78 predictores'),('filas2024sin','filas de 2024 sin'),
                ('660154filas','660154 filas'),('660154registros','660154 registros'),('52columnas','52 columnas'),
                ('639704filas','639704 filas'),('83columnas=78X+objetivo+D+3claves','83 columnas = 78 X + objetivo + D + 3 claves'),
                ('Xnuméricasfloat32','X numéricas float32'),('Yentre0y1','Y entre 0 y 1'),('predicciones2021–2023','predicciones 2021–2023'),
                ('12modelos','12 modelos'),('es0,038153(C78)','es 0,038153 (C78)'),('C55tiene0,026465','C55 tiene 0,026465'),
                ('de2,122741a2,297495puntos','de 2,122741 a 2,297495 puntos'),('edición2025','edición 2025'),('cohorte2023','cohorte 2023'),
                ('en2024','en 2024'),('modelado2024','modelado 2024')]:docs=docs.replace(a,b)
    (PACK/'LEEME.txt').write_text(docs,encoding='utf-8')


def verify():
    sys.path.insert(0,str(PACK/'03_codigo/flujo_principal'))
    from comun import cargar_base,cargar_modelo,predecir,contrato
    from threadpoolctl import threadpool_limits
    print('Recargando la matriz exportada y reproduciendo las12predicciones anuales.',flush=True)
    data=cargar_base();assert len(data)==639704
    checks=[]
    for name in contrato()['variables_por_modelo']:
        for year in [2021,2022,2023]:
            val=data.loc[data['año'].eq(year)]
            with threadpool_limits(limits=2):p=predecir(cargar_modelo(year,name),val,year)
            saved=pd.read_csv(PACK/f'04_resultados/vigente/predicciones/{name}_{year}.csv.gz',sep=';')
            assert np.array_equal(val.fila_csv,saved.fila_csv)
            assert np.allclose(val.tasa_desercion,saved.tasa_desercion,atol=1e-12,rtol=0)
            delta=float(np.max(np.abs(p-saved.prediccion)))
            assert delta<=1e-12,(name,year,delta)
            checks.append({'modelo':name,'anio':year,'filas':len(val),'max_diferencia_prediccion':delta})
            print(f'Comprobado {name} {year}.',flush=True)
    put(PACK/'05_documentacion/verificacion_prediccion_portable.json',{'correcto':True,'recetas_anuales':checks,
        'sin_rutas_al_proyecto_original':True,'sin_reentrenar':True})
    originals=json.loads((PACK/'05_documentacion/fuentes_originales_y_ubicaciones.json').read_text(encoding='utf-8'))
    for x in originals:assert digest(PACK/x['archivo_entrega'])==x['sha256'] and digest(ROOT/x['archivo_original'])==x['sha256']
    files={str(p.relative_to(PACK)): {'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(PACK.rglob('*'))
        if p.is_file() and p.name!='MANIFIESTO_ENTREGA.json' and '__pycache__' not in p.parts}
    put(PACK/'MANIFIESTO_ENTREGA.json',{'archivos':files,'total_archivos':len(files),
        'bytes_totales':sum(x['bytes'] for x in files.values()),'originales_conservados':True,
        'matriz_final_filas':639704,'matriz_final_X':78,'reproducciones_anuales_comprobadas':12})
    print(json.dumps({'carpeta':str(PACK),'archivos':len(files),'GB':sum(x['bytes'] for x in files.values())/1e9,
        'matriz83columnas':True,'predicciones_verificadas':12},ensure_ascii=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fase',choices=['bases','copiar','verificar'],required=True)
    a=p.parse_args();{'bases':bases,'copiar':copy_all,'verificar':verify}[a.fase]()
