"""Evaluación pareada y entrega del aporte de información histórica nueva."""
from __future__ import annotations
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from probar_edad_contexto_2021_2023 import ROOT,OUT,SOURCES,PREV,MODELS,YEARS,YEAR,Y,N,D

ALL=['C55_control']+MODELS
LABELS=['C55','Contexto previo','Edad previa + contexto','Edad actual y previa + contexto']
PAIRS=[(0,1),(0,2),(0,3),(1,2),(2,3)]


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def put(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def table(name,frame):frame.to_csv(OUT/name,sep=';',index=False,encoding='utf-8-sig')


def metrics(y,p,n):
    z=y==0;e=p-y
    return {'n':len(y),'R2':float(r2_score(y,p)),'RMSE_pp':float(100*np.sqrt(np.mean(e**2))),
        'MAE_pp':float(100*np.mean(np.abs(e))),'sesgo_pp':float(100*np.mean(e)),
        'n_ceros':int(z.sum()),'RMSE_ceros_pp':float(100*np.sqrt(np.mean(p[z]**2))),
        'MAE_ceros_pp':float(100*np.mean(p[z])),'SD_pred_ceros_pp':float(100*np.std(p[z])),
        'RMSE_positivos_pp':float(100*np.sqrt(np.mean(e[~z]**2))),
        'RMSE_ponderado_N_pp':float(100*np.sqrt(np.average(e**2,weights=n))),
        'MSE_ceros_pp2':float(10000*np.mean(p[z]**2)),
        'nivel_ceros_pp2':float((100*np.mean(p[z]))**2),'dispersion_ceros_pp2':float(10000*np.var(p[z]))}


def bootstrap(period,base,preds):
    labels=base.cod_mod.astype(str)+'|'+base.anexo.astype(str)
    code,services=pd.factorize(labels,sort=True)
    g=len(services);y=base[Y].to_numpy(float);z=y==0
    cols=[np.bincount(code,minlength=g),np.bincount(code,weights=y,minlength=g),
          np.bincount(code,weights=y*y,minlength=g),np.bincount(code,weights=z.astype(float),minlength=g)]
    for p in preds:
        e=p-y
        cols.extend([np.bincount(code,weights=e*e,minlength=g),np.bincount(code,weights=np.abs(e),minlength=g),
                     np.bincount(code,weights=np.where(z,p*p,0),minlength=g)])
    arr=np.column_stack(cols)
    rng=np.random.default_rng(271126+len(base))
    samples=np.empty((1000,len(PAIRS),4))
    def diff(s,a,b):
        count,sy,syy,nz=s[:4];sst=syy-sy*sy/count
        sa,sb=s[4+3*a:7+3*a],s[4+3*b:7+3*b]
        return [(sa[0]-sb[0])/sst,100*(np.sqrt(sb[0]/count)-np.sqrt(sa[0]/count)),
                100*(sb[1]-sa[1])/count,100*(np.sqrt(sb[2]/nz)-np.sqrt(sa[2]/nz))]
    for i in range(1000):
        s=arr[rng.integers(0,g,size=g)].sum(axis=0)
        for j,(a,b) in enumerate(PAIRS):samples[i,j]=diff(s,a,b)
    point=arr.sum(axis=0);rows=[]
    for j,(a,b) in enumerate(PAIRS):
        actual=diff(point,a,b)
        for k,name in enumerate(['R2','RMSE_pp','MAE_pp','RMSE_ceros_pp']):
            low,high=np.quantile(samples[:,j,k],[.025,.975])
            rows.append({'periodo':str(period),'referencia':ALL[a],'candidato':ALL[b],'metrica':name,
                'diferencia_candidato_menos_referencia':actual[k],'IC95_inferior':float(low),'IC95_superior':float(high),
                'servicios':g,'replicas':1000,'alcance':'Condicional a ajustes; sin incertidumbre de selección/reentrenamiento o shock anual.'})
    print(f'Bootstrap pareado {period}: {g} servicios.',flush=True)
    return rows


def figures(frame):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#6c757d','#D55E00','#0072B2','#009E73']
    folder=OUT/'figuras';folder.mkdir(exist_ok=True)
    for filename,fields in [('01_r2_y_error_total.png',['R2','RMSE_pp']),
                            ('02_ceros_y_mae.png',['RMSE_ceros_pp','MAE_pp'])]:
        fig,axes=plt.subplots(1,2,figsize=(12,4.8))
        for k,field in enumerate(fields):
            ax=axes[k]
            for name,label,color in zip(ALL,LABELS,colors):
                f=frame.loc[frame.modelo.eq(name) & frame.periodo.isin([str(y) for y in YEARS])]
                ax.plot(YEARS,f[field],marker='o',color=color,label=label,linewidth=2)
            ax.set_xticks(YEARS);ax.grid(axis='y',alpha=.2);ax.set_xlabel('Año evaluado')
            ax.set_ylabel({'R2':'R²','RMSE_pp':'RMSE total (puntos porcentuales)',
                'RMSE_ceros_pp':'RMSE en ceros (puntos porcentuales)','MAE_pp':'MAE total (puntos porcentuales)'}[field])
            if field=='R2':ax.axhline(0,color='#777',lw=.7)
        handles,labels=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.005))
        fig.suptitle('Mismas filas y respuestas; entrenamiento con años anteriores',fontsize=12)
        fig.subplots_adjust(bottom=.26,top=.87,wspace=.32,left=.08,right=.98)
        fig.savefig(folder/filename,dpi=160);plt.close(fig)


def evaluate():
    protocol=json.loads((OUT/'protocolo_antes_ajustes.json').read_text(encoding='utf-8'))
    sources_before={rel:sha(ROOT/rel) for rel in protocol['originales']}
    assert sources_before==protocol['originales']
    keys=pd.read_csv(ROOT/'exploracion_correlacion/claves_filas_2015_2023.csv',sep=';',
        usecols=['cod_mod','anexo','d_niv_mod','dsc_grado',YEAR],dtype={'cod_mod':'string','anexo':'string','d_niv_mod':'string','dsc_grado':'string'})
    yearly={};records=[];groups=[];boots=[];allbases=[];allpred=[[] for _ in ALL]
    for year in YEARS:
        frames=[]
        for name in ALL:
            path=OUT/f'predicciones/{name}_{year}.csv.gz'
            f=pd.read_csv(path,sep=';')
            assert len(f)=={2021:72813,2022:73131,2023:74006}[year]
            assert f[YEAR].eq(year).all() and f.fila_csv.is_unique
            if name!='C55_control':
                meta=json.loads((OUT/f'modelos/{name}_{year}.json').read_text(encoding='utf-8'))
                assert meta['estado']=='ok' and meta['ajuste']==[2015,year-1]
                assert sha(path)==meta['predicciones_sha256']
                assert sha(OUT/f'modelos/{name}_{year}.joblib')==meta['modelo_sha256']
            if frames:
                assert np.array_equal(f.fila_csv,frames[0].fila_csv)
                for c in [Y,N,D]:assert np.allclose(f[c],frames[0][c],atol=1e-12,rtol=0)
            frames.append(f)
        base=frames[0].copy()
        for c in ['cod_mod','anexo','dsc_grado']:base[c]=keys.loc[base.fila_csv,c].to_numpy()
        assert keys.loc[base.fila_csv,'d_niv_mod'].eq('Secundaria').all()
        preds=[f.prediccion.to_numpy(float) for f in frames]
        yearly[year]=(base,preds)
        allbases.append(base)
        for i,p in enumerate(preds):allpred[i].append(p)
    yearly['2021–2023 conjunto']=(pd.concat(allbases,ignore_index=True),[np.concatenate(x) for x in allpred])
    for period,(base,preds) in yearly.items():
        y,n=base[Y].to_numpy(float),base[N].to_numpy(float)
        strata=pd.cut(n,[0,5,10,20,50,100,np.inf],labels=['1–5','6–10','11–20','21–50','51–100','>100'])
        for name,p in zip(ALL,preds):
            item=metrics(y,p,n);records.append({'modelo':name,'periodo':str(period),**item})
            assert np.isclose(item['MSE_ceros_pp2'],item['nivel_ceros_pp2']+item['dispersion_ceros_pp2'],atol=1e-10)
            for level in strata.categories:
                mask=strata==level
                groups.append({'modelo':name,'periodo':str(period),'estrato_N':str(level),
                    'SSE_pct':float(100*np.sum((y[mask]-p[mask])**2)/np.sum((y-p)**2)),**metrics(y[mask],p[mask],n[mask])})
        boots.extend(bootstrap(period,base,preds))
    frame=pd.DataFrame(records)
    table('metricas_anuales_y_conjuntas.csv',frame)
    table('metricas_por_matricula.csv',pd.DataFrame(groups))
    table('bootstrap_pareado_servicios.csv',pd.DataFrame(boots))
    figures(frame)
    reference=frame.loc[frame.modelo.eq('C55_control')].set_index('periodo')
    adoption={}
    for name in MODELS:
        cand=frame.loc[frame.modelo.eq(name)].set_index('periodo')
        adoption[name]=all(cand.loc[str(t),'RMSE_pp']<reference.loc[str(t),'RMSE_pp'] and
            cand.loc[str(t),'MAE_pp']<=reference.loc[str(t),'MAE_pp'] and
            cand.loc[str(t),'RMSE_ceros_pp']<=reference.loc[str(t),'RMSE_ceros_pp'] for t in YEARS)
    pooled=frame.loc[frame.periodo.eq('2021–2023 conjunto')]
    best=pooled.sort_values('R2',ascending=False).iloc[0]
    summary={'sin_2024':True,'n_por_receta':219950,'respuestas_modificadas':0,'filas_eliminadas':0,
        'cumple_regla_conjunta_cada_anio':adoption,'mayor_R2_conjunto_solo_descriptivo':best.modelo,
        'R2_mayor':float(best.R2),'resultados_conjuntos':pooled.to_dict('records'),
        'evaluacion':'Retrospectiva; años ya explorados. SIAGIE edición2025; no certifica disponibilidad prospectiva.'}
    put('resumen_resultados_usuario.json',summary)
    # Casos elegidos por propiedades de los datos; nunca por error de un modelo.
    sample=[]
    for year,(base,_) in list(yearly.items())[:3]:
        zeros=base.loc[base[D].eq(0)].copy()
        for label,mask in [('N_hasta5',zeros[N].le(5)),('N_mayor100',zeros[N].gt(100))]:
            g=zeros.loc[mask]
            chosen=g.sample(min(10,len(g)),random_state=271126).copy()
            chosen['motivo_muestra']=label;sample.append(chosen)
    cases=pd.concat(sample,ignore_index=True)[['fila_csv','cod_mod','anexo','dsc_grado',YEAR,N,D,'motivo_muestra']]
    table('casos_ceros_para_validar_seguimiento.csv',cases)
    request='''SOLICITUD PREPARADA PARA VALIDAR SEGUIMIENTO; NO ENVIADA

Fuente responsable: Unidad de Estadística, MINEDU. Contacto publicado en los metadatos: estadistica07@minedu.gob.pe.
Se adjunta una selección de60 casos (o el número disponible) con deserción agregada cero en2021–2023, seleccionados por tamaño de matrícula y semilla fija, independientemente del error de los modelos.
Se solicita una tabla de seguimiento con identificador seudónimo estable, año, código modular, anexo, nivel, grado, fecha/corte de matrícula y retorno al sistema educativo en t+1, incluyendo traslados a otros servicios. Se necesitan las reglas de exclusión por fallecimiento y conclusión de quinto, y el tratamiento de promoción guiada2020–2022.
No se requieren nombres, DNI o domicilios. Debe documentarse si ausencia del registro significa no retorno verificado o falta de cobertura. Los archivos públicos agregados no permiten esa comprobación individual.
Hasta obtener esa evidencia se conservan todos los ceros y etiquetas originales.
'''
    (OUT/'SOLICITUD_SEGUIMIENTO_CEROS.txt').write_text(request,encoding='utf-8')
    report=f'''APORTE DE EDAD Y CONTEXTO HISTÓRICO — PRUEBA2021–2023

RESULTADO
Mayor R2 conjunto en esta comparación: {best.modelo}, R2={best.R2:.6f}.
La elección por R2 es descriptiva; la regla de adopción exige menor RMSE, MAE no mayor y RMSE ceros no mayor en cada año.
Cumplimiento de esa regla: {json.dumps(adoption,ensure_ascii=False)}.
Se mantuvieron todas las219950 filas por receta, las respuestas originales y el presupuesto de425árboles. Se entrenaron9modelos nuevos y se reutilizaron3controles C55. No se utilizó2024.

DATOS Y HALLAZGOS
Se descargaron los9archivos censales públicos2015–2023 y sus diccionarios, y los CSV SIAGIE2021–2023 con diccionario y metadatos. El SIAGIE coincide exactamente en matrícula total por servicio en todos los servicios evaluados de los tres años; esta coincidencia no prueba retorno individual en t+1.
En Censo2022–2023, C201 de Secundaria recoge turnos, no edades. No se interpretaron01/02/03 como años de edad. Se utilizó Censo2015–2020 para edad del servicio y SIAGIE2021–2023 después. El solapamiento2021 muestra diferencias entre cortes: consultar concordancia_censo_siagie_2021.json. No se calibró un puente a partir de etiquetas de prueba ni se forzaron conteos a coincidir.
Las edades censales se conservaron como intervalos cuando corresponde; las proporciones≤12,≥16,≥18,≥20 no requieren inventar edades puntuales en intervalos25–29,40+yotros. Edad vacía/cero en SIAGIE se conserva en la matrícula total y se refleja en la fracción de edad conocida.
Extraedad: proporción con edad al menos2años superior a12,13,14,15,16, según grado. El umbral1año es un rezago adicional exploratorio. Se usa la última composición observada del mismo grado estrictamente anterior; no se simulan estudiantes individuales ni se actualiza su edad artificialmente. Para2023 la composición censal previa por grado suele ser de2021: se incluye la brecha.
Territorio, gestión y área provienen de los archivos censales anuales, de un año estrictamente anterior. Los códigos de departamento/provincia/distrito son categorías, no magnitudes. No se usó geografía del padrón2025 como si fuera histórica. AREA_SIG, AREA_MED y AREA_CENSO conservan categorías diferenciadas.
El origen anual y las fechas internas de los ZIP aportan trazabilidad; no certifican toda disponibilidad de publicación. SIAGIE es edición2025: el contraste es retrospectivo, no validación prospectiva de la versión.

MÉTODO
Misma pérdida cross_entropy, peso raízN normalizado,425árboles,15hojas, tasa.04, mínimo100por hoja, L2=20, fracción de columnas.8, semilla42,2hilos. Sin eval_set ni selección de iteraciones con2021–2023. La receta C62 añade contexto anterior; C73 añade edad/cobertura previas; C78 añade composición de edad contemporánea. No se usan Aprobado, Desaprobado, PromocionGuiada, Retirado o Fallecido contemporáneos como X.
Vocabularios categóricos aprendidos en entrenamiento; nuevas categorías se tratan como ausentes. Faltante territorial explícito; faltantes numéricos nativos de LightGBM. Se verificó la invariancia ante cambio de respuestas evaluadas y la recarga exacta de modelos.

MÉTRICAS (ERRORES EN PUNTOS PORCENTUALES)
{frame[['modelo','periodo','n','R2','RMSE_pp','MAE_pp','RMSE_ceros_pp','SD_pred_ceros_pp','RMSE_positivos_pp']].to_string(index=False)}

INCERTIDUMBRE Y CEROS
bootstrap_pareado_servicios.csv contiene1000réplicas por servicio educativo, conservando juntos sus grados y años, para diferencias de R2,RMSE,MAE y RMSE en ceros. Son intervalos condicionales a los ajustes; no incluyen incertidumbre de selección/reentrenamiento, efectos comunes anuales o corrección por comparaciones múltiples. Estos años ya estaban explorados; no constituyen un nuevo holdout independiente.
MSE en ceros=media(predicción en ceros)^2+varianza(predicción en ceros), identidad comprobada en cada receta. Esta descomposición descriptiva no demuestra sesgo causal ni implica que toda predicción positiva sobre un cero observado sea incorrecta como media condicional.
Se informa el error por tamaño de matrícula y el error ponderado por alumnos por separado. Cambiar pesos o agregar grados modifica la pregunta y no se presenta como una mejora directamente comparable.

VERIFICACIÓN DE ETIQUETAS PENDIENTE
El dataset público SIAGIE está agregado por servicio, edad y discapacidad; no incluye grado ni un identificador longitudinal. Sus estados finales no equivalen a no retorno en t+1. Permite contrastar matrícula/retiros y añadir contexto, pero no confirmar individualmente los ceros de deserción.
Se entrega casos_ceros_para_validar_seguimiento.csv y SOLICITUD_SEGUIMIENTO_CEROS.txt para consulta a la fuente; no se envió ningún mensaje. No se corrigieron ni imputaron etiquetas, ni se eliminaron ceros, casos extremos o filas por el error de un modelo.

BIBLIOGRAFÍA APLICADA
'''
    for ref in protocol['bibliografia']:report+=f"{ref['titulo']}. {ref.get('anio','')}. {ref['url']}\nAplicación: {ref['aplica']}\n\n"
    report+='Los diccionarios y archivos originales descargados conservan sus SHA256 y URL en ampliacion_fuentes_20261127. Las tablas de códigos y las páginas relevantes de los diccionarios se conservaron para revisar la armonización.\n'
    (OUT/'INFORME_EDAD_CONTEXTO.txt').write_text(report,encoding='utf-8')
    for rel,expected in protocol['originales'].items():assert sha(ROOT/rel)==expected
    files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest_sha256.json'}
    put('manifest_sha256.json',{'archivos':files,'fuentes_originales':protocol['originales'],
        'fuentes_nuevas':{str(p.relative_to(ROOT)):sha(p) for p in sorted(SOURCES.rglob('*')) if p.is_file() and p.suffix not in ['.part']}})
    put('estado_entrega.json',{'estado':'evaluacion_completa','modelos_nuevos':9,'predicciones_anuales':12,'sin_2024':True,
        'originales_intactos':True,'ceros_reetiquetados':0})
    # El estado se incluye tras escribirlo; manifest no se incluye a sí mismo.
    manifest=json.loads((OUT/'manifest_sha256.json').read_text(encoding='utf-8'))
    manifest['archivos']['estado_entrega.json']=sha(OUT/'estado_entrega.json')
    put('manifest_sha256.json',manifest)
    print(pooled[['modelo','R2','RMSE_pp','MAE_pp','RMSE_ceros_pp']].to_string(index=False),flush=True)
    print(json.dumps(summary,ensure_ascii=True),flush=True)


if __name__=='__main__':evaluate()
