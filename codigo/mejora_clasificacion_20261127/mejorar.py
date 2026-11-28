"""Búsqueda finita de mejora, comparación retrospectiva e importancia de variables."""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import sys
import time
from pathlib import Path

sys.dont_write_bytecode=True

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

from comun_mejora import (ROOT,OLD,OUT,ROW,YEAR,N,D,RATE,LABEL,SERVICE,LEVELS,COMPACT,
    label,load_matrix,recipes,fit_candidate,raw_score,raw_probability,calibrated,calibrate_fit,
    choose_macro_threshold,metrics,prediction_frame,read_json,save_json,save_csv,sha256,groups)
from comun_clasificacion import confusion_metrics


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def say(message):
    print(f"[{now()}] {message}",flush=True)


def read_predictions(path):
    return pd.read_csv(path,sep=";",dtype={c:"string" for c in SERVICE},float_precision="round_trip")


def directories():
    for pop in LEVELS:
        for folder in [OUT/pop,OUT/pop/"modelos/desarrollo",OUT/pop/"predicciones/desarrollo",OUT/pop/"figuras"]:
            folder.mkdir(parents=True,exist_ok=True)
    (OUT/"figuras").mkdir(parents=True,exist_ok=True)


def prepare():
    directories()
    if (OUT/"protocolo_mejora.json").exists():
        say("Se conserva el protocolo de mejora ya fijado.")
        return
    protected=[ROOT/"MANIFIESTO_ENTREGA.json",ROOT/"02_bases_procesadas/base_auditada_2015_2023.csv.gz",
               OLD/"manifest_sha256.json",OLD/"protocolo_antes_modelar.json"]
    protected+=list((ROOT/"03_codigo/clasificacion_secundaria_eba").glob("*.py"))
    for pop in LEVELS:
        protected+=[OLD/pop/"modelo_principal.joblib",OLD/pop/"matriz_clasificacion.csv.gz",
                    OLD/pop/"seleccion_fijada_antes_2023.json",OLD/pop/"metricas_evaluacion_2023.csv"]
    plan=dict(creado_utc=now(),objetivo="Mejorar clasificación agregada con menor redundancia, adaptación temporal y umbral equilibrado.",
        etiqueta="1 si D>0, 0 si D=0; mismas filas y etiquetas originales.",
        control="RandomForest_natural de la versión inicial; se reutilizan sus modelos y scores como referencia congelada.",
        candidatos={pop:recipes(pop) for pop in LEVELS},compacto=COMPACT,
        mezclas="Cada candidato nuevo se mezcla con el RF original, con pesos del control 0,25/0,50/0,75. Pesos fijados antes de nuevos ajustes.",
        desarrollo="2021 y 2022, entrenar solo con años anteriores. Secundaria desde 2015; EBA desde 2020.",
        seleccion="Mayor media anual AP 2021–2022; desempate AUC mayor, Brier menor, nombre. Incluye control; no adoptar un modelo peor en desarrollo.",
        calibracion="Sigmoide monótona solo sobre OOF 2022 de la receta seleccionada, para reducir mezcla de distribuciones anuales.",
        umbral="Máximo F1 macro (ambas clases) en OOF 2022, con sensibilidad mínima 0,50; empate más cercano a 0,5; puntos medios entre scores. No maximizar F1 positivo solamente.",
        comparacion_operativa="Comparar original publicado, control con nueva calibración/umbral y receta seleccionada. Distinguir cambio de umbral de mejora de ranking.",
        evaluacion="2023 retrospectivo: ya se observaron estos años. No constituye una nueva prueba independiente. No cambiar selección ni umbral con resultados 2023.",
        explicacion="Correlaciones en datos hasta 2022, por año y tabla principal 2022. Permutación del modelo final en muestra estratificada de 2023, posterior a selección; no se realimenta la búsqueda.",
        correlacion="Pearson/punto-biserial y Spearman con pares disponibles; V de Cramér y tasas para categorías. No codificar infraestructura arbitrariamente, no p-valores i.i.d. ni efectos causales.",
        importancia="Caída de AP y AUC al permutar una variable (3 repeticiones) o un bloque (5). Hasta 12.000 filas estratificadas por grado/clase, solo para explicación. Métricas principales usan evaluación completa.",
        inferencia_importancia="Desviación entre permutaciones no es intervalo de confianza causal; variables correlacionadas pueden sustituirse. Permutar bloques preserva sus relaciones internas.",
        original_inmutable={str(p.relative_to(ROOT)):sha256(p) for p in protected},
        codigo_inicial={p.name:sha256(p) for p in Path(__file__).parent.glob("*.py")})
    save_json(OUT/"protocolo_mejora.json",plan)
    say("Protocolo de mejora fijado: cuatro candidatos nuevos, control y mezclas; sin modificar 2023 ni originales.")


def development(pop):
    path=OUT/pop/"seleccion_antes_evaluar_2023.json"
    if path.exists():
        say(f"Selección de {pop} ya fijada; se conserva.")
        return
    plan=read_json(OUT/"protocolo_mejora.json")
    data,blocks,cats=load_matrix(pop)
    blocks["compacto"]=COMPACT
    annual=[]
    definitions={"Control_RF":dict(tipo="control")}
    for year in [2021,2022]:
        train,val=data.loc[data[YEAR]<year],data.loc[data[YEAR].eq(year)]
        old=read_predictions(OLD/pop/f"predicciones/desarrollo/RandomForest_natural_{year}.csv.gz").set_index(ROW).loc[val.index]
        assert np.array_equal(old[LABEL],val[LABEL])
        control=old.prob_sin_calibrar.to_numpy()
        save_csv(prediction_frame(val,control,control,.5,"Control_RF","desarrollo"),OUT/pop/f"predicciones/desarrollo/Control_RF_{year}.csv.gz")
        annual.append(dict(modelo="Control_RF",anio=year,**metrics(val[LABEL],control)))
        for recipe in plan["candidatos"][pop]:
            name=recipe["id"]
            model_path=OUT/pop/f"modelos/desarrollo/{name}_{year}.joblib"
            start=time.monotonic()
            if model_path.exists():
                model=joblib.load(model_path)
            else:
                model=fit_candidate(recipe,train,blocks,cats)
                joblib.dump(model,model_path,compress=3)
            p=raw_probability(model,val)
            save_csv(prediction_frame(val,p,p,.5,name,"desarrollo"),OUT/pop/f"predicciones/desarrollo/{name}_{year}.csv.gz")
            result=metrics(val[LABEL],p)
            annual.append(dict(modelo=name,anio=year,segundos=round(time.monotonic()-start,2),**result))
            definitions[name]=dict(tipo="simple",candidato=name)
            for weight in [.25,.5,.75]:
                combo=f"Mezcla_{name}_control{int(100*weight)}"
                mixed=weight*control+(1-weight)*p
                definitions[combo]=dict(tipo="mezcla",candidato=name,peso_control=weight)
                annual.append(dict(modelo=combo,anio=year,**metrics(val[LABEL],mixed)))
                save_csv(prediction_frame(val,mixed,mixed,.5,combo,"desarrollo"),OUT/pop/f"predicciones/desarrollo/{combo}_{year}.csv.gz")
            save_csv(pd.DataFrame(annual),OUT/pop/"metricas_desarrollo_por_anio.csv")
            say(f"{pop} {year} {name}: AP={result['AP']:.4f}, AUC={result['ROC_AUC']:.4f}; {time.monotonic()-start:.1f}s")
            del model
            gc.collect()
    scores=pd.DataFrame(annual).groupby("modelo",as_index=False).agg(AP_media=("AP","mean"),AUC_media=("ROC_AUC","mean"),Brier_medio=("Brier","mean"))
    scores=scores.sort_values(["AP_media","AUC_media","Brier_medio","modelo"],ascending=[False,False,True,True],kind="stable")
    save_csv(scores,OUT/pop/"comparacion_desarrollo.csv")
    selected=scores.iloc[0].modelo
    definitions_to_save={k:definitions[k] for k in [selected,"Control_RF"]}
    calibration,threshold={},{}
    for name in definitions_to_save:
        f=read_predictions(OUT/pop/f"predicciones/desarrollo/{name}_2022.csv.gz")
        assert set(f[YEAR])=={2022}
        calibration[name]=calibrate_fit(f[LABEL],f.prob_sin_calibrar)
        calibration[name]["metodo"]="Sigmoide monótona sobre logit de probabilidades OOF 2022"
        p=calibrated(f.prob_sin_calibrar,calibration[name])
        threshold[name]=choose_macro_threshold(f[LABEL],p)
    save_json(path,dict(fijado_utc=now(),seleccionado=selected,definiciones=definitions_to_save,
                       calibradores=calibration,umbrales=threshold,anios_calibracion_umbral=[2022],
                       recetas=plan["candidatos"][pop],criterio=plan["seleccion"],evaluacion_2023_iniciada_al_fijar=False))
    say(f"{pop}: receta fijada {selected}; umbral macro-F1 {threshold[selected]:.4f}.")


def final_bundle(pop,definition,train,blocks,cats):
    if definition["tipo"]=="control":
        return dict(tipo="simple",componente=joblib.load(OLD/pop/"modelo_principal.joblib"))
    recipe=next(r for r in read_json(OUT/"protocolo_mejora.json")["candidatos"][pop] if r["id"]==definition["candidato"])
    path=OUT/pop/f"modelo_componente_{recipe['id']}.joblib"
    if path.exists():
        component=joblib.load(path)
    else:
        component=fit_candidate(recipe,train,blocks,cats)
        joblib.dump(component,path,compress=3)
    if definition["tipo"]=="simple":
        return dict(tipo="simple",componente=component)
    old=joblib.load(OLD/pop/"modelo_principal.joblib")
    return dict(tipo="mezcla",componentes=[old,component],pesos=[definition["peso_control"],1-definition["peso_control"]])


def evaluate(pop):
    data,blocks,cats=load_matrix(pop)
    blocks["compacto"]=COMPACT
    train,val=data.loc[data[YEAR]<2023],data.loc[data[YEAR].eq(2023)]
    selection=read_json(OUT/pop/"seleccion_antes_evaluar_2023.json")
    chosen=selection["seleccionado"]
    original=read_predictions(OLD/pop/"predicciones_modelo_principal_2023.csv.gz").set_index(ROW).loc[val.index]
    assert np.array_equal(original[LABEL],val[LABEL]) and np.array_equal(original[N],val[N])
    oldraw=original.prob_sin_calibrar.to_numpy()
    control_prob=calibrated(oldraw,selection["calibradores"]["Control_RF"])
    rows=[dict(version="Original_publicado",modelo="RandomForest_natural",**metrics(val[LABEL],original.prob_grupo_con_desercion,float(original.umbral.iloc[0]))),
          dict(version="Control_nuevo_umbral",modelo="Control_RF",**metrics(val[LABEL],control_prob,selection["umbrales"]["Control_RF"]))]
    path=OUT/pop/"modelo_mejorado.joblib"
    if path.exists():
        bundle=joblib.load(path)
    else:
        bundle=final_bundle(pop,selection["definiciones"][chosen],train,blocks,cats)
        bundle.update(calibracion=selection["calibradores"][chosen],umbral=selection["umbrales"][chosen],
                      poblacion=pop,seleccion=chosen,objetivo="Grupo servicio×grado×año con D>0",
                      alcance="Nueva comparación retrospectiva sobre 2023 ya inspeccionado; no holdout externo.")
        joblib.dump(bundle,path,compress=3)
    raw=raw_score(bundle,val)
    p=calibrated(raw,bundle["calibracion"])
    check=calibrated(raw_score(joblib.load(path),val.drop(columns=[D,RATE,LABEL])),bundle["calibracion"])
    assert np.allclose(p,check,rtol=0,atol=1e-12)
    result=metrics(val[LABEL],p,bundle["umbral"])
    rows.append(dict(version="Seleccionado_mejora",modelo=chosen,**result))
    rows.append(dict(version="Seleccionado_umbral_0.5",modelo=chosen,**metrics(val[LABEL],p,.5)))
    save_csv(pd.DataFrame(rows),OUT/pop/"comparacion_2023.csv")
    save_csv(prediction_frame(val,raw,p,bundle["umbral"],chosen,"retrospectiva_2023"),OUT/pop/"predicciones_mejoradas_2023.csv.gz")
    say(f"{pop} mejora 2023: {chosen}; AP={result['AP']:.4f}, AUC={result['ROC_AUC']:.4f}, precisión={result['precision']:.4f}, sensibilidad={result['sensibilidad']:.4f}, F1 macro={result['F1_macro']:.4f}")
    return data,bundle


def active_features(bundle):
    components=[bundle["componente"]] if bundle["tipo"]=="simple" else bundle["componentes"]
    return list(dict.fromkeys(c for b in components for c in b["predictores"]))


def importance(pop):
    data,_,_=load_matrix(pop)
    val=data.loc[data[YEAR].eq(2023)]
    model=joblib.load(OUT/pop/"modelo_mejorado.joblib")
    features=active_features(model)
    if len(val)>12000:
        strata=val.grado_num.astype(str)+":"+val[LABEL].astype(str)
        ix,_=next(StratifiedShuffleSplit(n_splits=1,train_size=12000,random_state=42).split(val,strata))
        sample=val.iloc[ix].copy()
    else:
        sample=val.copy()
    save_csv(sample[[ROW,*SERVICE,YEAR,"grado_num",LABEL]],OUT/pop/"muestra_importancia.csv")
    y=sample[LABEL].to_numpy()
    base=raw_score(model,sample)
    ap,auc=average_precision_score(y,base),roc_auc_score(y,base)
    rng=np.random.default_rng(42)
    individual=[]
    for i,c in enumerate(features,1):
        scores=[]
        for repeat in range(3):
            shuffled=sample.copy()
            shuffled[c]=sample[c].iloc[rng.permutation(len(sample))].to_numpy()
            p=raw_score(model,shuffled)
            scores.append((ap-average_precision_score(y,p),auc-roc_auc_score(y,p)))
        vals=np.asarray(scores)
        individual.append(dict(variable=c,etiqueta=label(c),caida_AP=float(vals[:,0].mean()),SD_AP=float(vals[:,0].std(ddof=1)),caida_AUC=float(vals[:,1].mean()),repeticiones=3,n=len(sample)))
        if i%8==0 or i==len(features):
            save_csv(pd.DataFrame(individual).sort_values("caida_AP",ascending=False),OUT/pop/"importancia_permutacion_variables.csv")
            say(f"Importancia {pop}: {i}/{len(features)} variables.")
    grouped=[]
    for name,columns in groups(features).items():
        scores=[]
        for repeat in range(5):
            perm=rng.permutation(len(sample))
            shuffled=sample.copy()
            for c in columns:
                shuffled[c]=sample[c].iloc[perm].to_numpy()
            p=raw_score(model,shuffled)
            scores.append((ap-average_precision_score(y,p),auc-roc_auc_score(y,p)))
        vals=np.asarray(scores)
        grouped.append(dict(bloque=name,variables=", ".join(columns),caida_AP=float(vals[:,0].mean()),SD_AP=float(vals[:,0].std(ddof=1)),caida_AUC=float(vals[:,1].mean()),repeticiones=5,n=len(sample)))
    save_csv(pd.DataFrame(grouped).sort_values("caida_AP",ascending=False),OUT/pop/"importancia_permutacion_bloques.csv")
    save_json(OUT/pop/"metadatos_importancia.json",dict(n=len(sample),n_evaluacion_completa=len(val),AP_base=float(ap),AUC_base=float(auc),
        anio=2023,muestra_solo_explicacion=True,modelo=selection_name(pop),
        precaucion="Descriptivo del modelo fijado; sin causalidad. SD refleja permutaciones, no IC. Correlacionadas pueden sustituirse; bloque conserva relaciones internas."))


def selection_name(pop):
    return read_json(OUT/pop/"seleccion_antes_evaluar_2023.json")["seleccionado"]


def comparison_bootstrap(pop):
    from estudio_clasificacion import ranking_stats
    new=read_predictions(OUT/pop/"predicciones_mejoradas_2023.csv.gz").sort_values(ROW)
    old=read_predictions(OLD/pop/"predicciones_modelo_principal_2023.csv.gz").set_index(ROW).loc[new[ROW]]
    y=new[LABEL].to_numpy(int)
    codes,service=pd.factorize(new.cod_mod.astype(str)+":"+new.anexo.astype(str),sort=True)
    prepared={}
    for name,frame in [("Mejora",new),("Original",old)]:
        p=frame.prob_grupo_con_desercion.to_numpy()
        t=float(frame.umbral.iloc[0]);pred=p>=t
        order=np.argsort(-p,kind="stable");ends=np.flatnonzero(np.r_[p[order][1:]!=p[order][:-1],True])
        cells=[np.bincount(codes,weights=m.astype(float),minlength=len(service)) for m in [(y==0)&~pred,(y==0)&pred,(y==1)&~pred,(y==1)&pred]]
        prepared[name]=(p,t,order,ends,cells)
        a,u=ranking_stats(y,p,np.ones(len(y)))
        assert abs(a-average_precision_score(y,p))<1e-12 and abs(u-roc_auc_score(y,p))<1e-12
    rng=np.random.default_rng(42);records=[]
    for repeat in range(1000):
        counts=rng.multinomial(len(service),np.full(len(service),1/len(service)));w=counts[codes]
        for name,(p,t,order,ends,cells) in prepared.items():
            tn,fp,fn,tp=[np.dot(counts,c) for c in cells]
            score=confusion_metrics(tn,fp,fn,tp)
            tp_curve=np.cumsum(w[order]*y[order])[ends].astype(float)
            fp_curve=np.cumsum(w[order]*(1-y[order]))[ends].astype(float)
            precision=np.divide(tp_curve,tp_curve+fp_curve,out=np.zeros_like(tp_curve),where=tp_curve+fp_curve>0)
            a=float(np.sum(precision*np.diff(np.r_[0,tp_curve]))/tp_curve[-1])
            u=float(np.trapezoid(np.r_[0,tp_curve/tp_curve[-1]],np.r_[0,fp_curve/fp_curve[-1]]))
            records.append(dict(version=name,replica=repeat,AP=a,ROC_AUC=u,**{k:score[k] for k in ["exactitud","exactitud_balanceada","precision","sensibilidad","F1","F1_macro"]}))
    boot=pd.DataFrame(records)
    a=boot.loc[boot.version.eq("Mejora")].set_index("replica")
    b=boot.loc[boot.version.eq("Original")].set_index("replica")
    actual=pd.read_csv(OUT/pop/"comparacion_2023.csv",sep=";").set_index("version")
    rows=[]
    for metric in ["AP","ROC_AUC","exactitud","exactitud_balanceada","precision","sensibilidad","F1","F1_macro"]:
        low,high=(a[metric]-b[metric]).quantile([.025,.975])
        rows.append(dict(metrica=metric,diferencia=actual.loc["Seleccionado_mejora",metric]-actual.loc["Original_publicado",metric],IC95_inferior=low,IC95_superior=high,servicios=len(service),replicas=1000))
    save_csv(pd.DataFrame(rows),OUT/pop/"bootstrap_diferencias_vs_original.csv")
    save_csv(boot,OUT/pop/"bootstrap_replicas.csv.gz")


def plots_and_report(pop):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
    title="Secundaria" if pop=="secundaria" else "EBA avanzado"
    table=pd.read_csv(OUT/pop/"comparacion_2023.csv",sep=";")
    selected=table.loc[table.version.eq("Seleccionado_mejora")].iloc[0]
    original=table.loc[table.version.eq("Original_publicado")].iloc[0]
    perm=pd.read_csv(OUT/pop/"importancia_permutacion_variables.csv",sep=";")
    joint=pd.read_csv(OUT/pop/"importancia_permutacion_bloques.csv",sep=";")
    fig,axes=plt.subplots(1,2,figsize=(13.2,6.4))
    for ax,frame,namecol,n in [(axes[0],perm,"etiqueta",10),(axes[1],joint,"bloque",8)]:
        f=frame.head(n).sort_values("caida_AP")
        ax.barh(f[namecol],100*f.caida_AP,xerr=100*f.SD_AP,color="#26748A",capsize=3)
        ax.axvline(0,color="#777777",lw=.7)
        ax.set_xlabel("Caída de AP al permutar (puntos)")
    axes[0].set_title("Variables individuales",loc="left",fontweight="bold")
    axes[1].set_title("Bloques de variables relacionadas",loc="left",fontweight="bold")
    fig.suptitle(f"{title} · aportes predictivos del modelo fijado",x=.025,ha="left",fontsize=15,fontweight="bold")
    explanation=read_json(OUT/pop/"metadatos_importancia.json")
    count=f"{explanation['n']:,}".replace(",",".")
    fig.text(.025,.015,f"Permutaciones: {count} grupos de 2023. Barras: media ± SD entre permutaciones; no efectos causales ni IC.",fontsize=9,color="#444444")
    fig.tight_layout(rect=[0,.05,1,.94])
    fig.savefig(OUT/pop/"figuras/02_importancia_variables.png",dpi=180,bbox_inches="tight",pad_inches=.2)
    plt.close(fig)
    corr=pd.read_csv(OUT/pop/"correlaciones_2022.csv",sep=";").sort_values("Spearman",key=lambda s:s.abs(),ascending=False)
    candidates=pd.read_csv(OUT/pop/"comparacion_desarrollo.csv",sep=";")
    diff=pd.read_csv(OUT/pop/"bootstrap_diferencias_vs_original.csv",sep=";")
    fields=["version","modelo","ROC_AUC","AP","exactitud","exactitud_balanceada","precision","sensibilidad","F1","F1_macro","umbral"]
    summary=dict(poblacion=pop,seleccionado=selected.modelo,
                 original={k:float(original[k]) for k in fields if k not in ["version","modelo"]},
                 mejora={k:float(selected[k]) for k in fields if k not in ["version","modelo"]},
                 variacion={k:float(selected[k]-original[k]) for k in ["ROC_AUC","AP","exactitud","exactitud_balanceada","precision","sensibilidad","F1","F1_macro"]},
                 resultado_retrospectivo=True)
    save_json(OUT/pop/"resumen_mejora.json",summary)
    text=f"""MEJORA DE CLASIFICACIÓN Y EXPLICACIÓN — {title}
Fecha: 27/11/2026. Cierre UTC {now()}.

RESULTADOS
Se seleccionó {selected.modelo} con AP media de validación 2021–2022. Se calibra y elige umbral exclusivamente con OOF 2022.
{table[fields].to_string(index=False,float_format=lambda x:f'{x:.6f}')}
Original_publicado conserva íntegramente el modelo y umbral de la versión inicial.
Control_nuevo_umbral usa exactamente el mismo ranking RF con calibración y umbral nuevos: separa mejora del punto de decisión de mejora del estimador.
Seleccionado_mejora sigue la receta fijada en desarrollo; su posición en 2023 no modifica la elección.
El F1 macro considera ambas clases; no equivale al F1 positivo. Sensibilidad mínima 0,50 se exige en desarrollo, no se garantiza sobre años futuros.

SELECCIÓN EN DESARROLLO
{candidates.to_string(index=False,float_format=lambda x:f'{x:.6f}')}

CORRELACIÓN CON LA CLASE (2022, SIN PREDICTORES DEL DESENLACE ACTUAL)
Primeras 15 asociaciones numéricas por |Spearman|. Pearson es punto-biserial con la clase 0/1.
{corr[['etiqueta','n_pares','Pearson','Spearman','faltantes_pct']].head(15).to_string(index=False,float_format=lambda x:f'{x:.4f}')}
Las tablas completas incluyen los años previos y cada año por separado; la figura resumida usa 2022 para no confundir tendencia anual con asociación dentro del año.
Las categorías se presentan con V de Cramér y tasas por nivel; no se asigna un orden numérico arbitrario a infraestructura o gestión.
Los faltantes se excluyen por pares para correlación. No son ceros. No se publican p-valores i.i.d. porque se repiten servicios y años.

IMPORTANCIA DEL MODELO FINAL POR PERMUTACIÓN
{perm.head(15).to_string(index=False,float_format=lambda x:f'{x:.6f}')}
AP baja al alterar una variable: el modelo depende predictivamente de ella. No es un coeficiente causal ni porcentaje de deserción atribuible a esa variable.
Variables correlacionadas pueden sustituirse y aparentar importancia individual baja.

IMPORTANCIA CONJUNTA DE BLOQUES
{joint[['bloque','caida_AP','SD_AP','caida_AUC','n','repeticiones']].to_string(index=False,float_format=lambda x:f'{x:.6f}')}
En cada bloque se aplica la misma permutación a sus columnas. Se conservan relaciones internas del bloque, aunque se rompen relaciones con otros bloques: interpretación diagnóstica, no intervención realista.
La desviación estándar es variabilidad entre permutaciones; no un intervalo de confianza de la importancia.
La muestra de hasta 12.000 filas solo acelera explicación. Todas las métricas principales de 2023 usan todas las filas originales.
La explicación se calcula después de fijar el modelo; no retroalimenta los ajustes ni la selección de variables.

INCERTIDUMBRE DE LA COMPARACIÓN VS ORIGINAL
{diff.to_string(index=False,float_format=lambda x:f'{x:.6f}')}
1.000 réplicas pareadas por servicio, manteniendo sus grados juntos. Condicional a estos ajustes: no selección, reentrenamiento, shocks anuales ni corrección por comparaciones múltiples.

LÍMITES E INTERPRETACIÓN
2023 ya fue analizado en estudios previos: esta es una mejora retrospectiva y no prueba independiente nueva. Confirmación exige una cohorte compatible con etiqueta completa o evaluación prospectiva.
Correlación, importancia predictiva y efecto causal son conceptos distintos. No afirmar que cambiar una variable reduzca deserción a partir de estas tablas.
La matrícula puede elevar la probabilidad de al menos un caso por tamaño del grupo. No se interpreta como mayor riesgo de cada estudiante.
El indicador es D>0 por servicio×grado×año. No se transforma la respuesta ni se borra casos para mejorar métricas.
Se conservan las reglas de egreso/promoción de la fuente. Los desenlaces t−1 se cierran con retorno en t; su disponibilidad histórica antes de la alerta no está certificada.
No hay p-valores causales, diagnóstico individual ni equivalencia entre probabilidad del grupo y porcentaje D/N.

ARCHIVOS
modelo_mejorado.joblib y predicciones_mejoradas_2023.csv.gz: receta seleccionada y predicción.
comparacion_2023.csv: original, control con nuevo umbral y receta nueva, incluido umbral 0,5.
correlaciones_2022.csv, correlaciones_por_anio.csv y matriz_correlacion_2022.png.
importancia_permutacion_variables.csv e importancia_permutacion_bloques.csv: tablas de explicación.

FUENTES
scikit-learn, permutation importance: https://scikit-learn.org/stable/modules/permutation_importance.html
scikit-learn, validación temporal: https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-of-time-series-data
SciPy, Spearman: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
"""
    (OUT/pop/"INFORME_MEJORA_Y_VARIABLES.txt").write_text(text,encoding="utf-8-sig")
    return summary


def close():
    plan=read_json(OUT/"protocolo_mejora.json")
    failures=[name for name,digest in plan["original_inmutable"].items() if sha256(ROOT/name)!=digest]
    assert not failures,failures
    summaries={pop:read_json(OUT/pop/"resumen_mejora.json") for pop in LEVELS}
    save_json(OUT/"resumen_ambas_poblaciones.json",summaries)
    comparisons=pd.concat([pd.read_csv(OUT/pop/"comparacion_2023.csv",sep=";").assign(poblacion=pop) for pop in LEVELS],ignore_index=True)
    save_csv(comparisons,OUT/"comparacion_ambas_poblaciones_2023.csv")
    save_json(OUT/"verificacion_final.json",dict(correcto=True,terminado_utc=now(),originales_intactos=True,
              etiquetas_y_filas_conservadas=True,modelos_recargados_sin_etiquetas_actuales=True,
              seleccion_y_umbral_solo_desarrollo=True,correlaciones_sin_desercion_actual_como_X=True))
    save_json(OUT/"manifest_sha256.json",dict(archivos={str(p.relative_to(OUT)):{"bytes":p.stat().st_size,"sha256":sha256(p)} for p in OUT.rglob("*") if p.is_file() and p.name!="manifest_sha256.json"}))
    say("Mejora, correlaciones e importancias terminadas. Originales intactos.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etapa",choices=["preparar","desarrollo","evaluar","importancia","informar","cerrar","todo"],default="todo")
    parser.add_argument("--poblacion",choices=["secundaria","eba","ambas"],default="ambas")
    args=parser.parse_args();pops=["eba","secundaria"] if args.poblacion=="ambas" else [args.poblacion]
    with threadpool_limits(limits=2):
        if args.etapa in ["preparar","todo"]:
            prepare()
        for pop in pops:
            if args.etapa in ["desarrollo","todo"]:
                development(pop)
            if args.etapa in ["evaluar","todo"]:
                evaluate(pop)
            if args.etapa in ["importancia","todo"]:
                importance(pop)
            if args.etapa in ["informar","todo"]:
                comparison_bootstrap(pop)
                plots_and_report(pop)
            gc.collect()
        if args.etapa=="cerrar" or (args.etapa=="todo" and args.poblacion=="ambas"):
            close()
