"""Correlaciones descriptivas y gráficos del objetivo binario agregado."""
import sys
import gc

sys.dont_write_bytecode=True

import numpy as np
import pandas as pd
from scipy.stats import spearmanr,chi2_contingency

from comun_mejora import OUT,OLD,LABEL,YEAR,LEVELS,CANONICAL,label,load_matrix,save_csv,save_json


def correlation_table(data,features):
    rows=[]
    for c in features:
        valid=data[c].notna()&data[LABEL].notna()
        x,y=data.loc[valid,c].to_numpy(float),data.loc[valid,LABEL].to_numpy(float)
        if len(x)<3 or np.unique(x).size<2 or np.unique(y).size<2:
            pearson,spearman=np.nan,np.nan
        else:
            pearson=float(np.corrcoef(x,y)[0,1])
            spearman=float(spearmanr(x,y).statistic)
        rows.append(dict(variable=c,etiqueta=label(c),n_pares=int(valid.sum()),Pearson=pearson,Spearman=spearman,
                         faltantes_pct=100*(1-valid.mean())))
    return pd.DataFrame(rows)


def categorical(data,cats):
    summaries,levels=[],[]
    for c in cats:
        s=data[c].astype("string").fillna("SIN_DATO")
        tab=pd.crosstab(s,data[LABEL]).reindex(columns=[0,1],fill_value=0)
        value=np.nan
        if len(tab)>1:
            chi2=chi2_contingency(tab.to_numpy(),correction=False).statistic
            value=float(np.sqrt(chi2/tab.to_numpy().sum()))
        summaries.append(dict(variable=c,etiqueta=label(c),n=len(data),categorias=len(tab),V_Cramer=value))
        for category,row in tab.iterrows():
            levels.append(dict(variable=c,etiqueta=label(c),categoria=str(category),n=int(row.sum()),
                               grupos_con_desercion=int(row[1]),fraccion_con_desercion=float(row[1]/row.sum())))
    return pd.DataFrame(summaries),pd.DataFrame(levels)


def run():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"savefig.facecolor":"white"})
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"figuras").mkdir(exist_ok=True)
    target_vectors={}
    for pop in LEVELS:
        dest=OUT/pop
        dest.mkdir(exist_ok=True)
        data,blocks,cats=load_matrix(pop)
        train=data.loc[data[YEAR]<=2022]
        num=[c for c in blocks["completo"] if c not in cats]
        overall=correlation_table(train,num)
        overall["abs_Spearman"]=overall.Spearman.abs()
        overall=overall.sort_values("abs_Spearman",ascending=False)
        save_csv(overall,dest/"correlaciones_hasta_2022.csv")
        yearly=[]
        for year,g in train.groupby(YEAR):
            f=correlation_table(g,num);f.insert(0,"anio",int(year));yearly.append(f)
        save_csv(pd.concat(yearly,ignore_index=True),dest/"correlaciones_por_anio.csv")
        year2022=train.loc[train[YEAR].eq(2022)]
        current=correlation_table(year2022,num)
        save_csv(current.sort_values("Spearman",key=lambda s:s.abs(),ascending=False),dest/"correlaciones_2022.csv")
        cat,levels=categorical(train,[c for c in cats if c in blocks["completo"]])
        save_csv(cat.sort_values("V_Cramer",ascending=False),dest/"asociaciones_categoricas.csv")
        save_csv(levels,dest/"tasas_por_categoria.csv")
        target_vectors[pop]=current.set_index("variable").loc[CANONICAL,"Spearman"]
        values=year2022[CANONICAL+[LABEL]].corr(method="spearman")
        save_csv(values.rename_axis("variable").reset_index(),dest/"matriz_spearman_2022.csv")
        fig,ax=plt.subplots(figsize=(12.7,10.8))
        matrix=values.to_numpy()
        im=ax.imshow(matrix,cmap="RdBu_r",vmin=-1,vmax=1)
        names=[label(c) for c in values.columns]
        ax.set_xticks(range(len(names)),names,rotation=55,ha="right",fontsize=9)
        ax.set_yticks(range(len(names)),names,fontsize=9)
        for i in range(len(names)):
            for j in range(len(names)):
                v=matrix[i,j]
                ax.text(j,i,f"{v:.2f}" if np.isfinite(v) else "—",ha="center",va="center",fontsize=8,color="white" if abs(v)>.62 else "#222222")
        fig.colorbar(im,ax=ax,shrink=.7,label="Correlación Spearman")
        name="Secundaria" if pop=="secundaria" else "EBA avanzado"
        ax.set_title(f"{name} · correlación de variables y clase · 2022",loc="left",fontweight="bold",fontsize=14,pad=16)
        fig.text(.025,.015,"Pares con datos disponibles. Asociación descriptiva, sin interpretación causal. Clase: grupo con al menos un desertor.",fontsize=9,color="#444444")
        fig.tight_layout(rect=[0,.04,1,1])
        fig.savefig(dest/"matriz_correlacion_2022.png",dpi=170,bbox_inches="tight",pad_inches=.2)
        plt.close(fig)
        save_json(dest/"metadatos_correlacion.json",dict(filas_hasta2022=len(train),filas_2022=len(year2022),
            predictores_numericos=len(num),sin_D_actual_ni_tasa_actual_en_correlaciones=True,
            faltantes="Pares completos por variable; no se imputan ceros.",
            Pearson="Correlación punto-biserial al ser la clase binaria.",Spearman="Asociación monótona descriptiva.",
            categoricas="V de Cramér y frecuencias por categoría; sin codificación numérica arbitraria.",
            limitacion="Filas repetidas por servicio y varios años: no se informan p-valores i.i.d. ni causalidad."))
        print(pop,current.set_index("variable").loc[CANONICAL,["Spearman","Pearson"]].to_string(),flush=True)
        del data,train,year2022
        gc.collect()
    both=pd.DataFrame(target_vectors).loc[CANONICAL]
    save_csv(both.rename_axis("variable").reset_index(),OUT/"correlacion_objetivo_2022.csv")
    fig,ax=plt.subplots(figsize=(8.7,8.6))
    matrix=both.to_numpy()
    im=ax.imshow(matrix,cmap="RdBu_r",vmin=-1,vmax=1,aspect="auto")
    ax.set_xticks([0,1],["Secundaria","EBA avanzado"],fontsize=12)
    ax.set_yticks(range(len(CANONICAL)),[label(c) for c in CANONICAL],fontsize=10)
    for i in range(len(CANONICAL)):
        for j in range(2):
            ax.text(j,i,f"{matrix[i,j]:+.3f}",ha="center",va="center",fontsize=12,fontweight="bold",color="white" if abs(matrix[i,j])>.62 else "#222222")
    ax.set_title("Correlación con la clase de deserción\nSpearman · grupos educativos de 2022",loc="left",fontsize=15,fontweight="bold",pad=18)
    fig.colorbar(im,ax=ax,shrink=.72,label="ρ de Spearman")
    fig.text(.025,.015,"Clase 1: al menos un desertor. Correlación no implica causalidad ni importancia del modelo.",fontsize=9,color="#444444")
    fig.tight_layout(rect=[0,.045,1,1])
    fig.savefig(OUT/"figuras/01_correlaciones_objetivo_2022.png",dpi=180,bbox_inches="tight",pad_inches=.2)
    plt.close(fig)


if __name__=="__main__":
    run()
