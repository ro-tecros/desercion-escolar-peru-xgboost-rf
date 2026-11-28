"""Reproducir predicciones guardadas; seleccionar la receta explícitamente."""
import argparse
import pandas as pd
from comun import RAIZ,ANIO,Y,N,D,cargar_base,cargar_modelo,predecir,contrato


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anio',type=int,choices=[2021,2022,2023],required=True)
    p.add_argument('--modelo',choices=list(contrato()['variables_por_modelo']),required=True)
    a=p.parse_args();data=cargar_base();val=data.loc[data[ANIO].eq(a.anio)]
    values=predecir(cargar_modelo(a.anio,a.modelo),val,a.anio)
    result=val[['fila_csv','cod_mod','anexo','dsc_grado',ANIO,Y,N,D]].copy();result['prediccion']=values
    folder=RAIZ/'04_resultados/recalculados';folder.mkdir(exist_ok=True)
    path=folder/f'{a.modelo}_{a.anio}.csv.gz'
    result.to_csv(path,sep=';',index=False,compression={'method':'gzip','compresslevel':1})
    print(path)
