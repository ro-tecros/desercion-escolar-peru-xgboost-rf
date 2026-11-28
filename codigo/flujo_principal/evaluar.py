"""Recalcular las métricas puntuales de las predicciones incluidas."""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from comun import RAIZ,RESULTADOS,ANIO,Y,N,contrato


def metricas(frame):
    y=frame[Y].to_numpy(float);p=frame.prediccion.to_numpy(float);e=p-y;zero=y==0
    return {'n':len(y),'R2':r2_score(y,p),'RMSE_pp':100*np.sqrt(np.mean(e*e)),
        'MAE_pp':100*np.mean(np.abs(e)),'RMSE_ceros_pp':100*np.sqrt(np.mean(p[zero]**2))}


if __name__=='__main__':
    records=[]
    for name in contrato()['variables_por_modelo']:
        pieces=[]
        for year in [2021,2022,2023]:
            frame=pd.read_csv(RESULTADOS/f'predicciones/{name}_{year}.csv.gz',sep=';')
            pieces.append(frame);records.append({'modelo':name,'periodo':str(year),**metricas(frame)})
        records.append({'modelo':name,'periodo':'2021–2023 conjunto',**metricas(pd.concat(pieces))})
    result=pd.DataFrame(records);folder=RAIZ/'04_resultados/recalculados';folder.mkdir(exist_ok=True)
    result.to_csv(folder/'metricas_recalculadas.csv',sep=';',index=False,encoding='utf-8-sig')
    print(result.to_string(index=False))
