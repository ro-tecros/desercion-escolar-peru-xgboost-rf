from pathlib import Path
import csv
import gzip
import math
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'resultados_modelamiento_s2/prueba_edad_contexto_20261127'
for path in sorted((OUT/'predicciones').glob('*.csv.gz')):
    n=sy=syy=sse=sae=nz=z2=0.
    with gzip.open(path,'rt',encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter=';'):
            y,p=float(r['tasa_desercion']),float(r['prediccion'])
            n+=1;sy+=y;syy+=y*y;sse+=(y-p)**2;sae+=abs(y-p)
            if y==0:nz+=1;z2+=p*p
    print(json.dumps({'archivo':path.name,'n':int(n),'R2':1-sse/(syy-sy*sy/n),
        'RMSE_pp':100*math.sqrt(sse/n),'MAE_pp':100*sae/n,'RMSE_ceros_pp':100*math.sqrt(z2/nz)}),flush=True)
