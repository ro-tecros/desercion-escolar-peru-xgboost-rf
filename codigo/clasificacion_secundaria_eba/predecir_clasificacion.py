"""Aplicar un clasificador guardado a variables preparadas, sin necesitar etiquetas.

--entrada es un CSV separado por ;, con las X de contrato_variables.json.
La construcción de historia debe respetar las fechas de la nueva predicción.
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode=True

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from comun_clasificacion import OUT,raw_probability,calibrated,prediction_frame,save_csv,SERVICE


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--poblacion",choices=["secundaria","eba"],required=True)
    p.add_argument("--entrada",type=Path,required=True)
    p.add_argument("--salida",type=Path,required=True)
    args=p.parse_args()
    bundle=joblib.load(OUT/args.poblacion/"modelo_principal.joblib")
    frame=pd.read_csv(args.entrada,sep=";",encoding="utf-8-sig",dtype={c:"string" for c in SERVICE+bundle["categoricas"]})
    missing=sorted(set(bundle["predictores"])-set(frame.columns))
    if missing:
        raise ValueError("Faltan variables del contrato: "+", ".join(missing))
    with threadpool_limits(limits=2):
        raw=raw_probability(bundle,frame)
        prob=calibrated(raw,bundle["calibracion"])
    result=prediction_frame(frame,raw,prob,bundle["umbral"],bundle["receta"]["id"],"datos_nuevos")
    args.salida.parent.mkdir(parents=True,exist_ok=True)
    save_csv(result,args.salida)
    print(f"{len(result)} grupos clasificados. Probabilidad de al menos un desertor por grupo. Salida: {args.salida}")


if __name__=="__main__":
    main()
