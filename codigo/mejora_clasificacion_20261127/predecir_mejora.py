"""Clasificar grupos nuevos con la receta mejorada, simple o mezclada.

Entrada: CSV separado por ; con las variables ya preparadas. La historia solo
puede contener información disponible en la fecha de la nueva predicción.
"""
import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from comun_mejora import OUT, SERVICE, raw_score, calibrated, prediction_frame, save_csv


def predict_frame(bundle, frame):
    components = [bundle["componente"]] if bundle["tipo"] == "simple" else bundle["componentes"]
    features = list(dict.fromkeys(c for b in components for c in b["predictores"]))
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError("Faltan variables preparadas: " + ", ".join(missing))
    with threadpool_limits(limits=2):
        raw = raw_score(bundle, frame)
        prob = calibrated(raw, bundle["calibracion"])
    return prediction_frame(frame, raw, prob, bundle["umbral"], bundle["seleccion"], "datos_nuevos")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poblacion", choices=["secundaria", "eba"], required=True)
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--salida", type=Path, required=True)
    args = parser.parse_args()
    bundle = joblib.load(OUT / args.poblacion / "modelo_mejorado.joblib")
    components = [bundle["componente"]] if bundle["tipo"] == "simple" else bundle["componentes"]
    cats = set(c for b in components for c in b["categoricas"])
    features = set(c for b in components for c in b["predictores"])
    types = {c: "float32" for c in features - cats}
    types.update({c: "string" for c in cats | set(SERVICE)})
    frame = pd.read_csv(args.entrada, sep=";", encoding="utf-8-sig", dtype=types)
    result = predict_frame(bundle, frame)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    save_csv(result, args.salida)
    print(f"{len(result)} grupos clasificados. Probabilidad de al menos un desertor por grupo. Salida: {args.salida}")


if __name__ == "__main__":
    main()
