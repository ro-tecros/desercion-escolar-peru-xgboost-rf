"""Cargar las recetas anuales de la prueba 2021–2023 sin volver a entrenar.

La entrada debe contener las 55 variables ya construidas con historia previa,
además de cod_mod y anexo para GPBoost. No calcula historia desde datos crudos.
"""
from __future__ import annotations

import joblib
import numpy as np
from probar_mezcla_gpboost_2021_2023 import OUT, PRIOR, YEARS, YEAR, gp_predict
from modelos_conteos_ceros import mean_predict

MODELS = ["C55_425", "C55_300_control", "BB_300", "Mezcla_75C55_25BB",
          "Mezcla300_presupuesto_igual", "GPBoost_binomial_servicio", "GPBoost_gauss_servicio", "GPBoost_gauss_busqueda_lineal"]


def load_recipe(year, name="C55_425"):
    if year not in YEARS or name not in MODELS:
        raise ValueError("Receta disponible solo para los modelos evaluados en 2021, 2022 y 2023")
    recipe = {"anio": year, "nombre": name}
    if name.startswith("Mezcla"):
        control = "C55_300_control" if name.startswith("Mezcla300") else "C55_425"
        recipe["componentes"] = [load_recipe(year, control), load_recipe(year, "BB_300")]
    elif name.startswith("GPBoost"):
        import gpboost as gpb
        stem = OUT / "modelos" / f"{name}_{year}"
        recipe["modelo"] = gpb.Booster(model_file=str(stem.with_suffix(".gpboost.json")))
        recipe["transformacion"] = joblib.load(stem.with_suffix(".transform.joblib"))
    else:
        path = (PRIOR / f"bases/media_val{year}.joblib" if name == "C55_300_control"
                else OUT / "modelos" / f"{name}_{year}.joblib")
        recipe["bundle"] = joblib.load(path)
    return recipe


def predict_recipe(recipe, data):
    name = recipe["nombre"]
    if YEAR not in data or not data[YEAR].eq(recipe["anio"]).all():
        raise ValueError("Aplicar cada receta solo al año para el que se ajustó; no hay receta de2024")
    if name.startswith("Mezcla"):
        a, b = recipe["componentes"]
        return .75*predict_recipe(a, data)+.25*predict_recipe(b, data)
    if name.startswith("GPBoost"):
        return gp_predict(recipe["modelo"], data, recipe["transformacion"])
    result = mean_predict(recipe["bundle"], data)
    assert np.isfinite(result).all()
    return result
