"""Recetas recargables. Entrada:55variables construidas con historia previa."""
import joblib
import numpy as np
from ejecutar_beta_variable_2021_2023 import OUT,PREVIOUS,MODELS,YEARS,YEAR,N
from modelos_conteos_ceros import mean_predict as control_predict,probability_zero
from beta_binomial_dispersion_variable import predict_kappa,predict_distribution


def load_recipe(year,name="C55_control"):
    if year not in YEARS or name not in MODELS:
        raise ValueError("Solo hay recetas de2021,2022,2023 para los modelos evaluados")
    recipe = {"anio":year,"nombre":name}
    if name.startswith("BB_media_"):
        recipe["bundle"] = joblib.load(OUT / f"modelos/{name}_{year}.joblib")
    else:
        old = "BB_300" if name == "BB_global_actual" else "C55_425"
        recipe["bundle"] = joblib.load(PREVIOUS / f"modelos/{old}_{year}.joblib")
        recipe["precision"] = joblib.load(OUT / f"precision_inicial/kappa_OOF_{year}.joblib")
    return recipe


def predict_recipe(recipe,data):
    if YEAR not in data or not data[YEAR].eq(recipe["anio"]).all():
        raise ValueError("Aplicar la receta al año correspondiente. No hay receta de2024")
    if recipe["nombre"].startswith("BB_media_"):
        return predict_distribution(recipe["bundle"],data)
    mu = control_predict(recipe["bundle"],data)
    precision = recipe["precision"]
    kappa = (predict_kappa(precision,data) if recipe["nombre"] == "C55_solo_dispersionX"
             else np.full(len(data),precision["global_inicial"]["kappa"]))
    n = data[N].to_numpy(dtype=float)
    q0 = np.where(n == 1,1-mu,probability_zero(mu,n,kappa))
    variance = mu*(1-mu)*(1+(n-1)/(1+kappa))/n
    return mu,kappa,q0,variance
