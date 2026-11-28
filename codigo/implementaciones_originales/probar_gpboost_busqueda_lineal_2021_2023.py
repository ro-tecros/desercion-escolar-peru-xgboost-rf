"""Extensión exploratoria: estabilizar GPBoost gaussiano con búsqueda de paso.

Se conserva la variante v3. No se ajustan pesos ni parámetros con el año
evaluado. La decisión de añadir esta variante sucede después de observar2021.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version

import gpboost as gpb
import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from probar_mezcla_gpboost_2021_2023 import (OUT, PROTOCOL, GP_PARAMS, GP_OPTIM, YEARS, YEAR, TARGET, N,
    data_for_experiment, numeric_matrix, service_keys, gp_predict, gp_raw_predict, point_metrics, save_predictions)
from validar_ceros_contexto import prepare_matrices
from modelos_conteos_ceros import atomic_model, write, sha256

NAME = "GPBoost_gauss_busqueda_lineal"
PARAMS = {**GP_PARAMS, "line_search_step_length": True}
SPEC = {"nombre": NAME, "likelihood": "gaussian", "pesos": "raizN_normalizada"}


def freeze_extension():
    base_path = OUT / "modelos/GPBoost_gauss_servicio_2021.gpboost.json"
    base = json.loads(base_path.read_text(encoding="utf-8"))
    residual = np.asarray(base["residual"], dtype=float)
    protocol = {"version": 4, "extension": "Exploratoria, posterior a observar los resultados de2021 y C55de2022",
        "no_reemplaza_v3": True, "protocolo_v3_sha256": sha256(PROTOCOL),
        "fecha_utc": datetime.now(timezone.utc).isoformat(),
        "motivacion": "El residual de entrenamiento y-F del gaussiano original tiene magnitudes extremas; buscar paso en la pérdida de entrenamiento, no en test.",
        "diagnostico_entrenamiento_original_2021": {"residual_y_menos_F_sd": float(residual.std()),
            "residual_min": float(residual.min()), "residual_max": float(residual.max()),
            "cov_pars": base["gp_model_str"]["cov_pars"]},
        "parametros": PARAMS, "optim": GP_OPTIM, "arboles": 300, "especificacion": SPEC,
        "evaluaciones": YEARS, "entrenamiento": {str(y): [2015,y-1] for y in YEARS},
        "no_usa_datos_2024": True, "sin_eval_set_ni_early_stopping": True,
        "no_selecciona_con_test": "La búsqueda de longitud de cada paso usa solo la pérdida de entrenamiento. La elección de añadir la variante es posthoc y no es confirmación independiente.",
        "referencia": "https://gpboost.readthedocs.io/en/stable/Parameters.html#line_search_step_length"}
    path = OUT / "protocolo_extension_v4_busqueda_lineal.json"
    if not path.exists():
        write(path, protocol)
    else:
        before = json.loads(path.read_text(encoding="utf-8"))
        assert {k:v for k,v in before.items() if k != "fecha_utc"} == {k:v for k,v in protocol.items() if k != "fecha_utc"}
    return path


def pilot():
    rng = np.random.default_rng(20261127)
    count = 1200
    group = rng.integers(0,100,count)
    x = rng.normal(size=(count,3))
    n = rng.integers(1,100,count)
    mu = 1/(1+np.exp(3-.5*x[:,0]-.3*rng.normal(size=100)[group]))
    y = rng.binomial(n,mu)/n
    weights = np.sqrt(n); weights /= weights.mean()
    groups = np.asarray([f"s{g}" for g in group]).reshape(-1,1)
    gp = gpb.GPModel(group_data=groups, likelihood="gaussian", weights=weights, num_parallel_threads=2, seed=42)
    gp.set_optim_params(GP_OPTIM)
    with threadpool_limits(limits=2):
        model = gpb.train({**PARAMS,"num_leaves":7,"min_data_in_leaf":20}, gpb.Dataset(x,label=y),
                          gp_model=gp,num_boost_round=15,verbose_eval=False)
        p = model.predict(x[:60],group_data_pred=groups[:60],pred_latent=False,predict_var=False)["response_mean"]
        path = OUT / "piloto_gauss_busqueda_lineal.gpboost.json"
        model.save_model(str(path),save_raw_data=False)
        loaded = gpb.Booster(model_file=str(path))
        alt = loaded.predict(x[:60],group_data_pred=groups[:60],pred_latent=False,predict_var=False)["response_mean"]
    assert np.isfinite(p).all() and np.allclose(p,alt,atol=1e-9,rtol=0)
    write(OUT / "verificacion_piloto_busqueda_lineal.json", {"gpboost_version":version("gpboost"),
          "entrenamiento_y_recarga_correctos": True, "solo_datos_simulados": True,
          "parametro_activo": bool(model.params["line_search_step_length"])})


def run(wait):
    protocol = freeze_extension()
    pilot()
    if wait:
        while not (OUT / "predicciones/BB_300_2023.json").exists():
            print("Esperando componentes para limitar a dos ajustes simultáneos", flush=True)
            time.sleep(30)
    data, features = data_for_experiment()
    for year in YEARS:
        stem = OUT / "modelos" / f"{NAME}_{year}"
        complete = OUT / "predicciones" / f"{NAME}_{year}.json"
        if complete.exists():
            print("Conservando " + stem.name, flush=True)
            continue
        train, val = data.loc[data[YEAR].lt(year)], data.loc[data[YEAR].eq(year)]
        transform, _, _ = prepare_matrices(train, train.iloc[:1], features)
        transform["likelihood"] = "gaussian"
        seen = np.isin(service_keys(val).ravel(),service_keys(train).ravel())
        started = time.monotonic()
        print(f"Ajustando {NAME}:2015–{year-1}; evaluar{year}",flush=True)
        if stem.with_suffix(".gpboost.json").exists():
            model = gpb.Booster(model_file=str(stem.with_suffix(".gpboost.json")))
        else:
            weights = np.sqrt(train[N].to_numpy(dtype=float)); weights /= weights.mean()
            gp = gpb.GPModel(group_data=service_keys(train),likelihood="gaussian",weights=weights,num_parallel_threads=2,seed=42)
            gp.set_optim_params(GP_OPTIM)
            x = numeric_matrix(train,transform)
            dataset = gpb.Dataset(x,label=train[TARGET].to_numpy(),feature_name=features,
                                 categorical_feature=[features.index(c) for c in transform["categoricas"]],free_raw_data=False)
            with threadpool_limits(limits=2):
                model = gpb.train(PARAMS,dataset,gp_model=gp,num_boost_round=300,verbose_eval=False)
            tmp = stem.with_name(stem.name+".gpboost.tmp")
            model.save_model(str(tmp),save_raw_data=False)
            tmp.replace(stem.with_suffix(".gpboost.json"))
            atomic_model(stem.with_suffix(".transform.joblib"),transform)
            write(stem.with_suffix(".ajuste.json"), {"estado":"ajuste_completo","ajuste":[2015,year-1],
                  "filas_ajuste":len(train),"iteraciones":300,"especificacion":SPEC,"parametros":PARAMS,
                  "sin_eval_set":True,"exploratorio_posthoc":True,"modelo_sha256":sha256(stem.with_suffix(".gpboost.json")),
                  "protocolo_sha256":sha256(protocol),"gpboost_version":version("gpboost")})
            del x, dataset
        with threadpool_limits(limits=2):
            raw = gp_raw_predict(model,val,transform)
            p = np.clip(raw,0,1)
            loaded = gpb.Booster(model_file=str(stem.with_suffix(".gpboost.json")))
            assert np.allclose(p,gp_predict(loaded,val,transform),atol=1e-9,rtol=0)
            altered = val.copy()
            altered[TARGET],altered["desertores"],altered["retiro"] = 0,-999,999
            assert np.allclose(p,gp_predict(loaded,altered,transform),atol=1e-9,rtol=0)
        save_predictions(NAME,year,val,p,seen)
        metrics = point_metrics(val,p)
        write(complete,{"estado":"ok","metricas":metrics,"recarga_y_permutacion_correctas":True,
              "sin_Y_test_para_ajustar":True,"exploratorio_posthoc":True,
              "recortes_fuera_0_1":int(((raw<0)|(raw>1)).sum()),"segundos":time.monotonic()-started})
        print(f"{NAME} {year}: R2={metrics['R2']:.6f},RMSE={metrics['RMSE_pp']:.6f},ceros={metrics['RMSE_ceros_pp']:.6f}",flush=True)
        del model,loaded,train,val
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--esperar-componentes",action="store_true")
    run(parser.parse_args().esperar_componentes)
