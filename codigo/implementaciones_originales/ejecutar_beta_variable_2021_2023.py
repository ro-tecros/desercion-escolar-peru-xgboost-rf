"""Ensayo retrospectivo de media y dispersión beta-binomial, sin 2024."""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime,timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

from probar_mezcla_gpboost_2021_2023 import (ROOT,PRIOR,OUT as PREVIOUS,YEAR,TARGET,N,YEARS,
    data_for_experiment,point_metrics,service_keys)
from modelos_conteos_ceros import (atomic_model,write,sha256,mean_predict as old_predict,
    logpmf,probability_zero)
from validar_ceros_contexto import prepare_matrices
from beta_binomial_dispersion_variable import (KAPPA_LIMITS,RIDGE,DISP_INPUTS,DISP_NUMERIC,
    fit_dispersion,predict_kappa,VariableBBObjective,native_params,predict_distribution)

OUT = ROOT / "resultados_modelamiento_s2/prueba_beta_binomial_dispersion_variable_20261127"
PROTOCOL = OUT / "protocolo_antes_ajustes.json"
MODELS = ["C55_control","BB_global_actual","C55_solo_dispersionX","BB_media_kappaX_OOF","BB_media_kappaX_alternada"]


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    for folder in ["modelos","predicciones","precision_inicial","trazas"]:
        (OUT / folder).mkdir(exist_ok=True)
    protocol = {"version":1,"solicitud":"Aplicar beta-binomial con media y dispersión variables y comparar 2021–2023 sin 2024",
        "evaluaciones":YEARS,"entrenamiento":{str(y):[2015,y-1] for y in YEARS},
        "modalidad":"Secundaria","unidad":"servicio-grado-año","respuesta":"D/N original",
        "poblacion":{str(y):n for y,n in zip(YEARS,[72813,73131,74006])},
        "modelos":MODELS,"arboles_media":native_params(),"numero_arboles_media":300,
        "control_C55":"Reutilizar la receta anual de425árboles ya guardada",
        "control_BB":"Reutilizar BB_global_actual de300árboles y su precisión global previa",
        "entradas_media":55,"dispersion_entradas":DISP_INPUTS,"dispersion_numericas":DISP_NUMERIC,
        "dispersion_base":"Intercepto, log1pN con bisagras fijas en5,20,100; grado; magnitud de cambio y desvío históricos; longitud y ausencia de historia",
        "dispersion_preprocesado":"Centro/SD de OOF histórico, escala mínima0.05, Z recortada a±10; indicadores0/1, grado con referencia. No modifica las55entradas de la media.",
        "dispersion_ajuste":{"enlace":"log(kappa)=Z beta; GAMLSSsigma=1/kappa","limites_kappa":KAPPA_LIMITS,
            "ridge":RIDGE,"limites_pendientes":[-3,3],"optimizador":"L-BFGS-B","maxiter":80,
            "extension_si_limite_iteraciones":80,"ftol":1e-9,"gtol":1e-5,"maxls":25},
        "OOF":"Reutilizar C55_fijo300 para2016..t-1, cada predicción ajustada antes de su año; ajustar kappa(X) y volver a entrenar la media BB300 con55X",
        "alternada":"Mismo kappa(X) inicial OOF;300actualizaciones de media, actualizar precisión tras100,200,300 usando solo entrenamiento y la misma base de diseño",
        "ablacion_dispersion_sola":"Mantener mediaC55 idéntica, cambiar kappa global por kappa(X); no se atribuirá mejoraR2 a esta operación",
        "N1":"Todas las observaciones se conservan. ParaN=1 la ley es Bernoulli y kappa no es identificable; derivada de precisión se fija exactamente en0",
        "estabilidad":"Hessiano de media acotado inferiormente en1e-5, como control; aceptar optimización de precisión solo si NLL penalizada no aumenta",
        "sin_eval_set_test":True,"sin_early_stopping_test":True,"sin_fuentes_2024":True,
        "alcance":"Retrospectivo;2021–2023ya explorados. No reserva independiente. Fechas de publicación no acreditadas; salvedad administrativa de promoción guiada en2021–2022",
        "criterio":"Informar cambios R2/RMSE,MAE,ceros y positivos cada año. Mejora conjunta requiere RMSEmenor,MAEno mayor y RMSEcerosno mayor en los tres años; no seleccionar pesos por resultado evaluado",
        "incertidumbre":"1000bootstrap pareados de servicios completos, grados y años juntos; condicional a modelos ajustados",
        "fuente_sha256":sha256(ROOT / "df_combined_2015_2023.csv"),
        "referencias":["https://www.jstatsoft.org/article/view/v023i07",
            "https://cran.r-project.org/web/packages/gamlss.dist/refman/gamlss.dist.html#BB",
            "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.betabinom.html",
            "https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html",
            "https://doi.org/10.1111/ecog.02881","https://doi.org/10.1111/j.1467-9868.2007.00593.x"],
        "implementacion":"Adaptación local con media LightGBM y precisión paramétrica penalizada; no es ejecución del paquete Rgamlss ni garantía de óptimo conjunto"}
    if PROTOCOL.exists():
        old = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        assert {k:v for k,v in old.items() if k != "fecha_utc"} == json.loads(json.dumps(protocol))
    else:
        write(PROTOCOL,{**protocol,"fecha_utc":datetime.now(timezone.utc).isoformat()})


def initial_precision(year,data):
    stem = OUT / "precision_inicial" / f"kappa_OOF_{year}"
    if stem.with_suffix(".json").exists():
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        assert meta["max_anio"] == year-1 and meta["estado"] == "ok"
        return joblib.load(stem.with_suffix(".joblib"))
    parts, sources = [], []
    for t in range(2016,year):
        path = PRIOR / f"bases/media_val{t}_pred.csv.gz"
        piece = pd.read_csv(path,sep=";")
        assert piece[YEAR].eq(t).all()
        parts.append(piece)
        sources.append({"archivo":str(path.relative_to(ROOT)),"sha256":sha256(path),"ajuste_max":t-1})
    past = pd.concat(parts,ignore_index=True)
    assert past.fila_csv.is_unique and int(past[YEAR].max()) == year-1
    rows = data.loc[past.fila_csv]
    for c in [YEAR,TARGET,N,"desertores"]:
        assert np.allclose(rows[c].to_numpy(),past[c],atol=1e-14,rtol=0),c
    global_path = PRIOR / f"contraste_2019_2023/precision_solo_pasado_{year}.json"
    global_precision = json.loads(global_path.read_text(encoding="utf-8"))
    assert global_precision["max_anio"] == year-1
    print(f"Ajustando kappa(X) con OOF2016–{year-1}: {len(rows)}filas",flush=True)
    started = time.monotonic()
    with threadpool_limits(limits=2):
        precision = fit_dispersion(rows,past.prediccion.to_numpy(),global_precision["kappa"])
    precision["global_inicial"] = global_precision
    precision["fuentes_OOF"] = sources
    atomic_model(stem.with_suffix(".joblib"),precision)
    write(stem.with_suffix(".json"),{"estado":"ok","max_anio":year-1,
        "modelo_sha256":sha256(stem.with_suffix(".joblib")),"diagnostico":precision["diagnostico"],
        "segundos":time.monotonic()-started,"fuentes":sources,"protocolo_sha256":sha256(PROTOCOL)})
    print(f"Kappa(X){year}: mediana={precision['diagnostico']['kappa_mediana']:.3f}; convergencia={precision['diagnostico']['convergencia']}",flush=True)
    return precision


def save_predictions(name,year,val,mu,kappa,seen,extra=None):
    n = val[N].to_numpy(dtype=float)
    kappa = np.broadcast_to(kappa,mu.shape).copy()
    q0 = np.where(n == 1,1-mu,probability_zero(mu,n,kappa))
    variance = mu*(1-mu)*(1+(n-1)/(1+kappa))/n
    assert np.isfinite(mu).all() and np.isfinite(kappa).all() and ((q0 >= 0)&(q0 <= 1+1e-10)).all()
    frame = pd.DataFrame({"fila_csv":val.index,YEAR:year,TARGET:val[TARGET].to_numpy(),N:n,
        "desertores":val.desertores.to_numpy(),"modelo":name,"prediccion":mu,"precision_kappa":kappa,
        "prob_cero":np.clip(q0,0,1),"varianza_tasa":variance,"servicio_visto_antes":seen})
    path = OUT / "predicciones" / f"{name}_{year}.csv.gz"
    temp = path.with_name(path.name+".tmp")
    frame.to_csv(temp,sep=";",index=False,compression={"method":"gzip","compresslevel":1})
    temp.replace(path)
    metrics = point_metrics(val,mu)
    metrics["NLL_BB"] = float(-np.mean(logpmf(val.desertores,n,mu,kappa)))
    write(path.with_name(f"{name}_{year}.json"),{"estado":"ok","metricas":metrics,"sin_2024":True,
        "sha256_predicciones":sha256(path),**(extra or {})})
    print(f"{name} {year}: R2={metrics['R2']:.6f};RMSE={metrics['RMSE_pp']:.6f};ceros={metrics['RMSE_ceros_pp']:.6f};NLL={metrics['NLL_BB']:.6f}",flush=True)


def controls(year,data,precision):
    train,val = data.loc[data[YEAR].lt(year)],data.loc[data[YEAR].eq(year)]
    seen = np.isin(service_keys(val).ravel(),service_keys(train).ravel())
    for name,old_name in [("C55_control","C55_425"),("BB_global_actual","BB_300")]:
        path = PREVIOUS / f"modelos/{old_name}_{year}.joblib"
        bundle = joblib.load(path)
        with threadpool_limits(limits=2):
            mu = old_predict(bundle,val)
        saved = pd.read_csv(PREVIOUS / f"predicciones/{old_name}_{year}.csv.gz",sep=";")
        assert np.array_equal(saved.fila_csv,val.index) and np.allclose(saved.prediccion,mu,atol=1e-12,rtol=0)
        k = precision["global_inicial"]["kappa"]
        save_predictions(name,year,val,mu,k,seen,{"modelo_original":str(path.relative_to(ROOT)),"modelo_original_sha256":sha256(path),
            "ley_P0":"Referencia BB con kappa global previo; en C55 esta ley se añade a su media para la comparación de distribución"})
        if name == "C55_control":
            save_predictions("C55_solo_dispersionX",year,val,mu,predict_kappa(precision,val),seen,
                {"media_identica_control":True,"solo_cambia_distribucion":True})


def fit_model(name,year,data,features,precision):
    train = data.loc[data[YEAR].lt(year)]
    transform,x,_ = prepare_matrices(train,train.iloc[:1],features)
    d,n = train.desertores.to_numpy(dtype=float),train[N].to_numpy(dtype=float)
    base = float(logit(np.clip(train[TARGET].mean(),1e-6,1-1e-6)))
    k = predict_kappa(precision,train)
    objective = VariableBBObjective(d,n,k)
    traces = []
    dataset = lgb.Dataset(x,label=train[TARGET].to_numpy(),init_score=np.full(len(train),base),
        feature_name=features,categorical_feature=transform["categoricas"],free_raw_data=False)
    with threadpool_limits(limits=2):
        model = lgb.Booster(params=native_params(),train_set=dataset)
        for step in range(1,301):
            model.update(fobj=objective)
            if step == 1:
                assert np.allclose(objective.first_raw,base,atol=1e-12,rtol=0)
            if step % 100 == 0:
                train_mu = expit(model.predict(x,raw_score=True)+base)
                record = {"arboles":step,"NLL_antes_precision":float(-np.mean(logpmf(d,n,train_mu,objective.kappa)))}
                if name == "BB_media_kappaX_alternada":
                    previous_precision = precision
                    precision = fit_dispersion(train,train_mu,precision["global_inicial"]["kappa"],initial=precision)
                    # Conservar procedencia de la inicialización temporal.
                    precision["global_inicial"] = previous_precision["global_inicial"]
                    precision["fuentes_OOF"] = previous_precision["fuentes_OOF"]
                    objective.kappa = predict_kappa(precision,train)
                    record["diagnostico_precision"] = precision["diagnostico"]
                record["NLL_despues_precision"] = float(-np.mean(logpmf(d,n,train_mu,objective.kappa)))
                traces.append(record)
                write(OUT / f"trazas/{name}_{year}.json",{"ajuste":[2015,year-1],"solo_entrenamiento":True,"bloques":traces})
                print(f"{name} {year}: {step}/300árboles;NLL_entrenamiento={record['NLL_despues_precision']:.6f}",flush=True)
    assert model.num_trees() == 300
    model = lgb.Booster(model_str=model.model_to_string())
    return {**transform,"modelo":model,"intercepto":base,"dispersion":precision,
        "nombre":name,"ajuste":[2015,year-1],"filas_ajuste":len(train),"iteraciones_fijas":300,
        "sin_eval_set":True,"sin_early_stopping":True,"trazas":traces,"protocolo_sha256":sha256(PROTOCOL)}


def run(kind):
    freeze()
    assert (OUT / "verificacion_numerica_piloto.json").exists()
    data,features = data_for_experiment()
    assert set(DISP_INPUTS).issubset(features)
    name = "BB_media_kappaX_OOF" if kind == "OOF" else "BB_media_kappaX_alternada"
    for year in YEARS:
        start = time.monotonic()
        if kind == "OOF":
            precision = initial_precision(year,data)
            controls(year,data,precision)
        else:
            marker = OUT / f"precision_inicial/kappa_OOF_{year}.json"
            while not marker.exists():
                print(f"Esperando precisión temporal inicial de{year}",flush=True)
                time.sleep(30)
            precision = initial_precision(year,data)
        stem = OUT / "modelos" / f"{name}_{year}"
        if stem.with_suffix(".json").exists():
            bundle = joblib.load(stem.with_suffix(".joblib"))
            print("Conservando "+stem.name,flush=True)
        else:
            print(f"Ajustando {name} con2015–{year-1}; evaluar{year}",flush=True)
            bundle = fit_model(name,year,data,features,precision)
            atomic_model(stem.with_suffix(".joblib"),bundle)
            write(stem.with_suffix(".json"),{"estado":"ajuste_completo","ajuste":[2015,year-1],
                "iteraciones":300,"filas_ajuste":bundle["filas_ajuste"],"sin_eval_set":True,
                "modelo_sha256":sha256(stem.with_suffix(".joblib")),"segundos":time.monotonic()-start})
        val = data.loc[data[YEAR].eq(year)]
        with threadpool_limits(limits=2):
            mu,kappa,q0,var = predict_distribution(bundle,val)
            reloaded = predict_distribution(joblib.load(stem.with_suffix(".joblib")),val)
            altered = val.copy()
            altered[TARGET],altered["desertores"],altered["retiro"] = 1.,-999,999
            invariant = predict_distribution(bundle,altered)
        for a,b,c in zip([mu,kappa,q0,var],reloaded,invariant):
            assert np.allclose(a,b,atol=1e-12,rtol=0) and np.allclose(a,c,atol=1e-12,rtol=0)
        seen = np.isin(service_keys(val).ravel(),service_keys(data.loc[data[YEAR].lt(year)]).ravel())
        save_predictions(name,year,val,mu,kappa,seen,{"recarga_e_invariancia_correctas":True,"sin_Y_test_para_ajustar":True})
        del bundle,val,precision
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fase",choices=["congelar","OOF","alternada"],required=True)
    args = p.parse_args()
    freeze() if args.fase == "congelar" else run(args.fase)
