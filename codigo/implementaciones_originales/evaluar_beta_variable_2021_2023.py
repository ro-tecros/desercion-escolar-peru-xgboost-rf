"""Métricas puntuales/distributivas, auditoría y bootstrap por servicio."""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime,timezone

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ejecutar_beta_variable_2021_2023 import OUT,PREVIOUS,PRIOR,ROOT,YEAR,TARGET,N,YEARS,MODELS,data_for_experiment,point_metrics
from modelos_conteos_ceros import sha256,write,logpmf,probability_zero
from predecir_beta_variable_2021_2023 import load_recipe,predict_recipe

PAIRS = [("C55_control",x) for x in ["BB_global_actual","C55_solo_dispersionX","BB_media_kappaX_OOF","BB_media_kappaX_alternada"]]
PAIRS += [("BB_global_actual",x) for x in ["BB_media_kappaX_OOF","BB_media_kappaX_alternada"]]
PAIRS += [("BB_media_kappaX_OOF","BB_media_kappaX_alternada")]


def csv(name,frame):
    frame.to_csv(OUT / name,sep=";",index=False,encoding="utf-8-sig")


def reference():
    columns = [YEAR,TARGET,N,"desertores","dsc_grado","d_niv_mod"]
    data = pd.read_csv(ROOT / "df_combined_2015_2023.csv",sep=";",usecols=columns)
    keys = pd.read_csv(ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv",sep=";",
        usecols=[YEAR,"dsc_grado","d_niv_mod","cod_mod","anexo"],dtype={"cod_mod":"string","anexo":"string"})
    assert data[YEAR].max() == 2023 and len(data) == len(keys)
    for col in [YEAR,"dsc_grado","d_niv_mod"]:
        assert data[col].equals(keys[col])
    data["servicio"] = keys.cod_mod+"|"+keys.anexo
    ref = data.loc[data.d_niv_mod.eq("Secundaria") & data[YEAR].isin(YEARS)].copy()
    assert len(ref) == 219950 and np.allclose(ref[TARGET],ref.desertores/ref[N],atol=1e-12,rtol=0)
    assert ref[N].ge(1).all() and ref.desertores.between(0,ref[N]).all()
    assert np.equal(ref[N],np.floor(ref[N])).all() and np.equal(ref.desertores,np.floor(ref.desertores)).all()
    ref["estrato_N"] = pd.cut(ref[N],[0,5,10,20,50,100,np.inf],labels=["1–5","6–10","11–20","21–50","51–100",">100"])
    ref["N_igual_1"] = ref[N].eq(1)
    return ref


def metrics(data,pred):
    p,k,q,v = [pred[c].to_numpy(dtype=float) for c in ["prediccion","precision_kappa","prob_cero","varianza_tasa"]]
    z = data[TARGET].eq(0).to_numpy(dtype=float)
    qq = np.clip(q,1e-12,1-1e-12)
    return {**point_metrics(data,p),"NLL_BB":float(-np.mean(logpmf(data.desertores,data[N],p,k))),
        "Brier_cero":float(np.mean((q-z)**2)),"Logloss_cero":float(-np.mean(z*np.log(qq)+(1-z)*np.log1p(-qq))),
        "P0_media_pct":float(100*q.mean()),"kappa_mediana":float(np.median(k)),
        "kappa_p05":float(np.quantile(k,.05)),"kappa_p95":float(np.quantile(k,.95)),
        "SD_predictiva_media_pp":float(100*np.mean(np.sqrt(v)))}


def read_predictions(ref,wait):
    preds,checks,rows,groups,calibration = {},[],[],[],[]
    for name in MODELS:
        first_metric_row = len(rows)
        pieces = []
        for year in YEARS:
            path = OUT / f"predicciones/{name}_{year}.csv.gz"
            while wait and not path.exists():
                print(f"Métricas esperando {name},{year}",flush=True)
                time.sleep(30)
            f = pd.read_csv(path,sep=";")
            val = ref.loc[ref[YEAR].eq(year)]
            assert np.array_equal(f.fila_csv,val.index) and f.modelo.eq(name).all()
            for col in [YEAR,TARGET,N,"desertores"]:
                assert np.allclose(f[col],val[col],atol=1e-14,rtol=0), (name,year,col)
            p,k,q,v = [f[c].to_numpy(dtype=float) for c in ["prediccion","precision_kappa","prob_cero","varianza_tasa"]]
            assert np.isfinite(np.column_stack([p,k,q,v])).all() and ((p >= 0)&(p <= 1)).all()
            assert ((k >= .05-1e-12)&(k <= 1e5+1e-7)).all()
            expected_q = np.where(f[N].eq(1),1-p,probability_zero(p,f[N],k))
            expected_v = p*(1-p)*(1+(f[N].to_numpy()-1)/(1+k))/f[N].to_numpy()
            assert np.allclose(q,expected_q,atol=1e-10,rtol=0) and np.allclose(v,expected_v,atol=1e-12,rtol=0)
            f.index = val.index
            pieces.append(f)
            checks.append({"modelo":name,"anio":year,"filas":len(f),"sha256":sha256(path),
                "mismas_filas_objetivo_D_y_N":True,"P0_y_varianza_coherentes":True})
        f = pd.concat(pieces).loc[ref.index]
        preds[name] = f
        if "servicio_visto_antes" not in ref:
            ref["servicio_visto_antes"] = f.servicio_visto_antes.to_numpy(dtype=bool)
        else:
            assert np.array_equal(ref.servicio_visto_antes,f.servicio_visto_antes)
        for year in [*YEARS,"2021–2023"]:
            mask = np.ones(len(ref),dtype=bool) if isinstance(year,str) else ref[YEAR].eq(year).to_numpy()
            data,pred = ref.loc[mask],f.loc[mask]
            rows.append({"anio":str(year),"modelo":name,**metrics(data,pred)})
            for axis in ["estrato_N","dsc_grado","N_igual_1","servicio_visto_antes"]:
                for value,sub in data.groupby(axis,observed=True,sort=False):
                    subp = pred.loc[sub.index]
                    sse = float(np.sum((subp.prediccion-sub[TARGET])**2))
                    total_sse = float(np.sum((pred.prediccion-data[TARGET])**2))
                    groups.append({"anio":str(year),"modelo":name,"eje":axis,"grupo":str(value),
                        **metrics(sub,subp),"filas_pct":100*len(sub)/len(data),"contribucion_SSE_pct":100*sse/total_sse})
            bins = pd.qcut(pred.prob_cero,q=10,duplicates="drop")
            for interval,binpred in pred.groupby(bins,observed=True,sort=True):
                calibration.append({"anio":str(year),"modelo":name,"intervalo":str(interval),"n":len(binpred),
                    "P0_media":float(binpred.prob_cero.mean()),"cero_observado":float(data.loc[binpred.index,TARGET].eq(0).mean())})
        (OUT / "metricas_parciales").mkdir(exist_ok=True)
        csv(f"metricas_parciales/{name}.csv",pd.DataFrame(rows[first_metric_row:]))
        print(f"Métricas verificadas:{name};2021,2022,2023",flush=True)
    a,b = preds["C55_control"],preds["C55_solo_dispersionX"]
    assert np.array_equal(a.prediccion.to_numpy(),b.prediccion.to_numpy())
    one = ref[N].eq(1)
    assert np.allclose(a.loc[one,"prob_cero"],b.loc[one,"prob_cero"],atol=1e-12,rtol=0)
    table = pd.DataFrame(rows)
    csv("metricas_anuales_y_conjuntas.csv",table)
    csv("metricas_por_grupo.csv",pd.DataFrame(groups))
    csv("calibracion_probabilidad_cero.csv",pd.DataFrame(calibration))
    decomp = table[["anio","modelo","n_ceros","RMSE_ceros_pp","MAE_ceros_pp","SD_pred_ceros_pp"]].copy()
    decomp["MSE_ceros_pp2"] = decomp.RMSE_ceros_pp**2
    decomp["nivel_medio_predicho_al_cuadrado_pp2"] = decomp.MAE_ceros_pp**2
    decomp["varianza_pred_ceros_pp2"] = decomp.SD_pred_ceros_pp**2
    assert np.allclose(decomp.MSE_ceros_pp2,decomp.nivel_medio_predicho_al_cuadrado_pp2+decomp.varianza_pred_ceros_pp2,atol=1e-10,rtol=0)
    csv("descomposicion_error_ceros.csv",decomp)
    write(OUT / "verificacion_predicciones_y_filas.json",{"comparaciones":checks,"total":len(checks),
        "filas_por_modelo":len(ref),"sin_2024":True,"dispersion_sola_no_cambia_media":True,
        "N1_prob_cero_no_depende_precision":True})
    return preds


def bootstrap(ref,preds):
    rng = np.random.default_rng(20261127)
    output = []
    for year in [*YEARS,"2021–2023"]:
        mask = np.ones(len(ref),dtype=bool) if isinstance(year,str) else ref[YEAR].eq(year).to_numpy()
        data = ref.loc[mask]
        g,services = pd.factorize(data.servicio,sort=True)
        count = len(services)
        y,n,d = data[TARGET].to_numpy(),data[N].to_numpy(),data.desertores.to_numpy()
        z,pos = y == 0,y > 0
        columns = [np.ones(len(y)),y,y*y,z,pos]
        for name in MODELS:
            f = preds[name].loc[mask]
            p,k,q = f.prediccion.to_numpy(),f.precision_kappa.to_numpy(),f.prob_cero.to_numpy()
            err,qq = p-y,np.clip(q,1e-12,1-1e-12)
            columns.extend([err*err,np.abs(err),err*err*z,err*err*pos,np.abs(err)*z,
                (q-z)**2,-logpmf(d,n,p,k),-(z*np.log(qq)+(1-z)*np.log1p(-qq))])
        aggregate = np.column_stack([np.bincount(g,weights=c,minlength=count) for c in columns])
        samples = []
        with threadpool_limits(limits=2):
            for offset in range(0,1000,25):
                draws = rng.integers(count,size=(25,count))
                weights = np.vstack([np.bincount(a,minlength=count) for a in draws])
                samples.append(weights @ aggregate)
        def calc(stats):
            nn,sy,sy2,nz,np_ = stats[:,:5].T
            result = {}
            for i,name in enumerate(MODELS):
                sse,sae,ssez,ssep,saez,brier,nll,ll = stats[:,5+8*i:13+8*i].T
                result[name] = {"R2":1-sse/(sy2-sy*sy/nn),"RMSE_pp":100*np.sqrt(sse/nn),"MAE_pp":100*sae/nn,
                    "RMSE_ceros_pp":100*np.sqrt(ssez/nz),"MAE_ceros_pp":100*saez/nz,
                    "SD_pred_ceros_pp":100*np.sqrt(np.maximum(ssez/nz-(saez/nz)**2,0)),
                    "RMSE_positivos_pp":100*np.sqrt(ssep/np_),"Brier_cero":brier/nn,"NLL_BB":nll/nn,"Logloss_cero":ll/nn}
            return result
        bs,actual = calc(np.vstack(samples)),calc(aggregate.sum(axis=0,keepdims=True))
        for name in MODELS:
            direct = metrics(data,preds[name].loc[mask])
            for metric,value in actual[name].items():
                assert np.isclose(value[0],direct[metric],atol=1e-9,rtol=0),(year,name,metric)
        for control,candidate in PAIRS:
            for metric in bs[control]:
                delta = bs[candidate][metric]-bs[control][metric]
                low,high = np.quantile(delta,[.025,.975])
                output.append({"anio":str(year),"control":control,"candidato":candidate,"metrica":metric,
                    "delta_candidato_menos_control":float(actual[candidate][metric][0]-actual[control][metric][0]),
                    "IC95_inferior":float(low),"IC95_superior":float(high),"servicios":count,"remuestreos":1000,
                    "semilla":20261127,"condicional_a_modelos_ajustados":True})
        print(f"Bootstrap terminado: {year};{count}servicios",flush=True)
    csv("bootstrap_pareado_servicios.csv",pd.DataFrame(output))


def audit(wait):
    data,features = data_for_experiment()
    data = data.loc[data[YEAR].isin(YEARS)].copy()
    gc.collect()
    checks,coefficients = [],[]
    for year in YEARS:
        val = data.loc[data[YEAR].eq(year)].sample(n=600,random_state=20261127).sort_index()
        changed = val.copy()
        changed[TARGET],changed["desertores"],changed["retiro"] = 1.,-999,999
        for name in MODELS:
            path = OUT / f"predicciones/{name}_{year}.csv.gz"
            while wait and not path.exists():
                print(f"Auditoría esperando {name},{year}",flush=True)
                time.sleep(30)
            recipe = load_recipe(year,name)
            with threadpool_limits(limits=2):
                actual = predict_recipe(recipe,val)
                altered = predict_recipe(recipe,changed)
            saved = pd.read_csv(path,sep=";").set_index("fila_csv").loc[val.index]
            maximum = []
            for arr,other,col in zip(actual,altered,["prediccion","precision_kappa","prob_cero","varianza_tasa"]):
                assert np.allclose(arr,saved[col],atol=1e-8 if col == "precision_kappa" else 1e-10,rtol=1e-12),(year,name,col)
                assert np.allclose(arr,other,atol=1e-12,rtol=0),(year,name,col)
                maximum.append(float(np.max(np.abs(arr-saved[col]))))
            bundle = recipe["bundle"]
            assert bundle["ajuste"] == [2015,year-1] and len(bundle["predictores"]) == 55
            assert bundle["sin_eval_set"] and bundle["sin_early_stopping"]
            expected_trees = 425 if name in ["C55_control","C55_solo_dispersionX"] else 300
            model = bundle["modelo"]
            assert (model.booster_.num_trees() if hasattr(model,"booster_") else model.num_trees()) == expected_trees
            if name.startswith("BB_media_"):
                precision = bundle["dispersion"]
                assert precision["diagnostico"]["anio_max"] == year-1
                for term,beta in zip(precision["base"]["nombres"],precision["coeficientes"]):
                    coefficients.append({"anio":year,"modelo":name,"termino":term,"coeficiente":float(beta)})
                assert len(bundle["trazas"]) == 3 and [t["arboles"] for t in bundle["trazas"]] == [100,200,300]
                if name.endswith("alternada"):
                    assert all(t["diagnostico_precision"]["anio_max"] == year-1 for t in bundle["trazas"])
            checks.append({"anio":year,"modelo":name,"filas_recargadas":len(val),"max_diferencia_media":maximum[0],
                "max_diferencia_kappa":maximum[1],"max_diferencia_P0":maximum[2],
                "respuesta_D_y_retiro_contemporaneos_no_entran":True,"arboles_reales":expected_trees})
            del recipe
            gc.collect()
        initial_path = OUT / f"precision_inicial/kappa_OOF_{year}.joblib"
        initial = joblib.load(initial_path)
        initial_meta = json.loads(initial_path.with_suffix(".json").read_text(encoding="utf-8"))
        assert sha256(initial_path) == initial_meta["modelo_sha256"] and initial_meta["max_anio"] == year-1
        for source in initial["fuentes_OOF"]:
            file = ROOT / source["archivo"]
            assert sha256(file) == source["sha256"]
            t = int(source["ajuste_max"])+1
            meta = json.loads((PRIOR / f"bases/media_val{t}.json").read_text(encoding="utf-8"))
            assert meta["ajuste_max"] == t-1 and t < year and meta["sin_eval_set"]
        print(f"Recargas y periodos de ajuste verificados:{year}",flush=True)
    protected = json.loads((ROOT / "resultados_exploracion_20261126/manifest_exploracion_actual.json").read_text(encoding="utf-8"))["fuentes_sha256"]
    sources = []
    for file,expected in protected.items():
        actual = sha256(ROOT / file)
        assert actual == expected,file
        sources.append({"archivo":file,"sha256":actual,"sin_cambios":True})
    previous_manifest = json.loads((PREVIOUS / "manifest_entrega_sha256.json").read_text(encoding="utf-8"))
    for file,expected in previous_manifest["archivos"].items():
        assert sha256(ROOT / file) == expected,file
    csv("coeficientes_precision.csv",pd.DataFrame(coefficients))
    write(OUT / "verificacion_independiente.json",{"fecha_utc":datetime.now(timezone.utc).isoformat(),"recargas":checks,
        "cantidad_entradas_media":55,"entradas_media":features,"sin_2024":True,"fuentes_originales":sources,
        "archivos_entrega_anterior_sin_cambios":len(previous_manifest["archivos"]),"historias_y_OOF_solo_pasado":True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase",choices=["metricas","auditoria"],required=True)
    parser.add_argument("--esperar",action="store_true")
    args = parser.parse_args()
    if args.fase == "auditoria":
        audit(args.esperar)
    else:
        ref = reference()
        predictions = read_predictions(ref,args.esperar)
        bootstrap(ref,predictions)
        print(pd.read_csv(OUT / "metricas_anuales_y_conjuntas.csv",sep=";")[["anio","modelo","R2","RMSE_pp","MAE_pp","RMSE_ceros_pp","Brier_cero","NLL_BB"]].to_string(index=False),flush=True)
