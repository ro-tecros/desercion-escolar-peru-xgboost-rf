"""Auditoría, métricas y bootstrap pareado por servicio; no entrena modelos."""
from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from probar_mezcla_gpboost_2021_2023 import OUT, ROOT, PRIOR, YEAR, TARGET, N, YEARS, point_metrics, data_for_experiment
from modelos_conteos_ceros import write, sha256
from predecir_mezcla_gpboost_2021_2023 import MODELS, load_recipe, predict_recipe

COMPARISONS = [("C55_425", x) for x in ["Mezcla_75C55_25BB", "BB_300", "GPBoost_binomial_servicio", "GPBoost_gauss_servicio"]]
COMPARISONS += [("C55_300_control", "Mezcla300_presupuesto_igual")]
COMPARISONS += [("C55_425", "GPBoost_gauss_busqueda_lineal")]


def csv(path, data):
    data.to_csv(path, sep=";", index=False, encoding="utf-8-sig")


def reference():
    cols = [YEAR, TARGET, N, "desertores", "dsc_grado", "d_niv_mod"]
    full = pd.read_csv(ROOT / "df_combined_2015_2023.csv", sep=";", usecols=cols)
    assert full[YEAR].max() == 2023
    keys = pd.read_csv(ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv", sep=";",
                       usecols=[YEAR, "dsc_grado", "d_niv_mod", "cod_mod", "anexo"],
                       dtype={"cod_mod": "string", "anexo": "string"})
    assert len(keys) == len(full)
    for col in [YEAR, "dsc_grado", "d_niv_mod"]:
        assert keys[col].equals(full[col]), col
    full["servicio"] = keys.cod_mod+"|"+keys.anexo
    data = full.loc[full.d_niv_mod.eq("Secundaria") & full[YEAR].isin(YEARS)].copy()
    data["fila_csv"] = data.index
    assert len(data) == 219950
    assert data.servicio.notna().all() and data[N].gt(0).all()
    assert np.allclose(data[TARGET], data.desertores/data[N], atol=1e-12, rtol=0)
    data["estrato_N"] = pd.cut(data[N], [0,5,10,20,50,100,np.inf], labels=["1–5","6–10","11–20","21–50","51–100",">100"])
    context = []
    for year in YEARS:
        past = full.loc[full.d_niv_mod.eq("Secundaria") & full[YEAR].lt(year)]
        val = data.loc[data[YEAR].eq(year)]
        mean_past = float(past[TARGET].mean())
        context.append({"anio": year, "filas_entrenamiento": len(past), "n": len(val),
                        "tasa_media_observada_pct": float(100*val[TARGET].mean()),
                        "tasa_media_pasada_pct": 100*mean_past,
                        "ceros_pct": float(100*val[TARGET].eq(0).mean()),
                        "desviacion_tasa_pp": float(100*val[TARGET].std(ddof=0)),
                        "RMSE_media_pasada_pp": float(100*np.sqrt(np.mean((val[TARGET]-mean_past)**2)))})
    csv(OUT / "contexto_anual.csv", pd.DataFrame(context))
    return data


def load_predictions(ref, wait=False):
    verification, metrics, strata = [], [], []
    all_predictions = {}
    for name in MODELS:
        pieces = []
        for year in YEARS:
            val = ref.loc[ref[YEAR].eq(year)]
            path = OUT / "predicciones" / f"{name}_{year}.csv.gz"
            while wait and not path.exists():
                print(f"Métricas en espera: {name}, {year}", flush=True)
                time.sleep(30)
            pred = pd.read_csv(path, sep=";")
            assert np.array_equal(pred.fila_csv, val.fila_csv), path
            for col in [YEAR, TARGET, N, "desertores"]:
                assert np.allclose(pred[col], val[col], atol=1e-14, rtol=0), (path, col)
            assert pred.modelo.eq(name).all()
            p = pred.prediccion.to_numpy()
            assert np.isfinite(p).all() and ((p >= 0)&(p <= 1)).all()
            if name.startswith("GPBoost"):
                meta_path = OUT / "modelos" / f"{name}_{year}.ajuste.json"
            elif name == "C55_300_control":
                meta_path = PRIOR / f"bases/media_val{year}.json"
            elif name.startswith("Mezcla"):
                meta_path = None
            else:
                meta_path = OUT / "modelos" / f"{name}_{year}.json"
            if meta_path and name != "C55_300_control":
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                assert meta["ajuste"] == [2015, year-1] and meta["sin_eval_set"]
                assert meta["filas_ajuste"] == {2021:419754,2022:492567,2023:565698}[year]
                assert meta["iteraciones"] == (425 if name == "C55_425" else 300)
                mp = OUT / "modelos" / f"{name}_{year}{'.gpboost.json' if name.startswith('GPBoost') else '.joblib'}"
                assert sha256(mp) == meta["modelo_sha256"]
            metrics.append({"anio": str(year), "modelo": name, **point_metrics(val, p)})
            pred.index = val.index
            pieces.append(pred)
            verification.append({"modelo": name, "anio": year, "filas": len(pred), "sha256_predicciones": sha256(path),
                                 "filas_objetivo_y_denominador_originales": True, "rango_correcto": True})
        pred = pd.concat(pieces).loc[ref.index]
        all_predictions[name] = pred.prediccion.to_numpy()
        if "servicio_visto_antes" not in ref:
            ref["servicio_visto_antes"] = pred.servicio_visto_antes.to_numpy(dtype=bool)
        else:
            assert np.array_equal(ref.servicio_visto_antes, pred.servicio_visto_antes)
        metrics.append({"anio": "2021–2023", "modelo": name, **point_metrics(ref, all_predictions[name])})
        for axis in ["estrato_N", "dsc_grado", "servicio_visto_antes"]:
            for year in [*YEARS, "2021–2023"]:
                mask = np.ones(len(ref), dtype=bool) if isinstance(year, str) else ref[YEAR].eq(year).to_numpy()
                for value, group in ref.loc[mask].groupby(axis, observed=True, sort=False):
                    indices = ref.index.get_indexer(group.index)
                    total_error = all_predictions[name][mask]-ref.loc[mask, TARGET].to_numpy()
                    group_error = all_predictions[name][indices]-group[TARGET].to_numpy()
                    strata.append({"anio": str(year), "modelo": name, "eje": axis, "grupo": str(value),
                                   **point_metrics(group, all_predictions[name][indices]),
                                   "filas_pct": float(100*len(group)/int(mask.sum())),
                                   "contribucion_SSE_pct": float(100*np.sum(group_error**2)/np.sum(total_error**2))})
    for mix, control in [("Mezcla_75C55_25BB", "C55_425"), ("Mezcla300_presupuesto_igual", "C55_300_control")]:
        assert np.allclose(all_predictions[mix], .75*all_predictions[control]+.25*all_predictions["BB_300"], atol=1e-14, rtol=0)
    csv(OUT / "metricas_anuales_y_conjuntas.csv", pd.DataFrame(metrics))
    csv(OUT / "metricas_por_grupo.csv", pd.DataFrame(strata))
    decomp = pd.DataFrame(metrics)[["anio","modelo","n_ceros","RMSE_ceros_pp","MAE_ceros_pp","SD_pred_ceros_pp"]].copy()
    decomp["MSE_ceros_pp2"] = decomp.RMSE_ceros_pp**2
    decomp["media_pred_ceros_al_cuadrado_pp2"] = decomp.MAE_ceros_pp**2
    decomp["varianza_pred_ceros_pp2"] = decomp.SD_pred_ceros_pp**2
    assert np.allclose(decomp.MSE_ceros_pp2, decomp.media_pred_ceros_al_cuadrado_pp2+decomp.varianza_pred_ceros_pp2, atol=1e-10, rtol=0)
    csv(OUT / "descomposicion_error_ceros.csv", decomp)
    diagnostic = []
    for year in [*YEARS, "2021–2023"]:
        mask = np.ones(len(ref), dtype=bool) if isinstance(year, str) else ref[YEAR].eq(year).to_numpy()
        y = ref.loc[mask, TARGET].to_numpy()
        for name in MODELS:
            if name == "C55_425":
                continue
            p, base = all_predictions[name][mask], all_predictions["C55_425"][mask]
            diagnostic.append({"anio": str(year), "candidato": name,
                               "correlacion_predicciones_con_C55": float(np.corrcoef(p, base)[0,1]),
                               "correlacion_residuos_con_C55": float(np.corrcoef(p-y, base-y)[0,1]),
                               "diferencia_media_absoluta_predicciones_pp": float(100*np.mean(np.abs(p-base)))})
    csv(OUT / "complementariedad_predicciones.csv", pd.DataFrame(diagnostic))
    coverage = []
    for year in YEARS:
        val = ref.loc[ref[YEAR].eq(year)]
        for seen, group in val.groupby("servicio_visto_antes", sort=True):
            coverage.append({"anio": year, "servicio_visto_antes": bool(seen), "filas": len(group),
                             "servicios_unicos": int(group.servicio.nunique())})
    csv(OUT / "cobertura_servicios.csv", pd.DataFrame(coverage))
    write(OUT / "verificacion_filas_y_metricas.json", {"evaluaciones": verification, "evaluaciones_completas": len(verification),
          "filas_por_modelo": len(ref), "sin_2024": True, "mezclas_fijas_verificadas": True,
          "nota_metadatos_ajuste": "El campo servicios_nuevos de los JSON GPBoost cuenta filas en grupos nuevos; el número de servicios únicos está en cobertura_servicios.csv."})
    return all_predictions


def bootstrap(ref, predictions):
    """Se remuestrea el servicio, conservando todos sus grados y años juntos."""
    rng = np.random.default_rng(20261127)
    rows = []
    for year in [*YEARS, "2021–2023"]:
        mask = np.ones(len(ref), dtype=bool) if isinstance(year, str) else ref[YEAR].eq(year).to_numpy()
        data = ref.loc[mask]
        g, labels = pd.factorize(data.servicio, sort=True)
        count = len(labels)
        y = data[TARGET].to_numpy()
        z, pos = y == 0, y > 0
        columns = [np.ones(len(y)), y, y*y, z, pos]
        for name in MODELS:
            err = predictions[name][mask]-y
            columns.extend([err*err, np.abs(err), err*err*z, err*err*pos, np.abs(err)*z])
        aggregate = np.column_stack([np.bincount(g, weights=c, minlength=count) for c in columns])
        samples = []
        with threadpool_limits(limits=2):
            for offset in range(0, 1000, 25):
                # Exact bootstrap multinomial: G draws of complete services.
                draws = rng.integers(count, size=(min(25,1000-offset), count))
                weights = np.vstack([np.bincount(draw, minlength=count) for draw in draws])
                samples.append(weights @ aggregate)
        boot = np.vstack(samples)
        def calc(stats):
            n, sy, sy2, nz, np_ = stats[:, :5].T
            result = {}
            for i, name in enumerate(MODELS):
                sse, sae, ssez, ssep, saez = stats[:, 5+5*i:10+5*i].T
                result[name] = {"R2": 1-sse/(sy2-sy*sy/n), "RMSE_pp": 100*np.sqrt(sse/n),
                                "MAE_pp": 100*sae/n, "RMSE_ceros_pp": 100*np.sqrt(ssez/nz),
                                "MAE_ceros_pp": 100*saez/nz, "RMSE_positivos_pp": 100*np.sqrt(ssep/np_)}
            return result
        b, observed = calc(boot), calc(aggregate.sum(axis=0, keepdims=True))
        for name in MODELS:
            direct = point_metrics(data, predictions[name][mask])
            for metric in observed[name]:
                assert np.isclose(observed[name][metric][0], direct[metric], atol=1e-10, rtol=0), (year,name,metric)
        for control, candidate in COMPARISONS:
            for metric in b[control]:
                difference = b[candidate][metric]-b[control][metric]
                low, high = np.quantile(difference, [.025, .975])
                rows.append({"anio": str(year), "control": control, "candidato": candidate, "metrica": metric,
                             "delta_candidato_menos_control": float(observed[candidate][metric][0]-observed[control][metric][0]),
                             "IC95_inferior": low, "IC95_superior": high, "remuestreos": 1000, "servicios": count,
                             "semilla": 20261127, "intervalo_condicional_a_modelos_ajustados": True})
        print(f"Bootstrap por servicio terminado: {year}, {count} servicios", flush=True)
    csv(OUT / "bootstrap_pareado_servicios.csv", pd.DataFrame(rows))


def verify_reloaded_models(wait=False):
    data, features = data_for_experiment()
    checks = []
    for year in YEARS:
        val = data.loc[data[YEAR].eq(year)].sample(n=600, random_state=20261127).sort_index()
        altered = val.copy()
        altered[TARGET], altered["desertores"], altered["retiro"] = 1., -999, 999
        for name in MODELS:
            path = OUT / "predicciones" / f"{name}_{year}.csv.gz"
            while wait and not path.exists():
                print(f"Auditoría en espera del ajuste: {name}, {year}", flush=True)
                time.sleep(30)
            recipe = load_recipe(year, name)
            with threadpool_limits(limits=2):
                actual = predict_recipe(recipe, val)
                invariant = predict_recipe(recipe, altered)
            saved = pd.read_csv(OUT / "predicciones" / f"{name}_{year}.csv.gz", sep=";").set_index("fila_csv")
            expected = saved.loc[val.index, "prediccion"].to_numpy()
            difference = float(np.max(np.abs(actual-expected)))
            assert np.allclose(actual, expected, atol=1e-9, rtol=0), (name, year, difference)
            assert np.allclose(actual, invariant, atol=1e-12, rtol=0)
            if "bundle" in recipe:
                bundle = recipe["bundle"]
                assert bundle["ajuste"] == [2015, year-1] and len(bundle["predictores"]) == 55
                assert bundle["sin_eval_set"] and bundle["sin_early_stopping"]
                if name == "BB_300":
                    assert bundle["precision"]["max_anio"] == year-1
                model = bundle["modelo"]
                actual_trees = int(model.booster_.num_trees() if hasattr(model, "booster_") else model.num_trees())
                assert actual_trees == (425 if name == "C55_425" else 300)
            if name.startswith("GPBoost"):
                assert len(recipe["transformacion"]["predictores"]) == 55
                assert not set(recipe["transformacion"]["predictores"]) & {TARGET, "desertores", "retiro", "cod_mod", "anexo", "nlat_ie", "nlong_ie"}
                native = json.loads((OUT / "modelos" / f"{name}_{year}.gpboost.json").read_text(encoding="utf-8"))
                train_n = data.loc[data[YEAR].lt(year), N].to_numpy(dtype=float)
                expected_weights = train_n if "binomial" in name else np.sqrt(train_n)/np.sqrt(train_n).mean()
                assert np.allclose(native["gp_model_str"]["weights"], expected_weights, atol=1e-12, rtol=0)
                assert recipe["modelo"].num_trees() == 300
                del native
            checks.append({"modelo": name, "anio": year, "filas": len(val), "max_diferencia_recarga": difference,
                           "respuesta_actual_D_y_retiro_no_entran": True})
            del recipe
            gc.collect()
        print(f"Recarga independiente y alteración de respuestas verificadas: {year}", flush=True)
    protected = json.loads((ROOT / "resultados_exploracion_20261126/manifest_exploracion_actual.json").read_text(encoding="utf-8"))["fuentes_sha256"]
    source_checks = []
    for name, expected in protected.items():
        actual = sha256(ROOT / name)
        assert actual == expected, name
        source_checks.append({"archivo": name, "sha256": actual, "sin_cambios": True})
    write(OUT / "verificacion_independiente_modelos.json", {"fecha_utc": datetime.now(timezone.utc).isoformat(),
          "recargas_y_alteraciones": checks, "entradas": features, "cantidad_entradas": len(features),
          "fuentes_originales": source_checks, "sin_datos_2024": True,
          "pesos_GP_guardados_iguales_a_N_o_raizN_segun_receta": True, "cantidad_real_arboles_verificada": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=["metricas", "recargas"], required=True)
    parser.add_argument("--esperar-modelos", action="store_true")
    args = parser.parse_args()
    if args.fase == "recargas":
        verify_reloaded_models(args.esperar_modelos)
    else:
        ref = reference()
        predictions = load_predictions(ref, args.esperar_modelos)
        bootstrap(ref, predictions)
        print(pd.read_csv(OUT / "metricas_anuales_y_conjuntas.csv", sep=";")[["anio","modelo","R2","RMSE_pp","MAE_pp","RMSE_ceros_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
