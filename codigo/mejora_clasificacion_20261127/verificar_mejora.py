"""Recalcular resultados y comprobar trazabilidad sin volver a ajustar modelos."""
import gc
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (average_precision_score, roc_auc_score, roc_curve,
                             accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix, brier_score_loss)
from threadpoolctl import threadpool_limits

from comun_mejora import (ROOT, OLD, OUT, ROW, YEAR, N, D, RATE, LABEL, SERVICE, LEVELS,
    CANONICAL, load_matrix, row_digest, raw_score, calibrated, groups, read_json,
    save_json, sha256)
from predecir_mejora import predict_frame


def read_scores(path):
    return pd.read_csv(path, sep=";", dtype={c: "string" for c in SERVICE},
                       float_precision="round_trip")


def components(bundle):
    return [bundle["componente"]] if bundle["tipo"] == "simple" else bundle["componentes"]


def verify_training(bundle, data, evaluation_year):
    recipe = bundle["receta"]
    train = data.loc[data[YEAR] < evaluation_year]
    window = recipe.get("window")
    if window is not None:
        train = train.loc[train[YEAR] >= train[YEAR].max() - window + 1]
    assert bundle["ids_ajuste_sha256"] == row_digest(train)
    assert bundle["n_ajuste"] == len(train)
    assert bundle["ajuste_anios"] == sorted(int(x) for x in train[YEAR].unique())
    assert max(bundle["ajuste_anios"]) < evaluation_year
    banned = {ROW, *SERVICE, YEAR, D, RATE, LABEL, "hubo_desercion", "retiro",
              "desercion_solo1", "desercion_solo2", "retiro_y_desercion1", "retiro_y_desercion2"}
    assert not set(bundle["predictores"]) & banned
    groups(bundle["predictores"])


def verify_threshold(selection, name):
    scores = read_scores(OUT / selection["poblacion"] / f"predicciones/desarrollo/{name}_2022.csv.gz")
    assert set(scores[YEAR]) == {2022}
    y = scores[LABEL].to_numpy(int)
    cal = selection["calibradores"][name]
    assert cal["a"] > 0
    p = calibrated(scores.prob_sin_calibrar, cal)
    t = selection["umbrales"][name]
    pred = p >= t
    actual = f1_score(y, pred, average="macro")
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    pos, neg = y.sum(), len(y) - y.sum()
    tp, fp = tpr * pos, fpr * neg
    fn, tn = pos - tp, neg - fp
    macro = .5 * (2*tp / (2*tp+fp+fn) + 2*tn / (2*tn+fp+fn))
    best = np.max(macro[tpr >= .5])
    assert abs(actual - best) < 1e-12, (actual, best)
    assert recall_score(y, pred) >= .5
    return float(actual)


def run():
    plan = read_json(OUT / "protocolo_mejora.json")
    for name, digest in plan["original_inmutable"].items():
        assert sha256(ROOT / name) == digest, name
    source_path = ROOT / "02_bases_procesadas/base_auditada_2015_2023.csv.gz"
    cols = [ROW, "d_niv_mod", YEAR, N, D, RATE, "hubo_desercion", "desercion_solo1",
            "desercion_solo2", "retiro_y_desercion1", "retiro_y_desercion2"]
    source = pd.read_csv(source_path, sep=";", usecols=cols).set_index(ROW)
    reconstructed = source.desercion_solo1 + source.desercion_solo2 + source.retiro_y_desercion1 + source.retiro_y_desercion2
    assert np.array_equal(reconstructed, source[D])
    assert np.array_equal(reconstructed.gt(0), source.hubo_desercion)
    assert np.allclose(source[RATE], source[D] / source[N], rtol=0, atol=1e-12)
    checks = {}
    for pop, level in LEVELS.items():
        data, blocks, cats = load_matrix(pop)
        selection = read_json(OUT / pop / "seleccion_antes_evaluar_2023.json")
        selection["poblacion"] = pop
        assert selection["anios_calibracion_umbral"] == [2022]
        assert selection["evaluacion_2023_iniciada_al_fijar"] is False
        annual = pd.read_csv(OUT / pop / "metricas_desarrollo_por_anio.csv", sep=";")
        assert set(annual.anio) == {2021, 2022}
        assert annual.groupby("modelo").size().eq(2).all()
        ranked = annual.groupby("modelo", as_index=False).agg(
            AP_media=("AP", "mean"), AUC_media=("ROC_AUC", "mean"), Brier_medio=("Brier", "mean"))
        ranked = ranked.sort_values(["AP_media", "AUC_media", "Brier_medio", "modelo"],
                                     ascending=[False, False, True, True], kind="stable")
        assert ranked.iloc[0].modelo == selection["seleccionado"]
        dev_error = []
        for row in annual.itertuples(index=False):
            f = read_scores(OUT / pop / f"predicciones/desarrollo/{row.modelo}_{row.anio}.csv.gz")
            truth = data.loc[data[YEAR].eq(row.anio)]
            assert set(f[ROW]) == set(truth[ROW])
            assert np.array_equal(data.loc[f[ROW], LABEL], f[LABEL])
            dev_error.append(abs(average_precision_score(f[LABEL], f.prob_sin_calibrar) - row.AP))
        assert max(dev_error) < 1e-12
        threshold_scores = {name: verify_threshold(selection, name) for name in selection["definiciones"]}
        for year in [2021, 2022]:
            for recipe in selection["recetas"]:
                b = joblib.load(OUT / pop / f"modelos/desarrollo/{recipe['id']}_{year}.joblib")
                verify_training(b, data, year)
                del b
        bundle = joblib.load(OUT / pop / "modelo_mejorado.joblib")
        assert bundle["seleccion"] == selection["seleccionado"]
        assert bundle["umbral"] == selection["umbrales"][bundle["seleccion"]]
        assert bundle["calibracion"] == selection["calibradores"][bundle["seleccion"]]
        for component in components(bundle):
            verify_training(component, data, 2023)
        pred = read_scores(OUT / pop / "predicciones_mejoradas_2023.csv.gz")
        truth = source.loc[source.d_niv_mod.eq(level) & source[YEAR].eq(2023)]
        assert not pred[ROW].duplicated().any() and set(pred[ROW]) == set(truth.index)
        y = truth.loc[pred[ROW], D].gt(0).to_numpy(int)
        assert np.array_equal(y, pred[LABEL])
        assert np.array_equal(truth.loc[pred[ROW], N], pred[N])
        val = data.loc[pred[ROW]].drop(columns=[LABEL, D, RATE])
        applied = predict_frame(bundle, val)
        p = applied.prob_grupo_con_desercion.to_numpy()
        reload_error = float(np.max(np.abs(p - pred.prob_grupo_con_desercion)))
        assert reload_error < 1e-12
        z = p >= bundle["umbral"]
        assert np.array_equal(z, pred.clase_predicha)
        tn, fp, fn, tp = confusion_matrix(y, z, labels=[0, 1]).ravel()
        actual = dict(ROC_AUC=roc_auc_score(y, p), AP=average_precision_score(y, p),
            exactitud=accuracy_score(y, z), exactitud_balanceada=balanced_accuracy_score(y, z),
            precision=precision_score(y, z), sensibilidad=recall_score(y, z),
            F1=f1_score(y, z), F1_macro=f1_score(y, z, average="macro"),
            Brier=brier_score_loss(y, p), TN=tn, FP=fp, FN=fn, TP=tp)
        saved = pd.read_csv(OUT / pop / "comparacion_2023.csv", sep=";").set_index("version").loc["Seleccionado_mejora"]
        metric_error = max(abs(float(v) - float(saved[k])) for k, v in actual.items())
        assert metric_error < 1e-12
        corr = pd.read_csv(OUT / pop / "correlaciones_2022.csv", sep=";").set_index("variable")
        target_corr = pd.read_csv(OUT / "correlacion_objetivo_2022.csv", sep=";").set_index("variable")
        year2022 = data.loc[data[YEAR].eq(2022)]
        corr_errors = []
        for c in CANONICAL:
            good = year2022[c].notna()
            rho = spearmanr(year2022.loc[good, c], year2022.loc[good, LABEL]).statistic
            pearson = np.corrcoef(year2022.loc[good, c], year2022.loc[good, LABEL])[0, 1]
            corr_errors += [abs(rho-corr.loc[c, "Spearman"]), abs(rho-target_corr.loc[c, pop]),
                            abs(pearson-corr.loc[c, "Pearson"])]
            assert int(good.sum()) == corr.loc[c, "n_pares"]
        assert max(corr_errors) < 1e-12
        assert set(corr.index) == set(blocks["completo"]) - set(cats)
        sample_ids = pd.read_csv(OUT / pop / "muestra_importancia.csv", sep=";")[ROW]
        assert not sample_ids.duplicated().any()
        assert set(sample_ids) <= set(pred[ROW])
        sample = data.loc[sample_ids]
        base = raw_score(bundle, sample)
        explanation = read_json(OUT / pop / "metadatos_importancia.json")
        assert explanation["n"] == len(sample) and explanation["n_evaluacion_completa"] == len(pred)
        assert abs(average_precision_score(sample[LABEL], base)-explanation["AP_base"]) < 1e-12
        features = list(dict.fromkeys(c for b in components(bundle) for c in b["predictores"]))
        perm = pd.read_csv(OUT / pop / "importancia_permutacion_variables.csv", sep=";")
        joint = pd.read_csv(OUT / pop / "importancia_permutacion_bloques.csv", sep=";")
        assert set(perm.variable) == set(features) and not perm.variable.duplicated().any()
        assert set(joint.bloque) == set(groups(features))
        assert perm.repeticiones.eq(3).all() and joint.repeticiones.eq(5).all()
        assert perm.n.eq(len(sample)).all() and joint.n.eq(len(sample)).all()
        assert perm.SD_AP.ge(0).all() and joint.SD_AP.ge(0).all()
        checks[pop] = dict(filas_evaluacion=len(pred),clase_reconstruida_desde_componentes=True,
            seleccion_recalculada_solo_2021_2022=True,umbrales_optimos_macroF1_2022=threshold_scores,
            ajustes_temporales_sin_2023=True,max_error_AP_desarrollo=float(max(dev_error)),
            max_error_metricas=float(metric_error),max_error_recarga=reload_error,
            max_error_correlacion=float(max(corr_errors)),muestra_importancia=len(sample),
            prediccion_sin_D_tasa_ni_clase_actual=True)
        print(pop, checks[pop], flush=True)
        del data, val, sample, bundle
        gc.collect()
    save_json(OUT / "verificacion_independiente.json", dict(correcto=True,
        poblaciones=checks,originales_intactos=True,comparacion_2023_retrospectiva=True))
    print("VERIFICACIÓN INDEPENDIENTE CORRECTA", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
