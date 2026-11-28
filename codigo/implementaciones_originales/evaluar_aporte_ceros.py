"""Evaluación pareada del contexto, las dos etapas y las probabilidades de cero."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, brier_score_loss, log_loss, roc_auc_score

from validar_ceros_contexto import OUT, SPECS
from familias_solicitadas_tesis import ROOT, OLD, RESULTS, FOLDS, sha256, YEAR, N, TARGET

CONTEXT = RESULTS / "contexto_y_rf_nativo/modelos"
PAIRS = [
    ("CE47_raizN", "CE48_composicion", "composicion"),
    ("CE47_raizN", "CE55_contexto", "contexto_total"),
    ("CE48_composicion", "CE55_contexto", "contexto_adicional_a_composicion"),
    ("Mezcla_RF_estable", "CE55_contexto", "contexto_frente_mejor_estable_previo"),
    ("CE47_sin_pesos", "DosEtapas_historia47", "dos_etapas_mismas47"),
    ("Directo_contexto55_sin_pesos", "DosEtapas_contexto55", "dos_etapas_mismas55"),
    ("DosEtapas_historia47", "DosEtapas_historia47_soporteN", "soporte_conteo47"),
    ("DosEtapas_contexto55", "DosEtapas_contexto55_soporteN", "soporte_conteo55"),
    ("CE47_sin_pesos", "DosEtapas_historia47_soporteN", "dos_etapas_y_soporte47"),
    ("Directo_contexto55_sin_pesos", "DosEtapas_contexto55_soporteN", "dos_etapas_y_soporte55"),
    ("CE55_contexto", "CE55_prob_cero_aprendida_coherente", "probabilidad_cero_sin_cambiar_media"),
]
BINS = [0, 5, 10, 20, 50, 100, np.inf]
BIN_NAMES = ["1–5", "6–10", "11–20", "21–50", "51–100", ">100"]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {"version": 1, "cortes": FOLDS, "comparaciones_fijadas": [list(pair) for pair in PAIRS],
                "estratos_matricula": BIN_NAMES, "replicas_bootstrap": 1000,
                "soporte_positivo": "max(media_positiva_predicha,1/N); aplicado a todas las filas sin usar Y",
                "prob_cero_auxiliar": "Media CE55 intacta y P(Y>0) del clasificador55, limitada a [media,min(N*media,1)]",
                "referencia_prob_cero_directos": "(1-media)^N es una referencia binomial adicional; la regresión fraccional por sí sola no especifica P(Y=0).",
                "no_diagnostica_ceros_estructurales": True, "no_usa_2019": True,
                "protocolo_ajuste_sha256": sha256(OUT / "protocolo_antes_ajustes.json"),
                "plan_sha256": sha256(ROOT / "PLAN_MEJORA_CEROS_20261126.txt"),
                "regla_adopcion": "Menor RMSE y MAE no mayor en mismas filas; estabilidad por año y daño en positivos informados aparte. Probabilidad de cero se evalúa separada de la media.",
                "alcance_intervalos": "Condicionales a predicciones ya ajustadas; no incluyen selección ni reajuste ni cambio entre años."}
    path = OUT / "protocolo_diagnostico_antes_comparacion.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        assert {k:v for k,v in previous.items() if k != "fecha_utc"} == protocol
    else:
        write(path, dict(protocol, fecha_utc=datetime.now(timezone.utc).isoformat()))


def read_model(directory, name):
    frames = []
    for year in FOLDS:
        record = json.loads((directory / f"{name}_val{year}.json").read_text(encoding="utf-8"))
        assert record["estado"] == "ok"
        frame = pd.read_csv(directory / f"{name}_val{year}_pred.csv.gz", sep=";")
        assert frame[YEAR].eq(year).all()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def binomial_zero(mean, enrollment):
    return np.exp(enrollment*np.log1p(-np.clip(mean, 1e-12, 1-1e-12)))


def load_cases():
    cases = {
        "CE47_raizN": read_model(OLD / "validacion_fraccional_matricula_v1/modelos", "LGBM_fraccional_matricula_peso0.5"),
        "CE47_sin_pesos": read_model(OLD / "validacion_fraccional_matricula_v1/modelos", "LGBM_fraccional_matricula_peso0.0"),
        "CE48_composicion": read_model(CONTEXT, "LGBM_CE_composicion48"),
        "CE55_contexto": read_model(CONTEXT, "LGBM_CE_contexto55"),
    }
    canonical = cases["CE47_raizN"]
    expected_index = canonical.fila_csv.to_numpy()
    for spec in SPECS:
        cases[spec["nombre"]] = read_model(OUT / "modelos", spec["nombre"])
    forest = read_model(RESULTS / "modelos", "RF_historia_hoja50_d14")
    mix = canonical.copy()
    assert np.array_equal(forest.fila_csv, expected_index)
    mix["prediccion"] = .25*forest.prediccion+.75*canonical.prediccion
    cases["Mezcla_RF_estable"] = mix
    for name, frame in list(cases.items()):
        assert frame.fila_csv.is_unique and len(frame) == 140213
        frame = frame.set_index("fila_csv").loc[expected_index].reset_index()
        assert np.allclose(frame[TARGET], canonical[TARGET], atol=1e-14, rtol=0)
        assert np.array_equal(frame[N], canonical[N])
        if "prob_cero" not in frame:
            frame["prob_cero"] = binomial_zero(frame.prediccion.to_numpy(), frame[N].to_numpy())
            frame["tipo_prob_cero"] = "referencia_binomial_desde_media"
        else:
            frame["tipo_prob_cero"] = "clasificador" if name.startswith("DosEtapas") else "referencia_binomial_desde_media"
        if name.startswith("Directo") and "media_condicional_positiva" in frame:
            frame = frame.rename(columns={"media_condicional_positiva": "media_directa"})
        frame["modelo"] = name
        assert frame.prediccion.between(0, 1).all() and frame.prob_cero.between(0, 1).all()
        cases[name] = frame
    violations = []
    for name in ["DosEtapas_historia47", "DosEtapas_contexto55"]:
        frame = cases[name]
        positive_mean = frame.media_condicional_positiva.to_numpy()
        lower = 1/frame[N].to_numpy()
        violations.append({"modelo": name, "filas": len(frame), "predicciones_positivas_bajo_1_sobre_N": int((positive_mean < lower-1e-12).sum())})
        bounded = frame.copy()
        bounded["prediccion"] = (1-bounded.prob_cero)*np.maximum(positive_mean, lower)
        bounded["modelo"] = name+"_soporteN"
        assert (bounded.prediccion.to_numpy() >= (1-bounded.prob_cero.to_numpy())/bounded[N].to_numpy()-1e-12).all()
        cases[name+"_soporteN"] = bounded
    # Otra hipótesis fijada antes de compararla: conservar la mejor media directa
    # con contexto y añadir una probabilidad de cero coherente con D entero.
    augmented = cases["CE55_contexto"].copy()
    mean = augmented.prediccion.to_numpy()
    raw_positive = 1-cases["DosEtapas_contexto55"].prob_cero.to_numpy()
    coherent_positive = np.clip(raw_positive, mean, np.minimum(augmented[N].to_numpy()*mean, 1))
    augmented["prob_cero"] = 1-coherent_positive
    augmented["tipo_prob_cero"] = "clasificador_limitado_por_soporte_N_y_media"
    augmented["modelo"] = "CE55_prob_cero_aprendida_coherente"
    assert np.array_equal(augmented.prediccion, cases["CE55_contexto"].prediccion)
    cases["CE55_prob_cero_aprendida_coherente"] = augmented
    pd.DataFrame(violations).to_csv(OUT / "incoherencia_soporte_positivo_sin_restriccion.csv", sep=";", index=False, encoding="utf-8-sig")
    return cases


def metrics(frame):
    y, p, n = frame[TARGET].to_numpy(), frame.prediccion.to_numpy(), frame[N].to_numpy()
    zero, positive, high = y == 0, y > 0, y > .2
    q = np.clip(frame.prob_cero.to_numpy(), 1e-15, 1-1e-15)
    error = p-y
    def rmse(mask):
        return float(100*np.sqrt(np.mean(error[mask]**2))) if mask.any() else np.nan
    def mae(mask):
        return float(100*np.mean(np.abs(error[mask]))) if mask.any() else np.nan
    return {"n": len(y), "R2": float(r2_score(y, p)) if np.var(y) > 0 else np.nan,
            "RMSE_pp": float(100*np.sqrt(mean_squared_error(y, p))), "MAE_pp": float(100*mean_absolute_error(y, p)),
            "sesgo_pp": float(100*error.mean()), "n_ceros": int(zero.sum()), "n_positivos": int(positive.sum()),
            "RMSE_ceros_pp": rmse(zero), "MAE_ceros_pp": mae(zero),
            "RMSE_positivos_pp": rmse(positive), "MAE_positivos_pp": mae(positive), "RMSE_altas_pp": rmse(high),
            "RMSE_ponderado_matricula_pp": float(100*np.sqrt(np.average(error**2, weights=n))),
            "ceros_observados_pct": float(100*zero.mean()), "prob_cero_promedio_pct": float(100*q.mean()),
            "Brier_cero": float(brier_score_loss(zero, q)), "logloss_cero": float(log_loss(zero, q, labels=[False, True])),
            "AUROC_cero": float(roc_auc_score(zero, q)) if zero.any() and positive.any() else np.nan}


def bootstrap(cases):
    names = list(cases)
    base = cases[names[0]]
    keys = pd.read_csv(ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv", sep=";", usecols=["cod_mod", "anexo"], dtype="string")
    aligned = keys.loc[base.fila_csv]
    group, labels = pd.factorize((aligned.cod_mod+"|"+aligned.anexo).to_numpy())
    y = base[TARGET].to_numpy()
    z, pos = y == 0, y > 0
    columns = [np.bincount(group), np.bincount(group, weights=y), np.bincount(group, weights=y*y),
               np.bincount(group, weights=z), np.bincount(group, weights=pos)]
    for name in names:
        frame = cases[name]
        error = frame.prediccion.to_numpy()-y
        q = np.clip(frame.prob_cero.to_numpy(), 1e-15, 1-1e-15)
        columns += [np.bincount(group, weights=error**2), np.bincount(group, weights=np.abs(error)),
                    np.bincount(group, weights=error**2*z), np.bincount(group, weights=error**2*pos),
                    np.bincount(group, weights=(q-z)**2)]
    stats = np.column_stack(columns)
    rng = np.random.default_rng(20261126)
    samples = {label: [] for _, _, label in PAIRS}
    for _ in range(1000):
        weights = np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
        totals = weights @ stats
        n, sy, sy2, nz, np_ = totals[:5]
        sst = sy2-sy*sy/n
        for old, new, label in PAIRS:
            a = totals[5+names.index(old)*5:10+names.index(old)*5]
            b = totals[5+names.index(new)*5:10+names.index(new)*5]
            samples[label].append([100*(np.sqrt(a[0]/n)-np.sqrt(b[0]/n)), 100*(a[1]-b[1])/n,
                                   (a[0]-b[0])/sst, 100*(np.sqrt(a[2]/nz)-np.sqrt(b[2]/nz)),
                                   100*(np.sqrt(a[3]/np_)-np.sqrt(b[3]/np_)), (a[4]-b[4])/n])
    rows = []
    metric_names = ["ganancia_RMSE_pp", "ganancia_MAE_pp", "delta_R2", "ganancia_RMSE_ceros_pp", "ganancia_RMSE_positivos_pp", "ganancia_Brier_cero"]
    for old, new, label in PAIRS:
        values = np.asarray(samples[label])
        for i, metric in enumerate(metric_names):
            rows.append({"comparacion": label, "control": old, "candidato": new, "metrica": metric,
                         "p025": float(np.quantile(values[:, i], .025)), "p975": float(np.quantile(values[:, i], .975))})
    pd.DataFrame(rows).to_csv(OUT / "sensibilidad_bootstrap_servicios.csv", sep=";", index=False, encoding="utf-8-sig")
    write(OUT / "metadatos_bootstrap.json", {"replicas": 1000, "servicios": len(labels), "filas": len(base), "semilla": 20261126,
             "signo": "Ganancia positiva favorece al candidato", "condicional_a_modelos_ajustados": True,
             "no_incluye_seleccion_reajuste_ni_incertidumbre_temporal": True})


def evaluate():
    freeze()
    cases = load_cases()
    manifest = json.loads((ROOT / "resultados_exploracion_20261126/manifest_exploracion_actual.json").read_text(encoding="utf-8"))
    assert all(sha256(ROOT / path) == digest for path, digest in manifest["fuentes_sha256"].items())
    pieces = []
    for part in pd.read_csv(ROOT / "df_combined_2015_2023.csv", sep=";", usecols=[YEAR, "d_niv_mod", TARGET, N, "desertores"], chunksize=100000):
        pieces.append(part.loc[part[YEAR].le(2018) & part.d_niv_mod.eq("Secundaria")])
    source = pd.concat(pieces)
    annual, stratified, summaries, calibration = [], [], [], []
    for name, frame in cases.items():
        expected = source.loc[frame.fila_csv]
        assert np.allclose(frame[TARGET], expected[TARGET], atol=1e-14, rtol=0)
        assert np.array_equal(frame[N], expected[N]) and len(frame) == 140213
        assert np.allclose(expected[TARGET], expected.desertores/expected[N], atol=1e-12, rtol=0)
        summaries.append({"modelo": name, "tipo_prob_cero": frame.tipo_prob_cero.iloc[0], **metrics(frame)})
        for year, group in frame.groupby(YEAR):
            annual.append({"modelo": name, YEAR: int(year), **metrics(group)})
        enrollment_bin = pd.cut(frame[N], BINS, labels=BIN_NAMES)
        for size, group in frame.groupby(enrollment_bin, observed=True):
            stratified.append({"modelo": name, "estrato_matricula": str(size), **metrics(group)})
        bins = pd.qcut(frame.prob_cero, 10, duplicates="drop")
        for interval, group in frame.groupby(bins, observed=True):
            calibration.append({"modelo": name, "intervalo": str(interval), "n": len(group),
                                "prob_cero_predicha": float(group.prob_cero.mean()),
                                "fraccion_ceros_observada": float(group[TARGET].eq(0).mean())})
        frame.to_csv(OUT / f"predicciones_oof_{name}.csv.gz", sep=";", index=False, compression="gzip")
    summary = pd.DataFrame(summaries).sort_values("RMSE_pp")
    summary.to_csv(OUT / "comparacion_oof.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(annual).to_csv(OUT / "comparacion_por_anio.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(stratified).to_csv(OUT / "errores_y_ceros_por_matricula.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(calibration).to_csv(OUT / "calibracion_prob_cero.csv", sep=";", index=False, encoding="utf-8-sig")
    # Referencia probabilística independiente: frecuencia de ceros en los años
    # de entrenamiento, no en la validación; sirve para valorar el clasificador.
    constant_rows = []
    for year in FOLDS:
        val = source.loc[source[YEAR].eq(year)]
        q0 = float(source.loc[source[YEAR] < year, TARGET].eq(0).mean())
        observed = val[TARGET].eq(0).to_numpy()
        constant_rows.append({YEAR: year, "prob_cero_pasado": q0, "n": len(val),
                              "Brier_cero": float(np.mean((q0-observed)**2)),
                              "logloss_cero": float(log_loss(observed, np.full(len(val), q0), labels=[False, True]))})
    pd.DataFrame(constant_rows).to_csv(OUT / "referencia_prob_cero_frecuencia_pasada.csv", sep=";", index=False, encoding="utf-8-sig")
    bootstrap(cases)
    write(OUT / "verificacion_independiente_comparacion.json", {"fuentes_intactas": True, "casos": len(cases),
              "filas_por_caso": 140213, "cortes": FOLDS, "todas_etiquetas_y_matriculas_coinciden_con_csv": True,
              "metricas_recalculadas_sklearn": True, "soporte_N_sin_usar_respuesta": True,
              "media_CE55_intacta_al_anadir_probabilidad_cero": True, "sin_evaluacion_nueva_2019": True})
    print(summary[["modelo", "R2", "RMSE_pp", "MAE_pp", "RMSE_ceros_pp", "RMSE_positivos_pp", "Brier_cero"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=["congelar", "evaluar"], required=True)
    args = parser.parse_args()
    {"congelar": freeze, "evaluar": evaluate}[args.fase]()


if __name__ == "__main__":
    main()
