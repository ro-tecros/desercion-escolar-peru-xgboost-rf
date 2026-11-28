"""Segundo ciclo: composición actual, contexto del servicio y RF por histogramas."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits

from familias_solicitadas_tesis import ROOT, RESULTS, OLD, FOLDS, load_development, measures, sha256, YEAR, N, TARGET
from contexto_actual_servicio import prepare, FEATURES
from mejorar_modelo_con_historial import fit_one, feature_frame, imputation_rules

OUT = RESULTS / "contexto_y_rf_nativo"
SPECS = [
    {"nombre": "LGBM_CE_composicion48", "familia": "lightgbm", "historia": True, "contexto": "solo_composicion",
     "params": {"num_leaves": 15, "objective": "cross_entropy"}, "alpha_matricula": .5, "parada_solo_rmse": True},
    {"nombre": "LGBM_CE_contexto55", "familia": "lightgbm", "historia": True, "contexto": "servicio",
     "params": {"num_leaves": 15, "objective": "cross_entropy"}, "alpha_matricula": .5, "parada_solo_rmse": True},
    {"nombre": "RF_histogramas_contexto31", "familia": "rf_histogramas", "historia": True, "contexto": "servicio",
     "params": {"num_leaves": 31, "max_depth": 12, "min_child_samples": 100, "objective": "regression"}, "alpha_matricula": .5},
    {"nombre": "RF_histogramas_contexto63", "familia": "rf_histogramas", "historia": True, "contexto": "servicio",
     "params": {"num_leaves": 63, "max_depth": 14, "min_child_samples": 50, "objective": "regression"}, "alpha_matricula": .5},
    {"nombre": "RF_histogramas_fraccional31", "familia": "rf_histogramas", "historia": True, "contexto": "servicio",
     "params": {"num_leaves": 31, "max_depth": 12, "min_child_samples": 100, "objective": "cross_entropy"}, "alpha_matricula": .5},
]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def feature_config(spec, original, history):
    context = FEATURES[:1] if spec["contexto"] == "solo_composicion" else FEATURES
    config = {**original, "categoricas": ["d_niv_mod", "dsc_grado"]}
    config["predictores"] = config["categoricas"]+[YEAR, N, "repetidores_fraccion_actual", "repetidores_inconsistentes"]+context
    features = config["predictores"]+history
    assert len(features) == len(set(features)) and len(features) in [48, 55]
    assert not set(features) & {TARGET, "desertores", "retiro", "hubo_desercion", "cod_mod", "anexo", "d_estado"}
    return config, features


def fit_rf(spec, year, data, features, categorical):
    train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR].eq(year)]
    rules = imputation_rules(train, categorical)
    vocab = {c: sorted(train[c].fillna(rules[c]).astype(str).unique().tolist()) for c in categorical}
    xt = feature_frame(train, features, categorical, rules, vocab)
    xv = feature_frame(val, features, categorical, rules, vocab)
    model = LGBMRegressor(**spec["params"], boosting_type="rf", n_estimators=240,
                          subsample=.8, subsample_freq=1, colsample_bytree=.8,
                          reg_lambda=20, random_state=42, n_jobs=2, verbosity=-1)
    weights = np.power(train[N].to_numpy(dtype=float), spec["alpha_matricula"])
    weights /= weights.mean()
    model.fit(xt, train[TARGET].to_numpy(), sample_weight=weights, categorical_feature=categorical)
    pred = model.predict(xv)
    bundle = {"modelo": model, "predictores": features, "categoricas": categorical, "imputacion": rules,
              "vocabulario": vocab, "especificacion": spec, "ajuste": [2015, year-1], "validacion": year,
              "iteraciones": 240, "recorte": [0, 1]}
    frame = pd.DataFrame({"fila_csv": val.index, YEAR: year, "modelo": spec["nombre"], TARGET: val[TARGET].to_numpy(), N: val[N].to_numpy(), "prediccion": np.clip(pred, 0, 1)})
    return bundle, {"modelo": spec["nombre"], "validacion": year, **measures(frame, pred)}, frame


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solo-contexto", action="store_true", help="Comprobar las dos ablaciones CE sin iniciar los tres RF nativos.")
    args = parser.parse_args()
    selected_specs = [s for s in SPECS if s["familia"] == "lightgbm"] if args.solo_contexto else SPECS
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "modelos").mkdir(exist_ok=True)
    data, base_features, original = load_development()
    context = prepare(2018)
    for col in FEATURES:
        data[col] = context["datos"].loc[data.index, col]
    history = [c for c in base_features if c.startswith("hist_")]
    assert len(history) == 41
    protocol = {"candidatos": SPECS, "cortes": FOLDS, "variables_contexto": FEATURES,
                "fuente_sha256": original["sha256_entrada"],
                "contexto_cache_sha256": sha256(RESULTS / "contexto_actual_servicio_hasta_2018.joblib"),
                "no_usa_2019": True, "respuesta_y_filas_preservadas": True,
                "motivo": "EDA: grupos pequeños, servicios repetidos y composición. Contexto agrega matrícula y repetición del mismo año, nunca deserción contemporánea.",
                "fuente_contexto": "https://repositorio.minedu.gob.pe/handle/20.500.12799/10990",
                "rf_documentacion": "https://lightgbm.readthedocs.io/en/stable/Parameters.html#boosting",
                "referencia_rf": "https://doi.org/10.1023/A:1010933404324",
                "fraccional": "https://doi.org/10.1002/(SICI)1099-1255(199611)11:6%3C619::AID-JAE418%3E3.0.CO;2-1",
                "adaptacion": "RF por histogramas usa submuestreo sin reemplazo y covariables nominales nativas. El objetivo fraccional en RF es un contraste adicional, no una afirmación del artículo de Breiman."}
    protocol_path = OUT / "protocolo_antes_ajustes.json"
    if protocol_path.exists():
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        assert {k:v for k,v in old.items() if k != "fecha_utc"} == protocol
    else:
        write(protocol_path, dict(protocol, fecha_utc=datetime.now(timezone.utc).isoformat()))
    rows, pools = [], []
    for spec in selected_specs:
        config, features = feature_config(spec, original, history)
        for year in FOLDS:
            stem = OUT / "modelos" / f"{spec['nombre']}_val{year}"
            record = stem.parent / (stem.name + ".json")
            if record.exists() and json.loads(record.read_text(encoding="utf-8")).get("estado") == "ok":
                print("Conservando " + stem.name, flush=True)
                continue
            print("Ajustando " + stem.name, flush=True)
            start = time.monotonic()
            with threadpool_limits(limits=2):
                if spec["familia"] == "lightgbm":
                    bundle, metric, pred = fit_one(spec, year, data, history, config)
                else:
                    bundle, metric, pred = fit_rf(spec, year, data, features, config["categoricas"])
                bundle["sha256_protocolo"] = sha256(protocol_path)
                bundle["contexto_version"] = 1
                bundle_path = stem.parent / (stem.name + ".joblib")
                joblib.dump(bundle, bundle_path, compress=3)
                reloaded = joblib.load(bundle_path)
                xv = feature_frame(data.loc[data[YEAR].eq(year)], reloaded["predictores"], reloaded["categoricas"], reloaded["imputacion"], reloaded["vocabulario"])
                actual = np.clip(reloaded["modelo"].predict(xv), 0, 1)
            difference = float(np.max(np.abs(actual-pred.prediccion)))
            assert difference < 1e-10
            metric.update({"modelo": spec["nombre"], "familia": spec["familia"], "segundos": time.monotonic()-start})
            pred.to_csv(stem.parent / (stem.name + "_pred.csv.gz"), sep=";", index=False, compression="gzip")
            write(record, {"estado": "ok", "metricas": metric, "especificacion": spec,
                           "protocolo_sha256": sha256(protocol_path), "recarga_max_diferencia": difference})
            print(f"  R2 {metric['R2']:.6f}; RMSE {metric['RMSE_pp']:.6f}; MAE {metric['MAE_pp']:.6f}", flush=True)
            del bundle, reloaded, actual, pred
            gc.collect()
    for spec in SPECS:
        frames = []
        for year in FOLDS:
            stem = OUT / "modelos" / f"{spec['nombre']}_val{year}"
            record_path = stem.parent / (stem.name + ".json")
            if not record_path.exists():
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            assert record["estado"] == "ok"
            rows.append(record["metricas"])
            frames.append(pd.read_csv(stem.parent / (stem.name + "_pred.csv.gz"), sep=";"))
        if len(frames) == len(FOLDS):
            pred = pd.concat(frames, ignore_index=True)
            pools.append({"modelo": spec["nombre"], **measures(pred, pred.prediccion)})
    pd.DataFrame(rows).to_csv(OUT / "comparacion_por_corte.csv", sep=";", index=False, encoding="utf-8-sig")
    ranking = pd.DataFrame(pools).sort_values("RMSE_pp")
    ranking.to_csv(OUT / "comparacion_oof.csv", sep=";", index=False, encoding="utf-8-sig")
    print(ranking[["modelo", "R2", "RMSE_pp", "MAE_pp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
