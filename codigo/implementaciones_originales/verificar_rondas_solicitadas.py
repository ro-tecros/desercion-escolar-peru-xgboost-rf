"""Recalcula las métricas con el CSV fuente; no llama al calculador del ajuste."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from familias_solicitadas_tesis import ROOT, RESULTS, OLD, FOLDS, sha256, specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parcial", action="store_true")
    args = parser.parse_args()
    eda = json.loads((ROOT / "resultados_exploracion_20261126/manifest_exploracion_actual.json").read_text(encoding="utf-8"))
    assert all(sha256(ROOT / name) == digest for name, digest in eda["fuentes_sha256"].items())
    source = pd.read_csv(ROOT / "df_combined_2015_2023.csv", sep=";",
                         usecols=["d_niv_mod", "año", "total_alumnos", "desertores", "tasa_desercion", "repetidor"])
    assert np.allclose(source.tasa_desercion, source.desertores/source.total_alumnos, atol=1e-12, rtol=0)
    protocols = [(RESULTS / "modelos", RESULTS / "protocolo_ronda1_antes_ajustes.json", specs())]
    context_protocol = RESULTS / "contexto_y_rf_nativo/protocolo_antes_ajustes.json"
    if context_protocol.exists():
        context_spec = json.loads(context_protocol.read_text(encoding="utf-8"))["candidatos"]
        protocols.append((context_protocol.parent / "modelos", context_protocol, context_spec))
    records, incomplete, twin = [], [], []
    for directory, protocol, candidates in protocols:
        for spec in candidates:
            for year in FOLDS:
                stem = directory / f"{spec['nombre']}_val{year}"
                record_path = directory / (stem.name+".json")
                if not record_path.exists() or json.loads(record_path.read_text(encoding="utf-8")).get("estado") != "ok":
                    incomplete.append(stem.name)
                    continue
                record = json.loads(record_path.read_text(encoding="utf-8"))
                assert record["protocolo_sha256"] == sha256(protocol)
                frame = pd.read_csv(directory / (stem.name+"_pred.csv.gz"), sep=";")
                expected = source.loc[source["año"].eq(year) & source.d_niv_mod.eq("Secundaria")]
                assert len(frame) == len(expected) and frame.fila_csv.is_unique
                assert set(frame.fila_csv) == set(expected.index)
                raw = expected.loc[frame.fila_csv]
                assert np.allclose(frame.tasa_desercion, raw.tasa_desercion, atol=1e-14, rtol=0)
                assert np.array_equal(frame.total_alumnos, raw.total_alumnos)
                assert np.isfinite(frame.prediccion).all() and frame.prediccion.between(0, 1).all()
                metrics = {"R2": float(r2_score(raw.tasa_desercion, frame.prediccion)),
                           "MAE_pp": float(100*mean_absolute_error(raw.tasa_desercion, frame.prediccion)),
                           "RMSE_pp": float(100*np.sqrt(mean_squared_error(raw.tasa_desercion, frame.prediccion)))}
                assert all(abs(value-record["metricas"][name]) < 1e-9 for name, value in metrics.items())
                assert record["recarga_max_diferencia"] < 1e-10
                bundle = joblib.load(directory / (stem.name+".joblib"))
                assert bundle["ajuste"] == [2015, year-1] and bundle["validacion"] == year
                assert len(bundle["predictores"]) in [47, 48, 55]
                assert not set(bundle["predictores"]) & {"tasa_desercion", "desertores", "hubo_desercion", "retiro", "cod_mod", "anexo", "d_estado"}
                if spec["familia"] == "twin":
                    diagnostic = bundle["modelo"].diagnostico_optimizacion_
                    assert len(diagnostic) == 2
                    for bound in diagnostic:
                        assert bound["brecha_por_fila"] <= bundle["modelo"].gap_tol
                        assert bound["filas"] == len(source.loc[source["año"].lt(year) & source.d_niv_mod.eq("Secundaria")])
                    twin.append({"modelo": spec["nombre"], "validacion": year, "optimizacion": diagnostic})
                records.append({"modelo": spec["nombre"], "validacion": year, "n": len(frame), **metrics})
    if not args.parcial:
        assert not incomplete, incomplete
        assert len(twin) == 4
    # Contraste del contexto de matrícula desde las claves y los conteos del CSV,
    # sin llamar a la función que creó las ocho variables.
    context_path = RESULTS / "contexto_actual_servicio_hasta_2018.joblib"
    context_ok = False
    if context_path.exists():
        cached = joblib.load(context_path)
        c = cached["datos"]
        keys = pd.read_csv(ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv", sep=";",
                           dtype={"cod_mod": "string", "anexo": "string"}, usecols=["cod_mod", "anexo"])
        work = source.loc[c.index, ["año", "total_alumnos", "repetidor"]].copy()
        work["cod_mod"] = keys.loc[c.index, "cod_mod"]
        work["anexo"] = keys.loc[c.index, "anexo"]
        group = work.groupby(["cod_mod", "anexo", "año"], observed=True)
        total = group.total_alumnos.transform("sum")
        assert np.allclose(c.ctx_log1p_matricula_servicio, np.log1p(total), atol=1e-12, rtol=0)
        assert np.allclose(c.ctx_repetidores_fraccion_servicio, group.repetidor.transform("sum")/total, atol=1e-12, rtol=0)
        assert np.allclose(c.ctx_fraccion_matricula_grado, work.total_alumnos/total, atol=1e-12, rtol=0)
        assert np.array_equal(c.ctx_numero_grados_observados, group.total_alumnos.transform("size"))
        assert cached["cambiar_respuestas_no_cambia_contexto"] and cached["retirar_futuro_no_cambia_contexto_previo"]
        context_ok = True
    result = {"fuentes_originales_intactas": True, "verificacion_parcial": args.parcial,
              "ajustes_verificados": len(records), "pendientes": incomplete, "metricas_independientes": records,
              "twin_certificados": twin, "contexto_recalculado_desde_fuente": context_ok,
              "seleccion_no_es_prueba_externa": True}
    destination = RESULTS / ("verificacion_parcial.json" if args.parcial else "verificacion_independiente_desarrollo.json")
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verificados": len(records), "pendientes": len(incomplete), "contexto_verificado": context_ok}), flush=True)


if __name__ == "__main__":
    main()
