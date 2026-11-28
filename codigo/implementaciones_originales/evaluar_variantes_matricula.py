"""Congela variantes de composición o fraccionales y evalúa solo mejoras de desarrollo.

2019 es exploratorio. La elección usa predicciones de2017 y2018 en las mismas
filas del control; no se abre la nueva evaluación si ningún candidato mejora ambos errores.
"""
from datetime import datetime, timezone
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd

import evaluar_mejora_historial as evaluation
from historial_desercion import OUT, SOURCE, KEY_SOURCE, TARGET, YEAR, sha256
from mejorar_modelo_con_historial import prepared, measures, FOLDS
from evaluar_historial_matricula import add_repeaters

CONTROL = "LGBM_historial_matricula_15hojas_repetidores"
CONTROL_CV = OUT / "validacion_historial_matricula_v1/modelos"
CONTROL_FINAL = OUT / "validacion_historial_matricula_v1/evaluacion_congelada_2019"
PATHS = {"composicion": OUT / "validacion_composicion_matricula_v1",
         "fraccional": OUT / "validacion_fraccional_matricula_v1"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def freeze(directory, scenario):
    protocol = read(directory / "protocolo_antes_evaluacion.json")
    specs = protocol["especificaciones"]
    data, _, _ = prepared()
    ranking, hashes = [], {}
    for name, model_dir in [(CONTROL, CONTROL_CV)]+[(spec["nombre"], directory / "modelos") for spec in specs]:
        frames = []
        for year in FOLDS:
            stem = f"{name}_val{year}"
            path = model_dir / (stem+".json")
            record = read(path)
            assert record["estado"] == "ok", stem
            if name != CONTROL:
                assert record["especificacion"] == next(spec for spec in specs if spec["nombre"] == name)
            predictions = model_dir / (stem+"_pred.csv.gz")
            frame = pd.read_csv(predictions, sep=";").set_index("fila_csv")
            expected = data.loc[data[YEAR].eq(year)]
            assert frame.index.is_unique and set(frame.index) == set(expected.index)
            assert frame[YEAR].eq(year).all()
            assert np.allclose(frame[TARGET], expected.loc[frame.index, TARGET], rtol=0, atol=1e-12)
            assert np.array_equal(frame["total_alumnos"], expected.loc[frame.index, "total_alumnos"])
            actual = measures(frame, frame["prediccion"])
            for metric in ["R2", "RMSE_pp", "MAE_pp"]:
                assert abs(actual[metric]-record["metricas"][metric]) < 1e-8
            assert path.with_suffix(".joblib").exists()
            frames.append(frame)
            hashes[stem] = {"registro": sha256(path), "predicciones": sha256(predictions)}
        combined = pd.concat(frames)
        ranking.append({"modelo": name, **measures(combined, combined["prediccion"])})
    ranking = pd.DataFrame(ranking).sort_values(["RMSE_pp", "MAE_pp"])
    reference = ranking.loc[ranking["modelo"].eq(CONTROL)].iloc[0]
    eligible = ranking.loc[(ranking["modelo"] != CONTROL) & (ranking["RMSE_pp"] < reference["RMSE_pp"]-1e-10)
                           & (ranking["MAE_pp"] <= reference["MAE_pp"])]
    if eligible.empty:
        result = {"mejora_nueva_en_desarrollo": False, "control": CONTROL, "2019_nuevo_no_evaluado": True,
                  "criterio": "Se exigen menor RMSE y MAE no peor en predicciones OOF2017–2018.", "huellas_oof": hashes}
        (directory / "resultado_desarrollo.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        ranking.to_csv(directory / "ranking_verificado_desarrollo.csv", sep=";", index=False, encoding="utf-8-sig")
        print("Ninguna variante mejora conjuntamente RMSE y MAE; se conserva el control y no se abre una evaluación nueva de2019.", flush=True)
        return
    name = str(eligible.iloc[0]["modelo"])
    references = read(CONTROL_FINAL / "seleccion_fijada_antes_2019.json")["referencias"]
    references.update(protocol.get("bibliografia", {}))
    references.update(protocol.get("fuente_composicion", {}).get("bibliografia", {}))
    record = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "primario": name,
        "modelos_para_evaluar": [name], "control_desarrollo": CONTROL, "cortes_desarrollo": FOLDS,
        "familias_de_esta_ronda": ["lightgbm_"+scenario], "candidatos": specs,
        "seleccion_usa_2019": False, "2019_ya_explorado": True,
        "criterio": "Menor RMSE OOF entre variantes que también tienen MAE no peor que el control de47entradas.",
        "huellas_oof": hashes, "fuente_sha256": sha256(SOURCE), "claves_sha256": sha256(KEY_SOURCE),
        "referencias": references, "protocolo": protocol,
        "alcance": "Contraste retrospectivo exploratorio. No se acreditan vintages históricos ni disponibilidad operativa ex ante."}
    final = directory / "evaluacion_congelada_2019"
    final.mkdir(parents=True, exist_ok=True)
    path = final / "seleccion_fijada_antes_2019.json"
    if path.exists():
        old = read(path)
        assert old["primario"] == name and old["huellas_oof"] == hashes
    else:
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    ranking.to_csv(final / "ranking_congelado_desarrollo.csv", sep=";", index=False, encoding="utf-8-sig")
    (directory / "resultado_desarrollo.json").write_text(json.dumps({"mejora_nueva_en_desarrollo": True, "primario": name, "huellas_oof": hashes}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(ranking[["modelo", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)
    print("Variante fijada con desarrollo: " + name, flush=True)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--escenario", choices=list(PATHS), required=True)
    parser.add_argument("--fase", choices=["congelar", "evaluar"], default="congelar")
    args = parser.parse_args()
    directory = PATHS[args.escenario]
    evaluation.FINAL = directory / "evaluacion_congelada_2019"
    if args.fase == "congelar":
        freeze(directory, args.escenario)
        return
    decision = read(directory / "resultado_desarrollo.json")
    if not decision["mejora_nueva_en_desarrollo"]:
        print("No hay mejora nueva elegible; evaluación2019 omitida según la regla fijada.", flush=True)
        return
    protocol = read(directory / "protocolo_antes_evaluacion.json")
    if args.escenario == "composicion":
        from composicion_matricula import augment
        transform = lambda frame: augment(add_repeaters(frame))
    else:
        transform = add_repeaters
    def fitter(name):
        previous = joblib.load(directory / "modelos" / f"{name}_val2018.joblib")
        history = protocol["historia"]
        current = [column for column in previous["predictores"] if column not in history]
        return evaluation.fit_final(name, source_model_dir=directory / "modelos", specs=protocol["especificaciones"],
            config_override={"predictores": current, "categoricas": previous["categoricas"]}, data_transform=transform)
    evaluation.evaluate(fitter=fitter, data_transform=transform,
        comparators={"Referencia_LGBM47": CONTROL_FINAL / f"{CONTROL}_ajuste_2015_2018.joblib"})


if __name__ == "__main__":
    main()
