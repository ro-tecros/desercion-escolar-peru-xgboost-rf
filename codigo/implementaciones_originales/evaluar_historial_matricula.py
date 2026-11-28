"""Congela el contraste de matrícula/historial y lo evalúa sin usar 2019 para seleccionar."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys

import numpy as np
import pandas as pd

import evaluar_mejora_historial as evaluation
from historial_desercion import OUT, SOURCE, KEY_SOURCE, YEAR, TARGET, sha256
from mejorar_modelo_con_historial import prepared, measures, FOLDS

CV = OUT / "validacion_historial_matricula_v1"
FINAL = CV / "evaluacion_congelada_2019"
FINAL.mkdir(parents=True, exist_ok=True)
evaluation.FINAL = FINAL


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def add_repeaters(data):
    data["repetidores_fraccion_actual"] = data["repetidor"] / data["total_alumnos"]
    inconsistent = data["repetidores_fraccion_actual"].gt(1)
    data.loc[inconsistent, "repetidores_fraccion_actual"] = np.nan
    data["repetidores_inconsistentes"] = inconsistent.astype("int8")
    return data


def freeze():
    protocol = read(CV / "protocolo_antes_evaluacion.json")
    specs = protocol["variantes"]
    data, _, _ = prepared()
    rows, hashes = [], {}
    for spec in specs:
        frames = []
        for year in FOLDS:
            stem = f"{spec['nombre']}_val{year}"
            record_path = CV / "modelos" / (stem + ".json")
            record = read(record_path)
            assert record["estado"] == "ok" and record["especificacion"] == spec, stem
            pred_path = record_path.with_name(stem + "_pred.csv.gz")
            frame = pd.read_csv(pred_path, sep=";").set_index("fila_csv")
            expected = data.loc[data[YEAR].eq(year)]
            assert frame.index.is_unique and set(frame.index) == set(expected.index)
            assert np.allclose(frame[TARGET], expected.loc[frame.index, TARGET], rtol=0, atol=1e-12)
            assert frame[YEAR].eq(year).all()
            actual = measures(frame, frame["prediccion"])
            for key in ["R2", "RMSE_pp", "MAE_pp"]:
                assert abs(actual[key]-record["metricas"][key]) < 1e-8
            assert record_path.with_suffix(".joblib").exists()
            hashes[stem] = {"registro": sha256(record_path), "predicciones": sha256(pred_path)}
            frames.append(frame)
        joined = pd.concat(frames)
        rows.append({"modelo": spec["nombre"], "repetidores_actuales": spec["repetidores_actuales"], **measures(joined, joined["prediccion"])})
    ranking = pd.DataFrame(rows).sort_values(["RMSE_pp", "MAE_pp"])
    reference = ranking.loc[~ranking["repetidores_actuales"]].iloc[0]
    balanced = ranking.loc[(ranking["RMSE_pp"] <= reference["RMSE_pp"]) & (ranking["MAE_pp"] <= reference["MAE_pp"])]
    primary = balanced.iloc[0]
    names = list(dict.fromkeys([str(primary["modelo"]), str(reference["modelo"])]))
    record = {"fecha_utc": datetime.now(timezone.utc).isoformat(), "primario": str(primary["modelo"]),
        "modelos_para_evaluar": names, "mejor_sin_repetidores": str(reference["modelo"]),
        "criterio": "Menor RMSE OOF 2017–2018 entre candidatos con MAE no peor que la mejor versión de historial/matrícula sin repetidores.",
        "seleccion_usa_2019": False, "2019_ya_explorado": True, "cortes_desarrollo": FOLDS,
        "familias_de_esta_ronda": ["lightgbm_historial_matricula"], "candidatos": specs,
        "huellas_oof": hashes, "fuente_sha256": sha256(SOURCE), "claves_sha256": sha256(KEY_SOURCE),
        "referencias": protocol["bibliografia"], "protocolo": protocol,
        "alcance": "Comparación retrospectiva que reduce entradas de publicación posterior. No se acreditan vintages históricos ni disponibilidad operativa ex ante. Los repetidores contemporáneos se conservan como escenario explícito separado."}
    path = FINAL / "seleccion_fijada_antes_2019.json"
    if path.exists():
        old = read(path)
        assert old["primario"] == record["primario"] and old["huellas_oof"] == hashes
    else:
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    ranking.to_csv(FINAL / "ranking_congelado_desarrollo.csv", sep=";", index=False, encoding="utf-8-sig")
    print(ranking[["modelo", "R2", "MAE_pp", "RMSE_pp"]].to_string(index=False), flush=True)
    print("Selección fijada solo con desarrollo: " + record["primario"], flush=True)


def final_model(name):
    protocol = read(CV / "protocolo_antes_evaluacion.json")
    spec = next(s for s in protocol["variantes"] if s["nombre"] == name)
    categorical = ["d_niv_mod", "dsc_grado"]
    features = categorical + [YEAR, "total_alumnos"]
    if spec["repetidores_actuales"]:
        features += ["repetidores_fraccion_actual", "repetidores_inconsistentes"]
    assert not set(features) & {"retiro", "desertores", TARGET, "cod_mod", "anexo", "d_estado", "d_gestion", "d_dpto"}
    return evaluation.fit_final(name, source_model_dir=CV / "modelos", specs=protocol["variantes"],
        config_override={"predictores": features, "categoricas": categorical}, data_transform=add_repeaters)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fase", choices=["congelar", "evaluar"], default="congelar")
    args = parser.parse_args()
    if args.fase == "congelar":
        freeze()
    else:
        pilot = OUT / "validacion_historial_v1/evaluacion_congelada_2019_piloto_boosting/LGBM_historia_31hojas_ajuste_2015_2018.joblib"
        evaluation.evaluate(fitter=final_model, data_transform=add_repeaters,
            comparators={"LGBM_historia_31hojas": pilot})
        # Añade las condiciones propias de este escenario al informe común.
        path = FINAL / "INFORME_MEJORA.txt"
        text = path.read_text(encoding="utf-8").split("CONDICIONES DEL CONTRASTE DE MATRÍCULA")[0].rstrip()
        text += ("\n\nCONDICIONES DEL CONTRASTE DE MATRÍCULA\n"
            "Se excluyen padrón, coordenadas, infraestructura y macroeconomía contemporánea de los nuevos candidatos.\n"
            "La repetición actual se estudia separadamente. La definición sugiere conocimiento al matricular, pero su publicación histórica no está acreditada.\n"
            "No se eliminan filas por incoherencias de repetidores: la fracción queda ausente y una marca identifica esa condición.\n"
            "La historia usa solo años anteriores y mantiene las limitaciones de vintage de la entrega.\n")
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
