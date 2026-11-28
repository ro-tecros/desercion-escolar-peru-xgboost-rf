"""Ablación de historial con LightGBM, contrastada desde predicciones exportadas."""

from pathlib import Path
import csv
import hashlib
import json
import math
import sys


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
MODELS = OUT / "validacion_historial_v1/modelos"


def fingerprint(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def recalculate(path):
    import gzip
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as file:
        rows = [(int(r["fila_csv"]), float(r["tasa_desercion"]), float(r["total_alumnos"]), float(r["prediccion"]))
                for r in csv.DictReader(file, delimiter=";")]
    rows.sort(key=lambda x: x[0])
    assert len({r[0] for r in rows}) == len(rows)
    assert all(0 <= r[1] <= 1 and 0 <= r[3] <= 1 and r[2] > 0 for r in rows)
    n = len(rows)
    mean = math.fsum(r[1] for r in rows) / n
    sse = math.fsum((r[3] - r[1]) ** 2 for r in rows)
    sst = math.fsum((r[1] - mean) ** 2 for r in rows)
    signature = hashlib.sha256()
    for row, y, size, pred in rows:
        signature.update(f"{row}|{y.hex()}|{size.hex()}\n".encode("utf-8"))
    return {"n": n, "R2": 1 - sse / sst, "RMSE_pp": 100 * math.sqrt(sse / n),
            "MAE_pp": 100 * math.fsum(abs(r[3] - r[1]) for r in rows) / n,
            "firma_cohorte_y_target": signature.hexdigest()}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    comparisons, raw = [], []
    for year in [2017, 2018]:
        results = {}
        parameters = []
        for name in ["LGBM_base31_31hojas", "LGBM_historia_31hojas"]:
            stem = f"{name}_val{year}"
            record_path = MODELS / (stem + ".json")
            pred_path = MODELS / (stem + "_pred.csv.gz")
            record = json.loads(record_path.read_text(encoding="utf-8"))
            assert record["estado"] == "ok"
            parameters.append(record["especificacion"]["params"])
            metric = recalculate(pred_path)
            assert metric["n"] == (69494 if year == 2017 else 70719)
            for key in ["R2", "MAE_pp", "RMSE_pp"]:
                assert abs(metric[key] - record["metricas"][key]) < 1e-8
            metric.update({"modelo": name, "validacion": year,
                           "registro_sha256": fingerprint(record_path), "predicciones_sha256": fingerprint(pred_path)})
            results[name] = metric
            raw.append(metric)
        assert parameters[0] == parameters[1]
        old, new = results["LGBM_base31_31hojas"], results["LGBM_historia_31hojas"]
        assert old["firma_cohorte_y_target"] == new["firma_cohorte_y_target"]
        comparisons.append({"validacion": year, "n": old["n"], "R2_sin_historia": old["R2"], "R2_con_historia": new["R2"],
            "MAE_sin_historia_pp": old["MAE_pp"], "MAE_con_historia_pp": new["MAE_pp"],
            "RMSE_sin_historia_pp": old["RMSE_pp"], "RMSE_con_historia_pp": new["RMSE_pp"],
            "delta_R2": new["R2"] - old["R2"],
            "reduccion_RMSE_pct": 100 * (old["RMSE_pp"] - new["RMSE_pp"]) / old["RMSE_pp"],
            "reduccion_MAE_pct": 100 * (old["MAE_pp"] - new["MAE_pp"]) / old["MAE_pp"]})
    result = {"comparaciones": comparisons, "metricas_recalculadas": raw,
              "mismos_registros_y_target": True, "misma_configuracion_31_hojas": True,
              "seleccion_iteraciones": "Cada candidato usa su propia parada en el año de validación; ambos siguen la misma regla.",
              "2019_incluido": False, "evaluacion_independiente": False,
              "alcance": "Ablación de desarrollo. Cambia el historial y, como resultado de la misma regla de parada, puede cambiar el número de iteraciones. No prueba un efecto causal ni estabilidad en otros años."}
    (OUT / "aporte_historial_verificado.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["APORTE DEL HISTORIAL CON LIGHTGBM", "", "Comparación de 31 variables frente a 31 + 41 históricas, con 31 hojas y la misma regla de parada.",
             "Las predicciones exportadas se recalcularon con una implementación independiente. Se verificó que cada pareja contiene los mismos registros, matrículas y respuestas.", ""]
    for row in comparisons:
        lines += [f"Validación {row['validacion']}; n={row['n']}",
                  f"R2: {row['R2_sin_historia']:.6f} a {row['R2_con_historia']:.6f}.",
                  f"RMSE: {row['RMSE_sin_historia_pp']:.6f} a {row['RMSE_con_historia_pp']:.6f} pp; reducción {row['reduccion_RMSE_pct']:.3f}%.",
                  f"MAE: {row['MAE_sin_historia_pp']:.6f} a {row['MAE_con_historia_pp']:.6f} pp; reducción {row['reduccion_MAE_pct']:.3f}%.", ""]
    lines += [result["alcance"], "", "Sustento: información histórica administrativa en MINEDU (2024); boosting por histogramas en Ke et al. (2017); validación de datos dependientes en Roberts et al. (2017). La adaptación a tasas agregadas y el rendimiento aquí reportado son del experimento local.",
              "https://repositorio.minedu.gob.pe/handle/20.500.12799/10990",
              "https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree",
              "https://doi.org/10.1111/ecog.02881"]
    (OUT / "APORTE_HISTORIAL.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    positions = np.arange(2)
    for ax, key, label in zip(axes, ["R2", "RMSE_pp", "MAE_pp"], ["R²", "RMSE (pp)", "MAE (pp)"]):
        old = [r[key] for r in raw if r["modelo"] == "LGBM_base31_31hojas"]
        new = [r[key] for r in raw if r["modelo"] == "LGBM_historia_31hojas"]
        bars1 = ax.bar(positions - .18, old, .36, label="Sin historial", color="#466c92")
        bars2 = ax.bar(positions + .18, new, .36, label="Con historial", color="#d19b37")
        ax.set_xticks(positions, ["2017", "2018"])
        ax.set_xlabel("Año de validación")
        ax.set_title(label)
        ax.set_ylim(0, max(old + new) * 1.22)
        ax.bar_label(bars1, fmt="%.3f", padding=3, fontsize=8)
        ax.bar_label(bars2, fmt="%.3f", padding=3, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("Aporte del historial con LightGBM de 31 hojas", fontsize=13)
    fig.savefig(OUT / "aporte_historial_2017_2018.png", dpi=180)
    plt.close(fig)
    print(json.dumps(comparisons, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
