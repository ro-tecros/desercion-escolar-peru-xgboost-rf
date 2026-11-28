"""Verifica las métricas exportadas y estima incertidumbre pareada por servicio.

Ejecutar después de evaluar_alternativas_modelo.py --fase todo.
El bootstrap describe variación entre servicios dentro de 2019; no valida otros años.
"""

from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "resultados_modelamiento_s2/train_2015_2018_test_2019"
OUT = BASE / "evaluacion_alternativas_20261126"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    result = json.loads((OUT / "resultado_evaluacion.json").read_text(encoding="utf-8"))
    frozen = json.loads((OUT / "seleccion_congelada_antes_test.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(OUT / "predicciones_2019.csv.gz", sep=";")
    table = pd.read_csv(OUT / "evaluacion_exploratoria_2019.csv", sep=";")
    for name, data in predictions.groupby("modelo", sort=False):
        assert len(data) == 71792 and not data["fila_fuente"].duplicated().any()
        assert data["prediccion"].between(0, 1).all()
        y, pred = data["observado"].to_numpy(), data["prediccion"].to_numpy()
        assert np.isfinite(y).all() and np.isfinite(pred).all()
        row = table.loc[table["modelo"].eq(name)].iloc[0]
        error = pred - y
        assert np.isclose(row["RMSE_pp"], 100 * np.sqrt(np.mean(error ** 2)), atol=1e-10, rtol=0)
        assert np.isclose(row["MAE_pp"], 100 * np.mean(np.abs(error)), atol=1e-10, rtol=0)
        assert np.isclose(row["R2"], 1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2), atol=1e-10, rtol=0)
    for name, expected in frozen["protegidos"].items():
        path = ROOT / ("df_combined_2015_2023.csv" if name == "datos" else "modelamiento S2.ipynb")
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    # La geografía ya fue alineada y auditada con el CSV original en el experimento anterior.
    geography = pd.read_csv(BASE / "seleccion_variables/geografia_registros_2019.csv.gz", sep=";",
                            dtype={"cod_mod": "string", "anexo": "string"})
    assert len(geography) == 71792 and geography["fila_csv"].is_unique
    control = predictions.loc[predictions["modelo"].eq(result["control"])].set_index("fila_fuente")
    alternative = predictions.loc[predictions["modelo"].eq(result["alternativa_evaluada"])].set_index("fila_fuente")
    alternative = alternative.loc[control.index]
    assert np.array_equal(control["observado"], alternative["observado"])
    joined = control.join(geography.set_index("fila_csv")[["cod_mod", "anexo"]], validate="one_to_one")
    assert not joined[["cod_mod", "anexo"]].isna().any().any()
    joined["sq_control"] = (control["prediccion"] - control["observado"]) ** 2
    joined["sq_nuevo"] = (alternative["prediccion"] - alternative["observado"]) ** 2
    grouped = joined.groupby(["cod_mod", "anexo"], observed=True).agg(
        n=("observado", "size"), sq_control=("sq_control", "sum"), sq_nuevo=("sq_nuevo", "sum"))
    assert len(grouped) == 14853
    rng = np.random.default_rng(42)
    gains_pp, gains_pct = [], []
    for _ in range(1000):
        # Repetir un servicio repite juntos todos sus grados.
        counts = rng.multinomial(len(grouped), np.full(len(grouped), 1 / len(grouped)))
        denominator = counts @ grouped["n"].to_numpy()
        rmse_control = 100 * np.sqrt((counts @ grouped["sq_control"].to_numpy()) / denominator)
        rmse_new = 100 * np.sqrt((counts @ grouped["sq_nuevo"].to_numpy()) / denominator)
        gains_pp.append(rmse_control - rmse_new)
        gains_pct.append(100 * (rmse_control - rmse_new) / rmse_control)
    check = {
        "metricas_recalculadas": True, "predicciones_completas_y_acotadas": True,
        "base_y_notebook_sin_cambios": True, "servicios": len(grouped), "replicas": 1000,
        "unidad_bootstrap": "cod_mod + anexo; grados del mismo servicio juntos",
        "control": result["control"], "alternativa": result["alternativa_evaluada"],
        "ganancia_rmse_pp_ic95": np.quantile(gains_pp, [.025, .975]).tolist(),
        "ganancia_rmse_relativa_pct_ic95": np.quantile(gains_pct, [.025, .975]).tolist(),
        "semilla": 42,
        "alcance": "Intervalo percentil condicionado a los modelos ajustados y al año 2019. No incorpora variación entre años, incertidumbre de ajuste ni servicios no observados.",
    }
    (OUT / "verificacion_y_bootstrap.json").write_text(json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    marker = "VERIFICACIÓN ADICIONAL Y BOOTSTRAP POR SERVICIO"
    report_path = OUT / "INFORME_EVALUACION.txt"
    report = report_path.read_text(encoding="utf-8").split(marker)[0].rstrip()
    lower, upper = check["ganancia_rmse_pp_ic95"]
    report += (f"\n\n{marker}\nMétricas de las predicciones exportadas recalculadas y verificadas.\n"
               f"Bootstrap pareado: 1000 réplicas de {len(grouped)} servicios, manteniendo juntos sus grados.\n"
               f"IC percentil 95% de la ganancia de RMSE: [{lower:.6f}, {upper:.6f}] puntos porcentuales.\n"
               "Positivo significa mejora de la alternativa. Este intervalo describe variación entre servicios en 2019; no confirma estabilidad temporal.\n")
    by_group = pd.read_csv(OUT / "metricas_por_grupo_2019.csv", sep=";")
    size_rows = by_group.loc[
        by_group["dimension"].eq("matricula")
        & by_group["modelo"].isin([result["control"], result["alternativa_evaluada"]]),
        ["modelo", "grupo", "n", "RMSE_pp", "MAE_pp"],
    ]
    report += "\nERROR POR TAMAÑO DEL GRUPO EN 2019\n" + size_rows.round(6).to_string(index=False) + "\n"
    report += ("\nSIGUIENTE EXPERIMENTO PROPUESTO\n"
               "Contrastar historial estrictamente anterior: tasa previa, tendencia y matrícula previa por servicio-grado. "
               "Su aporte debe medirse con los mismos cortes; esta evaluación no le atribuye una mejora ya comprobada.\n")
    report_path.write_text(report, encoding="utf-8")
    print(json.dumps(check, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
