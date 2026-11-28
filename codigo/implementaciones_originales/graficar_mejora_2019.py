"""Figura exportable a partir de la evaluación ya verificada; no ajusta modelos."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
PILOT = OUT / "validacion_historial_v1/evaluacion_congelada_2019_piloto_boosting"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--escenario", choices=["boosting", "matricula"], default="boosting")
args = parser.parse_args()
if args.escenario == "matricula":
    PILOT = OUT / "validacion_historial_matricula_v1/evaluacion_congelada_2019"
check = json.loads((PILOT / "verificacion_independiente.json").read_text(encoding="utf-8"))
table = pd.DataFrame(check["metricas_recalculadas_desde_exportaciones"]).set_index("modelo")
names = [check["control"], check["nuevo"]]
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6), layout="constrained")
for ax, metric, label, good in zip(axes, ["R2", "RMSE_pp", "MAE_pp"], ["R²", "RMSE (pp)", "MAE (pp)"], ["Mayor es mejor", "Menor es mejor", "Menor es mejor"]):
    values = table.loc[names, metric].to_numpy()
    bars = ax.bar([0, 1], values, width=.58, color=["#58758f", "#b87625"])
    label_new = "LightGBM\nhistorial y repetidores" if args.escenario == "matricula" else "LightGBM\ncon historial"
    ax.set_xticks([0, 1], ["CatBoost actual\n20 variables", label_new], fontsize=9)
    ax.set_title(label + "\n" + good, fontsize=11, pad=10)
    ax.set_ylim(0, max(values) * 1.2)
    ax.bar_label(bars, fmt="%.4f" if metric == "R2" else "%.3f", padding=4, fontsize=10)
    ax.spines[["right", "top"]].set_visible(False)
fig.suptitle("Evaluación retrospectiva de 2019 · 71.792 observaciones", fontsize=13)
fig.supxlabel("Ajuste 2015–2018 · selección 2017–2018 · 2019 ya había sido explorado", fontsize=9)
target = OUT / ("mejora_historial_matricula_2019.png" if args.escenario == "matricula" else "mejora_historial_2019.png")
fig.savefig(target, dpi=190)
plt.close(fig)
print(target, flush=True)
