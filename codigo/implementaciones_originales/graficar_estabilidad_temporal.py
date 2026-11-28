"""Figura científica de resultados temporales, sin reestimar parámetros."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
STABILITY = OUT / "estabilidad_temporal_v1"
check = json.loads((STABILITY / "verificacion_independiente_estabilidad.json").read_text(encoding="utf-8"))
assert check["modelos_verificados"] == check["modelos_previstos"] == 16
table = pd.read_csv(STABILITY / "metricas_recalculadas_independientes.csv", sep=";")
labels = {"LGBM_base31_31hojas": ("31 entradas, sin historial", "#466c92", "o"),
    "LGBM_historia_31hojas": ("72 entradas, con historial", "#b87625", "s"),
    "LGBM_historial_matricula_31hojas": ("45: matrícula e historial", "#487a62", "^"),
    "LGBM_historial_matricula_15hojas_repetidores": ("47: añade repetidores", "#985b82", "D")}
fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.6))
fig.subplots_adjust(left=.055, right=.99, top=.81, bottom=.27, wspace=.24)
for ax, metric, title in zip(axes, ["R2", "RMSE_pp", "MAE_pp"], ["R² · mayor es mejor", "RMSE (pp) · menor es mejor", "MAE (pp) · menor es mejor"]):
    for name, (label, color, marker) in labels.items():
        rows = table.loc[table["modelo"].eq(name)].sort_values("evaluacion")
        ax.plot(rows["evaluacion"], rows[metric], color=color, marker=marker, label=label, linewidth=1.6, markersize=5)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([2020, 2021, 2022, 2023])
    ax.set_xlabel("Año evaluado")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    if metric == "R2":
        ax.axhline(0, color="#64748b", linewidth=.8, linestyle="--")
handles, legend_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(.5, .055), ncol=2, frameon=False, fontsize=9)
fig.suptitle("LightGBM en secundaria · estabilidad con configuraciones fijadas en 2017–2018", fontsize=13, y=.97)
fig.text(.5, .015, "Cada ajuste usa años anteriores. Contraste retrospectivo; 2020–2022 tienen salvedad de promoción guiada.", ha="center", fontsize=9)
fig.savefig(OUT / "estabilidad_modelos_2020_2023.png", dpi=180)
plt.close(fig)

repetition = pd.read_csv(STABILITY / "distribucion_repeticion_por_anio.csv", sep=";")
response = pd.read_csv(STABILITY / "distribucion_respuesta_por_anio.csv", sep=";")
fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.4), layout="constrained")
axes[0].plot(repetition["año"], repetition["repetidores_por_matricula_pp"], marker="o", color="#466c92")
axes[0].set_title("Σ repetidores / Σ matrículas (%)", fontsize=11)
axes[1].plot(response["año"], response["media_tasa_pp"], marker="o", color="#b87625")
axes[1].set_title("Media de tasas por servicio-grado (%)", fontsize=11)
for ax in axes:
    ax.axvspan(2020, 2022, color="#cbd5e1", alpha=.35, label="Periodos de promoción guiada")
    ax.set_ylim(bottom=0)
    ax.set_xticks([2015, 2017, 2019, 2021, 2023])
    ax.set_xlabel("Año")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
axes[0].legend(frameon=False, fontsize=8, loc="upper right")
fig.suptitle("Cambios de distribución en la misma base de secundaria", fontsize=13)
fig.supxlabel("El sombreado aporta contexto temporal; no identifica un efecto causal. Las dos tasas usan ponderaciones distintas.", fontsize=9)
fig.savefig(OUT / "cambios_repeticion_respuesta_2015_2023.png", dpi=180)
plt.close(fig)
print(OUT / "estabilidad_modelos_2020_2023.png", flush=True)
print(OUT / "cambios_repeticion_respuesta_2015_2023.png", flush=True)
