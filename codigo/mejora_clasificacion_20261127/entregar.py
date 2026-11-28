"""Cerrar la entrega: comprobar resultados, gráficos, resumen e integridad."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import joblib
import numpy as np
import pandas as pd

from comun_mejora import ROOT, OUT, LEVELS, CANONICAL, LABEL, label, read_json, save_json, sha256


def rotulos_calibracion():
    # La función de calibración reutilizada llevaba una descripción de su estudio
    # original (2021–2022). Corregir solo el rótulo; a, b y predicciones no cambian.
    for pop in LEVELS:
        path = OUT / pop / "seleccion_antes_evaluar_2023.json"
        selection = read_json(path)
        for cal in selection["calibradores"].values():
            cal["metodo"] = "Sigmoide monótona sobre logit de probabilidades OOF 2022"
        save_json(path, selection)
        model_path = OUT / pop / "modelo_mejorado.joblib"
        model = joblib.load(model_path)
        model["calibracion"] = selection["calibradores"][model["seleccion"]]
        joblib.dump(model, model_path, compress=3)


def graficos_correlacion():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "savefig.facecolor": "white"})
    names = [label(c) for c in CANONICAL + [LABEL]]
    for pop in LEVELS:
        frame = pd.read_csv(OUT / pop / "matriz_spearman_2022.csv", sep=";").set_index("variable")
        a = frame.loc[CANONICAL + [LABEL], CANONICAL + [LABEL]].to_numpy()
        fig, ax = plt.subplots(figsize=(13.8, 11.5), layout="constrained")
        im = ax.imshow(a, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)), names, rotation=55, ha="right", fontsize=9)
        ax.set_yticks(range(len(names)), names, fontsize=9)
        for i in range(len(names)):
            for j in range(len(names)):
                v = a[i, j]
                ax.text(j, i, f"{v:.2f}" if np.isfinite(v) else "—", ha="center", va="center",
                        fontsize=8, color="white" if abs(v) > .62 else "#222222")
        fig.colorbar(im, ax=ax, shrink=.7, label="ρ de Spearman")
        title = "Secundaria" if pop == "secundaria" else "EBA avanzado"
        ax.set_title(f"{title} · variables y clase de deserción · 2022",
                     loc="left", fontsize=14, fontweight="bold", pad=18)
        fig.savefig(OUT / pop / "matriz_correlacion_2022.png", dpi=170,
                    bbox_inches="tight", pad_inches=.25)
        plt.close(fig)
    both = pd.read_csv(OUT / "correlacion_objetivo_2022.csv", sep=";").set_index("variable").loc[CANONICAL]
    a = both[["secundaria", "eba"]].to_numpy()
    fig, ax = plt.subplots(figsize=(10, 8.5), layout="constrained")
    im = ax.imshow(a, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks([0, 1], ["Secundaria", "EBA avanzado"], fontsize=12)
    ax.set_yticks(range(len(CANONICAL)), [label(c) for c in CANONICAL], fontsize=10)
    for i in range(len(CANONICAL)):
        for j in range(2):
            ax.text(j, i, f"{a[i,j]:+.3f}", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.set_title("Correlación con la clase de deserción\nSpearman · grupos educativos de 2022",
                 loc="left", fontsize=15, fontweight="bold", pad=18)
    fig.colorbar(im, ax=ax, shrink=.72, label="ρ de Spearman")
    ax.set_xlabel("Clase 1: al menos un desertor. Asociación descriptiva; no causal.", labelpad=14, fontsize=9)
    fig.savefig(OUT / "figuras/01_correlaciones_objetivo_2022.png", dpi=180,
                bbox_inches="tight", pad_inches=.25)
    plt.close(fig)


def resumen():
    lines = ["CLASIFICACIÓN: MEJORA, VARIABLES Y CORRELACIONES", "Fecha: 27/11/2026", "",
             "La clase es 1 si el grupo servicio × grado × año registra al menos un desertor.",
             "No es una predicción del porcentaje D/N ni una clasificación de estudiantes.", "",
             "Se probaron 4 recetas nuevas y 12 mezclas por población, junto con el RF de control.",
             "La selección usa AP media de validación temporal 2021 y 2022. Calibración y umbral: solo 2022.",
             "2023 ya se había examinado; los resultados siguientes son una comparación retrospectiva.", ""]
    for pop in LEVELS:
        title = "SECUNDARIA" if pop == "secundaria" else "EBA AVANZADO"
        f = pd.read_csv(OUT / pop / "comparacion_2023.csv", sep=";").set_index("version")
        old, new = f.loc["Original_publicado"], f.loc["Seleccionado_mejora"]
        lines += [title, f"Receta elegida en desarrollo: {new.modelo}. Grupos 2023: {int(new.n):,}.",
                  "Métrica                          Original       Candidato      Cambio (puntos)"]
        for key, name in [("ROC_AUC", "AUC ROC"), ("AP", "AP"), ("exactitud", "Exactitud"),
                          ("exactitud_balanceada", "Exactitud balanceada"), ("precision", "Precisión de alertas"),
                          ("sensibilidad", "Sensibilidad"), ("F1", "F1 positivo"), ("F1_macro", "F1 macro")]:
            lines.append(f"{name:30s} {100*old[key]:9.2f} % {100*new[key]:11.2f} % {100*(new[key]-old[key]):+13.2f}")
        lines += [f"Falsas alertas: {int(old.FP):,} → {int(new.FP):,}; casos no detectados: {int(old.FN):,} → {int(new.FN):,}."]
        if new.ROC_AUC <= old.ROC_AUC and new.AP <= old.AP:
            lines += ["La búsqueda no mejoró el ranking en 2023: AUC y AP no superan al original."]
            if new.precision > old.precision and new.sensibilidad < old.sensibilidad:
                lines += ["El nuevo punto de decisión reduce falsas alertas y mejora precisión y F1 macro, con pérdida de sensibilidad.",
                          "Es una mejora del balance de decisiones, manteniendo el mismo estimador y orden de riesgo."]
            elif new.sensibilidad > old.sensibilidad and new.FP > old.FP:
                lines += ["El aumento de sensibilidad y F1 positivo viene acompañado de más falsas alertas y menor F1 macro.",
                          "Para un balance entre ambas clases conviene conservar la versión original de EBA por ahora."]
        elif new.ROC_AUC > old.ROC_AUC and new.AP > old.AP:
            lines += ["La receta mejora AUC y AP en esta comparación retrospectiva.",
                      "Revisar los intervalos pareados y el intercambio entre precisión y sensibilidad antes de adoptar."]
        else:
            lines += ["AUC y AP cambian en direcciones distintas; no hay superioridad en todas las métricas."]
        lines += ["Mayor uso predictivo por bloques (caída de AP al permutar, puntos):"]
        blocks = pd.read_csv(OUT / pop / "importancia_permutacion_bloques.csv", sep=";")
        for row in blocks.head(4).itertuples(index=False):
            lines.append(f"  {row.bloque}: {100*row.caida_AP:.3f} ± {100*row.SD_AP:.3f} (SD).")
        lines += ["Principales variables individuales (caída de AP, puntos):"]
        individual = pd.read_csv(OUT / pop / "importancia_permutacion_variables.csv", sep=";")
        for row in individual.head(5).itertuples(index=False):
            lines.append(f"  {row.etiqueta}: {100*row.caida_AP:.3f}.")
        lines += ["", f"Informe: {pop}/INFORME_MEJORA_Y_VARIABLES.txt", ""]
    corr = pd.read_csv(OUT / "correlacion_objetivo_2022.csv", sep=";")
    lines += ["CORRELACIÓN SPEARMAN CON LA CLASE, 2022", "Variable;Secundaria;EBA avanzado"]
    lines += [f"{label(r.variable)};{r.secundaria:+.3f};{r.eba:+.3f}" for r in corr.itertuples(index=False)]
    lines += ["", "Cómo interpretar:",
              "Correlación: asociación directa entre una variable y la clase. Faltantes excluidos por pares.",
              "Importancia: cuánto empeora el modelo fijado al alterar una variable o bloque.",
              "Las historias de deserción están correlacionadas entre sí: examinar también bloques.",
              "SD entre permutaciones no es IC. La importancia no indica la dirección de una relación.",
              "La matrícula se relaciona con tener al menos un caso: grupos grandes tienen más oportunidades de registrar alguno.",
              "Ninguna de estas medidas demuestra que modificar una variable cause menos deserción.",
              "La disponibilidad de desenlaces históricos antes de la fecha de alerta requiere comprobarse para uso prospectivo.", "",
              "Los modelos originales permanecen intactos. modelo_mejorado.joblib identifica el candidato del experimento;",
              "no garantiza que sea superior al original. comparacion_2023.csv separa ranking y cambio de umbral.",
              "Ver bootstrap_diferencias_vs_original.csv para IC pareados por servicio, condicionales al ajuste.",
              "Ver verificacion_independiente.json para la comprobación de etiquetas, ajustes temporales, métricas y correlaciones."]
    (OUT / "LEER_RESULTADOS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    save_json(OUT / "codigo_entrega_sha256.json", {p.name: sha256(p) for p in Path(__file__).parent.iterdir() if p.is_file()})


if __name__ == "__main__":
    rotulos_calibracion()
    from verificar_mejora import run
    from mejorar import close, plots_and_report
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        run()
    for pop in LEVELS:
        plots_and_report(pop)
    graficos_correlacion()
    resumen()
    close()
    print("Entrega verificada y gráficos de correlación revisados.", flush=True)
