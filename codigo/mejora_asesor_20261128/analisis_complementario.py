# [ASISTENCIA DE IA] Archivo escrito y ejecutado con Claude Code (Anthropic; modelo Claude Opus 5.5),
# 28/11/2026, a partir de las instrucciones de los autores. Prompts utilizados: ver PROMPTS_IA.md en la raíz
# del repositorio. Los autores son responsables de su revisión y validación.
"""Análisis posteriores a la selección (no cambian el modelo elegido):
1) IC bootstrap del seleccionado frente al control con calibración/umbral ajustados (versión 27/11);
2) descomposición: el mismo promedio con variables base y sin edad del mismo año (sensibilidad);
3) importancia por permutación de bloques del modelo seleccionado (2023, muestra de 12.000) y figura.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent))
import experimento as ex
from experimento import ROW, YEAR, LABEL, OUT, SEED, JOBS, Candidate, specs, read_pred, calibrated, confusion_metrics, save_csv, read_json, say

POP = "secundaria"


def boot_vs_control(sel, reps=1000):
    name = sel["seleccionado"]
    a = read_pred(POP, name, 2023).sort_index()
    b = read_pred(POP, "Control_RF", 2023).loc[a.index]
    pa = np.asarray(calibrated(a.prob_sin_calibrar, sel["calibradores"][name]))
    pb = np.asarray(calibrated(b.prob_sin_calibrar, sel["calibradores"]["Control_RF"]))
    ta, tb = sel["umbrales"][name], sel["umbrales"]["Control_RF"]
    y = a[LABEL].to_numpy(int)
    codes, svc = pd.factorize(a.cod_mod.astype(str) + ":" + a.anexo.astype(str))
    rng = np.random.default_rng(SEED)
    rec = []
    for _ in range(reps):
        w = rng.multinomial(len(svc), np.full(len(svc), 1 / len(svc)))[codes].astype(float)
        out = {}
        for tag, p, t in (("a", pa, ta), ("b", pb, tb)):
            pred = p >= t
            m = confusion_metrics(np.sum(w * ((y == 0) & ~pred)), np.sum(w * ((y == 0) & pred)),
                                  np.sum(w * ((y == 1) & ~pred)), np.sum(w * ((y == 1) & pred)))
            out[tag] = dict(AP=average_precision_score(y, p, sample_weight=w), ROC_AUC=roc_auc_score(y, p, sample_weight=w),
                            F1_macro=m["F1_macro"], precision=m["precision"], sensibilidad=m["sensibilidad"], exactitud=m["exactitud"])
        rec.append({k: out["a"][k] - out["b"][k] for k in out["a"]})
    d = pd.DataFrame(rec)
    point = {}
    for tag, p, t in (("a", pa, ta), ("b", pb, tb)):
        point[tag] = ex.metrics(y, p, t)
    res = pd.DataFrame([dict(metrica=k, diferencia=point["a"][k] - point["b"][k], IC95_inferior=d[k].quantile(.025),
                             IC95_superior=d[k].quantile(.975), replicas=reps, servicios=len(svc)) for k in d])
    save_csv(res, OUT / POP / "bootstrap_seleccionado_vs_control_27nov.csv")
    return res


def decomposition(data, sets, cats):
    """Mismo promedio (RF_amplio + LightGBM_amplio) con otros conjuntos de variables. Solo AP/AUC."""
    rows = []
    sp = {s["id"]: s for s in specs(POP)}
    for setname in ("base", "ampliado_sin_edad_actual"):
        for year in (2021, 2022, 2023):
            train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR].eq(year)]
            ps = []
            for part in ("RF_amplio", "LightGBM_amplio"):
                spec = dict(sp[part], set=setname)
                ps.append(Candidate(spec, sets, cats).fit(train).score(val))
            p = (ps[0] + ps[1]) / 2
            rows.append(dict(variables=setname, anio=year, AP=average_precision_score(val[LABEL], p),
                             ROC_AUC=roc_auc_score(val[LABEL], p)))
            say(f"descomposición {setname} {year}: AP={rows[-1]['AP']:.4f} AUC={rows[-1]['ROC_AUC']:.4f}")
    for year in (2021, 2022, 2023):
        f = read_pred(POP, "Promedio_RF_amplio_LightGBM_amplio", year)
        c = read_pred(POP, "Control_RF", year)
        rows.append(dict(variables="ampliado (seleccionado)", anio=year, AP=average_precision_score(f[LABEL], f.prob_sin_calibrar),
                         ROC_AUC=roc_auc_score(f[LABEL], f.prob_sin_calibrar)))
        rows.append(dict(variables="control RF original", anio=year, AP=average_precision_score(c[LABEL], c.prob_sin_calibrar),
                         ROC_AUC=roc_auc_score(c[LABEL], c.prob_sin_calibrar)))
    res = pd.DataFrame(rows)
    save_csv(res, OUT / POP / "descomposicion_variables_vs_algoritmo.csv")
    return res


BLOCKS = {
    "Historia de deserción del grupo": lambda c: c.startswith("hist_") and not c.startswith(("hist_servicio", "hist_cohorte", "hist_grado", "hist_n_obs", "hist_ultimo_anio", "hist_brecha", "hist_tiene", "hist_lag1_N", "hist_acum_N", "hist_delta_log_N")),
    "Tamaño y composición actual": lambda c: c in ("total_alumnos", "log_matricula", "fraccion_mujeres", "fraccion_repetidores") or c.startswith("ctx_"),
    "Historia del servicio": lambda c: c.startswith("hist_servicio"),
    "Grado anterior y referencias del grado": lambda c: c.startswith(("hist_cohorte", "hist_grado")) or c == "grado",
    "Matrícula histórica y cobertura": lambda c: c in ("hist_n_obs", "hist_ultimo_anio", "hist_brecha", "hist_tiene_lag1", "hist_lag1_N", "hist_acum_N", "hist_delta_log_N", "anio"),
    "Edad y extraedad": lambda c: c.startswith("edad_"),
    "Ubicación y gestión (censo previo)": lambda c: c.startswith("geo_"),
    "Infraestructura previa": lambda c: c.startswith("infra_"),
}


def importance(data, sets):
    import joblib
    feats = sets["ampliado"]
    groups = {}
    for c in feats:
        hit = [k for k, f in BLOCKS.items() if f(c)]
        assert len(hit) == 1, (c, hit)
        groups.setdefault(hit[0], []).append(c)
    models = [joblib.load(OUT / POP / f"modelo_{n}.joblib") for n in ("RF_amplio", "LightGBM_amplio")]
    val = data.loc[data[YEAR].eq(2023)]
    strata = val.grado_num.astype(str) + ":" + val[LABEL].astype(str)
    ix, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=12000, random_state=SEED).split(val, strata))
    s = val.iloc[ix].copy()
    y = s[LABEL].to_numpy()
    score = lambda f: (models[0].score(f) + models[1].score(f)) / 2
    base = score(s)
    ap0, auc0 = average_precision_score(y, base), roc_auc_score(y, base)
    rng = np.random.default_rng(SEED)
    rows = []
    for name, cols in groups.items():
        vals = []
        for _ in range(5):
            perm = rng.permutation(len(s))
            sh = s.copy()
            for c in cols:
                sh[c] = s[c].iloc[perm].to_numpy()
            p = score(sh)
            vals.append((ap0 - average_precision_score(y, p), auc0 - roc_auc_score(y, p)))
        v = np.asarray(vals)
        rows.append(dict(bloque=name, n_variables=len(cols), caida_AP=v[:, 0].mean(), SD_AP=v[:, 0].std(ddof=1), caida_AUC=v[:, 1].mean()))
        say(f"importancia {name}: {100 * v[:, 0].mean():.2f} pts AP")
    res = pd.DataFrame(rows).sort_values("caida_AP", ascending=False)
    save_csv(res, OUT / POP / "importancia_bloques_seleccionado.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    f = res.sort_values("caida_AP")
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    ax.barh(f.bloque, 100 * f.caida_AP, xerr=100 * f.SD_AP, color="#26748A", capsize=3)
    ax.axvline(0, color="#777777", lw=.7)
    ax.set_xlabel("Caída de AP al permutar el bloque (puntos)")
    fig.tight_layout()
    (OUT / POP / "figuras").mkdir(exist_ok=True)
    fig.savefig(OUT / POP / "figuras/importancia_bloques_seleccionado.png", dpi=200, facecolor="white")
    plt.close(fig)
    return res


if __name__ == "__main__":
    sel = read_json(OUT / POP / "seleccion_antes_de_2023.json")
    with threadpool_limits(limits=JOBS):
        print(boot_vs_control(sel).to_string(index=False), flush=True)
        data, sets, cats = ex.load(POP)
        print(importance(data, sets).to_string(index=False), flush=True)
        print(decomposition(data, sets, cats).to_string(index=False), flush=True)
    for pop in ("secundaria", "eba"):
        print(pop, "\n", pd.read_csv(OUT / pop / "comparacion_desarrollo.csv", sep=";").to_string(index=False))
