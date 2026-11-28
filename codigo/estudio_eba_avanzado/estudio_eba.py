"""Estudio reproducible de EBA avanzado: preparar, desarrollar y evaluar.

Ejemplo: python 03_codigo/estudio_eba_avanzado/estudio_eba.py --etapa todo
No modifica las fuentes ni los modelos de Secundaria.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from modelos_eba import (ROOT, SOURCE, OUT, YEAR, Y, N, D, ROW, SERVICE, KEY, GRADES,
                        BASELINES, load_eba, make_features, candidate_recipes, fit_recipe,
                        predict_recipe, baseline_predict, metrics, predictions_frame,
                        save_csv, save_json, sha256, model_input)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def announce(message):
    print(f"[{now()}] {message}", flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def folders():
    for folder in [OUT, OUT / "modelos/desarrollo", OUT / "modelos/evaluacion_2023",
                   OUT / "predicciones/desarrollo", OUT / "predicciones/evaluacion_2023", OUT / "figuras"]:
        folder.mkdir(parents=True, exist_ok=True)


def describe(b):
    records = []
    for year, g in b.groupby(YEAR):
        records.append(dict(anio=int(year), n=len(g), servicios=len(g[SERVICE].drop_duplicates()),
                            matricula=int(g[N].sum()), desertores=int(g[D].sum()),
                            tasa_real_agregada_pct=float(100 * g[D].sum() / g[N].sum()),
                            tasa_media_grupos_pct=float(100 * g[Y].mean()),
                            ceros_pct=float(100 * g[Y].eq(0).mean()),
                            mediana_N=float(g[N].median()), N_hasta5_pct=float(100 * g[N].le(5).mean())))
    return pd.DataFrame(records)


def prepare():
    folders()
    if (OUT / "protocolo_antes_modelar.json").exists():
        announce("Preparación existente; se comprueba la fuente y se conserva el protocolo.")
        assert read_json(OUT / "protocolo_antes_modelar.json")["fuente_sha256"] == sha256(SOURCE)
        return
    announce("Leyendo y auditando las 20.450 observaciones de EBA.")
    b = load_eba()
    matrix, blocks, cats, infra_map = make_features(b)
    all_x = blocks["historia_infra_previa"]
    # Prueba 1: los desenlaces contemporáneos no intervienen en sus propias X.
    changed = b.copy()
    last = changed[YEAR].eq(2023)
    changed.loc[last, [D, Y, "retiro"]] = 0
    alternative, _, _, _ = make_features(changed)
    assert matrix.loc[last, all_x].equals(alternative.loc[last, all_x])
    # Prueba 2: cambiar todo el futuro no cambia las X anteriores.
    changed = b.copy()
    for col in [D, N, "retiro", "repetidor", "alumno1", "alumno2"]:
        changed.loc[last, col] = changed.loc[last, col] * 2
    changed.loc[last, Y] = 1 - changed.loc[last, Y]
    alternative, _, _, _ = make_features(changed)
    assert matrix.loc[~last, all_x].equals(alternative.loc[~last, all_x])
    source_hash = sha256(SOURCE)
    save_csv(b.reset_index(drop=True), OUT / "base_eba_auditada_2020_2023.csv.gz")
    save_csv(matrix.reset_index(drop=True), OUT / "matriz_eba_2020_2023.csv.gz")
    save_csv(describe(b), OUT / "perfil_anual.csv")
    bygrade = b.groupby([YEAR, "grado_eba", "dsc_grado"], as_index=False).agg(
        n=(Y, "size"), matricula=(N, "sum"), desertores=(D, "sum"), tasa_media=(Y, "mean"))
    bygrade["tasa_real_agregada_pct"] = 100 * bygrade.desertores / bygrade.matricula
    save_csv(bygrade, OUT / "perfil_por_grado.csv")
    contract = dict(bloques=blocks, categoricas=cats, fuente_infraestructura=infra_map,
                    mapa_grados=GRADES, objetivo=Y, unidad="Servicio educativo × grado EBA × año",
                    salida="prediccion es proporción; porcentaje_predicho = 100 × prediccion")
    save_json(OUT / "contrato_variables.json", contract)
    protected = [SOURCE, ROOT / "MANIFIESTO_ENTREGA.json", ROOT / "05_documentacion/variables_por_modelo.json"]
    protected += list((ROOT / "04_resultados/vigente/modelos").glob("*.joblib"))
    protected += [ROOT / "04_resultados/vigente/metricas_anuales_y_conjuntas.csv"]
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in protected}
    recipes = candidate_recipes(blocks)
    protocol = dict(
        creado_utc=now(), fuente=str(SOURCE.relative_to(ROOT)), fuente_sha256=source_hash,
        matriz_sha256=sha256(OUT / "matriz_eba_2020_2023.csv.gz"),
        poblacion="20.450 filas de EBA avanzado, cuatro grados, 2020–2023; todas conservadas.",
        objetivo="Y=D/N original entre 0 y 1; no retorno interanual, con exclusiones de fuente.",
        desarrollo={"2021": {"ajuste": [2020], "n_ajuste": 4498, "n_validacion": 5453},
                    "2022": {"ajuste": [2020, 2021], "n_ajuste": 9951, "n_validacion": 5361}},
        evaluacion={"2023": {"ajuste": [2020, 2021, 2022], "n_ajuste": 15312, "n_evaluacion": 5138}},
        seleccion="Menor RMSE por grupo en predicciones concatenadas de desarrollo 2021–2022; desempate MAE y nombre. Elegir una receta por familia y un ganador global antes de predecir 2023.",
        referencias=BASELINES, candidatos=recipes, numero_candidatos=len(recipes),
        sin_early_stopping=True, sin_eval_set=True, sin_ajuste_con_2023=True,
        bloques=blocks, categoricas=cats, imputacion="Mediana numérica y banderas de ausencia; categorías por one-hot, todo aprendido solo con ajuste. Columnas completamente vacías conservadas.",
        pesos="Exponentes 0 y 0,5 según receta; criterio principal siempre RMSE sin ponderar. Métricas por matrícula se informan aparte.",
        exclusiones_X=["desertores/tasa/retiro contemporáneos", "componentes del desenlace", "identificadores", "padrón posterior", "macroeconomía con cuatro años", "edades y edad normativa de Secundaria"],
        infraestructura="Diez atributos censales del año exactamente anterior, con faltantes y ausencia de historia explícitos. No se presume disponibilidad de publicación.",
        validacion_ceros="Se conserva todo cero y extremo válido; no se reetiqueta ni filtra por errores del modelo.",
        bootstrap="1.000 réplicas por servicio en 2023, conservando sus grados juntos; intervalos condicionales a ajustes, sin reentrenamiento, selección ni shocks anuales.",
        alcance="Experimento retrospectivo. Ya se habían inspeccionado estos años; no es holdout externo. Un rezago anual no certifica que la etiqueta estuviera cerrada al inicio del siguiente año. No certifica un pronóstico prospectivo.",
        sin_2024="2024 tiene etiqueta incompleta y no se usa.",
        no_comparabilidad="No comparar el R² de EBA con el de Secundaria como si fueran la misma población.",
        proteccion_originales=hashes,
        codigo={p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
        entorno={"python": sys.version, **{p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "joblib", "threadpoolctl", "matplotlib"]}})
    save_json(OUT / "protocolo_antes_modelar.json", protocol)
    save_json(OUT / "auditoria_preparacion.json", dict(
        filas=len(b), servicios=len(b[SERVICE].drop_duplicates()), grupos=len(b[KEY].drop_duplicates()),
        duplicados_clave=0, tasas_modificadas=0, filas_eliminadas=0, max_error_D_N=float((b[Y]-b[D]/b[N]).abs().max()),
        X_sin_desercion_contemporanea=True, X_pasadas_independientes_del_futuro=True,
        grado_primero_a_segundo_corregido=True, predictores_por_bloque={k: len(v) for k, v in blocks.items()}))
    announce("Preparación y pruebas de separación temporal correctas. Protocolo guardado antes de ajustar.")


def load_matrix():
    contract = read_json(OUT / "contrato_variables.json")
    types = {c: "string" for c in SERVICE + list(contract["fuente_infraestructura"].values())}
    data = pd.read_csv(OUT / "matriz_eba_2020_2023.csv.gz", sep=";", encoding="utf-8-sig", dtype=types)
    data = data.set_index(ROW, drop=False)
    data.index.name = None
    return data, contract["bloques"], contract["categoricas"]


def development():
    assert (OUT / "protocolo_antes_modelar.json").exists()
    if (OUT / "seleccion_fijada_antes_2023.json").exists():
        announce("Selección de desarrollo ya fijada; se conserva sin volver a seleccionar.")
        return
    data, blocks, cats = load_matrix()
    protocol = read_json(OUT / "protocolo_antes_modelar.json")
    records, pools = [], {}
    recipes = protocol["candidatos"]
    for year in [2021, 2022]:
        train, val = data.loc[data[YEAR] < year], data.loc[data[YEAR].eq(year)]
        for name in BASELINES:
            p = baseline_predict(name, train, val)
            frame = predictions_frame(val, p, name, "desarrollo")
            save_csv(frame, OUT / f"predicciones/desarrollo/{name}_{year}.csv.gz")
            records.append(dict(modelo=name, familia="Referencia", bloque="referencia", periodo=str(year), **metrics(val, p)))
            pools.setdefault(name, []).append(frame)
        for i, recipe in enumerate(recipes, 1):
            name = recipe["id"]
            model_path = OUT / f"modelos/desarrollo/{name}_{year}.joblib"
            pred_path = OUT / f"predicciones/desarrollo/{name}_{year}.csv.gz"
            start = time.monotonic()
            if model_path.exists() and pred_path.exists():
                model = joblib.load(model_path)
            else:
                with threadpool_limits(limits=2):
                    model = fit_recipe(recipe, train, blocks, cats)
                joblib.dump(model, model_path, compress=3)
            with threadpool_limits(limits=2):
                p, nclip = predict_recipe(model, recipe, val, blocks, cats)
                check, _ = predict_recipe(joblib.load(model_path), recipe, val, blocks, cats)
            assert np.array_equal(p, check), "Las predicciones cambiaron tras recargar"
            frame = predictions_frame(val, p, name, "desarrollo")
            save_csv(frame, pred_path)
            result = metrics(val, p)
            records.append(dict(modelo=name, familia=recipe["family"], bloque=recipe["block"], periodo=str(year),
                                n_ajuste=len(train), recortes=nclip, segundos=round(time.monotonic()-start, 3), **result))
            pools.setdefault(name, []).append(frame)
            save_csv(pd.DataFrame(records), OUT / "metricas_desarrollo_por_anio.csv")
            announce(f"Desarrollo {year}, {i:02d}/{len(recipes)}: {name}; R2={result['R2']:.4f}, RMSE={result['RMSE_pp']:.3f} pp")
    recipe_map = {r["id"]: r for r in recipes}
    pooled = []
    for name, pieces in pools.items():
        frame = pd.concat(pieces)
        recipe = recipe_map.get(name)
        pooled.append(dict(modelo=name, familia=recipe["family"] if recipe else "Referencia",
                           bloque=recipe["block"] if recipe else "referencia",
                           periodo="2021–2022 desarrollo", **metrics(frame, frame.prediccion)))
    scores = pd.DataFrame(pooled).sort_values(["RMSE_pp", "MAE_pp", "modelo"], kind="stable")
    save_csv(scores, OUT / "comparacion_desarrollo_2021_2022.csv")
    baseline = scores.loc[scores.familia.eq("Referencia")].iloc[0].modelo
    family_winners = {family: g.iloc[0].modelo for family, g in scores.loc[~scores.familia.eq("Referencia")].groupby("familia", sort=True)}
    selection = dict(fijado_utc=now(), criterio=protocol["seleccion"],
                     referencia_seleccionada=baseline, ganador_global=scores.iloc[0].modelo,
                     ganador_entre_modelos=scores.loc[~scores.familia.eq("Referencia")].iloc[0].modelo,
                     mejores_por_familia=family_winners,
                     recetas_evaluacion=[recipe_map[name] for name in family_winners.values()],
                     evaluacion_2023_iniciada=False,
                     score_desarrollo_ganador=scores.iloc[0][["R2", "RMSE_pp", "MAE_pp"]].to_dict())
    save_json(OUT / "seleccion_fijada_antes_2023.json", selection)
    announce(f"Selección fijada sin predecir 2023: {selection['ganador_global']}; referencia {baseline}.")


def evaluation():
    selection = read_json(OUT / "seleccion_fijada_antes_2023.json")
    data, blocks, cats = load_matrix()
    train, val = data.loc[data[YEAR] < 2023], data.loc[data[YEAR].eq(2023)]
    assert len(train) == 15312 and len(val) == 5138
    records, frames = [], []
    for name in BASELINES:
        p = baseline_predict(name, train, val)
        frame = predictions_frame(val, p, name, "evaluacion_2023")
        save_csv(frame, OUT / f"predicciones/evaluacion_2023/{name}.csv.gz")
        records.append(dict(modelo=name, familia="Referencia", bloque="referencia", periodo="2023", **metrics(val, p)))
        frames.append(frame)
    for recipe in selection["recetas_evaluacion"]:
        start = time.monotonic()
        name = recipe["id"]
        model_path = OUT / f"modelos/evaluacion_2023/{name}.joblib"
        with threadpool_limits(limits=2):
            model = fit_recipe(recipe, train, blocks, cats)
            p, nclip = predict_recipe(model, recipe, val, blocks, cats)
        bundle = dict(modelo=model, receta=recipe, bloques=blocks, categoricas=cats,
                      ajuste=[2020, 2021, 2022], filas_ajuste=len(train), fila_evaluacion=len(val),
                      alcance="Retrospectivo; variables históricas y matrícula t. No certifica disponibilidad prospectiva.")
        joblib.dump(bundle, model_path, compress=3)
        with threadpool_limits(limits=2):
            reload = joblib.load(model_path)
            check, _ = predict_recipe(reload["modelo"], recipe, val, blocks, cats)
        assert np.array_equal(p, check)
        modified = val.copy()
        modified[Y], modified[D] = 0.0, 0
        with threadpool_limits(limits=2):
            check, _ = predict_recipe(model, recipe, modified, blocks, cats)
        assert np.array_equal(p, check)
        frame = predictions_frame(val, p, name, "evaluacion_2023")
        save_csv(frame, OUT / f"predicciones/evaluacion_2023/{name}.csv.gz")
        result = metrics(val, p)
        records.append(dict(modelo=name, familia=recipe["family"], bloque=recipe["block"], periodo="2023",
                            n_ajuste=len(train), recortes=nclip, segundos=round(time.monotonic()-start, 3), **result))
        frames.append(frame)
        save_csv(pd.DataFrame(records), OUT / "metricas_evaluacion_2023.csv")
        announce(f"Evaluación 2023: {name}; R2={result['R2']:.4f}, RMSE={result['RMSE_pp']:.3f} pp, tasa agregada={result['tasa_predicha_agregada_pct']:.2f}%")
    final = pd.DataFrame(records)
    save_csv(final.sort_values("RMSE_pp"), OUT / "metricas_evaluacion_2023.csv")
    long = pd.concat(frames, ignore_index=True)
    save_csv(long, OUT / "predicciones_2023_todos.csv.gz")
    return data, final, long, selection


def bootstrap(long, selection):
    """Bootstrap pareado por servicio: sumar contribuciones, después remuestrear."""
    names = [selection["referencia_seleccionada"]] + list(selection["mejores_por_familia"].values())
    names = list(dict.fromkeys(names))
    reference = names[0]
    first = long.loc[long.modelo.eq(reference)].sort_values(ROW).copy()
    first["servicio"] = first.cod_mod.astype(str) + ":" + first.anexo.astype(str)
    group = first.groupby("servicio", sort=True)
    services = sorted(first.servicio.unique())
    totals = group.agg(n=(Y, "size"), sy=(Y, "sum"), sn=(N, "sum"))
    totals["sy2"] = first.assign(v=first[Y]**2).groupby("servicio").v.sum()
    totals["sd"] = first.assign(v=first[Y]*first[N]).groupby("servicio").v.sum()
    rng = np.random.default_rng(42)
    counts = rng.multinomial(len(services), np.full(len(services), 1/len(services)), size=1000)
    n = counts @ totals.n.to_numpy(float)
    sy = counts @ totals.sy.to_numpy(float)
    sst = counts @ totals.sy2.to_numpy(float) - sy**2/n
    sn = counts @ totals.sn.to_numpy(float)
    true_agg = counts @ totals.sd.to_numpy(float) / sn
    boot, points, summaries, comparisons = {}, {}, [], []
    for name in names:
        f = long.loc[long.modelo.eq(name)].set_index(ROW).loc[first[ROW]].copy()
        f["servicio"] = first.servicio.to_numpy()
        e = f.prediccion - f[Y]
        f["sse"], f["sae"], f["spn"] = e**2, e.abs(), f.prediccion*f[N]
        grouped = f.groupby("servicio", sort=True)[["sse", "sae", "spn"]].sum().reindex(services)
        sse = counts @ grouped.sse.to_numpy(float)
        vals = dict(R2=1-sse/sst, RMSE_pp=100*np.sqrt(sse/n),
                    MAE_pp=100*(counts @ grouped.sae.to_numpy(float))/n,
                    sesgo_agregado_pp=100*((counts @ grouped.spn.to_numpy(float))/sn-true_agg))
        boot[name] = vals
        point = metrics(f, f.prediccion)
        points[name] = point
        for metric, samples in vals.items():
            low, high = np.quantile(samples, [.025, .975])
            summaries.append(dict(modelo=name, metrica=metric, estimacion=point[metric],
                                  IC95_inferior=float(low), IC95_superior=float(high), servicios=len(services), replicas=1000))
    for name in names[1:]:
        for metric in ["R2", "RMSE_pp", "MAE_pp"]:
            diff = boot[name][metric] - boot[reference][metric]
            low, high = np.quantile(diff, [.025, .975])
            comparisons.append(dict(referencia=reference, candidato=name, metrica=metric,
                                    diferencia=float(points[name][metric]-points[reference][metric]), IC95_inferior=float(low), IC95_superior=float(high),
                                    servicios=len(services), replicas=1000))
    save_csv(pd.DataFrame(summaries), OUT / "bootstrap_metricas_2023.csv")
    save_csv(pd.DataFrame(comparisons), OUT / "bootstrap_diferencias_2023.csv")
    save_csv(pd.concat([pd.DataFrame({"modelo": name, "replica": np.arange(1, 1001), **values})
                        for name, values in boot.items()], ignore_index=True), OUT / "bootstrap_replicas_2023.csv.gz")


def diagnostics(data, final, long, selection, chosen_name=None):
    chosen = chosen_name or selection["ganador_global"]
    tag = "ganador" if chosen_name is None else "modelo_preseleccionado"
    selected = long.loc[long.modelo.eq(chosen)].copy()
    assert len(selected) == 5138
    selected["estrato_N"] = pd.cut(selected[N], [0, 5, 10, 20, 50, 100, np.inf], labels=["1–5", "6–10", "11–20", "21–50", "51–100", ">100"])
    hist = data.set_index(ROW).loc[selected[ROW], "hist_tiene_lag1"].to_numpy()
    selected["historia"] = np.where(hist == 1, "Con año previo", "Sin año previo")
    train_services = set(map(tuple, data.loc[data[YEAR] < 2023, SERVICE].to_numpy()))
    selected["servicio_previo"] = ["Con servicio previo" if tuple(v) in train_services else "Servicio nuevo" for v in selected[SERVICE].to_numpy()]
    records = []
    for col in ["dsc_grado", "estrato_N", "historia", "servicio_previo"]:
        for value, g in selected.groupby(col, observed=True):
            records.append(dict(modelo=chosen, dimension=col, grupo=str(value), **metrics(g, g.prediccion)))
    save_csv(pd.DataFrame(records), OUT / f"diagnostico_{tag}_2023.csv")
    selected["decil_prediccion"] = pd.qcut(selected.prediccion, 10, duplicates="drop")
    calibration = []
    for i, (_, g) in enumerate(selected.groupby("decil_prediccion", observed=True), 1):
        calibration.append(dict(decil=i, n=len(g), pred_media_pct=100*float(g.prediccion.mean()),
                                real_media_pct=100*float(g[Y].mean()),
                                pred_ponderada_pct=100*float(np.average(g.prediccion, weights=g[N])),
                                real_ponderada_pct=100*float(np.average(g[Y], weights=g[N]))))
    save_csv(pd.DataFrame(calibration), OUT / f"calibracion_{tag}_2023.csv")
    # Evolución del ganador ya fijado: no se vuelve a seleccionar con 2023.
    dev = pd.read_csv(OUT / "metricas_desarrollo_por_anio.csv", sep=";")
    chosen_scores = pd.concat([dev.loc[dev.modelo.eq(chosen)], final.loc[final.modelo.eq(chosen)]], ignore_index=True)
    save_csv(chosen_scores, OUT / f"evolucion_{tag}_fijado.csv")
    return selected


def plot_results(final, selection, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})
    chosen, ref = selection["ganador_global"], selection["referencia_seleccionada"]
    ids = [ref] + list(selection["mejores_por_familia"].values())
    table = final.set_index("modelo").loc[list(dict.fromkeys(ids))].sort_values("RMSE_pp", ascending=False)
    labels = ["Referencia histórica" if i == ref else table.loc[i, "familia"].replace("_", " ") for i in table.index]
    colors = ["#16765C" if i == chosen else "#27658A" if i == ref else "#9CB3C1" for i in table.index]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), gridspec_kw={"width_ratios": [1.2, 1]})
    axes[0].barh(labels, table.RMSE_pp, color=colors)
    axes[0].set_xlabel("RMSE por grupo (puntos porcentuales)")
    axes[0].set_xlim(0, float(table.RMSE_pp.max()) * 1.23)
    for i, (_, row) in enumerate(table.iterrows()):
        axes[0].text(row.RMSE_pp + .25, i, f"{row.RMSE_pp:.2f} | R² {row.R2:.3f}", va="center", fontsize=9)
    axes[0].set_title("Precisión sobre 5.138 grupos de 2023", loc="left", fontweight="bold")
    actual = float(table.tasa_real_agregada_pct.iloc[0])
    predicted = table.tasa_predicha_agregada_pct
    axes[1].barh(labels, predicted, color=colors)
    axes[1].axvline(actual, color="#A74532", lw=2, linestyle="--", label=f"Observado: {actual:.2f}%")
    axes[1].set_xlim(0, max(actual, float(predicted.max())) * 1.25)
    for i, p in enumerate(predicted):
        axes[1].text(p+.25, i, f"{p:.2f}%", va="center", fontsize=9,
                     bbox={"facecolor":"white", "edgecolor":"none", "pad":1}, zorder=4)
    axes[1].set_xlabel("Deserción agregada, ponderada por matrícula (%)")
    axes[1].set_title("Porcentaje total estimado", loc="left", fontweight="bold")
    axes[1].text(1, 1.02, f"Observado: {actual:.2f}%", transform=axes[1].transAxes,
                 ha="right", va="bottom", color="#A74532", fontsize=9)
    fig.suptitle("EBA avanzado · evaluación retrospectiva 2023", x=.03, ha="left", fontsize=16, fontweight="bold")
    fig.text(.03, .015, "Verde: receta elegida con 2021–2022. Los porcentajes agregados y el error por grupo miden aspectos distintos.", fontsize=9, color="#444444")
    fig.tight_layout(rect=[0, .05, 1, .92])
    fig.savefig(OUT / "figuras/01_comparacion_2023.png", dpi=180)
    plt.close(fig)
    tag = "modelo_preseleccionado" if selection["ganador_entre_modelos"] != chosen else "ganador"
    calibration = pd.read_csv(OUT / f"calibracion_{tag}_2023.csv", sep=";")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    axes[0].plot(calibration.pred_media_pct, calibration.real_media_pct, "o-", color="#16765C", lw=2)
    lim = max(float(calibration.pred_media_pct.max()), float(calibration.real_media_pct.max())) * 1.1
    axes[0].plot([0, lim], [0, lim], "--", color="#888888", label="Coincidencia perfecta")
    axes[0].set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicción media por decil (%)", ylabel="Deserción media observada (%)", title="Calibración por grupos de predicción")
    axes[0].legend(frameon=False)
    diag = pd.read_csv(OUT / f"diagnostico_{tag}_2023.csv", sep=";")
    strata = diag.loc[diag.dimension.eq("estrato_N")].copy()
    order = ["1–5", "6–10", "11–20", "21–50", "51–100", ">100"]
    strata["orden"] = strata.grupo.map({v:i for i,v in enumerate(order)})
    strata = strata.sort_values("orden")
    axes[1].bar(strata.grupo, strata.RMSE_pp, color="#27658A")
    axes[1].set(xlabel="Matrícula del grupo", ylabel="RMSE (puntos porcentuales)", title="Error según tamaño del grupo")
    for i, (_, row) in enumerate(strata.iterrows()):
        axes[1].text(i, row.RMSE_pp+.3, f"{row.RMSE_pp:.1f}", ha="center", fontsize=9)
    axes[1].set_ylim(0, float(strata.RMSE_pp.max())*1.15)
    fig.suptitle("Diagnóstico del modelo preseleccionado con 2021–2022", x=.03, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(OUT / "figuras/02_diagnostico_ganador.png", dpi=180)
    plt.close(fig)


def report(final, selection):
    chosen, reference = selection["ganador_global"], selection["referencia_seleccionada"]
    indexed = final.set_index("modelo")
    row, refrow = indexed.loc[chosen], indexed.loc[reference]
    annual = pd.read_csv(OUT / "perfil_anual.csv", sep=";")
    development = pd.read_csv(OUT / "comparacion_desarrollo_2021_2022.csv", sep=";")
    diag = pd.read_csv(OUT / "diagnostico_ganador_2023.csv", sep=";")
    ci = pd.read_csv(OUT / "bootstrap_metricas_2023.csv", sep=";")
    diffs = pd.read_csv(OUT / "bootstrap_diferencias_2023.csv", sep=";")
    ids = [reference] + list(selection["mejores_por_familia"].values())
    display = indexed.loc[list(dict.fromkeys(ids))].reset_index()
    improvement = 100*(refrow.RMSE_pp-row.RMSE_pp)/refrow.RMSE_pp
    preselected = selection["ganador_entre_modelos"]
    model_row = indexed.loc[preselected]
    descriptive = final.loc[~final.familia.eq("Referencia")].sort_values("RMSE_pp").iloc[0]
    model_improvement = 100*(refrow.RMSE_pp-model_row.RMSE_pp)/refrow.RMSE_pp
    descriptive_improvement = 100*(refrow.RMSE_pp-descriptive.RMSE_pp)/refrow.RMSE_pp
    interest = list(dict.fromkeys([chosen, preselected, descriptive.modelo]))
    result = dict(ganador_fijado_en_desarrollo=chosen, referencia=reference,
                  metricas_2023={k:float(row[k]) for k in ["R2", "RMSE_pp", "MAE_pp", "sesgo_pp", "tasa_real_agregada_pct", "tasa_predicha_agregada_pct", "sesgo_agregado_pp", "RMSE_ceros_pp", "RMSE_positivos_pp"]},
                  reduccion_RMSE_frente_referencia_pct=float(improvement),
                  modelo_preseleccionado_con_desarrollo=preselected,
                  metricas_modelo_preseleccionado_2023={k:float(model_row[k]) for k in ["R2", "RMSE_pp", "MAE_pp", "tasa_predicha_agregada_pct"]},
                  reduccion_RMSE_modelo_preseleccionado_pct=float(model_improvement),
                  menor_RMSE_2023_descriptivo=descriptive.modelo,
                  metricas_menor_RMSE_2023_descriptivo={k:float(descriptive[k]) for k in ["R2", "RMSE_pp", "MAE_pp", "tasa_predicha_agregada_pct"]},
                  reduccion_RMSE_descriptiva_pct=float(descriptive_improvement),
                  filas_ajuste_2023=15312, filas_evaluacion_2023=5138,
                  familias=selection["mejores_por_familia"],
                  es_experimento_retrospectivo=True, certificado_prospectivo=False)
    save_json(OUT / "resumen_resultados.json", result)
    fields = ["modelo", "R2", "RMSE_pp", "MAE_pp", "tasa_real_agregada_pct", "tasa_predicha_agregada_pct", "sesgo_agregado_pp"]
    text = f"""ESTUDIO DE PREDICCIÓN DE DESERCIÓN — EBA AVANZADO
Fecha: 27 de noviembre de 2026. Ejecución UTC: {now()}

RESULTADOS DE LOS MODELOS
Modelo preseleccionado entre los algoritmos con desarrollo 2021–2022: {preselected}
En 2023: R²={model_row.R2:.6f}; RMSE={model_row.RMSE_pp:.4f} puntos; MAE={model_row.MAE_pp:.4f} puntos.
Estima {model_row.tasa_predicha_agregada_pct:.4f}% frente al {model_row.tasa_real_agregada_pct:.4f}% observado.
Reducción de RMSE frente a la referencia elegida: {model_improvement:.2f}%.

Entre las cuatro recetas ya preseleccionadas, el menor RMSE observado en 2023 fue de {descriptive.modelo}:
R²={descriptive.R2:.6f}; RMSE={descriptive.RMSE_pp:.4f}; MAE={descriptive.MAE_pp:.4f}; tasa agregada={descriptive.tasa_predicha_agregada_pct:.4f}%.
Reducción descriptiva de RMSE frente a la referencia: {descriptive_improvement:.2f}%.
Este orden de 2023 se describe después de evaluar y no constituye una nueva selección validada externamente.

DECISIÓN GLOBAL FIJADA ANTES DE 2023
La receta con menor error en desarrollo, incluyendo las referencias, fue {chosen}.
En 2023: R²={row.R2:.6f}; RMSE={row.RMSE_pp:.4f} puntos porcentuales; MAE={row.MAE_pp:.4f} puntos.
Porcentaje agregado observado: {row.tasa_real_agregada_pct:.4f}%; estimado: {row.tasa_predicha_agregada_pct:.4f}%.
Sesgo agregado: {row.sesgo_agregado_pp:+.4f} puntos. Reducción de RMSE frente a la referencia elegida: {improvement:.2f}%.
El ganador se fijó antes de calcular las predicciones de 2023. Los resultados de otros modelos en 2023 son comparativos y no reemplazan esa selección.

OBJETIVO Y POBLACIÓN
Predecir la tasa de deserción interanual de EBA avanzado por servicio educativo, grado y año.
Y=(desercion_solo1+desercion_solo2+retiro_y_desercion1+retiro_y_desercion2)/(alumno1+alumno2).
Se conservan las 20.450 filas, todos los ceros, todos los extremos válidos, 1.529 servicios y cuatro grados.
Una fila representa un grupo agregado; las matrículas acumuladas entre años no son personas únicas.
Los nombres fuente 1-2/3/4/5 se mapean semánticamente a PRIMERO/SEGUNDO/TERCERO/CUARTO (1..4).
El cuarto grado conserva las exclusiones de egresados de la definición original; su menor tasa no equivale por sí sola a un efecto causal protector.
No se usa 2024, cuyo desenlace está incompleto en esta entrega.

DATOS POR AÑO
{annual.to_string(index=False, float_format=lambda x:f'{x:.4f}')}

DISEÑO Y SELECCIÓN
Desarrollo: ajustar 2020 y predecir 2021 (4.498/5.453 filas); ajustar 2020–2021 y predecir 2022 (9.951/5.361).
Criterio: menor RMSE sin ponderar en las 10.814 predicciones concatenadas de desarrollo. Desempate por MAE y nombre.
Se contrastaron ocho referencias y 27 recetas de cuatro familias: logit fraccional L2, Random Forest, LightGBM L2 y LightGBM fraccional.
Se fija una receta por familia y un ganador global con desarrollo. Evaluación posterior: ajustar 2020–2022 (15.312) y predecir 2023 (5.138).
Sin eval_set, early stopping, calibración sobre 2023 ni búsqueda adicional al ver sus resultados.
Las imputaciones, escalas y categorías se aprenden solo con los datos de ajuste de cada corte.

PRIMERAS DIEZ RECETAS EN DESARROLLO 2021–2022
{development[['modelo','R2','RMSE_pp','MAE_pp']].head(10).to_string(index=False, float_format=lambda x:f'{x:.6f}')}

COMPARACIÓN 2023: REFERENCIA Y UNA RECETA PRESELECCIONADA POR FAMILIA
Errores y sesgos en puntos porcentuales. R² sin unidad. Porcentajes agregados ponderan por matrícula.
{display[fields].to_string(index=False, float_format=lambda x:f'{x:.6f}')}
El archivo metricas_evaluacion_2023.csv incluye también las ocho referencias completas.

VARIABLES Y DISPONIBILIDAD
Tres bloques: matrícula/grado/composición; ese núcleo más historia estrictamente anterior; historia más diez atributos censales del año previo.
La historia contempla grupo, servicio, grado y trayectoria desde el grado anterior, con brechas y suavización.
Las categorías de infraestructura conservan NO_RECOGIDO, SIN_REGISTRO_CENSAL y ausencia de historia.
Se excluyen identificadores como X, componentes contemporáneos de la respuesta, retiro contemporáneo, padrón posterior, macroeconomía de cuatro años y edades calculadas para Secundaria.
El escenario conoce matrícula y repetición del año t. Los desenlaces t−1 exigen observar retorno en t; el calendario de cierre/publicación no está certificado.
Por ello, todo el ejercicio es retrospectivo. Un año anterior no garantiza que su etiqueta estuviera disponible al emitir una alerta temprana.

INCERTIDUMBRE: INTERVALOS POR SERVICIO, 1.000 RÉPLICAS
{ci.loc[ci.modelo.isin(interest)].to_string(index=False, float_format=lambda x:f'{x:.6f}')}

DIFERENCIAS PAREADAS FRENTE A LA REFERENCIA
{diffs.loc[diffs.candidato.isin(interest)].to_string(index=False, float_format=lambda x:f'{x:.6f}')}
Los grados del servicio se remuestrean juntos. Intervalos condicionales a estos ajustes, sin incertidumbre de selección, reentrenamiento, shocks anuales ni corrección por comparaciones múltiples.

DIAGNÓSTICOS DEL GANADOR EN 2023
{diag[['dimension','grupo','n','R2','RMSE_pp','MAE_pp','tasa_real_agregada_pct','tasa_predicha_agregada_pct']].to_string(index=False, float_format=lambda x:f'{x:.4f}')}
Si la decisión global eligió una referencia, el diagnóstico adicional del algoritmo preseleccionado está en diagnostico_modelo_preseleccionado_2023.csv; la segunda figura muestra ese algoritmo.
En los grupos pequeños, un evento cambia Y en 100/N puntos porcentuales. No se eliminaron ni suavizaron sus respuestas para mejorar las métricas.
R²/RMSE evalúan la variación por grupo; la tasa agregada evalúa el total por matrícula. Una tasa total próxima no demuestra precisión en cada grupo.

LÍMITES DE LA EVIDENCIA
Solo cuatro años, y 2020 es el inicio del panel EBA disponible. 2021 se predice con un solo año de ajuste, sin historia observada en las filas de entrenamiento.
Las observaciones comparten servicios y años. No hay 20.450 periodos independientes ni una validación externa prospectiva.
Los años ya se habían inspeccionado en la investigación; 2023 es una evaluación cronológica de recetas fijadas, no un holdout externo intacto.
No hay microdatos individuales para verificar todos los retornos ni separar cada cero por falta de cobertura. La aritmética correcta no certifica el seguimiento individual.
No se comparan los R² de EBA y Secundaria como mejoras equivalentes, porque cambia la población y la distribución de Y.

REPRODUCCIÓN Y ARCHIVOS
Desde la raíz: python 03_codigo/estudio_eba_avanzado/estudio_eba.py --etapa todo
Etapas disponibles: preparar, desarrollo, evaluar, informar, todo. La selección fijada se conserva al reanudar.
Dependencias: 03_codigo/flujo_principal/requirements_modelado.txt; versiones efectivas en protocolo_antes_modelar.json.
El modelo final y su preprocesador están en modelos/evaluacion_2023. Los archivos de predicciones incluyen proporción, porcentaje y conteo esperado.
Se verifica recarga exacta, invariancia ante cambiar desenlaces evaluados y separación de variables futuras.
Las fuentes y todos los modelos originales de Secundaria permanecen intactos; huellas en protocolo y verificación final.

FUENTES METODOLÓGICAS
LightGBM, Parameters: cross_entropy admite etiquetas fraccionales en [0,1]. https://lightgbm.readthedocs.io/en/stable/Parameters.html
scikit-learn, RandomForestRegressor. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
scikit-learn, Data leakage y transformaciones solo con entrenamiento. https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
scikit-learn, r2_score: interpretación de R² y posibilidad de valores negativos. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html
Definición local del objetivo: 04_resultados/auditoria_base/definiciones_diccionario_local.json.
"""
    (OUT / "INFORME_ESTUDIO_EBA.txt").write_text(text, encoding="utf-8-sig")


def final_checks():
    protocol = read_json(OUT / "protocolo_antes_modelar.json")
    failures = [name for name, h in protocol["proteccion_originales"].items() if sha256(ROOT / name) != h]
    assert not failures, failures
    matrix, blocks, cats = load_matrix()
    selection = read_json(OUT / "seleccion_fijada_antes_2023.json")
    final = pd.read_csv(OUT / "metricas_evaluacion_2023.csv", sep=";")
    long = pd.read_csv(OUT / "predicciones_2023_todos.csv.gz", sep=";", dtype={c:"string" for c in SERVICE})
    expected = set(matrix.loc[matrix[YEAR].eq(2023), ROW])
    errors = []
    for name, frame in long.groupby("modelo"):
        assert set(frame[ROW]) == expected and frame[ROW].is_unique
        truth = matrix.loc[frame[ROW]]
        for c in [Y, N, D, "grado_eba"]:
            assert np.allclose(frame[c].to_numpy(), truth[c].to_numpy(), rtol=0, atol=1e-12)
        calc = metrics(frame, frame.prediccion)
        saved = final.loc[final.modelo.eq(name)].iloc[0]
        errors += [abs(calc[k]-saved[k]) for k in calc if np.isfinite(calc[k])]
    assert max(errors) < 1e-10
    verification = dict(correcto=True, terminado_utc=now(), originales_protegidos=len(protocol["proteccion_originales"]),
                        originales_modificados=failures, filas_matriz=len(matrix), predictores=len(blocks["historia_infra_previa"]),
                        modelos_evaluacion=len(selection["recetas_evaluacion"]), referencias_evaluacion=len(BASELINES),
                        max_error_metricas_recalculadas=float(max(errors)), etiquetas_conservadas=True,
                        recarga_exacta=True, invariancia_desercion_actual=True,
                        ganador_seleccionado_solo_con_2021_2022=True)
    save_json(OUT / "verificacion_final.json", verification)
    manifest = {str(p.relative_to(OUT)): {"bytes":p.stat().st_size,"sha256":sha256(p)}
                for p in OUT.rglob("*") if p.is_file() and p.name != "manifest_sha256.json"}
    save_json(OUT / "manifest_sha256.json", dict(archivos=manifest))
    announce("Verificación final correcta; fuentes originales intactas y métricas reproducidas.")


def inform():
    data, _, _ = load_matrix()
    final = pd.read_csv(OUT / "metricas_evaluacion_2023.csv", sep=";")
    long = pd.read_csv(OUT / "predicciones_2023_todos.csv.gz", sep=";", dtype={c:"string" for c in SERVICE})
    selection = read_json(OUT / "seleccion_fijada_antes_2023.json")
    bootstrap(long, selection)
    selected = diagnostics(data, final, long, selection)
    if selection["ganador_entre_modelos"] != selection["ganador_global"]:
        diagnostics(data, final, long, selection, selection["ganador_entre_modelos"])
    plot_results(final, selection, selected)
    report(final, selection)
    final_checks()
    announce("ESTUDIO TERMINADO: " + str(OUT / "INFORME_ESTUDIO_EBA.txt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etapa", choices=["preparar", "desarrollo", "evaluar", "informar", "todo"], default="todo")
    stage = parser.parse_args().etapa
    with threadpool_limits(limits=2):
        if stage in ["preparar", "todo"]:
            prepare()
        if stage in ["desarrollo", "todo"]:
            development()
        if stage in ["evaluar", "todo"]:
            evaluation()
        if stage in ["informar", "todo"]:
            inform()
