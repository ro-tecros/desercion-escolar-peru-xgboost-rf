"""Exploración reproducible de las fuentes actuales, previa al modelado.

No entrena modelos, no imputa respuestas, no elimina extremos válidos y no
modifica fuentes. Usa únicamente los campos de alumnos necesarios para la
auditoría; no lee nombres ni datos de contacto. Las decisiones de tratamiento
se separan de la auditoría retrospectiva de años ya explorados.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados_exploracion_20261126"
SOURCE = ROOT / "df_combined_2015_2023.csv"
RAW = ROOT / "Data_alumnos.csv"
KEYS = ROOT / "exploracion_correlacion/claves_filas_2015_2023.csv"
YEAR, LEVEL, TARGET, N, D = "año", "d_niv_mod", "tasa_desercion", "total_alumnos", "desertores"
SERVICE = ["cod_mod", "anexo", LEVEL]
ENTITY = SERVICE + ["dsc_grado"]
KEY = ENTITY + [YEAR]
COUNTS = [f"{c}{s}" for s in (1, 2) for c in
          ("alumno", "repetidor", "retiro_solo", "desercion_solo", "retiro_y_desercion")]
INFRA = ["san_fis_fiscal", "acceso_internet", "tiene_3_servbasicos", "sshh_estado",
         "carpeta", "pizarra", "tipodeabastecimientodeagua",
         "tipodeabastecimientodeenergíaelé", "tipodeconexiónadesagüe", "conectividad"]
MARKERS = ["NO_RECOGIDO", "SIN_REGISTRO_CENSAL", "SIN_RESPUESTA"]
CHECKS = []


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding="utf-8")


def table(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(OUT / (name + ".csv"), sep=";", index=False, encoding="utf-8-sig")
    return frame


def check(name, passed, detail=None):
    item = {"comprobacion": name, "correcto": bool(passed)}
    if detail is not None:
        item["detalle"] = detail
    CHECKS.append(item)
    if not passed:
        write_json("comprobaciones.json", CHECKS)
        raise AssertionError(name)


def rate_summary(g):
    y, n = g[TARGET], g[N]
    return {"filas": len(g), "matriculas_acumuladas": int(n.sum()),
            "desertores_acumulados": int(g[D].sum()),
            "media_tasa_pp": 100 * y.mean(),
            "tasa_ponderada_pp": 100 * g[D].sum() / n.sum(),
            "desviacion_tasa_pp": 100 * y.std(ddof=0),
            "ceros_pct": 100 * y.eq(0).mean(), "tasa100_pct": 100 * y.eq(1).mean(),
            "tasa_mayor20_pct": 100 * y.gt(.2).mean(),
            "mediana_tasa_pp": 100 * y.median(),
            "p90_tasa_pp": 100 * y.quantile(.9),
            "p99_tasa_pp": 100 * y.quantile(.99),
            "mediana_matricula": float(n.median()), "p99_matricula": float(n.quantile(.99)),
            "matricula_hasta5_pct": 100 * n.le(5).mean()}


def group_summary(data, columns, extras=None):
    result = []
    for key, g in data.groupby(columns, observed=True, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(columns, key)) | rate_summary(g)
        if extras:
            row.update(extras(g))
        result.append(row)
    return pd.DataFrame(result)


def read_sources():
    meta = json.loads((ROOT / "exploracion_correlacion/metodologia.json").read_text(encoding="utf-8"))
    protected = [RAW, SOURCE, KEYS, ROOT / "Hoja de cálculo sin título.xlsx",
                 ROOT / "variables_nacionales_2015_2023.csv",
                 ROOT / "fuentes_infraestructura/infraestructura_2015_2023.csv",
                 ROOT / "Preprocesamiento S2.ipynb", ROOT / "modelamiento S2.ipynb"]
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in protected}
    check("CSV sin imputar coincide con la procedencia documentada",
          hashes[SOURCE.name] == meta["exportaciones"][SOURCE.name])
    check("Alumnos coincide con la procedencia documentada",
          hashes[RAW.name] == meta["fuentes_entrada"][RAW.name])
    check("Claves coinciden con la procedencia documentada",
          hashes[str(KEYS.relative_to(ROOT))] == meta["exportaciones"][KEYS.name])
    types = dict(meta["tipos_csv"])
    for col in meta["columnas_categoricas"]:
        types[col] = "category"
    data = pd.read_csv(SOURCE, sep=";", encoding="utf-8-sig", dtype=types)
    keys = pd.read_csv(KEYS, sep=";", encoding="utf-8-sig",
                       dtype={c: "string" for c in ["_fila", "cod_mod", "anexo", "codlocal", LEVEL, "dsc_grado"]})
    check("Igual cantidad de filas entre datos y claves", len(data) == len(keys) == meta["filas"])
    for col in [YEAR, LEVEL, "dsc_grado"]:
        check("Alineación posicional comprobada: " + col,
              np.array_equal(data[col].astype(str), keys[col].astype(str)))
    check("Clave natural no duplicada", not keys.duplicated(KEY).any())
    check("Huella por fila única", keys["_fila"].is_unique)
    check("Claves naturales completas", not keys[KEY].isna().any().any())
    for col in ["_fila", "cod_mod", "anexo", "codlocal", "infra_anio_fuente", "_infra_observada"]:
        data[col] = keys[col].to_numpy()
    raw_types = {c: "string" for c in ENTITY + ["codlocal", "fecha_act", "fechareg"]}
    raw_types[YEAR] = "int32"
    raw_types.update({c: "float64" for c in COUNTS})
    chunks = []
    for chunk in pd.read_csv(RAW, sep=";", encoding="utf-8-sig", usecols=list(raw_types),
                             dtype=raw_types, chunksize=100000):
        chunks.append(chunk)
    raw = pd.concat(chunks, ignore_index=True)
    check("Fuente de alumnos sin duplicación de la unidad natural", not raw.duplicated(KEY).any())
    raw[N] = raw.alumno1 + raw.alumno2
    raw[D] = raw.desercion_solo1 + raw.desercion_solo2 + raw.retiro_y_desercion1 + raw.retiro_y_desercion2
    raw[TARGET] = raw[D] / raw[N].where(raw[N].gt(0))
    eligible = raw.loc[raw[YEAR].between(2015, 2023)]
    aligned = data[KEY].merge(eligible[KEY + COUNTS], on=KEY, how="left", validate="one_to_one", sort=False, indicator=True)
    check("Cada fila analítica tiene exactamente una fila original", aligned["_merge"].eq("both").all())
    check("Se conserva toda la población 2015–2023 de alumnos", len(eligible) == len(data))
    for col in COUNTS:
        data[col] = aligned[col].to_numpy()
    check("Matrícula se reconstruye desde ambos sexos", np.array_equal(data[N], data.alumno1 + data.alumno2))
    reconstructed_d = data.desercion_solo1 + data.desercion_solo2 + data.retiro_y_desercion1 + data.retiro_y_desercion2
    check("Numerador se reconstruye desde los cuatro componentes", np.array_equal(data[D], reconstructed_d))
    check("Tasa coincide con numerador y denominador originales", np.allclose(data[TARGET], reconstructed_d / data[N], atol=1e-12, rtol=0))
    check("Indicador de deserción se reconstruye", np.array_equal(data.hubo_desercion, data[D].gt(0).astype(int)))
    check("Repetición se reconstruye", np.array_equal(data.repetidor, data.repetidor1 + data.repetidor2))
    check("Retiro se reconstruye", np.array_equal(data.retiro, data.retiro_solo1 + data.retiro_solo2))
    observed = data["infra_anio_fuente"].notna()
    check("Infraestructura observada corresponde al año de la fila",
          data.loc[observed, "infra_anio_fuente"].eq(data.loc[observed, YEAR]).all())
    return data, raw, meta, hashes


def quality_tables(data, raw, meta):
    rows = []
    for (level, year), g in raw.groupby([LEVEL, YEAR], observed=True):
        rows.append({LEVEL: level, YEAR: int(year), "filas": len(g),
                     "matricula_cero": int(g[N].eq(0).sum()),
                     "matricula_negativa": int(g[N].lt(0).sum()),
                     "desertores_cero": int(g[D].eq(0).sum()),
                     "conteos_faltantes": int(g[COUNTS].isna().any(axis=1).sum()),
                     "etiqueta_utilizable": bool(year <= 2023),
                     "motivo": "Etiqueta incompleta según diccionario B56:B62; sus ceros no son negativos observados" if year == 2024 else "Reconstrucción aritmética; verificar comparabilidad entre periodos"})
    table("01_fuente_por_anio_nivel", rows)
    checks = {"matricula_no_positiva": data[N].le(0),
              "desertores_fuera_denominador": data[D].lt(0) | data[D].gt(data[N]),
              "tasa_fuera_0_1": ~data[TARGET].between(0, 1),
              "conteo_no_entero": pd.Series(~np.equal(data[COUNTS], np.floor(data[COUNTS])).all(axis=1), index=data.index),
              "conteo_negativo_o_faltante": (data[COUNTS].lt(0) | data[COUNTS].isna()).any(axis=1),
              "repetidores_superan_matricula": data.repetidor.gt(data[N])}
    for s in (1, 2):
        checks[f"desercion_supera_matricula_sexo{s}"] = (data[f"desercion_solo{s}"] + data[f"retiro_y_desercion{s}"]).gt(data[f"alumno{s}"])
        checks[f"retiros_y_desercion_superan_matricula_sexo{s}"] = (data[f"desercion_solo{s}"] + data[f"retiro_y_desercion{s}"] + data[f"retiro_solo{s}"]).gt(data[f"alumno{s}"])
        checks[f"repetidores_superan_matricula_sexo{s}"] = data[f"repetidor{s}"].gt(data[f"alumno{s}"])
    table("02_coherencia_conteos", [{"regla": c, "filas_incumplen": int(mask.sum())} for c, mask in checks.items()])
    check("Todas las comprobaciones aritméticas de conteos pasan", all(not mask.any() for mask in checks.values()))
    rows = []
    for col in meta["tipos_csv"]:
        s = data[col]
        item = {"variable": col, "tipo": str(s.dtype), "distintos": s.nunique(dropna=True),
                "nulos": int(s.isna().sum()), "nulos_pct": 100 * s.isna().mean()}
        for marker in MARKERS:
            item[marker] = int(s.eq(marker).sum()) if col in meta["columnas_categoricas"] else 0
        item["observados_sin_marcadores_pct"] = 100 * (~s.isna() & ~s.isin(MARKERS)).mean()
        rows.append(item)
    table("03_perfil_columnas_sin_imputacion", rows)
    rows = []
    for (level, year), g in data.groupby([LEVEL, YEAR], observed=True):
        for col in INFRA:
            s = g[col]
            row = {LEVEL: level, YEAR: int(year), "variable": col, "filas": len(g), "nulos": int(s.isna().sum())}
            row.update({m: int(s.eq(m).sum()) for m in MARKERS})
            row["observados"] = int((s.notna() & ~s.isin(MARKERS)).sum())
            row["observados_pct"] = 100 * row["observados"] / len(g)
            rows.append(row)
    table("04_disponibilidad_infraestructura", rows)
    coverage = data.assign(infra_observada=data["infra_anio_fuente"].notna())
    table("05_cobertura_cruce", group_summary(coverage, [LEVEL, YEAR, "infra_observada"]))
    table("06_cobertura_cruce_territorial", group_summary(coverage, [LEVEL, "d_dpto", "infra_observada"]))
    lat, lon = data.nlat_ie, data.nlong_ie
    table("07_geografia_calidad", [{"regla": name, "filas": int(mask.sum())} for name, mask in {
        "coordenada_faltante": lat.isna() | lon.isna(),
        "fuera_limite_geografico_mundial": ~lat.between(-90, 90) | ~lon.between(-180, 180),
        "coordenada_0_0_revisar": lat.eq(0) & lon.eq(0),
        "fuera_rectangulo_amplio_peru_revisar_no_borrar": ~lat.between(-19, 1) | ~lon.between(-82, -68),
    }.items()])
    # Fechas publicadas en el archivo; no implican la fecha original de cada atributo.
    date_rows = []
    for col in ["fecha_act", "fechareg"]:
        for value, n in raw[col].value_counts(dropna=False).head(12).items():
            date_rows.append({"campo": col, "valor": str(value), "filas": int(n),
                              "nota": "Fecha del padrón; no prueba una versión histórica del atributo"})
    table("08_fechas_padron", date_rows)


def distribution_tables(data):
    data["estrato_matricula"] = pd.cut(data[N], [0, 5, 10, 20, 50, 100, np.inf],
        labels=["1–5", "6–10", "11–20", "21–50", "51–100", ">100"])
    table("09_resumen_por_nivel", group_summary(data, [LEVEL]))
    table("10_serie_anual_por_nivel", group_summary(data, [LEVEL, YEAR], lambda g: {
        "repeticion_ponderada_pp": 100 * g.repetidor.sum() / g[N].sum(),
        "desercion_al_culminar_pct_numerador": 100 * (g.desercion_solo1 + g.desercion_solo2).sum() / g[D].sum(),
        "retiro_y_desercion_pct_numerador": 100 * (g.retiro_y_desercion1 + g.retiro_y_desercion2).sum() / g[D].sum()}))
    table("11_respuesta_por_denominador", group_summary(data, [LEVEL, "estrato_matricula"]))
    table("12_respuesta_por_grado_anio", group_summary(data, [LEVEL, YEAR, "dsc_grado"]))
    table("13_respuesta_por_territorio", group_summary(data, [LEVEL, "d_dpto"]))
    data["intervalo_target"] = pd.cut(data[TARGET], [-np.inf, 0, .05, .1, .2, 1],
                                      labels=["0", "(0,5%]", "(5%,10%]", "(10%,20%]", "(20%,100%]"])
    hist = data.groupby([LEVEL, YEAR, "intervalo_target"], observed=True).size().rename("filas").reset_index()
    hist["porcentaje_nivel_anio"] = hist.filas / hist.groupby([LEVEL, YEAR], observed=True).filas.transform("sum") * 100
    table("14_intervalos_respuesta", hist)
    sec = data.loc[data[LEVEL].eq("Secundaria")]
    train = sec.loc[sec[YEAR].le(2018)]
    q1, q3 = train[TARGET].quantile([.25, .75])
    upper = float(q3 + 1.5 * (q3 - q1))
    n1, n3 = train[N].quantile([.25, .75])
    nupper = float(n3 + 1.5 * (n3 - n1))
    write_json("reglas_senalizacion_extremos.json", {
        "aprendidas_con": "Secundaria 2015–2018 únicamente",
        "tasa_q1": float(q1), "tasa_q3": float(q3), "tasa_limite_superior_IQR": upper,
        "matricula_limite_superior_IQR": nupper,
        "accion": "Señalización descriptiva; NO eliminar filas, NO recortar ni transformar etiquetas"})
    flagged = sec.assign(extremo_target_IQR=sec[TARGET].gt(upper),
                         extremo_matricula_IQR=sec[N].gt(nupper))
    table("15_extremos_por_denominador", group_summary(flagged, ["estrato_matricula"], lambda g: {
        "extremos_target_IQR": int(g.extremo_target_IQR.sum()),
        "extremos_matricula_IQR": int(g.extremo_matricula_IQR.sum()),
        "tasa100_filas": int(g[TARGET].eq(1).sum()),
        "tasa_cambio_por_un_evento_pp_mediana": float((100 / g[N]).median())}))
    rows = []
    for year, g in sec.groupby(YEAR, observed=True):
        p = g[D].sum() / g[N].sum()
        rows.append({YEAR: int(year), "filas": len(g), "p_constante_ilustrativa": p,
                     "ceros_observados_pct": 100 * g[D].eq(0).mean(),
                     "ceros_binomial_homogenea_ilustracion_pct": 100 * np.power(1-p, g[N]).mean(),
                     "advertencia": "Independencia y p homogénea no comprobadas; no es prueba de inflación de ceros ni un techo del R2"})
    table("16_ceros_y_denominador_ilustracion", rows)


def panel_tables(data):
    rows, lags = [], []
    for level, original in data.groupby(LEVEL, observed=True):
        ordered = original.sort_values(ENTITY + [YEAR], kind="stable").copy()
        grouped = ordered.groupby(ENTITY, observed=True, sort=False)
        ordered["anio_previo_observado"] = grouped[YEAR].shift(1)
        ordered["tasa_previa_observada"] = grouped[TARGET].shift(1)
        ordered["brecha"] = ordered[YEAR] - ordered.anio_previo_observado
        sizes = grouped.size()
        for length, n_entities in sizes.value_counts().sort_index().items():
            rows.append({LEVEL: level, "anios_observados": int(length), "unidades_servicio_grado": int(n_entities)})
        services = original[SERVICE].drop_duplicates()
        for year, g in ordered.groupby(YEAR, observed=True):
            exact = g.brecha.eq(1)
            previous = g.anio_previo_observado.notna()
            gt20 = exact & g.tasa_previa_observada.gt(.2)
            gt20_now = g[TARGET].gt(.2)
            lags.append({LEVEL: level, YEAR: int(year), "filas": len(g),
                         "servicios_unicos_nivel_todo_periodo": len(services),
                         "con_historia_previa": int(previous.sum()), "con_lag1_exacto": int(exact.sum()),
                         "sin_historia_pct": 100 * (~previous).mean(),
                         "retorno_tras_brecha": int((previous & ~exact).sum()),
                         "correlacion_spearman_lag1": g.loc[exact, TARGET].corr(g.loc[exact, "tasa_previa_observada"], method="spearman") if exact.any() else np.nan,
                         "tasa_alta_previa_filas": int(gt20.sum()),
                         "tasa_alta_persistente_pct": 100 * (gt20 & gt20_now).sum() / gt20.sum() if gt20.any() else np.nan})
    table("17_longitud_panel", rows)
    table("18_historia_disponible_por_anio", lags)
    return data.loc[data[LEVEL].eq("Secundaria") & data[YEAR].le(2018)]


def associations(data, train, meta):
    rows = []
    for col in meta["columnas_categoricas"]:
        if col == LEVEL:
            continue
        work = train[[col, TARGET]].copy()
        s = work[col].astype("string").fillna("<NULO>")
        stats = work.groupby(s, observed=True)[TARGET].agg(["size", "mean"])
        sst = ((work[TARGET] - work[TARGET].mean()) ** 2).sum()
        ssb = (stats["size"] * (stats["mean"] - work[TARGET].mean()) ** 2).sum()
        rows.append({"variable": col, "eta_cuadrado": ssb / sst,
                     "categorias_incluye_ausencia": len(stats), "filas": len(work),
                     "periodo": "Secundaria 2015–2018; descriptivo, sin inferencia causal"})
    table("19_asociaciones_categoricas_desarrollo", pd.DataFrame(rows).sort_values("eta_cuadrado", ascending=False))
    rows = []
    for col in [N, "repetidor", "retiro", "nlat_ie", "nlong_ie", YEAR]:
        for year, g in data.loc[data[LEVEL].eq("Secundaria")].groupby(YEAR, observed=True):
            if g[col].nunique() < 2:
                continue
            rows.append({"variable": col, YEAR: int(year), "filas": len(g),
                         "pearson": g[col].corr(g[TARGET]),
                         "spearman": g[col].corr(g[TARGET], method="spearman"),
                         "rol": "Excluir de X: incluye información t+1" if col == "retiro" else "Asociación descriptiva, no causal"})
    table("20_asociaciones_numericas_por_anio", rows)
    rows = []
    sec = data.loc[data[LEVEL].eq("Secundaria")]
    for year, g in sec.groupby(YEAR, observed=True):
        if year < 2019:
            continue
        for col in meta["columnas_categoricas"]:
            known = train[col].dropna().unique()
            new = g[col].notna() & ~g[col].isin(known)
            rows.append({YEAR: int(year), "variable": col, "filas_categoria_no_vista_en_2015_2018": int(new.sum()),
                         "pct": 100 * new.mean(), "categorias_nuevas": int(g.loc[new, col].nunique())})
    table("21_categorias_nuevas_post_desarrollo", rows)
    rows = []
    for (level, year), g in data.groupby([LEVEL, YEAR], observed=True):
        pair = g[["acceso_internet", "conectividad"]].astype("string").fillna("<NULO>")
        for key, n in pair.value_counts(dropna=False).items():
            rows.append({LEVEL: level, YEAR: int(year), "acceso_internet": key[0], "conectividad": key[1], "filas": int(n)})
    table("22_cruce_internet_conectividad", rows)
    nationals = [c for c in meta["tipos_csv"] if c.endswith("_pct") or c in [
        "ingreso_real_pc_mensual_soles_2023", "gasto_publico_secundaria_soles_corrientes",
        "ipc_nacional_promedio_base_2021", "gasto_publico_secundaria_soles_2023"]]
    by_year = sec.groupby(YEAR, observed=True)[nationals].first()
    target_year = sec.groupby(YEAR, observed=True)[TARGET].mean()
    rows = []
    for c in nationals:
        max_within_year = sec.groupby(YEAR, observed=True)[c].nunique().max()
        rows.append({"variable": c, "max_distintos_dentro_anio": int(max_within_year),
                     "pares_anuales": len(by_year),
                     "spearman_niveles_anuales": by_year[c].corr(target_year, method="spearman"),
                     "spearman_cambios_anuales": by_year[c].diff().corr(target_year.diff(), method="spearman"),
                     "nota": "Solo nueve años; los cambios tienen ocho pares. La repetición por fila no amplía el tamaño temporal."})
    table("23_nacionales_unidad_anual", rows)
    table("24_nacionales_correlacion_entre_predictoras", by_year.corr(method="spearman").rename_axis("variable").reset_index())
    rows = []
    for col in meta["tipos_csv"]:
        s = train[col]
        observed = s.notna() & ~s.isin(MARKERS)
        rows.append({"variable": col, "filas_desarrollo": len(s),
                     "observados_utiles": int(observed.sum()),
                     "distintos_observados": int(s.loc[observed].nunique()),
                     "ausente_completa_o_sin_medicion_comparable": not observed.any(),
                     "constante_observada": s.loc[observed].nunique() <= 1})
    table("25_disponibilidad_en_desarrollo", rows)


def feature_roles(meta):
    keys = {c: ("clave", "Enlazar, auditar y agrupar; no usar como magnitud numérica", "Identificador de la unidad")
            for c in ["cod_mod", "anexo", "codlocal", "_fila"]}
    roles = {
        TARGET: ("respuesta", "Excluir de X contemporánea", "Etiqueta exige matrícula t+1; usar solo para evaluación o historia anterior disponible"),
        D: ("respuesta derivada", "Excluir de X contemporánea", "Numerador de la etiqueta"),
        "hubo_desercion": ("respuesta derivada", "Excluir de X contemporánea", "Se obtiene de la misma etiqueta"),
        "retiro": ("información futura", "Excluir contemporánea; rezago sujeto a publicación", "retiro_solo conoce el retorno en t+1"),
        "repetidor": ("predictor condicionado", "Tasa repetidor/N; comparar sin esta entrada", "Definición compatible con matrícula t; publicación histórica no acreditada"),
        N: ("predictor y denominador", "Conservar N; explorar log1p(N) sin cambiar Y", "Solo bajo pronóstico emitido después de conocer la matrícula t"),
        LEVEL: ("estratificación", "Modelos separados: secundaria y EBA", "EBA comienza en 2020 en esta entrega"),
        "dsc_grado": ("predictor", "Categoría; no imponer una distancia sin definición", "Disponible al definir el grupo"),
        YEAR: ("tiempo", "Corte cronológico; tendencia candidata", "No convertir un año futuro en una categoría ya conocida"),
    }
    rows = []
    for col in list(meta["tipos_csv"]) + list(keys):
        if col in keys:
            role, action, available = keys[col]
        elif col in roles:
            role, action, available = roles[col]
        elif col in INFRA:
            role, action, available = ("contexto censal histórico", "Conservar indicadores de disponibilidad; ablar respecto del núcleo de matrícula", "Año censal correcto; fecha de publicación debe verificarse")
        elif col in ["nlat_ie", "nlong_ie", "d_tipssexo", "d_gestion", "d_ges_dep", "dareacenso", "d_dpto", "d_cod_tur", "d_estado"]:
            role, action, available = ("padrón posterior", "Solo escenario retrospectivo hasta acreditar versión histórica", "Actualización del padrón posterior a los años de evaluación")
        else:
            role, action, available = ("macro nacional anual", "Ablación separada, controlar año; no inferencia por 660154 filas", "Fecha/vintage de publicación no acreditados")
        rows.append({"variable": col, "rol": role, "tratamiento": action, "disponibilidad": available})
    rows.append({"variable": "historia de deserción/repetición/matrícula", "rol": "predictor propuesto",
                 "tratamiento": "Rezago exacto t−1 y último observado separados; suavización con pasado y fallback; indicadores de brecha",
                 "disponibilidad": "Solo años anteriores, sujetos a que su publicación preceda a la predicción"})
    table("26_roles_y_disponibilidad", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    print("Leyendo fuentes actuales sin imputación ni entrenamiento...", flush=True)
    data, raw, meta, hashes = read_sources()
    print(f"Alineadas {len(data):,} filas; auditando calidad y cobertura...", flush=True)
    quality_tables(data, raw, meta)
    distribution_tables(data)
    train = panel_tables(data)
    print("Calculando estructura de panel, disponibilidad y asociaciones por año...", flush=True)
    associations(data, train, meta)
    feature_roles(meta)
    check("Fuentes y notebooks originales intactos al terminar",
          all(sha256(ROOT / name) == digest for name, digest in hashes.items()))
    write_json("comprobaciones.json", CHECKS)
    write_json("manifest_exploracion_actual.json", {
        "fecha_utc": datetime.now(timezone.utc).isoformat(), "filas_analiticas": len(data),
        "filas_fuente_alumnos_incluido_2024": len(raw), "columnas_analiticas_originales": len(meta["tipos_csv"]),
        "fuentes_sha256": hashes, "columnas_leidas_de_alumnos": ENTITY + [YEAR, "codlocal", "fecha_act", "fechareg"] + COUNTS,
        "version_python": platform.python_version(), "version_pandas": pd.__version__, "version_numpy": np.__version__,
        "codigo_sha256": sha256(Path(__file__)),
        "dataset_sin_imputar": SOURCE.name, "entrenamientos_ejecutados": 0,
        "fuentes_modificadas": False, "exploracion_sobre_todas_las_filas": True,
        "periodo_desarrollo_referencia": [2015, 2018],
        "periodos_ya_explorados_no_son_prueba_nueva": [2019, 2020, 2021, 2022, 2023],
        "informe_previo_obsoleto": "Resumen exploracion y plan de modelamiento S2.md describe otra cobertura e infraestructura; se conserva como antecedente, no como diagnóstico vigente",
        "tablas_sha256": {p.name: sha256(p) for p in sorted(OUT.glob("[0-9][0-9]_*.csv"))}})
    print(f"Exploración completa: {len(CHECKS)} comprobaciones correctas, {len(list(OUT.glob('[0-9][0-9]_*.csv')))} tablas; ningún modelo entrenado.", flush=True)


if __name__ == "__main__":
    main()
