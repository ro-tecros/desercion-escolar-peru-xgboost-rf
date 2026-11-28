"""Diferencias frente al modelo47, sin seleccionar ni entrenar con2019."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
BASE = ROOT / "resultados_modelamiento_s2/train_2015_2018_test_2019"
RESULTS = OUT / "incrementos_frente_modelo47_2019"
RESULTS.mkdir(parents=True, exist_ok=True)
PARENT = "LGBM_historial_matricula_15hojas_repetidores"
TARGET = "tasa_desercion"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parent_dir = OUT / "validacion_historial_matricula_v1/evaluacion_congelada_2019"
    frozen = read(parent_dir / "seleccion_fijada_antes_2019.json")
    assert sha(ROOT / "df_combined_2015_2023.csv") == frozen["fuente_sha256"]
    parent_all = pd.read_csv(parent_dir / "predicciones_2019.csv.gz", sep=";")
    parent = parent_all.loc[parent_all["modelo"].eq(PARENT)].set_index("_fila_csv").sort_index()
    assert len(parent) == 71792 and parent.index.is_unique
    geography = pd.read_csv(BASE / "seleccion_variables/geografia_registros_2019.csv.gz", sep=";",
        dtype={"cod_mod": "string", "anexo": "string"}).set_index("fila_csv")
    y, p0 = parent[TARGET].to_numpy(), parent["prediccion"].to_numpy()
    e0 = p0-y
    locations = [OUT / "validacion_composicion_matricula_v1/evaluacion_congelada_2019",
                 OUT / "validacion_fraccional_matricula_v1/evaluacion_congelada_2019",
                 OUT / "validacion_historial_v1/evaluacion_congelada_2019"]
    results, intervals, pending = [], [], []
    for directory in locations:
        check_path = directory / "verificacion_independiente.json"
        if not check_path.exists():
            pending.append(str(directory.relative_to(OUT)))
            continue
        verified = read(check_path)
        name = verified["nuevo"]
        frame = pd.read_csv(directory / "predicciones_2019.csv.gz", sep=";")
        frame = frame.loc[frame["modelo"].eq(name)].set_index("_fila_csv")
        assert frame.index.is_unique and set(frame.index) == set(parent.index)
        frame = frame.loc[parent.index]
        assert np.array_equal(frame[TARGET], y) and np.array_equal(frame["total_alumnos"], parent["total_alumnos"])
        p1 = frame["prediccion"].to_numpy()
        assert np.isfinite(p1).all() and np.all((p1 >= 0) & (p1 <= 1))
        e1 = p1-y
        point = {"comparador": name, "referencia": PARENT, "n": len(y),
            "ganancia_RMSE_pp": float(100*(np.sqrt(np.mean(e0*e0))-np.sqrt(np.mean(e1*e1)))),
            "ganancia_MAE_pp": float(100*np.mean(np.abs(e0)-np.abs(e1))),
            "delta_R2": float(np.sum(e0*e0-e1*e1)/np.sum((y-y.mean())**2))}
        results.append(point)
        data = geography.loc[parent.index, ["cod_mod", "anexo", "d_dpto"]].copy()
        data = data.assign(y=y, y2=y*y, se0=e0*e0, se1=e1*e1, ae0=np.abs(e0), ae1=np.abs(e1))
        assert not data.isna().any().any()
        with threadpool_limits(limits=1):
            for keys in [["cod_mod", "anexo"], ["d_dpto"]]:
                grouped = data.groupby(keys, observed=True).agg(n=("y", "size"), y=("y", "sum"), y2=("y2", "sum"),
                    se0=("se0", "sum"), se1=("se1", "sum"), ae0=("ae0", "sum"), ae1=("ae1", "sum"))
                a = grouped[["n", "y", "y2", "se0", "se1", "ae0", "ae1"]].to_numpy(dtype=float)
                rng = np.random.default_rng(42)
                changes = []
                for _ in range(1000):
                    counts = rng.multinomial(len(a), np.full(len(a), 1/len(a)))
                    n, sy, sy2, se0, se1, ae0, ae1 = counts @ a
                    sst = sy2-sy*sy/n
                    changes.append([100*(np.sqrt(se0/n)-np.sqrt(se1/n)), 100*(ae0-ae1)/n, (se0-se1)/sst])
                changes = np.asarray(changes)
                low, high = np.quantile(changes, [.025, .975], axis=0)
                intervals.append({"comparador": name, "bloque": "+".join(keys), "bloques": len(a), "replicas": len(changes),
                    "RMSE_pp_ic95_bajo": float(low[0]), "RMSE_pp_ic95_alto": float(high[0]),
                    "MAE_pp_ic95_bajo": float(low[1]), "MAE_pp_ic95_alto": float(high[1]),
                    "delta_R2_ic95_bajo": float(low[2]), "delta_R2_ic95_alto": float(high[2]),
                    "intervalo_RMSE_completo_positivo": bool(low[0] > 0)})
    pd.DataFrame(results).to_csv(RESULTS / "diferencias_puntuales.csv", sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(RESULTS / "sensibilidad_por_bloques.csv", sep=";", index=False, encoding="utf-8-sig")
    result = {"referencia": PARENT, "n": len(y), "comparaciones": results, "intervalos": intervals, "pendientes": pending,
        "limite": "Descriptivo y exploratorio, condicionado a los modelos y2019. No incorpora selección, entrenamiento ni cambio temporal. No se elige candidato con estos resultados ni se garantiza cobertura poblacional.",
        "fuente_remuestreo": "https://doi.org/10.1111/j.1467-9868.2007.00593.x"}
    (RESULTS / "comparaciones_verificadas.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["INCREMENTOS FRENTE AL MODELO DE47ENTRADAS", "", "Positivo favorece al comparador frente al padre47.",
        pd.DataFrame(results).round(6).to_string(index=False), "", pd.DataFrame(intervals).round(6).to_string(index=False),
        "", result["limite"], "Comparaciones pendientes de verificación: " + str(pending), result["fuente_remuestreo"]]
    (RESULTS / "INFORME_INCREMENTOS.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(pd.DataFrame(results).round(7).to_string(index=False), flush=True)
    print(pd.DataFrame(intervals).round(7).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
