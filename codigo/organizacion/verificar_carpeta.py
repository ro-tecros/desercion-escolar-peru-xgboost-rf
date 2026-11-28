"""Verificar integridad y, opcionalmente, cargar los clasificadores de esta carpeta."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "MANIFIESTO_CARPETA_CLASIFICACION.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modelos", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    failures = []
    total = len(manifest["archivos"])
    for i, (relative, expected) in enumerate(manifest["archivos"].items(), 1):
        path = (ROOT / relative).resolve()
        assert path.is_relative_to(ROOT), relative
        if not path.is_file() or path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            failures.append(relative)
        if i % 400 == 0:
            print(f"Integridad: {i}/{total} archivos.", flush=True)
    assert not failures, failures
    print(f"Integridad correcta: {total} archivos.", flush=True)
    results = {}
    if args.modelos:
        import joblib
        import numpy as np
        import pandas as pd
        from threadpoolctl import threadpool_limits
        sys.path[:0] = [str(ROOT/"03_codigo/mejora_clasificacion_20261127"),
                       str(ROOT/"03_codigo/clasificacion_secundaria_eba")]
        import comun_mejora as newer
        import comun_clasificacion as common
        assert common.ROOT.resolve() == ROOT and newer.ROOT.resolve() == ROOT
        assert Path(common.__file__).resolve().is_relative_to(ROOT)
        assert Path(newer.__file__).resolve().is_relative_to(ROOT)
        old = ROOT/"04_resultados/clasificacion_secundaria_eba_20261127"
        new = ROOT/"04_resultados/mejora_clasificacion_correlaciones_20261127"
        for pop in ["secundaria", "eba"]:
            contract = json.loads((old/pop/"contrato_variables.json").read_text(encoding="utf-8-sig"))
            cats = set(contract["categoricas"])
            features = contract["bloques"]["completo"]
            types = {c:"float32" for c in features if c not in cats}
            types.update({c:"string" for c in cats | set(common.SERVICE)})
            matrix = ROOT/f"02_bases_procesadas/clasificacion/{pop}/matriz_clasificacion.csv.gz"
            frame = pd.read_csv(matrix, sep=";", dtype=types, nrows=64)
            frame = frame.drop(columns=[common.D, common.RATE, common.LABEL])
            with threadpool_limits(limits=2):
                original = joblib.load(old/pop/"modelo_principal.joblib")
                proposed = joblib.load(new/pop/"modelo_mejorado.joblib")
                p0 = common.calibrated(common.raw_probability(original, frame), original["calibracion"])
                p1 = common.calibrated(newer.raw_score(proposed, frame), proposed["calibracion"])
            assert len(p0) == len(p1) == len(frame)
            assert np.isfinite(p0).all() and np.isfinite(p1).all()
            assert ((p0>=0)&(p0<=1)).all() and ((p1>=0)&(p1<=1)).all()
            results[pop] = dict(filas_prueba=len(frame), modelos_cargados=2,
                rutas_resueltas_dentro_de_carpeta=True, prediccion_sin_desercion_actual=True)
            print(f"Portabilidad {pop}: dos modelos cargados y {len(frame)} grupos predichos.", flush=True)
    report = dict(correcto=True, fecha_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        archivos_verificados=total, modelos=results,
        alcance="Integridad de copia y prueba de carga/predicción; no reentrenamiento ni nueva evaluación estadística.")
    path = ROOT/"05_documentacion/verificacion_carpeta_clasificacion.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8-sig")
    manifest["archivos"][str(path.relative_to(ROOT)).replace("\\","/")] = dict(bytes=path.stat().st_size, sha256=digest(path))
    manifest["cantidad_archivos"] = len(manifest["archivos"])
    manifest["bytes_archivos"] = sum(v["bytes"] for v in manifest["archivos"].values())
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8-sig")
    print("CARPETA VERIFICADA", flush=True)


if __name__ == "__main__":
    main()
