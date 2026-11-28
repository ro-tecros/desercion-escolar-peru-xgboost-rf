"""Copiar la entrega completa y organizar accesos al estudio de clasificación."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import time


SOURCE = Path(r"C:\Users\USUARIO\Desktop\TESIS_ENTREGA_LIMPIA_20261127")
DEFAULT_DEST = Path(r"C:\Users\USUARIO\Desktop\TESIS_CLASIFICACION_SECUNDARIA_EBA_20261127")
INITIAL = Path("04_resultados/clasificacion_secundaria_eba_20261127")
LATEST = Path("04_resultados/mejora_clasificacion_correlaciones_20261127")


def say(value):
    print(value, flush=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig")


def verified_copy(source, destination):
    before = source.stat()
    destination.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with source.open("rb") as src, destination.open("xb") as target:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
            target.write(block)
            h.update(block)
    shutil.copystat(source, destination)
    after = source.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), str(source)
    assert destination.stat().st_size == before.st_size and digest(destination) == h.hexdigest(), str(destination)
    return dict(bytes=before.st_size, sha256=h.hexdigest())


VERIFIER = '''"""Verificar integridad y, opcionalmente, cargar los clasificadores de esta carpeta."""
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
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\\n", encoding="utf-8-sig")
    manifest["archivos"][str(path.relative_to(ROOT)).replace("\\\\","/")] = dict(bytes=path.stat().st_size, sha256=digest(path))
    manifest["cantidad_archivos"] = len(manifest["archivos"])
    manifest["bytes_archivos"] = sum(v["bytes"] for v in manifest["archivos"].values())
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\\n", encoding="utf-8-sig")
    print("CARPETA VERIFICADA", flush=True)


if __name__ == "__main__":
    main()
'''


GUIDE = """TESIS — CLASIFICACIÓN DE DESERCIÓN: SECUNDARIA Y EBA AVANZADO
Entrega independiente del 27/11/2026.

ESTRUCTURA
01_bases_originales: todas las fuentes y diccionarios originales, sin cambios.
02_bases_procesadas: bases auditadas, cruces e insumos; clasificacion/ contiene
                    las matrices de secundaria y EBA y sus contratos.
03_codigo: preparación, clasificación, búsqueda de mejoras y explicaciones;
           se conservan también los programas y cuadernos anteriores.
04_resultados: modelos ajustados, predicciones, métricas, figuras e informes.
05_documentacion: documentos originales, guías, contratos, protocolos,
                  requisitos del entorno y verificaciones de esta copia.

ABRIR LOS RESULTADOS ACTUALES
04_resultados/mejora_clasificacion_correlaciones_20261127/LEER_RESULTADOS.txt
04_resultados/mejora_clasificacion_correlaciones_20261127/figuras/01_correlaciones_objetivo_2022.png
Cada población contiene su gráfico de importancia, matriz de correlación,
comparacion_2023.csv y el informe INFORME_MEJORA_Y_VARIABLES.txt.
Los informes también están reunidos en 05_documentacion/clasificacion/.

QUÉ PREDICEN LOS MODELOS
Grupo = servicio educativo × grado × año.
Clase 1: al menos un desertor registrado; clase 0: ninguno.
La probabilidad del grupo no equivale al porcentaje de alumnos desertores.

RESULTADO DE LA BÚSQUEDA DE MEJORAS
Secundaria: se mantiene el Random Forest original, con calibración y umbral
ajustados. Precisión 46,3 → 54,8 %, sensibilidad 77,9 → 63,0 % y F1 macro
63,6 → 68,7 %. El AUC permanece en 0,7675.
EBA: la variante aumenta sensibilidad a costa de precisión y equilibrio entre
clases. No hay mejora global demostrada; se conserva el modelo anterior como
referencia recomendada. Todos los candidatos y resultados están disponibles.
Los desenlaces de 2023 ya se habían examinado: comparación retrospectiva.
Correlación e importancia predictiva no prueban efectos causales.

CÓDIGO PARA CONTINUAR
03_codigo/clasificacion_secundaria_eba/: clasificación original y predicción.
03_codigo/mejora_clasificacion_20261127/: variantes, correlaciones, importancia
                                       y predicción del candidato seleccionado.
03_codigo/organizacion/verificar_carpeta.py: comprueba integridad de esta carpeta.
03_codigo/requirements_clasificacion.txt: versiones de las dependencias usadas.
Ejecutar desde la raíz de esta carpeta, con Python y las dependencias instaladas.
No es necesario reentrenar para consultar resultados o cargar modelos.

COMANDOS
Instalar dependencias:
python -m pip install -r 03_codigo/requirements_clasificacion.txt
Comprobar copia y cargar ambos modelos de cada población:
python -B 03_codigo/organizacion/verificar_carpeta.py --modelos
Aplicar el ajuste de secundaria a variables previamente preparadas:
python -B 03_codigo/mejora_clasificacion_20261127/predecir_mejora.py --poblacion secundaria --entrada variables.csv --salida predicciones.csv
Aplicar el modelo original de EBA:
python -B 03_codigo/clasificacion_secundaria_eba/predecir_clasificacion.py --poblacion eba --entrada variables.csv --salida predicciones.csv
La historia de las nuevas entradas debe prepararse respetando las fechas de
disponibilidad; revisar contrato_variables.json y los LEEME de cada estudio.

CONSERVACIÓN Y TRAZABILIDAD
Se copió todo el proyecto fuente, incluidos los antecedentes de regresión.
LEEME.txt y MANIFIESTO_ENTREGA.json se conservan como documentos de la entrega
anterior; esta guía identifica el trabajo actual de clasificación.
No se cambiaron las rutas internas de los estudios, para conservar código,
modelos y verificaciones. Las matrices en 02_bases_procesadas/clasificacion/
son copias verificadas de las que se conservan junto a los resultados originales.
Los programas de clasificación resuelven rutas desde esta carpeta nueva.
Las implementaciones históricas mantienen sus instrucciones y rutas de origen.
El entorno Python se instala por separado; no se copian entornos virtuales.

MANIFIESTO_CARPETA_CLASIFICACION.json describe todos los archivos de esta carpeta.
05_documentacion/verificacion_copia_original.json acredita igualdad SHA-256
de los archivos copiados con la fuente. El índice está en
05_documentacion/indice_clasificacion.csv.
El proyecto fuente se conserva intacto en su ubicación anterior.
"""


def build(destination):
    source = SOURCE.resolve(strict=True)
    destination = destination.resolve()
    assert destination != source and not destination.is_relative_to(source)
    if destination.exists():
        raise FileExistsError(f"La carpeta destino ya existe: {destination}")
    files = sorted((p for p in source.rglob("*") if p.is_file()), key=lambda p:str(p.relative_to(source)).casefold())
    assert all(not p.is_symlink() for p in files)
    total_bytes = sum(p.stat().st_size for p in files)
    assert shutil.disk_usage(destination.parent).free > total_bytes + 512*1024*1024
    destination.mkdir()
    say(f"Copiando {len(files)} archivos ({total_bytes/1024**3:.2f} GiB) a {destination}")
    copied = {}
    nbytes = 0
    stamp = time.monotonic()
    for i, p in enumerate(files, 1):
        relative = p.relative_to(source)
        copied[relative.as_posix()] = verified_copy(p, destination/relative)
        nbytes += p.stat().st_size
        if time.monotonic()-stamp >= 20 or i == len(files):
            say(f"Copia verificada: {i}/{len(files)} archivos; {nbytes/1024**3:.2f}/{total_bytes/1024**3:.2f} GiB.")
            stamp = time.monotonic()
    extras = []

    def duplicate(relative, target):
        value = verified_copy(destination/relative, destination/target)
        extras.append(dict(origen=relative.as_posix(), destino=target.as_posix(), **value))

    for pop in ["secundaria", "eba"]:
        for name in ["matriz_clasificacion.csv.gz", "contrato_variables.json"]:
            duplicate(INITIAL/pop/name, Path("02_bases_procesadas/clasificacion")/pop/name)
        for folder, names in [(INITIAL, ["INFORME_CLASIFICACION.txt", "contrato_variables.json", "resumen_resultados.json"]),
                              (LATEST, ["INFORME_MEJORA_Y_VARIABLES.txt", "resumen_mejora.json", "metadatos_correlacion.json", "metadatos_importancia.json"])]:
            for name in names:
                duplicate(folder/pop/name, Path("05_documentacion/clasificacion")/pop/name)
    for folder, name, targetname in [(INITIAL,"LEER_RESULTADOS.txt","LEER_CLASIFICACION_ORIGINAL.txt"),
                                      (LATEST,"LEER_RESULTADOS.txt","LEER_MEJORA_Y_CORRELACIONES.txt"),
                                      (INITIAL,"protocolo_antes_modelar.json","protocolo_clasificacion_original.json"),
                                      (LATEST,"protocolo_mejora.json","protocolo_mejora.json")]:
        duplicate(folder/name, Path("05_documentacion/clasificacion")/targetname)

    (destination/"ABRIR_PRIMERO_CLASIFICACION.txt").write_text(GUIDE, encoding="utf-8-sig")
    (destination/"05_documentacion/GUIA_CLASIFICACION.txt").write_text(GUIDE, encoding="utf-8-sig")
    environment = json.loads((destination/INITIAL/"protocolo_antes_modelar.json").read_text(encoding="utf-8-sig"))["entorno"]
    requirements = "\n".join(f"{key}=={value}" for key,value in environment.items() if key!="python")+"\n"
    (destination/"03_codigo/requirements_clasificacion.txt").write_text(requirements, encoding="utf-8")
    save_json(destination/"05_documentacion/entorno_clasificacion.json", environment)
    scriptdir = destination/"03_codigo/organizacion"
    scriptdir.mkdir(exist_ok=True)
    (scriptdir/"verificar_carpeta.py").write_text(VERIFIER, encoding="utf-8")
    shutil.copy2(Path(__file__), scriptdir/"organizar_entrega.py")
    index = [
        ("Base original", "Ambas", "01_bases_originales/Data_alumnos.csv", "Fuente original, sin cambios"),
        ("Base auditada", "Ambas", "02_bases_procesadas/base_auditada_2015_2023.csv.gz", "Datos auditados usados por clasificación"),
        ("Resultados actuales", "Ambas", (LATEST/"LEER_RESULTADOS.txt").as_posix(), "Comparación, mejoras y variables"),
        ("Correlación", "Ambas", (LATEST/"figuras/01_correlaciones_objetivo_2022.png").as_posix(), "Spearman con la clase, 2022"),
        ("Código original", "Ambas", "03_codigo/clasificacion_secundaria_eba/LEEME.txt", "Preparación, modelado y predicción"),
        ("Código mejora", "Ambas", "03_codigo/mejora_clasificacion_20261127/LEEME.txt", "Mejora, importancia y correlación"),
    ]
    for pop in ["secundaria", "eba"]:
        index += [("Matriz procesada", pop, f"02_bases_procesadas/clasificacion/{pop}/matriz_clasificacion.csv.gz", "Matriz completa con etiqueta e historia"),
                  ("Contrato de variables", pop, f"02_bases_procesadas/clasificacion/{pop}/contrato_variables.json", "Variables, bloques y categorías"),
                  ("Modelo original", pop, (INITIAL/pop/"modelo_principal.joblib").as_posix(), "Random Forest de referencia"),
                  ("Modelo del experimento de mejora", pop, (LATEST/pop/"modelo_mejorado.joblib").as_posix(), "Consultar balance de resultados antes de adoptar"),
                  ("Resultados 2023", pop, (LATEST/pop/"comparacion_2023.csv").as_posix(), "Original, nuevo umbral y candidato"),
                  ("Importancia", pop, (LATEST/pop/"figuras/02_importancia_variables.png").as_posix(), "Predictores y bloques"),
                  ("Informe actual", pop, f"05_documentacion/clasificacion/{pop}/INFORME_MEJORA_Y_VARIABLES.txt", "Informe completo de esta población")]
    with (destination/"05_documentacion/indice_clasificacion.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["tipo", "poblacion", "ruta_relativa", "descripcion"])
        writer.writerows(index)
    assert all((destination/row[2]).exists() for row in index)
    save_json(destination/"05_documentacion/verificacion_copia_original.json", dict(
        correcto=True, fecha_utc=dt.datetime.now(dt.timezone.utc).isoformat(), origen=str(source), destino=str(destination),
        archivos_originales=len(copied), bytes_originales=total_bytes, todos_sha256_iguales=True,
        fuente_conservada=True, archivos_copiados=copied, copias_organizadas_adicionales=extras))
    entries = {p.relative_to(destination).as_posix():dict(bytes=p.stat().st_size, sha256=digest(p))
               for p in sorted(destination.rglob("*")) if p.is_file()}
    save_json(destination/"MANIFIESTO_CARPETA_CLASIFICACION.json", dict(
        creado_utc=dt.datetime.now(dt.timezone.utc).isoformat(), origen=str(source), destino=str(destination),
        cantidad_archivos=len(entries), bytes_archivos=sum(v["bytes"] for v in entries.values()), archivos=entries))
    say(f"CARPETA CREADA: {destination}; {len(entries)} archivos más el manifiesto.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destino", type=Path, default=DEFAULT_DEST)
    build(parser.parse_args().destino)
