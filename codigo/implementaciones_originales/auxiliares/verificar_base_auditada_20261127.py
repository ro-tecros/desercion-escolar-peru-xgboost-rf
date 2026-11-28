"""Verificación independiente mediante CSV/gzip estándar, sin reconstruir pandas."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
from itertools import zip_longest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'base_auditada_20261127'
MODELS = ROOT / 'resultados_modelamiento_s2/prueba_beta_binomial_dispersion_variable_20261127'


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run():
    summary = json.loads((OUT / 'resumen_auditoria.json').read_text(encoding='utf-8'))
    assert summary['correcciones_campos'] == summary['filas_eliminadas'] == 0
    counts = {}
    zeros = 0
    with (ROOT / 'df_combined_2015_2023.csv').open(encoding='utf-8-sig', newline='') as a, \
            gzip.open(OUT / 'base_auditada_2015_2023.csv.gz', 'rt', encoding='utf-8-sig', newline='') as b:
        source = csv.DictReader(a, delimiter=';')
        audited = csv.DictReader(b, delimiter=';')
        assert len(audited.fieldnames) == len(set(audited.fieldnames)) == summary['columnas']
        for i, pair in enumerate(zip_longest(source, audited)):
            x, y = pair
            assert x is not None and y is not None, 'Pérdida/adición de filas'
            assert int(y['_fila_csv']) == i
            for col in ['año', 'd_niv_mod', 'dsc_grado']:
                assert x[col] == y[col], (i, col)
            for col in ['total_alumnos', 'desertores', 'repetidor', 'retiro', 'hubo_desercion']:
                assert int(x[col]) == int(y[col]), (i, col)
            assert float(x['tasa_desercion']) == float(y['tasa_desercion']), (i, 'tasa')
            n = int(y['alumno1']) + int(y['alumno2'])
            d = sum(int(y[c]) for c in ['desercion_solo1', 'desercion_solo2', 'retiro_y_desercion1', 'retiro_y_desercion2'])
            assert n == int(y['total_alumnos']) > 0
            assert d == int(y['desertores']) and 0 <= d <= n
            assert math.isclose(d / n, float(y['tasa_desercion']), rel_tol=0, abs_tol=1e-15)
            assert 2015 <= int(y['año']) <= 2023
            zeros += d == 0
            key = y['d_niv_mod'] + '|' + y['año']
            counts[key] = counts.get(key, 0) + 1
    assert i + 1 == summary['filas'] and zeros == summary['ceros']
    print(f'Lectura independiente: {i + 1} filas y todos los conteos/tasas conservados.', flush=True)
    # Acumuladores independientes de las métricas, sobre predicciones previas.
    references = {}
    with (OUT / 'metricas_mismas_filas_2021_2023.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f, delimiter=';'):
            references.setdefault((row['modelo'], row['periodo']), []).append(row)
    checked = []
    for model in ['C55_control', 'BB_media_kappaX_OOF']:
        pooled = [0., 0., 0., 0., 0., 0., 0., 0.]
        for year in [2021, 2022, 2023]:
            acc = [0., 0., 0., 0., 0., 0., 0., 0.]
            with gzip.open(MODELS / f'predicciones/{model}_{year}.csv.gz', 'rt', encoding='utf-8-sig', newline='') as f:
                for row in csv.DictReader(f, delimiter=';'):
                    y, p = float(row['tasa_desercion']), float(row['prediccion'])
                    e = y - p
                    vals = [1, y, y * y, e * e, abs(e), int(y == 0), p * p if y == 0 else 0, p if y == 0 else 0]
                    for j in range(len(acc)):
                        acc[j] += vals[j]
            for j in range(len(acc)):
                pooled[j] += acc[j]
            validate_metric(model, str(year), acc, references)
            checked.append(model + '_' + str(year))
        validate_metric(model, '2021–2023 conjunto', pooled, references)
        checked.append(model + '_conjunto')
    manifest = json.loads((OUT / 'manifest_sha256.json').read_text(encoding='utf-8'))
    for rel, expected in manifest['archivos'].items():
        assert sha(OUT / rel) == expected, rel
    expected_sources = summary['fuentes_sha256']
    for rel, expected in expected_sources.items():
        assert sha(ROOT / rel) == expected, rel
    result = {'correcto': True, 'metodo': 'Lectura secuencial CSV/gzip y acumuladores Python estándar independientes de pandas y sklearn',
              'filas': i + 1, 'ceros_conservados': zeros, 'conteos_y_tasa_original_exactos': True,
              'conteos_por_poblacion_y_anio': counts, 'metricas_recalculadas': checked,
              'filas_de_metricas_comprobadas': len(checked) * 2,
              'script_verificador': str(Path(__file__).relative_to(ROOT)), 'script_verificador_sha256': sha(Path(__file__)),
              'fuentes_originales_SHA256_correctos': len(expected_sources),
              'archivos_manifest_verificados': len(manifest['archivos'])}
    path = OUT / 'verificacion_independiente.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest['archivos'][path.name] = sha(path)
    (OUT / 'manifest_sha256.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'conteos_por_poblacion_y_anio'}, ensure_ascii=True), flush=True)


def validate_metric(model, period, acc, references):
    n, sy, syy, sse, sae, nz, zsq, zsum = acc
    values = {'R2': 1 - sse / (syy - sy * sy / n), 'RMSE_pp': 100 * math.sqrt(sse / n),
              'MAE_pp': 100 * sae / n, 'RMSE_ceros_pp': 100 * math.sqrt(zsq / nz),
              'MAE_ceros_pp': 100 * zsum / nz}
    expected_versions = references[(model, period)]
    assert {r['version_base'] for r in expected_versions} == {'antes', 'base_auditada'}
    for expected in expected_versions:
        assert int(expected['n']) == int(n)
        for field, actual in values.items():
            assert math.isclose(float(expected[field]), actual, rel_tol=0, abs_tol=1e-9), (model, period, field)


if __name__ == '__main__':
    run()
