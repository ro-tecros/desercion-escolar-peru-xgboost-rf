"""Matrices descriptivas de predictores del entrenamiento, sin ajustar modelos."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.stats.contingency import association

MARCADORES = {'NO_RECOGIDO', 'SIN_REGISTRO_CENSAL', 'SIN_RESPUESTA'}
ETIQUETAS = {
    'd_niv_mod': 'Nivel / modalidad',
    'd_tipssexo': 'Composición por sexo',
    'd_gestion': 'Tipo de gestión',
    'd_ges_dep': 'Dependencia',
    'dareacenso': 'Área censal',
    'd_dpto': 'Departamento',
    'd_cod_tur': 'Turno',
    'd_estado': 'Estado del servicio',
    'dsc_grado': 'Grado',
    'san_fis_fiscal': 'Saneamiento físico legal',
    'acceso_internet': 'Acceso a internet',
    'tiene_3_servbasicos': 'Tres servicios de red pública',
    'sshh_estado': 'Estado de inodoros / letrinas',
    'carpeta': 'Déficit de mobiliario',
    'pizarra': 'Déficit de pizarras',
    'tipodeabastecimientodeagua': 'Procedencia del agua',
    'tipodeabastecimientodeenergíaelé': 'Procedencia de electricidad',
    'tipodeconexiónadesagüe': 'Conexión de desagüe',
    'conectividad': 'Tecnología de internet',
    'nlat_ie': 'Latitud',
    'nlong_ie': 'Longitud',
    'año': 'Año',
    'total_alumnos': 'Matrícula',
    'pbi_real_crecimiento_pct': 'Crecimiento del PBI',
    'pobreza_monetaria_pct': 'Pobreza monetaria',
    'ingreso_real_pc_mensual_soles_2023': 'Ingreso real por habitante',
    'inflacion_nacional_dic_dic_pct': 'Inflación',
    'gasto_publico_secundaria_soles_corrientes': 'Gasto educativo corriente',
    'hogares_con_internet_pct': 'Hogares con internet',
    'ipc_nacional_promedio_base_2021': 'IPC nacional',
    'gasto_publico_secundaria_soles_2023': 'Gasto educativo real',
}


def sha256_archivo(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def v_cramer(codes_x, codes_y):
    valid = (codes_x >= 0) & (codes_y >= 0)
    x, y = codes_x[valid], codes_y[valid]
    n = len(x)
    if n < 2 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return np.nan, n
    kx, ky = int(x.max()) + 1, int(y.max()) + 1
    counts = np.bincount(x * ky + y, minlength=kx * ky).reshape(kx, ky)
    counts = counts[counts.sum(axis=1) > 0][:, counts.sum(axis=0) > 0]
    return float(np.clip(association(counts, method='cramer', correction=False), 0, 1)), n


def razon_eta(codes, values):
    valid = (codes >= 0) & np.isfinite(values)
    codes, values = codes[valid], values[valid]
    n = len(values)
    if n < 2 or len(np.unique(codes)) < 2 or np.ptp(values) == 0:
        return np.nan, n
    counts = np.bincount(codes)
    sums = np.bincount(codes, weights=values)
    present = counts > 0
    means = sums[present] / counts[present]
    mean = values.mean()
    numerator = np.sum(counts[present] * (means - mean) ** 2)
    denominator = np.sum((values - mean) ** 2)
    return float(np.sqrt(np.clip(numerator / denominator, 0, 1))), n


def dibujar_matriz(matrix, labels, destination, title, subtitle, notes, signed=False, split=None):
    size = len(matrix)
    big = size > 20
    fig, ax = plt.subplots(figsize=(22, 20) if big else (15, 13))
    fig.subplots_adjust(left=.26, right=.94, bottom=.29 if big else .30, top=.90)
    if signed:
        cmap = plt.get_cmap('RdBu_r').copy()
        low, high = -1, 1
    else:
        cmap = LinearSegmentedColormap.from_list('asociacion', ['#f8fafc', '#c7e1e5', '#69b2bc', '#177e89', '#073643'])
        low, high = 0, 1
    cmap.set_bad('white')
    values = matrix.to_numpy(dtype=float)
    upper = np.triu(np.ones_like(values, dtype=bool), 1)
    masked = np.ma.masked_where(upper | ~np.isfinite(values), values)
    mesh = ax.pcolormesh(masked, cmap=cmap, vmin=low, vmax=high, edgecolors='white', linewidth=.45)
    for i in range(size):
        for j in range(i + 1):
            v = values[i, j]
            if not np.isfinite(v):
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor='#e8ebed', edgecolor='white', linewidth=.45))
                text_value, color = 'ND', '#6b7280'
            else:
                text_value = f'{v:.2f}'
                color = 'white' if (abs(v) > .57 if signed else v > .64) else '#142b35'
            ax.text(j + .5, i + .5, text_value, ha='center', va='center', color=color,
                    fontsize=7.2 if big else 10.3)
    ax.set(xlim=(0, size), ylim=(size, 0), aspect='equal')
    ax.set_xticks(np.arange(size) + .5, labels=labels, rotation=65, ha='right', rotation_mode='anchor')
    ax.set_yticks(np.arange(size) + .5, labels=labels)
    ax.tick_params(axis='both', which='both', length=0, labelsize=9 if big else 10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if split:
        ax.plot([split, split], [split, size], color='#74828b', linewidth=1.2)
        ax.plot([0, split], [split, split], color='#74828b', linewidth=1.2)
    colorbar = fig.colorbar(mesh, ax=ax, fraction=.026, pad=.025, shrink=.65)
    colorbar.set_label('Spearman ρ (con signo)' if signed else 'Magnitud de asociación (0–1)', fontsize=11)
    colorbar.ax.tick_params(labelsize=9)
    fig.text(.07, .967, title, fontsize=23 if big else 22, weight='bold', color='#17333e', ha='left')
    fig.text(.07, .939, subtitle, fontsize=12, color='#485a65', ha='left')
    for k, note in enumerate(notes):
        fig.text(.07, .108 - .022 * k, note, ha='left', fontsize=10, color='#485a65')
    for extension in ['png', 'pdf']:
        fig.savefig(destination.with_suffix('.' + extension), dpi=220 if big else 200, facecolor='white')
    plt.close(fig)


def generar_matrices_predictoras(carpeta_resultados):
    folder = Path(carpeta_resultados).resolve()
    config_file = folder / 'configuracion_modelamiento.json'
    config = json.loads(config_file.read_text(encoding='utf-8'))
    first, last = config['entrenamiento']
    tag = f'{first}_{last}'
    source = folder / f'train_{tag}.csv'
    expected_sha = config['exportaciones_corte'][source.name]
    assert sha256_archivo(source) == expected_sha, 'El CSV de entrenamiento cambió.'
    predictors, categorical, numerical = config['predictores'], config['categoricas'], config['numericas']
    assert len(predictors) == len(set(predictors)) == 31
    assert not set(predictors) & {'tasa_desercion', 'desertores', 'retiro', 'repetidor', 'hubo_desercion'}
    data = pd.read_csv(source, sep=';', encoding='utf-8-sig', usecols=predictors,
                       dtype={c: 'string' for c in categorical}, float_precision='round_trip')[predictors]
    assert len(data) == config['filas_train_final']
    assert data['año'].between(first, last).all()
    assert not data.isna().any().any()
    n_years = int(data['año'].nunique())
    levels = sorted(data['d_niv_mod'].unique().tolist())
    output = folder / 'matrices_predictoras'
    output.mkdir(exist_ok=True)
    clean = data.copy()
    rows = []
    for variable in predictors:
        is_cat = variable in categorical
        marker = data[variable].isin(MARCADORES) if is_cat else pd.Series(False, index=data.index)
        if is_cat:
            clean[variable] = data[variable].mask(marker)
        available = int(clean[variable].notna().sum())
        distinct = int(clean[variable].nunique(dropna=True))
        status = 'Sin respuestas comparables' if available == 0 else ('Constante' if distinct < 2 else 'Disponible')
        rows.append({'variable': variable, 'etiqueta': ETIQUETAS[variable],
                     'tipo': 'Categórica' if is_cat else 'Numérica', 'registros': len(data),
                     'marcadores_ausencia': int(marker.sum()), 'observaciones_comparables': available,
                     'valores_distintos': distinct, 'estado': status})
    profile = pd.DataFrame(rows)
    profiles = profile.set_index('variable')
    codes = {c: pd.factorize(clean[c], sort=False)[0] for c in categorical}
    numeric_arrays = {c: clean[c].to_numpy(dtype=float) for c in numerical}
    spearman = clean[numerical].corr(method='spearman')
    pearson = clean[numerical].corr(method='pearson')
    matrix = pd.DataFrame(np.nan, index=predictors, columns=predictors)
    pair_counts = pd.DataFrame(0, index=predictors, columns=predictors, dtype='int64')
    methods = pd.DataFrame('', index=predictors, columns=predictors)
    pairs = []
    for i, left in enumerate(predictors):
        for j in range(i + 1):
            right = predictors[j]
            if i == j:
                n = int(profiles.loc[left, 'observaciones_comparables'])
                value = 1.0 if profiles.loc[left, 'valores_distintos'] > 1 else np.nan
                method = 'Diagonal'
            elif left in categorical and right in categorical:
                value, n = v_cramer(codes[left], codes[right])
                method = 'V de Cramér sin corrección de continuidad'
            elif left in numerical and right in numerical:
                n = int((np.isfinite(numeric_arrays[left]) & np.isfinite(numeric_arrays[right])).sum())
                value = float(abs(spearman.loc[left, right]))
                method = '|Spearman|'
            else:
                cat, num = (left, right) if left in categorical else (right, left)
                value, n = razon_eta(codes[cat], numeric_arrays[num])
                method = 'Eta (numérica condicionada por categoría)'
            matrix.loc[left, right] = matrix.loc[right, left] = value
            pair_counts.loc[left, right] = pair_counts.loc[right, left] = n
            methods.loc[left, right] = methods.loc[right, left] = method
            if i != j:
                pairs.append({'variable_1': right, 'variable_2': left, 'medida': method,
                              'asociacion': value, 'n_pares': n})
    np.testing.assert_allclose(matrix.to_numpy(), matrix.to_numpy().T, atol=1e-12, equal_nan=True)
    finite = matrix.to_numpy()[np.isfinite(matrix.to_numpy())]
    assert ((finite >= 0) & (finite <= 1)).all()
    assert pair_counts.to_numpy().max() <= len(data)
    assert list(matrix.columns) == predictors
    for name, frame in {
        'matriz_mixta': matrix, 'n_pares_matriz_mixta': pair_counts,
        'medidas_por_par': methods, 'spearman_numericas': spearman, 'pearson_numericas': pearson,
    }.items():
        frame.to_csv(output / f'{name}_{tag}.csv', sep=';', encoding='utf-8-sig', index_label='variable')
    profile.to_csv(output / 'diccionario_predictoras.csv', sep=';', encoding='utf-8-sig', index=False)
    pd.DataFrame(pairs).to_csv(output / 'asociaciones_por_par.csv', sep=';', encoding='utf-8-sig', index=False)
    labels = [f'{i + 1:02d}  {ETIQUETAS[c]}' for i, c in enumerate(predictors)]
    n_text = f'{len(data):,}'.replace(',', '.')
    subtitle = f'Entrenamiento {first}–{last} · {n_text} registros · {len(categorical)} variables categóricas y {len(numerical)} numéricas'
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        dibujar_matriz(matrix, labels, output / f'matriz_predictoras_mixta_{tag}',
            'Asociación entre las 31 variables predictoras', subtitle,
            ['Numérica–numérica: |Spearman|. Categórica–categórica: V de Cramér. Categórica–numérica: η.',
             'ND: sin respuestas comparables o sin variación en el par. Se excluyen los marcadores de ausencia censal.',
             f'Cada par usa sus registros disponibles. Las variables nacionales tienen solo {n_years} valores anuales repetidos.',
             'Los coeficientes describen magnitudes de asociación y emplean medidas diferentes según el tipo de variable.'],
            split=len(categorical))
        dibujar_matriz(spearman, [ETIQUETAS[c] for c in numerical], output / f'matriz_predictoras_spearman_{tag}',
            'Correlación entre las variables numéricas',
            f'Spearman con signo · Entrenamiento {first}–{last} · {n_text} registros · {len(numerical)} predictoras',
            ['ρ varía entre −1 y 1. El color y el signo indican la dirección de la asociación monótona.',
             f'Las variables nacionales tienen solo {n_years} valores anuales repetidos por registro.',
             'Análisis descriptivo del entrenamiento. Las correlaciones no acreditan relaciones causales.'],
            signed=True, split=4)
    unavailable = profile.loc[profile['estado'].ne('Disponible'), ['variable', 'estado']].to_dict('records')
    metadata = {'fecha_solicitud': '2026-11-13', 'entrenamiento': [first, last], 'filas': len(data),
        'anios_distintos': n_years, 'niveles_educativos': levels,
        'predictoras': predictors, 'numericas': numerical, 'categoricas': categorical,
        'sha256_train': expected_sha, 'sha256_configuracion': sha256_archivo(config_file),
        'fuente_con_imputacion_de_train': True, 'test_utilizado': False,
        'marcadores_excluidos_en_asociaciones': sorted(MARCADORES),
        'tratamiento_faltantes': 'Pares disponibles tras excluir marcadores de ausencia en cada categoría.',
        'sin_asociacion_estimable': unavailable,
        'medidas': {'numericas': 'Spearman con signo', 'mixta_num_num': '|Spearman|',
                    'mixta_cat_cat': 'V de Cramér (chi-cuadrado sin corrección de continuidad)',
                    'mixta_cat_num': 'Eta: raíz de varianza entre grupos / varianza total'},
        'referencias': [
            'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html',
            'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.contingency.association.html',
            'https://shakedzy.xyz/dython/modules/nominal/#correlation_ratio'],
    }
    notes = f'''# Matrices de variables predictoras

Datos: entrenamiento {first}–{last}, {n_text} registros. Niveles: {', '.join(levels)}. Se usan
exclusivamente las 31 entradas del modelo. Las estadísticas descriptivas parten
del CSV imputado con los años de train y no utilizan el test.

- `matriz_predictoras_mixta_{tag}.png` y `.pdf`: las 31 variables, con medidas
  adaptadas a su tipo. Los valores numéricos usan el valor absoluto de Spearman,
  las categorías usan V de Cramér y los pares mixtos usan la razón eta.
- `matriz_predictoras_spearman_{tag}.png` y `.pdf`: las 12 numéricas con signo.
- Los CSV conservan las cifras sin redondear. `n_pares_matriz_mixta_{tag}.csv`
  indica el tamaño de muestra de cada par y `diccionario_predictoras.csv`
  relaciona las etiquetas con los nombres originales y su disponibilidad.
- También se guarda Pearson para las 12 variables numéricas en CSV.

`NO_RECOGIDO`, `SIN_REGISTRO_CENSAL` y `SIN_RESPUESTA` se excluyen únicamente
para calcular asociaciones entre respuestas comparables. Cada par usa sus
propios registros disponibles. Los archivos de entrenamiento y los modelos
permanecen intactos. Las respuestas que ya habían sido imputadas permanecen en
este análisis; por ello estas matrices describen la base preparada.

Las variables sin asociación estimable se identifican en `diccionario_predictoras.csv`
y aparecen como **ND**. En el corte 2015–2018, el nivel educativo es constante
(Secundaria) y el saneamiento físico legal carece de respuestas comparables.
ND también se utiliza cuando uno de los campos es constante en los registros
compartidos del par. ND se conserva como faltante en los CSV, nunca como cero.

Las series nacionales aportan solo {n_years} valores anuales, repetidos en los
registros. Sus correlaciones reflejan principalmente los movimientos entre
esos años. No se calculan p-valores ni se afirma causalidad. La matriz
mixta combina coeficientes diferentes y se interpreta como un mapa descriptivo
de asociaciones, no como una matriz de covarianzas.

Métodos: [Spearman (SciPy)]({metadata['referencias'][0]}),
[V de Cramér (SciPy)]({metadata['referencias'][1]}) y
[razón eta (documentación de Dython)]({metadata['referencias'][2]}).
'''
    (output / 'LEEME.md').write_text(notes, encoding='utf-8')
    assert sha256_archivo(source) == expected_sha
    metadata['archivos'] = {p.name: {'sha256': sha256_archivo(p), 'bytes': p.stat().st_size}
                            for p in sorted(output.iterdir()) if p.is_file() and p.name != 'metodologia_matrices.json'}
    (output / 'metodologia_matrices.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'carpeta': str(output), 'filas': len(data), 'predictoras': len(predictors),
            'sin_asociacion_estimable': unavailable,
            'mixta': str(output / f'matriz_predictoras_mixta_{tag}.png'),
            'spearman': str(output / f'matriz_predictoras_spearman_{tag}.png')}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('carpeta_resultados', type=Path)
    args = parser.parse_args()
    print(json.dumps(generar_matrices_predictoras(args.carpeta_resultados), ensure_ascii=False, indent=2))
