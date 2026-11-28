"""Asociaciones de las entradas del modelo con tasa_desercion en train."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from matriz_predictoras import (
    ETIQUETAS, MARCADORES, dibujar_matriz, generar_matrices_predictoras,
    razon_eta, sha256_archivo,
)


def _columna_target(ax, frame, signed):
    values = frame['coeficiente'].to_numpy(dtype=float)
    cmap = plt.get_cmap('RdBu_r' if signed else 'YlGnBu').copy()
    cmap.set_bad('white')
    image = ax.pcolormesh(np.ma.masked_invalid(values[:, None]), cmap=cmap,
                          vmin=-1 if signed else 0, vmax=1,
                          edgecolors='white', linewidth=.8)
    for i, value in enumerate(values):
        if not np.isfinite(value):
            ax.add_patch(Rectangle((0, i), 1, 1, facecolor='#e8ebed', edgecolor='white'))
            text_value, color = 'ND', '#6b7280'
        else:
            text_value = '0.000' if abs(value) < .0005 else f'{value:.3f}'
            color = 'white' if (abs(value) > .57 if signed else value > .64) else '#142b35'
        ax.text(.5, i+.5, text_value, ha='center', va='center', fontsize=11, color=color)
    ax.set(xlim=(0, 1), ylim=(len(frame), 0))
    ax.set_xticks([.5], ['tasa_desercion'])
    ax.set_yticks(np.arange(len(frame))+.5, frame['etiqueta'].tolist())
    ax.tick_params(length=0, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title('Numéricas · Spearman ρ' if signed else 'Categóricas · Eta η', fontsize=13, pad=13)
    return image


def generar_asociaciones_target(carpeta_resultados):
    folder = Path(carpeta_resultados).resolve()
    cfg = json.loads((folder / 'configuracion_modelamiento.json').read_text(encoding='utf-8'))
    first, last = cfg['entrenamiento']
    tag = f'{first}_{last}'
    target = cfg['target']
    predictors, categorical, numerical = cfg['predictores'], cfg['categoricas'], cfg['numericas']
    assert target == 'tasa_desercion' and target not in predictors
    assert not set(predictors) & {'desertores', 'retiro', 'repetidor', 'hubo_desercion'}
    source = folder / f'train_{tag}.csv'
    expected = cfg['exportaciones_corte'][source.name]
    assert sha256_archivo(source) == expected
    data = pd.read_csv(source, sep=';', encoding='utf-8-sig', usecols=predictors+[target],
                       dtype={c: 'string' for c in categorical}, float_precision='round_trip')
    assert len(data) == cfg['filas_train_final']
    assert data['año'].between(first, last).all()
    assert data[target].between(0, 1).all() and data[target].nunique() > 1
    output = folder / 'matrices_predictoras' / 'relacion_target'
    output.mkdir(parents=True, exist_ok=True)
    spear = data[numerical+[target]].corr(method='spearman')
    rows = []
    y = data[target].to_numpy(dtype=float)
    for variable in predictors:
        if variable in numerical:
            coefficient = float(spear.loc[variable, target])
            n = int(data[[variable, target]].dropna().shape[0])
            measure, kind = 'Spearman ρ', 'Numérica'
            n_unique = int(data[variable].nunique())
        else:
            clean = data[variable].mask(data[variable].isin(MARCADORES))
            coefficient, n = razon_eta(pd.factorize(clean, sort=False)[0], y)
            n_unique = int(clean.nunique(dropna=True))
            measure, kind = 'Eta η: target condicionado por categoría', 'Categórica'
        state = 'Disponible' if np.isfinite(coefficient) else ('Sin respuestas comparables' if n == 0 else 'Sin variación')
        rows.append({'variable': variable, 'etiqueta': ETIQUETAS[variable], 'target': target,
                     'tipo': kind, 'medida': measure, 'coeficiente': coefficient,
                     'magnitud': abs(coefficient), 'n_pares': n, 'categorias_o_valores': n_unique,
                     'estado': state})
    table = pd.DataFrame(rows)
    table.to_csv(output / f'asociacion_predictoras_target_{tag}.csv', sep=';', encoding='utf-8-sig', index=False)
    table.set_index('variable')[['coeficiente']].rename(columns={'coeficiente': target}).to_csv(
        output / f'matriz_predictoras_vs_target_{tag}.csv', sep=';', encoding='utf-8-sig', index_label='variable')
    spear.to_csv(output / f'matriz_spearman_con_target_{tag}.csv', sep=';', encoding='utf-8-sig', index_label='variable')
    numeric_table = table.loc[table['tipo'].eq('Numérica')].sort_values('magnitud', ascending=False, kind='stable', na_position='last')
    categorical_table = table.loc[table['tipo'].eq('Categórica')].sort_values('magnitud', ascending=False, kind='stable', na_position='last')
    n_text = f'{len(data):,}'.replace(',', '.')
    years = int(data['año'].nunique())
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        fig = plt.figure(figsize=(16, 13))
        ax_numeric = fig.add_axes([.28, .31, .10, .56])
        ax_categorical = fig.add_axes([.79, .17, .10, .70])
        im_numeric = _columna_target(ax_numeric, numeric_table, True)
        im_categorical = _columna_target(ax_categorical, categorical_table, False)
        cbar_numeric = fig.colorbar(im_numeric, cax=fig.add_axes([.40, .34, .015, .47]))
        cbar_numeric.set_label('Spearman ρ', fontsize=10)
        cbar_categorical = fig.colorbar(im_categorical, cax=fig.add_axes([.91, .23, .015, .55]))
        cbar_categorical.set_label('Eta η', fontsize=10)
        for cbar in [cbar_numeric, cbar_categorical]:
            cbar.ax.tick_params(labelsize=9)
        fig.text(.05, .968, 'Relación de las predictoras con la deserción', fontsize=22,
                 weight='bold', color='#17333e')
        fig.text(.05, .937, f'Target: tasa_desercion · Entrenamiento {first}–{last} · {n_text} registros',
                 fontsize=12, color='#485a65')
        notes = [
            'Cada celda compara una predictora con el target. Los paneles se ordenan por magnitud dentro de cada medida.',
            'Spearman conserva el signo (−1 a 1). Eta mide asociación categórica–target (0 a 1).',
            'ND: sin respuestas comparables o sin variación. Se excluyen los marcadores de ausencia censal.',
            f'Las series nacionales tienen {years} valores anuales repetidos. Análisis univariado y descriptivo del entrenamiento.',
        ]
        for i, note in enumerate(notes):
            fig.text(.05, .105-.022*i, note, fontsize=10, color='#485a65')
        main_path = output / f'predictoras_vs_target_{tag}'
        for ext in ['png', 'pdf']:
            fig.savefig(main_path.with_suffix('.'+ext), dpi=220, facecolor='white')
        plt.close(fig)
        numeric_path = output / f'matriz_numericas_con_target_{tag}'
        dibujar_matriz(spear, [ETIQUETAS[c] for c in numerical]+['Tasa de deserción (target)'], numeric_path,
            'Correlación de las numéricas con la deserción',
            f'Spearman con signo · Entrenamiento {first}–{last} · {n_text} registros · Target en la última fila',
            ['La última fila muestra la correlación de cada predictora numérica con tasa_desercion.',
             f'Las series nacionales tienen {years} valores anuales repetidos por registro.',
             'El target se añade únicamente al análisis. El modelo conserva sus 31 variables de entrada.'], signed=True, split=4)

    matrix_folder = folder / 'matrices_predictoras'
    matrix_file = matrix_folder / f'matriz_mixta_{tag}.csv'
    if not matrix_file.exists():
        generar_matrices_predictoras(folder)
    previous_meta = json.loads((matrix_folder / 'metodologia_matrices.json').read_text(encoding='utf-8'))
    assert previous_meta['sha256_train'] == expected
    previous = pd.read_csv(matrix_file, sep=';', encoding='utf-8-sig', index_col=0)
    assert previous.index.tolist() == previous.columns.tolist() == predictors
    complete = previous.reindex(index=predictors+[target], columns=predictors+[target])
    for row in rows:
        complete.loc[row['variable'], target] = complete.loc[target, row['variable']] = row['magnitud']
    complete.loc[target, target] = 1.
    complete.to_csv(output / f'matriz_mixta_con_target_{tag}.csv', sep=';', encoding='utf-8-sig', index_label='variable')
    full_path = output / f'matriz_completa_con_target_{tag}'
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        dibujar_matriz(complete, [ETIQUETAS[c] for c in predictors]+['TARGET: tasa de deserción'], full_path,
            'Matriz de las predictoras y la tasa de deserción',
            f'Entrenamiento {first}–{last} · {n_text} registros · 31 predictoras y target en la última fila',
            ['Última fila: relación de cada predictora con el target. Numéricas: |Spearman|. Categóricas: eta.',
             'Entre predictoras se conserva la matriz mixta anterior. ND: sin variación o sin respuestas comparables.',
             'El detalle de las numéricas conserva el signo en la figura de Spearman.',
             'La incorporación del target es exclusivamente descriptiva y no cambia las entradas del modelo.'], split=len(categorical))
    unavailable = table.loc[table['estado'].ne('Disponible'), ['variable', 'estado']].to_dict('records')
    meta = {'fecha_solicitud': '2026-11-13', 'target': target, 'predictoras': predictors,
        'entrenamiento': [first, last], 'filas': len(data), 'test_utilizado': False,
        'sha256_train': expected, 'sha256_generador': sha256_archivo(Path(__file__)),
        'numericas_medida': 'Spearman con signo', 'categoricas_medida': 'Eta: target condicionado por categoría',
        'marcadores_excluidos': sorted(MARCADORES), 'no_estimables': unavailable,
        'modelo_modificado': False, 'target_incluido_como_predictor': False,
        'nota': 'Asociaciones univariadas del CSV preparado; no equivalen a importancia predictiva ni a causalidad.'}
    text = f'''# Predictoras respecto de tasa_desercion

Se comparan las **31 variables predictoras con el target `tasa_desercion`**,
usando exclusivamente el entrenamiento {first}–{last}, con {n_text} registros.

- `predictoras_vs_target_{tag}.png` y `.pdf`: una celda por predictora respecto
  del target, con paneles separados para numéricas y categóricas.
- `matriz_numericas_con_target_{tag}.png` y `.pdf`: matriz de las 12 numéricas
  y el target. La última fila compara cada variable con la deserción.
- `matriz_completa_con_target_{tag}.png` y `.pdf`: matriz mixta de las 31
  predictoras y el target, incorporado en la última fila y columna.
- Los CSV contienen los coeficientes sin redondear, el número de pares y la medida.

Spearman usa rangos y conserva el signo. Para las categorías se calcula eta:
raíz de la proporción de variación del target entre los grupos definidos por la
predictora. Eta varía de 0 a 1 y no tiene signo. En la matriz mixta se emplea
el valor absoluto de Spearman para representar magnitudes en una escala 0–1.
Las dos medidas se interpretan según su definición y no se mezclan en un único ranking.

Los indicadores de pregunta no recogida, local sin registro y falta de respuesta
se excluyen únicamente de estas asociaciones por pares. Las respuestas ya imputadas
se conservan. ND identifica falta de respuestas comparables o ausencia de variación.
Las series nacionales aportan solo {years} valores anuales repetidos por registro.

Estas asociaciones son descriptivas y univariadas. No equivalen a la importancia
del modelo, no acreditan causalidad y no descartan relaciones no lineales o
interacciones. El target se incorpora únicamente a las figuras y tablas: no se
añade a las entradas del modelo ni se reajustan modelos con este análisis.

La matriz anterior entre predictoras sigue siendo útil para estudiar asociaciones
y redundancia entre entradas. Estas nuevas figuras responden a su relación con el target.

Métodos: [Spearman (SciPy)](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)
y [eta (documentación de Dython)](https://shakedzy.xyz/dython/modules/nominal/#correlation_ratio).
'''
    (output / 'LEEME.md').write_text(text, encoding='utf-8')
    assert sha256_archivo(source) == expected
    meta['archivos'] = {p.name: {'sha256': sha256_archivo(p), 'bytes': p.stat().st_size}
                        for p in sorted(output.iterdir()) if p.is_file() and p.name != 'metodologia_target.json'}
    (output / 'metodologia_target.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'carpeta': str(output), 'figura_target': str(main_path.with_suffix('.png')),
            'matriz_numericas_target': str(numeric_path.with_suffix('.png')),
            'matriz_completa_target': str(full_path.with_suffix('.png')),
            'target': target, 'predictoras': len(predictors), 'filas': len(data),
            'no_estimables': unavailable}
