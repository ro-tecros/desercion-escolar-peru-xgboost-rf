"""Selección temporal de entradas: ajuste 2015–2017, validación 2018, test 2019.

Conserva los resultados anteriores y escribe el experimento en una subcarpeta.
La selección se congela antes de calcular las nuevas métricas de 2019.
"""

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostRegressor, Pool, EFeaturesSelectionAlgorithm
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score

from matriz_predictoras import ETIQUETAS


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def guardar_json(path, value):
    temporary = Path(path).with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def aplicar_reglas(data, rules):
    result = data.copy()
    for column, rule in rules['parametros'].items():
        if column in result:
            present = result[column].notna()
            result[column] = result[column].fillna(rule['valor'])
            assert result.loc[present, column].eq(data.loc[present, column]).all()
    assert not result.isna().any().any()
    return result


def matriz(data, features, categorical):
    result = data[features].copy()
    for column in features:
        result[column] = (data[column].astype(str).to_numpy(dtype=object)
                          if column in categorical else
                          pd.to_numeric(data[column], errors='raise').astype('float64'))
    return result


def medidas(y, prediction, enrollment):
    y, prediction, enrollment = map(lambda a: np.asarray(a, dtype=float), (y, prediction, enrollment))
    assert len(y) == len(prediction) == len(enrollment)
    assert np.isfinite(prediction).all() and ((prediction >= 0) & (prediction <= 1)).all()
    error = prediction - y
    return {'n': len(y), 'R2': float(r2_score(y, prediction)),
            'MAE_pp': float(100 * np.mean(np.abs(error))),
            'RMSE_pp': float(100 * np.sqrt(np.mean(error**2))),
            'sesgo_pp': float(100 * error.mean()),
            'RMSE_ponderado_pp': float(100 * np.sqrt(np.average(error**2, weights=enrollment))),
            'tasa_predicha_ponderada_pct': float(100 * np.average(prediction, weights=enrollment)),
            'tasa_observada_ponderada_pct': float(100 * np.average(y, weights=enrollment))}


def cargar_periodo(source, dtypes, start, end):
    parts = []
    for chunk in pd.read_csv(source, sep=';', encoding='utf-8-sig', dtype=dtypes,
                             float_precision='round_trip', chunksize=100000):
        part = chunk.loc[chunk['año'].between(start, end)]
        if len(part):
            parts.append(part.copy())
    data = pd.concat(parts)
    assert data.index.is_unique and data['año'].between(start, end).all()
    assert np.allclose(data['tasa_desercion'], data['desertores']/data['total_alumnos'], rtol=0, atol=1e-12)
    return data


def dibujar_resultados(output, validation, importance, selection, test):
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42}):
        available = importance.loc[importance['estado'].eq('Estimable en 2018')].sort_values('incremento_RMSE_pp')
        fig, ax = plt.subplots(figsize=(12, 10))
        fig.subplots_adjust(left=.38, right=.96, top=.88, bottom=.16)
        colors = ['#237e8a' if x > 0 else '#b4714c' for x in available['incremento_RMSE_pp']]
        ax.barh(available['etiqueta'], available['incremento_RMSE_pp'], color=colors)
        ax.errorbar(available['incremento_RMSE_pp'], np.arange(len(available)),
                    xerr=available['desviacion_permutaciones_pp'], fmt='none', ecolor='#35434c', capsize=3)
        ax.axvline(0, color='#647480', lw=.8)
        ax.grid(axis='x', alpha=.18)
        ax.set_xlabel('Incremento del RMSE al permutar (puntos porcentuales)')
        fig.suptitle('Importancia por permutación en la validación de 2018', fontsize=17, y=.96)
        fig.text(.04, .91, 'Modelo con 31 entradas ajustado en 2015–2017 · 5 permutaciones por variable', fontsize=11)
        fig.text(.04, .045, 'Barras de error: ±1 desviación entre permutaciones; no son intervalos de confianza.\n'
                 'Se omiten las entradas constantes en 2018: su importancia no es estimable por permutación.\n'
                 'La importancia corresponde a este modelo y período; no identifica causas de deserción.', fontsize=10, linespacing=1.6)
        for extension in ['png', 'pdf']:
            fig.savefig(output / f'importancia_permutacion_2018.{extension}', dpi=180)
        plt.close(fig)

        table = validation.sort_values('n_predictoras')
        fig, axes = plt.subplots(1, 2, figsize=(13, 6))
        fig.subplots_adjust(left=.08, right=.97, top=.76, bottom=.24, wspace=.3)
        axes[0].plot(table['n_predictoras'], table['RMSE_pp'], '-o', color='#237e8a')
        selected_row = table.loc[table['modelo'].eq(selection['modelo'])].iloc[0]
        axes[0].scatter([selected_row['n_predictoras']], [selected_row['RMSE_pp']], s=110, color='#bd783a', zorder=3)
        for _, row in table.iterrows():
            axes[0].annotate(f"{row['RMSE_pp']:.3f}", (row['n_predictoras'], row['RMSE_pp']),
                             xytext=(0, 8), textcoords='offset points', ha='center', fontsize=9)
        axes[0].set(xlabel='Número de predictoras', ylabel='RMSE (puntos porcentuales)',
                    title='Selección: validación 2018')
        axes[0].set_xticks(table['n_predictoras'])
        axes[0].margins(y=.25)
        axes[0].grid(alpha=.18)
        for index, (_, row) in enumerate(test.iterrows()):
            axes[1].bar(index, row['RMSE_pp'], width=.55, color=['#8195a0', '#237e8a'][index])
            axes[1].text(index, row['RMSE_pp']+.07, f"{row['RMSE_pp']:.3f}", ha='center')
        axes[1].set_xticks(range(len(test)), [f"{row['n_predictoras']} predictoras" for _, row in test.iterrows()])
        axes[1].set(ylabel='RMSE (puntos porcentuales)', title='Comprobación posterior: test 2019',
                    ylim=(0, max(test['RMSE_pp'])*1.2))
        axes[1].grid(axis='y', alpha=.18)
        fig.suptitle('Selección de variables con separación temporal', fontsize=19, y=.96)
        fig.text(.08, .85, 'Ajuste interno: 2015–2017 · Reajuste final: 2015–2018', fontsize=11)
        fig.text(.08, .06, 'La elección se congeló con el menor RMSE de 2018 antes de calcular las nuevas métricas de 2019.\n'
                 '2019 ya se examinó en experimentos anteriores: esta comprobación sigue siendo exploratoria.\n'
                 'Los cambios pequeños de error no demuestran una mejora estable en otros años.', fontsize=10, linespacing=1.6)
        for extension in ['png', 'pdf']:
            fig.savefig(output / f'comparacion_seleccion_temporal.{extension}', dpi=180)
        plt.close(fig)


def ejecutar_seleccion(carpeta_resultados):
    start_time = time.monotonic()
    folder = Path(carpeta_resultados).resolve()
    root = folder.parent.parent
    output = folder / 'seleccion_variables'
    output.mkdir(exist_ok=True)
    cfg_path = folder / 'configuracion_modelamiento.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    assert cfg['entrenamiento_interno'] == [2015, 2017] and cfg['validacion'] == 2018
    assert cfg['entrenamiento'] == [2015, 2018] and cfg['test'] == 2019
    source = Path(cfg['dataset'])
    assert sha256(source) == cfg['sha256_entrada']
    preserved = {str(path.relative_to(root)): sha256(path) for path in [
        source, root/'exploracion_correlacion/df_preparado_2015_2023.csv',
        cfg_path, folder/'modelo_regresion.joblib', folder/'modelos_validacion.joblib',
        folder/'train_2015_2018.csv', folder/'test_2019.csv', folder/'evaluacion_2019.csv']}
    dtypes = json.loads((root/'exploracion_correlacion/metodologia.json').read_text(encoding='utf-8'))['tipos_csv']
    features, categorical, target = cfg['predictores'], cfg['categoricas'], cfg['target']
    assert len(features) == 31 and not set(features) & set(cfg['excluidas_de_X'])
    rules, final_rules = cfg['imputacion_validacion'], cfg['imputacion_final']
    assert rules['ajuste_hasta'] == 2017 and final_rules['ajuste_hasta'] == 2018
    raw_development = cargar_periodo(source, dtypes, 2015, 2018)
    train = aplicar_reglas(raw_development.loc[raw_development['año'].le(2017)], rules)
    valid = aplicar_reglas(raw_development.loc[raw_development['año'].eq(2018)], rules)
    assert len(train) == 204791 and len(valid) == 70719
    x_train, x_valid = matriz(train, features, categorical), matriz(valid, features, categorical)
    y_train, y_valid = train[target].to_numpy(), valid[target].to_numpy()
    print('Ajuste interno:', len(train), '| Validación 2018:', len(valid), flush=True)

    bundles = joblib.load(folder/'modelos_validacion.joblib')
    baseline = bundles[cfg['regresor_seleccionado']]
    del bundles
    assert baseline['ajuste_hasta'] == 2017 and baseline['imputacion'] == rules
    assert baseline['predictores'] == features
    pred_baseline = np.clip(baseline['modelo'].predict(x_valid, thread_count=cfg['hilos']), 0, 1)
    baseline_metrics = medidas(y_valid, pred_baseline, valid['total_alumnos'])
    original_val = pd.read_csv(folder/'comparacion_validacion_2018.csv', sep=';', encoding='utf-8-sig')
    expected = original_val.loc[original_val['modelo'].eq(cfg['regresor_seleccionado']), 'RMSE_pp'].iloc[0]
    assert np.isclose(baseline_metrics['RMSE_pp'], expected, rtol=0, atol=1e-10)
    print('RMSE original de validación reproducido:', baseline_metrics['RMSE_pp'], flush=True)

    def negative_rmse(estimator, x, y):
        pred = np.clip(estimator.predict(x, thread_count=cfg['hilos']), 0, 1)
        return -float(np.sqrt(np.mean((np.asarray(y)-pred)**2)))

    print('Calculando importancia por permutación: 31 entradas, 5 repeticiones...', flush=True)
    perm = permutation_importance(baseline['modelo'], x_valid, y_valid, scoring=negative_rmse,
                                  n_repeats=5, random_state=cfg['semilla'], n_jobs=1)
    importance = pd.DataFrame({'variable': features, 'etiqueta': [ETIQUETAS[x] for x in features],
        'incremento_RMSE_pp': 100*perm.importances_mean,
        'desviacion_permutaciones_pp': 100*perm.importances_std,
        'valores_distintos_validacion': [int(x_valid[x].nunique()) for x in features]})
    importance['estado'] = np.where(importance['valores_distintos_validacion'].le(1),
        'Constante en 2018: no estimable por permutación', 'Estimable en 2018')
    importance.to_csv(output/'importancia_permutacion_2018.csv', sep=';', encoding='utf-8-sig', index=False)
    pd.DataFrame(100*perm.importances, index=features,
        columns=[f'repeticion_{i+1}' for i in range(5)]).to_csv(
            output/'permutaciones_detalle.csv', sep=';', encoding='utf-8-sig', index_label='variable')
    print('Importancia por permutación guardada.', flush=True)

    excluded = {'d_niv_mod': 'Constante: solo Secundaria en el ajuste interno.',
                'san_fis_fiscal': 'Cero respuestas sustantivas observadas hasta 2018; solo marcadores de ausencia.'}
    assert train['d_niv_mod'].nunique() == valid['d_niv_mod'].nunique() == 1
    assert rules['parametros']['san_fis_fiscal']['observados_ajuste'] == 0
    assert final_rules['parametros']['san_fis_fiscal']['observados_ajuste'] == 0
    available = [feature for feature in features if feature not in excluded]
    params = {'iterations': 400, 'depth': 6, 'learning_rate': .06, 'l2_leaf_reg': 10,
              'loss_function': 'RMSE', 'eval_metric': 'RMSE', 'random_seed': cfg['semilla'],
              'thread_count': cfg['hilos'], 'allow_writing_files': False}
    selections = {'original_31': features.copy()}
    val_rows = [{'modelo': 'original_31', 'n_predictoras': 31, **baseline_metrics}]
    val_predictions = pd.DataFrame({'fila_csv': valid.index, target: y_valid,
                                   'total_alumnos': valid['total_alumnos'].to_numpy(),
                                   'original_31': pred_baseline})
    models = {}
    for count in [20, 15, 10, 5]:
        name = f'rfe_{count}'
        cats = [c for c in categorical if c in available]
        print(f'Selección nativa CatBoost: {len(available)} → {count} variables', flush=True)
        selector = CatBoostRegressor(**params)
        summary = selector.select_features(
            Pool(x_train[available], y_train, cat_features=cats),
            eval_set=Pool(x_valid[available], y_valid, cat_features=cats),
            features_for_select=available, num_features_to_select=count,
            algorithm=EFeaturesSelectionAlgorithm.RecursiveByLossFunctionChange,
            steps=1, train_final_model=False, verbose=100)
        selected_names = summary['selected_features_names']
        selected = [feature for feature in features if feature in selected_names]
        assert len(selected) == count and set(selected).issubset(available)
        guardar_json(output/f'seleccion_nativa_{count}.json', summary)
        selections[name] = selected
        available = selected
        cats = [c for c in categorical if c in selected]
        model = CatBoostRegressor(**params)
        print(f'Ajustando candidato {name} en 2015–2017, 400 árboles fijos...', flush=True)
        model.fit(x_train[selected], y_train, cat_features=cats, use_best_model=False, verbose=100)
        prediction = np.clip(model.predict(x_valid[selected], thread_count=cfg['hilos']), 0, 1)
        row = {'modelo': name, 'n_predictoras': count, **medidas(y_valid, prediction, valid['total_alumnos'])}
        val_rows.append(row)
        val_predictions[name] = prediction
        models[name] = {'modelo': model, 'predictores': selected, 'categoricas': cats,
                        'imputacion': rules, 'ajuste_desde': 2015, 'ajuste_hasta': 2017, 'target': target}
        pd.DataFrame(val_rows).to_csv(output/'comparacion_validacion_2018.csv', sep=';', encoding='utf-8-sig', index=False)
        print(f"{name}: validación RMSE={row['RMSE_pp']:.6f} pp, R²={row['R2']:.6f}", flush=True)

    validation = pd.DataFrame(val_rows).sort_values('RMSE_pp', kind='stable').reset_index(drop=True)
    chosen = validation.iloc[0]['modelo']
    selection = {'modelo': chosen, 'predictores': selections[chosen], 'n_predictoras': len(selections[chosen]),
        'criterio': 'Menor RMSE de validación 2018; incluye el modelo original con 31 entradas.',
        'entrenamiento_interno': [2015, 2017], 'validacion': 2018,
        'test_para_seleccionar': False, 'test_2019_ya_examinado_en_experimentos_previos': True,
        'fecha_congelacion': datetime.now(ZoneInfo('America/Bogota')).isoformat(),
        'metodo': 'Eliminación recursiva por lotes con CatBoost RecursiveByLossFunctionChange: 29→20→15→10→5.',
        'exclusiones_previas': excluded, 'subconjuntos': selections, 'hiperparametros_fijos': params,
        'importancia_permutacion': {'ajuste_modelo': [2015, 2017], 'evaluacion': 2018,
                                   'repeticiones': 5, 'metrica': 'RMSE de predicciones recortadas a [0,1]'},
        'sha256_entrada': cfg['sha256_entrada']}
    guardar_json(output/'seleccion_congelada_2018.json', selection)
    selection_hash = sha256(output/'seleccion_congelada_2018.json')
    validation.to_csv(output/'comparacion_validacion_2018.csv', sep=';', encoding='utf-8-sig', index=False)
    val_predictions.to_csv(output/'predicciones_validacion_2018.csv.gz', sep=';', encoding='utf-8-sig', index=False)
    joblib.dump(models, output/'modelos_validacion_reducidos.joblib', compress=3)
    print(f'Selección congelada antes de evaluar 2019: {chosen}.', flush=True)

    # A partir de este punto se incorpora el test para la comprobación posterior.
    test_loaded = datetime.now(ZoneInfo('America/Bogota')).isoformat()
    raw_test = cargar_periodo(source, dtypes, 2019, 2019)
    test = aplicar_reglas(raw_test, final_rules)
    development = aplicar_reglas(raw_development, final_rules)
    assert len(development) == 275510 and len(test) == 71792
    final_original = joblib.load(folder/'modelo_regresion.joblib')
    assert final_original['imputacion'] == final_rules and final_original['ajuste_hasta'] == 2018
    x_test = matriz(test, features, categorical)
    original_pred = np.clip(final_original['modelo'].predict(x_test, thread_count=cfg['hilos']), 0, 1)
    test_rows = [{'modelo': 'original_31', 'n_predictoras': 31,
                 **medidas(test[target], original_pred, test['total_alumnos'])}]
    test_predictions = test[['año', 'd_niv_mod', 'dsc_grado', 'dareacenso', 'd_dpto', 'total_alumnos', target]].copy()
    test_predictions.insert(0, 'fila_csv', test.index.to_numpy())
    test_predictions['original_31'] = original_pred
    if chosen == 'original_31':
        final_bundle = final_original
        selected_prediction = original_pred
    else:
        selected = selections[chosen]
        cats = [c for c in categorical if c in selected]
        print('Reajustando el subconjunto elegido con todos los datos 2015–2018...', flush=True)
        final_model = CatBoostRegressor(**params)
        final_model.fit(matriz(development, selected, cats), development[target],
                        cat_features=cats, use_best_model=False, verbose=100)
        selected_prediction = np.clip(final_model.predict(x_test[selected], thread_count=cfg['hilos']), 0, 1)
        final_bundle = {'modelo': final_model, 'nombre': chosen, 'tipo': 'catboost',
            'predictores': selected, 'categoricas': cats, 'numericas': [c for c in selected if c not in cats],
            'target': target, 'recorte': [0., 1.], 'imputacion': final_rules,
            'ajuste_desde': 2015, 'ajuste_hasta': 2018,
            'sha256_fuente': cfg['sha256_entrada'], 'seleccion_congelada_sha256': selection_hash}
        test_rows.append({'modelo': chosen, 'n_predictoras': len(selected),
                          **medidas(test[target], selected_prediction, test['total_alumnos'])})
        test_predictions[chosen] = selected_prediction
    joblib.dump(final_bundle, output/'modelo_seleccionado.joblib', compress=3)
    test_scores = pd.DataFrame(test_rows)
    test_scores.to_csv(output/'evaluacion_2019.csv', sep=';', encoding='utf-8-sig', index=False)
    test_predictions.to_csv(output/'predicciones_2019.csv.gz', sep=';', encoding='utf-8-sig', index=False)
    assert sha256(output/'seleccion_congelada_2018.json') == selection_hash
    dibujar_resultados(output, validation, importance, selection, test_scores)

    for name, expected_hash in preserved.items():
        assert sha256(root/name) == expected_hash, f'Se modificó un resultado previo: {name}'
    result = {'carpeta': str(output), 'modelo': chosen, 'n_predictoras': len(selections[chosen]),
        'predictoras': selections[chosen], 'filas_train_interno': len(train), 'filas_validacion': len(valid),
        'filas_train_final': len(development), 'filas_test': len(test),
        'seleccion_congelada_sha256': selection_hash, 'test_cargado_despues_de_congelar': test_loaded,
        'validacion': validation.to_dict('records'), 'test': test_scores.to_dict('records'),
        'preservados_sha256': preserved, 'segundos': round(time.monotonic()-start_time, 2),
        'limitaciones': cfg['limitaciones'] + [
            'La importancia es propia del modelo, cuya capacidad predictiva es baja.',
            'Año y series nacionales constantes en 2018: importancia por permutación no estimable.',
            'Entradas correlacionadas pueden repartirse la importancia.',
            'No se han calculado intervalos predictivos ni demostrado estabilidad entre años.']}
    guardar_json(output/'resultado_seleccion.json', result)
    print('Experimento de selección terminado.', flush=True)
    print(test_scores.to_string(index=False), flush=True)
    return result
