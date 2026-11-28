"""Completa los gráficos de exploración desde los CSV de la preparación vigente."""
from pathlib import Path
import json
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from infraestructura_historica import sha256_archivo


def completar_exploracion(carpeta):
    root = Path(carpeta).resolve()
    dest = root / 'exploracion_correlacion'
    metadata = json.loads((dest / 'metodologia.json').read_text(encoding='utf-8'))
    source = root / 'df_combined_2015_2023.csv'
    assert isinstance(metadata.get('infraestructura'), dict), 'Ejecutar primero el preprocesamiento histórico.'
    assert metadata['exportaciones'][source.name] == sha256_archivo(source)
    numeric = ['total_alumnos', 'nlat_ie', 'nlong_ie']
    data = pd.read_csv(source, sep=';', encoding='utf-8-sig', usecols=numeric + ['tasa_desercion', 'retiro', 'repetidor', 'd_niv_mod', 'desertores'])
    target = data['tasa_desercion']

    def correlations(frame, columns, output):
        rows = []
        for variable in columns:
            subset = frame[[variable, 'tasa_desercion']].dropna()
            rows.append({'variable': variable, 'n_pares': len(subset), 'pearson': subset[variable].corr(subset['tasa_desercion'], method='pearson'), 'spearman': subset[variable].corr(subset['tasa_desercion'], method='spearman')})
        pd.DataFrame(rows).to_csv(dest / output, sep=';', encoding='utf-8-sig', index=False)

    for method in ['pearson', 'spearman']:
        matrix = data[numeric + ['tasa_desercion']].corr(method=method)
        matrix.to_csv(dest / f'matriz_numericas_{method}.csv', sep=';', encoding='utf-8-sig')
        if method == 'spearman':
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(matrix.rename(index={'total_alumnos': 'Matrícula', 'nlat_ie': 'Latitud', 'nlong_ie': 'Longitud', 'tasa_desercion': 'Tasa de deserción'}, columns={'total_alumnos': 'Matrícula', 'nlat_ie': 'Latitud', 'nlong_ie': 'Longitud', 'tasa_desercion': 'Tasa de deserción'}), annot=True, fmt='.3f', cmap='RdBu_r', vmin=-1, vmax=1, ax=ax)
            ax.set_title('Asociaciones numéricas antes de imputar · Spearman')
            fig.tight_layout()
            fig.savefig(dest / '01_matriz_numericas.png', dpi=160)
            plt.close(fig)
    correlations(data, numeric, 'correlacion_numericas_target.csv')
    correlations(data, ['repetidor', 'retiro'], 'correlacion_auxiliares_revision_temporal.csv')
    groups = data.groupby('d_niv_mod').agg(registros=('tasa_desercion', 'size'), desertores=('desertores', 'sum'), matriculados=('total_alumnos', 'sum'), tasa_media_pct=('tasa_desercion', lambda s: 100 * s.mean()))
    groups['tasa_ponderada_matricula_pct'] = 100 * groups['desertores'] / groups['matriculados']
    groups.to_csv(dest / 'resumen_niveles.csv', sep=';', encoding='utf-8-sig')

    associations = pd.read_csv(dest / 'asociacion_categoricas.csv', sep=';', encoding='utf-8-sig').sort_values('eta_cuadrado')
    labels = {'d_niv_mod': 'Nivel/modalidad', 'd_tipssexo': 'Composición por sexo', 'd_gestion': 'Gestión', 'd_ges_dep': 'Dependencia', 'dareacenso': 'Área geográfica', 'd_dpto': 'Departamento', 'd_cod_tur': 'Turno', 'd_estado': 'Estado del servicio', 'dsc_grado': 'Grado', 'san_fis_fiscal': 'Saneamiento físico legal', 'acceso_internet': 'Acceso a internet', 'tiene_3_servbasicos': 'Tres servicios de red pública', 'sshh_estado': 'Estado de inodoros/letrinas', 'carpeta': 'Déficit de mobiliario', 'pizarra': 'Déficit de pizarras', 'tipodeabastecimientodeagua': 'Procedencia del agua', 'tipodeabastecimientodeenergíaelé': 'Procedencia de electricidad', 'tipodeconexiónadesagüe': 'Tipo de desagüe', 'conectividad': 'Tipo de conexión a internet'}
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.barh(associations['variable'].map(labels).fillna(associations['variable']), associations['eta_cuadrado'], color='#287d8e')
    ax.set(xlabel='Eta cuadrado (asociación univariada)', title='Variables categóricas y tasa de deserción · 2015–2023')
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(dest / '02_asociacion_categoricas.png', dpi=160)
    plt.close(fig)

    annual = pd.read_csv(dest / 'serie_anual_misma_cobertura.csv', sep=';', encoding='utf-8-sig')
    national = [c for c in annual if c not in ['año', 'desertores', 'matriculados', 'tasa_desercion']]
    annual[national + ['tasa_desercion']].corr(method='pearson').to_csv(dest / 'matriz_nacionales_pearson.csv', sep=';', encoding='utf-8-sig')
    correlations(annual, national, 'correlacion_nacionales_target.csv')
    correlations(annual, ['año'], 'diagnostico_tendencia_anual.csv')
    main = ['pbi_real_crecimiento_pct', 'pobreza_monetaria_pct', 'ingreso_real_pc_mensual_soles_2023', 'inflacion_nacional_dic_dic_pct', 'gasto_publico_secundaria_soles_2023', 'hogares_con_internet_pct']
    macro_labels = ['Crecimiento del PBI', 'Pobreza monetaria', 'Ingreso real', 'Inflación', 'Gasto educativo real', 'Hogares con internet']
    values = [annual[c].corr(annual['tasa_desercion'], method='spearman') for c in main]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(macro_labels, values, color=['#287d8e' if v >= 0 else '#c77c49' for v in values])
    ax.axvline(0, color='#333333', linewidth=.8)
    ax.set(xlim=(-1, 1), xlabel='Correlación de Spearman', title='Contexto nacional y tasa anual · nueve años')
    ax.invert_yaxis()
    for bar, value in zip(bars, values):
        ax.text(value + (.025 if value >= 0 else -.025), bar.get_y() + bar.get_height() / 2, f'{value:.3f}', va='center', ha='left' if value >= 0 else 'right')
    fig.tight_layout()
    fig.savefig(dest / '04_nacionales_vs_target.png', dpi=160)
    plt.close(fig)

    # El pickle previo pertenece a otra base. Se conserva fuera de los archivos activos.
    previous_pickle = dest / 'df_preparado_2015_2023.pkl.gz'
    if previous_pickle.is_file():
        archive = dest / 'anteriores_preprocesamiento'
        archive.mkdir(exist_ok=True)
        archived = archive / previous_pickle.name
        if archived.exists():
            raise FileExistsError(f'Ya existe {archived}; revisar antes de mover una versión anterior.')
        shutil.move(str(previous_pickle), str(archived))
    outputs = {p.name: sha256_archivo(p) for p in sorted(dest.iterdir()) if p.is_file() and p.suffix in ['.csv', '.png', '.json'] and p.name != 'manifest_exploracion.json'}
    manifest = {'preparado_sha256': metadata['exportaciones']['df_preparado_2015_2023.csv'], 'sin_imputar_sha256': metadata['exportaciones'][source.name], 'archivos': outputs, 'nota': 'Las cinco figuras y las tablas auxiliares corresponden al mismo preprocesamiento histórico.'}
    (dest / 'manifest_exploracion.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest
