import os

import numpy as np
import pandas as pd

from pipeline_config import (
    CORRELATION_THRESHOLD,
    DERIVED_FEATURE_WEIGHTS,
    LABEL_COLUMN_NAMES,
    MODEL_NAME,
)
from plot_style import configure_matplotlib

configure_matplotlib()
import matplotlib.pyplot as plt


def is_label_column(column):
    return str(column).strip().lower() in LABEL_COLUMN_NAMES


def make_safe_name(name):
    safe = ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in str(name))
    return safe.strip('_') or 'target'


def fill_derived_features(data):
    ratio_columns = ['Sn_ratio', 'Si_ratio', 'Pb_ratio', 'Ge_ratio']
    if not all(column in data.columns for column in ratio_columns):
        return data

    ratios = data[ratio_columns].apply(pd.to_numeric, errors='coerce').fillna(0)

    for feature, weights in DERIVED_FEATURE_WEIGHTS.items():
        if feature in data.columns:
            values = sum(ratios[column] * weight for column, weight in weights.items())
            data[feature] = pd.to_numeric(data[feature], errors='coerce').fillna(values)

    if 'Mix entropy' in data.columns:
        entropy_terms = []
        for column in ratio_columns:
            fraction = ratios[column] / 3.0
            term = pd.Series(0.0, index=fraction.index)
            positive = fraction > 0
            term.loc[positive] = fraction.loc[positive] * np.log(fraction.loc[positive])
            entropy_terms.append(term)
        data['Mix entropy'] = pd.to_numeric(data['Mix entropy'], errors='coerce').fillna(
            -8.314 * ((2.0 / 3.0) * np.log(2.0 / 3.0) + sum(entropy_terms))
        )

    return data


def load_sheet_data(input_path, sheet_name):
    data = pd.read_excel(input_path, sheet_name=sheet_name)
    data = fill_derived_features(data)
    data.fillna(0, inplace=True)

    if data.shape[1] < 2:
        raise ValueError(f'{sheet_name} needs at least one feature column and one target column.')

    target_column = data.columns[-1]
    raw_feature_columns = [column for column in data.columns[:-1] if not is_label_column(column)]

    features = data[raw_feature_columns].apply(pd.to_numeric, errors='coerce')
    feature_columns = [column for column in features.columns if not features[column].isna().all()]
    x = features[feature_columns].fillna(0)
    y = pd.to_numeric(data[target_column], errors='coerce')

    valid_rows = y.notna()
    x = x.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)
    data = data.loc[valid_rows].reset_index(drop=True)

    if x.empty:
        raise ValueError(f'{sheet_name} has no numeric feature columns before target {target_column}.')

    return {
        'sheet': sheet_name,
        'target': str(target_column),
        'safe_target': make_safe_name(target_column),
        'data': data,
        'x_original': x.copy(),
        'x': x,
        'y': y,
    }


def load_all_task_data(input_path):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f'Input file not found: {input_path}')

    sheet_names = pd.ExcelFile(input_path).sheet_names
    if not sheet_names:
        raise ValueError(f'No sheets found in {input_path}')

    return [load_sheet_data(input_path, sheet_name) for sheet_name in sheet_names]


def select_features_by_correlation(x, threshold=0.9):
    corr_matrix = x.corr(numeric_only=True).abs()
    feature_columns = list(corr_matrix.columns)
    removed_features = set()
    removal_records = []

    for left_index, left_feature in enumerate(feature_columns):
        if left_feature in removed_features:
            continue

        for right_index in range(left_index + 1, len(feature_columns)):
            right_feature = feature_columns[right_index]
            if right_feature in removed_features:
                continue

            corr_value = corr_matrix.loc[left_feature, right_feature]
            if pd.notna(corr_value) and corr_value > threshold:
                removed_features.add(right_feature)
                removal_records.append({
                    'kept_feature': left_feature,
                    'removed_feature': right_feature,
                    'abs_correlation': corr_value,
                })

    selected_features = [feature for feature in feature_columns if feature not in removed_features]
    return x[selected_features].copy(), selected_features, removal_records, corr_matrix


def apply_global_feature_selection(task_data_list, threshold=0.9):
    reference_task = task_data_list[0]
    reference_x = reference_task['x_original']
    _, selected_features, removal_records, reference_corr_matrix = select_features_by_correlation(reference_x, threshold)

    missing_by_sheet = []
    for task_data in task_data_list:
        missing_features = [feature for feature in selected_features if feature not in task_data['x_original'].columns]
        if missing_features:
            missing_by_sheet.append({
                'sheet': task_data['sheet'],
                'target': task_data['target'],
                'missing_features': missing_features,
            })

    if missing_by_sheet:
        raise ValueError(f'Some sheets do not contain the selected global features: {missing_by_sheet}')

    for task_data in task_data_list:
        task_data['x'] = task_data['x_original'][selected_features].copy()
        task_data['selected_features'] = selected_features
        task_data['removed_features'] = removal_records
        task_data['feature_correlation_matrix'] = reference_corr_matrix
        task_data['feature_selection_reference_sheet'] = reference_task['sheet']

    return selected_features, removal_records, reference_corr_matrix, reference_task['sheet']


def prepare_task_data(input_path, output_dir):
    task_data_list = load_all_task_data(input_path)
    plot_feature_correlation_heatmap(task_data_list[0]['x_original'], output_dir)
    selected_features, removed_features, _, reference_sheet = apply_global_feature_selection(
        task_data_list,
        CORRELATION_THRESHOLD,
    )
    print(f'Global feature selection reference sheet: {reference_sheet}')
    print(f'Selected global features ({len(selected_features)}): {selected_features}')
    print(f'Removed high-correlation features ({len(removed_features)}): {removed_features}')
    write_selected_features_workbook(task_data_list, output_dir)
    return task_data_list


def plot_feature_correlation_heatmap(x, output_dir):
    corr_matrix = x.corr(numeric_only=True)
    matrix_path = os.path.join(output_dir, f'{MODEL_NAME}_feature_correlation_matrix.xlsx')
    heatmap_path = os.path.join(output_dir, f'{MODEL_NAME}_feature_correlation_heatmap.png')
    corr_matrix.to_excel(matrix_path, sheet_name='feature_correlation')

    plt.rcParams['font.size'] = 9

    size = max(7, min(14, 0.75 * len(corr_matrix.columns)))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(corr_matrix.values, cmap='coolwarm', vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(corr_matrix.columns)))
    ax.set_yticks(np.arange(len(corr_matrix.index)))
    ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
    ax.set_yticklabels(corr_matrix.index)

    show_values = len(corr_matrix.columns) <= 14
    if show_values:
        for i in range(len(corr_matrix.index)):
            for j in range(len(corr_matrix.columns)):
                value = corr_matrix.iloc[i, j]
                text_color = 'white' if abs(value) > 0.55 else 'black'
                ax.text(j, i, f'{value:.2f}', ha='center', va='center', color=text_color, fontsize=8)

    ax.set_title('Feature Correlation')
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Feature correlation matrix saved: {matrix_path}')
    print(f'Feature correlation heatmap saved: {heatmap_path}')


def write_selected_features_workbook(task_data_list, output_dir):
    reference_task = task_data_list[0]
    reference_sheet = reference_task.get('feature_selection_reference_sheet', reference_task['sheet'])
    selected_features = list(reference_task['selected_features'])
    original_features = list(reference_task['x_original'].columns)
    removed_features = list(reference_task['removed_features'])
    selected_path = os.path.join(output_dir, f'{MODEL_NAME}_selected_features.xlsx')

    summary_df = pd.DataFrame([{
        'feature_selection_reference_sheet': reference_sheet,
        'task_count': len(task_data_list),
        'original_feature_count': len(original_features),
        'selected_feature_count': len(selected_features),
        'removed_feature_count': len(original_features) - len(selected_features),
        'correlation_threshold': CORRELATION_THRESHOLD,
    }])
    task_df = pd.DataFrame([
        {
            'sheet': task_data['sheet'],
            'target': task_data['target'],
            'uses_global_selected_features': True,
        }
        for task_data in task_data_list
    ])
    selected_df = pd.DataFrame([
        {'feature_order': order, 'feature': feature}
        for order, feature in enumerate(selected_features, start=1)
    ])
    removed_df = pd.DataFrame(
        [
            {**record, 'correlation_threshold': CORRELATION_THRESHOLD}
            for record in removed_features
        ],
        columns=['kept_feature', 'removed_feature', 'abs_correlation', 'correlation_threshold'],
    )

    with pd.ExcelWriter(selected_path, engine='openpyxl') as writer:
        summary_df.to_excel(writer, sheet_name='summary', index=False)
        task_df.to_excel(writer, sheet_name='tasks', index=False)
        selected_df.to_excel(writer, sheet_name='selected_features', index=False)
        removed_df.to_excel(writer, sheet_name='removed_features', index=False)
        reference_name = make_safe_name(reference_sheet)
        reference_task['feature_correlation_matrix'].to_excel(writer, sheet_name=f'{reference_name}_corr'[:31])

    print(f'Selected feature report saved: {selected_path}')
