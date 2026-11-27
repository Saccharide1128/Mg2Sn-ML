import os

import numpy as np
import pandas as pd

from data_preprocessing import fill_derived_features, make_safe_name, prepare_task_data
from model_training import load_xgb_params, train_evaluate_predict
from outputs import write_combined_result_figure, write_summary_workbook
from pipeline_config import DERIVED_FEATURE_WEIGHTS, MODEL_NAME, get_paths


ELEMENT_COLUMNS = ['Sn', 'Si', 'Pb', 'Ge']
RATIO_COLUMNS = ['Sn_ratio', 'Si_ratio', 'Pb_ratio', 'Ge_ratio']
DERIVED_FEATURE_COLUMNS = list(DERIVED_FEATURE_WEIGHTS) + ['Mix entropy']

RUN_COMPOSITION_SCREENING = True

GRID_DENOMINATOR = 27

DROP_SPARSE_COMPOSITIONS = False
MAX_ZERO_ELEMENTS = 1

SCREENING_FILE = f'{MODEL_NAME}_composition_screening_grid{GRID_DENOMINATOR}.xlsx'


def enumerate_compositions(total_units):
    records = []
    for sn in range(total_units + 1):
        for si in range(total_units - sn + 1):
            for pb in range(total_units - sn - si + 1):
                records.append({
                    'Sn': sn,
                    'Si': si,
                    'Pb': pb,
                    'Ge': total_units - sn - si - pb,
                })
    return pd.DataFrame(records, columns=ELEMENT_COLUMNS)


def build_prediction_features(composition, total_units, feature_columns, model=None):
    frame = composition[ELEMENT_COLUMNS] / float(total_units)
    frame.columns = RATIO_COLUMNS

    for column in DERIVED_FEATURE_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = fill_derived_features(frame)

    expected = getattr(model, 'feature_names_in_', None)
    order = list(expected) if expected is not None else list(feature_columns)

    missing = [column for column in order if column not in frame.columns]
    if missing:
        print(f'Warning: features not derivable from composition ratios, filled with 0: {missing}')
        for column in missing:
            frame[column] = 0.0

    return frame[order].astype(float)


def build_prediction_table(composition, features, target, values):
    table = pd.concat([
        composition.reset_index(drop=True),
        features.reset_index(drop=True),
    ], axis=1)
    table[f'{target}_prediction'] = values
    return table.sort_values(f'{target}_prediction', ascending=False,
                             na_position='last').reset_index(drop=True)


def screen_composition_space(results, output_dir):
    composition = enumerate_compositions(GRID_DENOMINATOR)
    if DROP_SPARSE_COMPOSITIONS:
        composition = composition[
            (composition == 0).sum(axis=1) <= MAX_ZERO_ELEMENTS
        ].reset_index(drop=True)

    print(f'Composition screening: {len(composition)} compositions '
          f'(Sn + Si + Pb + Ge = {GRID_DENOMINATOR})')

    tables = {}
    for result in results:
        target = result['target']
        model = result['final_model']
        features = build_prediction_features(
            composition, GRID_DENOMINATOR, result['selected_features'], model)

        values = np.asarray(model.predict(features)).ravel()
        table = build_prediction_table(composition, features, target, values)
        tables[result['safe_target']] = table

        distinct = table[f'{target}_prediction'].nunique()
        print(f'  {target}: {len(table)} 行，{distinct} 个不同预测值')

    screening_path = os.path.join(output_dir, SCREENING_FILE)
    with pd.ExcelWriter(screening_path, engine='openpyxl') as writer:
        for safe_target, table in tables.items():
            table.to_excel(writer, sheet_name=make_safe_name(safe_target)[:31], index=False)

    print(f'Composition screening workbook saved: {screening_path}')
    return screening_path


def main():
    input_path, output_dir, shap_dir = get_paths()
    task_data_list = prepare_task_data(input_path, output_dir)
    params, split_random_state = load_xgb_params(output_dir)

    results = []
    for task_data in task_data_list:
        results.append(train_evaluate_predict(task_data, output_dir, shap_dir, params, split_random_state))

    write_summary_workbook(results, output_dir)
    write_combined_result_figure(results, output_dir, shap_dir)

    if RUN_COMPOSITION_SCREENING:
        screen_composition_space(results, output_dir)
    else:
        print('Composition screening skipped.')

    print('All tasks completed.')


if __name__ == '__main__':
    main()
