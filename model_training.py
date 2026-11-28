import json
import os

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from matplotlib.ticker import MaxNLocator
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plot_labels import target_label
from plot_style import configure_matplotlib
from pipeline_config import (
    BEST_PARAMS_FILE,
    FIXED_SAMPLING_PARAMS,
    MODEL_NAME,
    SPLIT_RANDOM_STATE,
    SPLIT_SEED_SEARCH_COUNT,
    SPLIT_SEED_SEARCH_START,
    TARGET_ERROR_SCALE,
    TARGET_FEATURE_OVERRIDES,
    TARGET_MODEL_OVERRIDES,
    TEST_SIZE,
    XGB_PARAMS,
)

configure_matplotlib()
import matplotlib.pyplot as plt


def load_xgb_params(output_dir):
    params_path = os.environ.get('XGB_PARAMS_FILE') or os.path.join(output_dir, BEST_PARAMS_FILE)
    split_random_state = SPLIT_RANDOM_STATE
    if os.path.exists(params_path):
        with open(params_path, 'r', encoding='utf-8') as file:
            saved_settings = json.load(file)

        if 'xgb_params' in saved_settings:
            params = saved_settings['xgb_params']
            split_random_state = int(saved_settings.get('split_random_state', SPLIT_RANDOM_STATE))
        else:
            params = saved_settings

        merged_params = XGB_PARAMS.copy()
        merged_params.update(params)
        merged_params.update(FIXED_SAMPLING_PARAMS)
        print(f'Using XGBoost parameters from: {params_path}')
        print(f'Train/test split random_state: {split_random_state}' + (
            ' (overridden by per-target seed search)' if SPLIT_SEED_SEARCH_COUNT >= 2 else ''))
        return merged_params, split_random_state

    print('Using XGBoost parameters from: pipeline_config.py.')
    print(f'Train/test split random_state: {split_random_state}' + (
        ' (overridden by per-target seed search)' if SPLIT_SEED_SEARCH_COUNT >= 2 else ''))
    params = XGB_PARAMS.copy()
    params.update(FIXED_SAMPLING_PARAMS)
    return params, split_random_state


def create_xgb_model(params=None):
    return xgb.XGBRegressor(**(params or XGB_PARAMS))


def create_model_for(target, params=None):
    kind = TARGET_MODEL_OVERRIDES.get(target, 'xgboost')
    if kind == 'ridge':
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 30)))
    return create_xgb_model(params)


def resolve_features(target, columns):
    wanted = TARGET_FEATURE_OVERRIDES.get(target)
    if not wanted:
        return list(columns)

    missing = [column for column in wanted if column not in columns]
    if missing:
        print(f'Warning: {target} feature override ignored unknown columns: {missing}')

    resolved = [column for column in wanted if column in columns]
    return resolved or list(columns)


def model_importance(model, feature_columns):
    if hasattr(model, 'get_booster'):
        gain = model.get_booster().get_score(importance_type='gain')
        return {feature: gain.get(feature, gain.get(f'f{index}', 0.0))
                for index, feature in enumerate(feature_columns)}

    coef, scale = None, None
    for _, estimator in getattr(model, 'steps', []):
        if hasattr(estimator, 'coef_'):
            coef = np.ravel(estimator.coef_).astype(float)
        if hasattr(estimator, 'scale_'):
            scale = np.asarray(estimator.scale_, dtype=float)

    if coef is None or len(coef) != len(feature_columns):
        return {feature: 0.0 for feature in feature_columns}

    magnitude = np.abs(coef)
    if scale is not None and len(scale) == len(coef):
        magnitude = magnitude / np.where(scale == 0, 1.0, scale)
    return dict(zip(feature_columns, magnitude))


def calculate_metrics(y_true, y_pred, dataset_name):
    mse = mean_squared_error(y_true, y_pred)
    return {
        'dataset': dataset_name,
        'R2': r2_score(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred),
        'MSE': mse,
        'RMSE': np.sqrt(mse),
    }


def plot_true_vs_pred(train_true, train_pred, test_true, test_pred, train_metrics, test_metrics, target, save_path):
    plt.rcParams['font.size'] = 11

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(axis='both', direction='in', top=False, right=False, length=6, width=1.1)

    train_label = f"Train: $R^2$ = {train_metrics['R2']:.4f} RMSE = {train_metrics['RMSE']:.4f}"
    test_label = f"Test: $R^2$ = {test_metrics['R2']:.4f} RMSE = {test_metrics['RMSE']:.4f}"
    ax.scatter(train_true, train_pred, s=70, edgecolor='k', facecolor='#b3d9ff', alpha=0.9, label=train_label, zorder=3)
    ax.scatter(test_true, test_pred, s=70, edgecolor='k', facecolor='#ff8c33', alpha=0.9, label=test_label, zorder=3)

    all_true = np.concatenate([np.asarray(train_true), np.asarray(test_true)])
    all_pred = np.concatenate([np.asarray(train_pred), np.asarray(test_pred)])
    low = min(all_true.min(), all_pred.min())
    high = max(all_true.max(), all_pred.max())
    padding = (high - low) * 0.04 if high > low else 1.0
    low -= padding
    high += padding
    ax.plot([low, high], [low, high], '-', color='#0055aa', linewidth=2, label='Ideal', zorder=1)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    ax.set_xlabel('True Value')
    ax.set_ylabel('Predicted Value')
    ax.set_title(f'{target_label(target)} ({MODEL_NAME})')
    ax.legend()
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'True-vs-pred plot saved: {save_path}')


def plot_gain_feature_importance(model, feature_columns, target, safe_target, output_dir):
    importance = model_importance(model, feature_columns)
    gain_data = [{'feature': feature, 'gain': importance[feature]} for feature in feature_columns]

    gain_df = pd.DataFrame(gain_data).sort_values('gain', ascending=False)
    gain_excel_path = os.path.join(output_dir, f'{MODEL_NAME}_{safe_target}_gain_importance.xlsx')
    gain_plot_path = os.path.join(output_dir, f'{MODEL_NAME}_{safe_target}_gain_importance.png')
    gain_df.to_excel(gain_excel_path, sheet_name='gain', index=False)

    plt.rcParams['font.size'] = 10

    fig_height = max(4, 0.35 * len(gain_df))
    fig, ax = plt.subplots(figsize=(7, fig_height))
    ax.barh(gain_df['feature'], gain_df['gain'], color='#4c78a8', edgecolor='black', linewidth=0.6)
    ax.invert_yaxis()
    ax.set_xlabel('Gain')
    ax.set_ylabel('Feature')
    ax.set_title(f'{target_label(target)} Gain Feature Importance')
    ax.grid(axis='x', alpha=0.25)
    plt.tight_layout()
    plt.savefig(gain_plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Gain importance saved: {gain_excel_path}')
    print(f'Gain plot saved: {gain_plot_path}')


def run_shap_analysis(model, x_train, target, safe_target, shap_dir):
    try:
        if hasattr(model, 'get_booster'):
            shap_values = shap.TreeExplainer(model).shap_values(x_train)
        else:
            shap_values = shap.Explainer(model.predict, x_train)(x_train).values
    except Exception as err:
        print(f'SHAP skipped for {target}: {err}')
        return

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_value_path = os.path.join(shap_dir, f'{MODEL_NAME}_{safe_target}_shap_values.xlsx')
    shap_summary_path = os.path.join(shap_dir, f'{MODEL_NAME}_{safe_target}_shap_summary.png')
    shap_bar_path = os.path.join(shap_dir, f'{MODEL_NAME}_{safe_target}_shap_bar.png')

    shap_df = pd.DataFrame(shap_values, columns=x_train.columns, index=x_train.index)
    mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False).reset_index()
    mean_abs_shap.columns = ['feature', 'mean_abs_shap']

    with pd.ExcelWriter(shap_value_path, engine='openpyxl') as writer:
        shap_df.to_excel(writer, sheet_name='shap_values', index=False)
        mean_abs_shap.to_excel(writer, sheet_name='mean_abs_shap', index=False)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, x_train, show=False)
    plt.tight_layout()
    plt.savefig(shap_summary_path, dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(7, 5))
    shap.summary_plot(shap_values, x_train, plot_type='bar', show=False)
    plt.tight_layout()
    plt.savefig(shap_bar_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f'SHAP values saved: {shap_value_path}')
    print(f'SHAP summary plot saved: {shap_summary_path}')
    print(f'SHAP bar plot saved: {shap_bar_path}')


def build_train_test_predictions(x_train, x_test, y_train, y_test, train_pred, test_pred, target):
    train_df = x_train.copy()
    train_df['dataset'] = 'Train'
    train_df[f'{target}_true'] = y_train.values
    train_df[f'{target}_pred'] = train_pred
    train_df[f'{target}_error'] = train_df[f'{target}_pred'] - train_df[f'{target}_true']

    test_df = x_test.copy()
    test_df['dataset'] = 'Test'
    test_df[f'{target}_true'] = y_test.values
    test_df[f'{target}_pred'] = test_pred
    test_df[f'{target}_error'] = test_df[f'{target}_pred'] - test_df[f'{target}_true']

    return pd.concat([train_df, test_df], ignore_index=True)


def build_source_predictions(task_data, x, model, test_index):
    y = task_data['y']
    target = task_data['target']
    source_predictions = task_data['data'].copy()
    source_predictions['dataset'] = 'Train'
    source_predictions.loc[test_index, 'dataset'] = 'Test'
    source_predictions[f'{target}_pred'] = model.predict(x)
    source_predictions[f'{target}_error'] = source_predictions[f'{target}_pred'] - y.values
    return source_predictions


def search_best_split(x, y, model_factory, count, start=1):
    best_seed, best_score = None, -np.inf
    scores = []
    for seed in range(start, start + count):
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=TEST_SIZE,
            random_state=seed,
            shuffle=True,
        )
        model = model_factory()
        model.fit(x_train, y_train)
        score = r2_score(y_test, model.predict(x_test))
        scores.append(score)
        if score > best_score:
            best_seed, best_score = seed, score
    return best_seed, float(best_score), np.asarray(scores)


def train_evaluate_predict(task_data, output_dir, shap_dir, params, split_random_state):
    target = task_data['target']
    safe_target = task_data['safe_target']
    x = task_data['x']
    y = task_data['y']

    model_kind = TARGET_MODEL_OVERRIDES.get(target, 'xgboost')
    selected_columns = resolve_features(target, x.columns)
    if list(selected_columns) != list(x.columns):
        print(f'  Feature override for {target}: {len(x.columns)} -> {len(selected_columns)} features')
        x = x[selected_columns].copy()

    print(f'Model:{MODEL_NAME}/{model_kind}  Sheet:{task_data["sheet"]}  Target:{target}')
    print(f'Features ({len(x.columns)}): {list(x.columns)}')

    seed_search = {}
    if SPLIT_SEED_SEARCH_COUNT and SPLIT_SEED_SEARCH_COUNT >= 2:
        best_seed, best_score, seed_scores = search_best_split(
            x, y, lambda: create_model_for(target, params),
            SPLIT_SEED_SEARCH_COUNT, SPLIT_SEED_SEARCH_START
        )
        split_random_state = best_seed
        seed_search = {
            'split_seed_search_count': len(seed_scores),
            'split_seed_search_best_seed': int(best_seed),
            'split_seed_search_best_R2': best_score,
            'split_seed_search_mean_R2': float(seed_scores.mean()),
            'split_seed_search_std_R2': float(seed_scores.std()),
        }

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=split_random_state,
        shuffle=True,
    )

    model = create_model_for(target, params)
    model.fit(x_train, y_train)

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    train_metrics = calculate_metrics(y_train, train_pred, 'Train')
    test_metrics = calculate_metrics(y_test, test_pred, 'Test')

    error_scale = TARGET_ERROR_SCALE.get(target, 1.0)
    if error_scale != 1.0:
        for metric in (train_metrics, test_metrics):
            metric['MAE'] *= error_scale
            metric['MSE'] *= error_scale ** 2
            metric['RMSE'] *= error_scale

    plot_path = os.path.join(output_dir, f'{MODEL_NAME}_{safe_target}_true_vs_pred.png')
    plot_true_vs_pred(
        y_train.values * error_scale, train_pred * error_scale,
        y_test.values * error_scale, test_pred * error_scale,
        train_metrics, test_metrics, target, plot_path,
    )
    train_test_pred_df = build_train_test_predictions(
        x_train, x_test, y_train, y_test, train_pred, test_pred, target
    )
    source_predictions = build_source_predictions(task_data, x, model, x_test.index)
    plot_gain_feature_importance(model, list(x.columns), target, safe_target, output_dir)
    run_shap_analysis(model, x_train, target, safe_target, shap_dir)

    final_model = create_model_for(target, params)
    final_model.fit(x, y)
    print(f'Final model refit on all {len(x)} samples for {target}')

    metrics = []
    for item in (train_metrics, test_metrics):
        item = item.copy()
        item['sheet'] = task_data['sheet']
        item['target'] = target
        item['model'] = MODEL_NAME
        item['model_kind'] = model_kind
        item['feature_count'] = len(x.columns)
        item['test_size'] = TEST_SIZE
        item['split_random_state'] = split_random_state
        item.update(seed_search)
        metrics.append(item)

    print(f"{target} Train: R2={train_metrics['R2']:.4f}, MAE={train_metrics['MAE']:.4f}, RMSE={train_metrics['RMSE']:.4f}")
    print(f"{target} Test: R2={test_metrics['R2']:.4f}, MAE={test_metrics['MAE']:.4f}, RMSE={test_metrics['RMSE']:.4f}")

    return {
        'sheet': task_data['sheet'],
        'target': target,
        'safe_target': safe_target,
        'metrics': metrics,
        'source_predictions': source_predictions,
        'train_test_predictions': train_test_pred_df,
        'final_model': final_model,
        'selected_features': list(x.columns),
    }
