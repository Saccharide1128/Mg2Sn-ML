import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb
from skopt import Optimizer
from skopt.space import Integer, Real
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from pipeline_config import (
    BEST_PARAMS_FILE,
    FIXED_SAMPLING_PARAMS,
    MODEL_NAME,
    SPLIT_RANDOM_STATE,
    TEST_SIZE,
    XGB_PARAMS,
)
from plot_style import configure_matplotlib

configure_matplotlib()
import matplotlib.pyplot as plt

BAYES_MAX_CALLS = int(os.environ.get('XGB_BAYES_MAX_CALLS', '200'))
BAYES_INITIAL_POINTS = int(os.environ.get('XGB_BAYES_INITIAL_POINTS', '30'))
BAYES_TARGET_AVG_R2 = float(os.environ.get('XGB_BAYES_TARGET_AVG_R2', '0.95'))
BAYES_SPLIT_RANDOM_STATE_MIN = int(os.environ.get('XGB_BAYES_SPLIT_RANDOM_STATE_MIN', '1'))
BAYES_SPLIT_RANDOM_STATE_MAX = int(os.environ.get('XGB_BAYES_SPLIT_RANDOM_STATE_MAX', '10000'))

XGB_SEARCH_SPACE = [
    Integer(200, 1500, name='n_estimators'),
    Real(0.01, 0.6, prior='log-uniform', name='learning_rate'),
    Integer(8, 16, name='max_depth'),
    Integer(1, 12, name='min_child_weight'),
    Real(1e-5, 1.0, prior='log-uniform', name='reg_alpha'),
    Real(0.1, 30.0, prior='log-uniform', name='reg_lambda'),
    Real(1e-6, 1.0, prior='log-uniform', name='gamma'),
    Integer(BAYES_SPLIT_RANDOM_STATE_MIN, BAYES_SPLIT_RANDOM_STATE_MAX, name='split_random_state'),
]


def point_to_named_params(point, search_space):
    return {dimension.name: value for dimension, value in zip(search_space, point)}


def make_xgb_params(candidate_params):
    int_params = {'n_estimators', 'max_depth', 'min_child_weight'}
    tuned_params = {}
    for key, value in candidate_params.items():
        if key == 'split_random_state':
            continue
        tuned_params[key] = int(value) if key in int_params else float(value)

    params = XGB_PARAMS.copy()
    params.update(tuned_params)
    params.update(FIXED_SAMPLING_PARAMS)
    return params


def get_split_random_state(candidate_params):
    return int(candidate_params.get('split_random_state', SPLIT_RANDOM_STATE))


def evaluate_xgb_params_on_tasks(task_data_list, params, split_random_state):
    per_task_scores = []

    for task_data in task_data_list:
        x = task_data['x']
        y = task_data['y']
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=TEST_SIZE,
            random_state=split_random_state,
            shuffle=True,
        )

        model = xgb.XGBRegressor(**params)
        model.fit(x_train, y_train)
        test_pred = model.predict(x_test)
        per_task_scores.append({
            'sheet': task_data['sheet'],
            'target': task_data['target'],
            'test_R2': r2_score(y_test, test_pred),
            'split_random_state': split_random_state,
        })

    avg_r2 = float(np.mean([item['test_R2'] for item in per_task_scores]))
    return avg_r2, per_task_scores


def save_best_params_json(best_result, output_dir):
    params_path = os.path.join(output_dir, BEST_PARAMS_FILE)
    payload = {
        'xgb_params': best_result['params'],
        'split_random_state': best_result['split_random_state'],
        'optimization': {
            'best_avg_R2': best_result['avg_R2'],
            'best_call': best_result['best_call'],
            'calls_used': best_result['calls_used'],
            'target_avg_R2': BAYES_TARGET_AVG_R2,
        },
    }
    with open(params_path, 'w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    print(f'Best parameter json saved: {params_path}')
    return params_path


def get_task_r2_columns(history_df):
    excluded_columns = {'avg_R2'}
    return [
        column
        for column in history_df.columns
        if column.endswith('_R2') and column not in excluded_columns
    ]


def build_optimization_plot_data(history_df, best_result):
    history_df = history_df.copy()
    history_df['best_avg_R2_so_far'] = history_df['avg_R2'].cummax()
    history_df['target_avg_R2'] = BAYES_TARGET_AVG_R2
    history_df['is_best_call'] = history_df['call'] == best_result['best_call']

    convergence_columns = [
        'call',
        'avg_R2',
        'best_avg_R2_so_far',
        'target_avg_R2',
        'is_best_call',
        'split_random_state',
    ]
    convergence_df = history_df[[column for column in convergence_columns if column in history_df.columns]].copy()

    task_rows = []
    task_r2_columns = get_task_r2_columns(history_df)
    for column in task_r2_columns:
        target = column[:-3]
        best_so_far = history_df[column].cummax()
        for row_index, row in history_df.iterrows():
            task_rows.append({
                'call': row['call'],
                'target': target,
                'test_R2': row[column],
                'best_test_R2_so_far': best_so_far.loc[row_index],
                'avg_R2': row['avg_R2'],
                'best_avg_R2_so_far': row['best_avg_R2_so_far'],
                'split_random_state': row.get('split_random_state'),
                'is_best_call': row['call'] == best_result['best_call'],
            })
    task_r2_df = pd.DataFrame(task_rows)

    param_columns = [dimension.name for dimension in XGB_SEARCH_SPACE]
    param_scatter_columns = ['call', 'avg_R2', 'best_avg_R2_so_far'] + [
        column for column in param_columns if column in history_df.columns
    ]
    param_scatter_df = history_df[param_scatter_columns].copy()

    return convergence_df, task_r2_df, param_scatter_df


def save_optimization_plot_data(history_df, best_result, output_dir):
    convergence_df, task_r2_df, param_scatter_df = build_optimization_plot_data(history_df, best_result)
    plot_data_path = os.path.join(output_dir, f'{MODEL_NAME}_bayes_plot_data_for_origin.xlsx')

    with pd.ExcelWriter(plot_data_path, engine='openpyxl') as writer:
        convergence_df.to_excel(writer, sheet_name='convergence', index=False)
        task_r2_df.to_excel(writer, sheet_name='task_r2_long', index=False)
        param_scatter_df.to_excel(writer, sheet_name='param_scatter', index=False)
        history_df.to_excel(writer, sheet_name='raw_history', index=False)

    print(f'Bayesian optimization plot data saved: {plot_data_path}')
    return plot_data_path


def plot_optimization_history(history_df, best_result, output_dir):
    if history_df.empty:
        return None

    plot_path = os.path.join(output_dir, f'{MODEL_NAME}_bayes_optimization_process.png')
    convergence_df, _, _ = build_optimization_plot_data(history_df, best_result)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.scatter(
        convergence_df['call'],
        convergence_df['avg_R2'],
        s=24,
        color='#9aa0a6',
        alpha=0.65,
        label='Trial avg Test R2',
        zorder=2,
    )
    ax.plot(
        convergence_df['call'],
        convergence_df['best_avg_R2_so_far'],
        color='#1f77b4',
        linewidth=2.2,
        label='Best avg Test R2 so far',
        zorder=3,
    )
    ax.axhline(
        BAYES_TARGET_AVG_R2,
        color='#d62728',
        linestyle='--',
        linewidth=1.4,
        label=f'Target avg R2 = {BAYES_TARGET_AVG_R2:.3f}',
        zorder=1,
    )

    best_call = best_result['best_call']
    best_avg_r2 = best_result['avg_R2']
    ax.scatter([best_call], [best_avg_r2], s=80, color='#ff7f0e', edgecolor='black', zorder=4)
    ax.annotate(
        f'Best call {best_call}\nR2={best_avg_r2:.4f}',
        xy=(best_call, best_avg_r2),
        xytext=(8, 10),
        textcoords='offset points',
        fontsize=10,
        bbox={'boxstyle': 'round,pad=0.25', 'facecolor': 'white', 'edgecolor': '#cccccc', 'alpha': 0.9},
    )

    ax.set_xlabel('Bayesian optimization call')
    ax.set_ylabel('Average Test R2')
    ax.set_title(f'{MODEL_NAME} Bayesian Optimization Progress')
    ax.grid(True, alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Bayesian optimization process plot saved: {plot_path}')
    return plot_path


def plot_task_r2_history(history_df, best_result, output_dir):
    if history_df.empty:
        return None

    _, task_r2_df, _ = build_optimization_plot_data(history_df, best_result)
    if task_r2_df.empty:
        return None

    plot_path = os.path.join(output_dir, f'{MODEL_NAME}_bayes_task_r2_process.png')
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    for target, target_df in task_r2_df.groupby('target', sort=False):
        ax.plot(
            target_df['call'],
            target_df['best_test_R2_so_far'],
            linewidth=1.8,
            label=target,
        )

    ax.axhline(BAYES_TARGET_AVG_R2, color='#d62728', linestyle='--', linewidth=1.2, label='Target avg R2')
    ax.set_xlabel('Bayesian optimization call')
    ax.set_ylabel('Best Test R2 so far')
    ax.set_title(f'{MODEL_NAME} Per-Task Optimization Progress')
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Bayesian per-task R2 process plot saved: {plot_path}')
    return plot_path


def plot_param_response_scatter(history_df, best_result, output_dir):
    if history_df.empty:
        return None

    _, _, param_scatter_df = build_optimization_plot_data(history_df, best_result)
    param_columns = [
        column
        for column in [dimension.name for dimension in XGB_SEARCH_SPACE]
        if column in param_scatter_df.columns
    ]
    if not param_columns:
        return None

    plot_path = os.path.join(output_dir, f'{MODEL_NAME}_bayes_param_response_scatter.png')
    n_cols = 2
    n_rows = int(np.ceil(len(param_columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(9.5, 3.2 * n_rows), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)

    best_call = best_result['best_call']
    best_row = param_scatter_df.loc[param_scatter_df['call'] == best_call]

    for axis_index, parameter in enumerate(param_columns):
        ax = axes[axis_index]
        scatter = ax.scatter(
            param_scatter_df[parameter],
            param_scatter_df['avg_R2'],
            c=param_scatter_df['call'],
            cmap='viridis',
            s=26,
            alpha=0.75,
        )
        if not best_row.empty:
            ax.scatter(
                best_row[parameter],
                best_row['avg_R2'],
                s=90,
                color='#ff7f0e',
                edgecolor='black',
                zorder=3,
            )
        ax.set_xlabel(parameter)
        ax.set_ylabel('Average Test R2')
        ax.grid(True, alpha=0.2)
        if parameter in {'learning_rate', 'reg_alpha', 'reg_lambda', 'gamma'}:
            ax.set_xscale('log')

    for axis_index in range(len(param_columns), len(axes)):
        axes[axis_index].axis('off')

    fig.colorbar(scatter, ax=axes[:len(param_columns)], shrink=0.85, label='Call')
    fig.suptitle(f'{MODEL_NAME} Parameter Response During Bayesian Optimization')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Bayesian parameter response scatter plot saved: {plot_path}')
    return plot_path


def bayesian_optimize_xgb_params(task_data_list, output_dir):
    optimizer = Optimizer(
        dimensions=XGB_SEARCH_SPACE,
        base_estimator='RF',
        n_initial_points=min(BAYES_INITIAL_POINTS, BAYES_MAX_CALLS),
        acq_func='EI',
        random_state=SPLIT_RANDOM_STATE,
    )
    history = []
    best_result = {
        'avg_R2': -float('inf'),
        'params': XGB_PARAMS.copy(),
        'per_task_scores': [],
        'calls_used': 0,
        'best_call': 0,
        'stopped_early': False,
        'split_random_state': SPLIT_RANDOM_STATE,
    }

    for call_index in range(1, BAYES_MAX_CALLS + 1):
        best_result['calls_used'] = call_index
        point = optimizer.ask()
        candidate_params = point_to_named_params(point, XGB_SEARCH_SPACE)
        params = make_xgb_params(candidate_params)
        split_random_state = get_split_random_state(candidate_params)
        avg_r2, per_task_scores = evaluate_xgb_params_on_tasks(task_data_list, params, split_random_state)
        optimizer.tell(point, -avg_r2)

        row = {'call': call_index, 'avg_R2': avg_r2, 'split_random_state': split_random_state}
        row.update(candidate_params)
        for item in per_task_scores:
            row[f"{item['target']}_R2"] = item['test_R2']
        history.append(row)

        if avg_r2 > best_result['avg_R2']:
            best_result = {
                'avg_R2': avg_r2,
                'params': params,
                'per_task_scores': per_task_scores,
                'calls_used': call_index,
                'best_call': call_index,
                'stopped_early': False,
                'split_random_state': split_random_state,
            }
            task_score_text = ', '.join(f"{item['target']}={item['test_R2']:.4f}" for item in per_task_scores)
            print(f'[{call_index:03d}/{BAYES_MAX_CALLS}] best avg Test R2={avg_r2:.6f} ({task_score_text})')

        if best_result['avg_R2'] >= BAYES_TARGET_AVG_R2:
            best_result['stopped_early'] = True
            best_result['calls_used'] = call_index
            print(f'Stopped early because avg Test R2 reached {BAYES_TARGET_AVG_R2:.3f}.')
            break

    report_path = os.path.join(output_dir, f'{MODEL_NAME}_bayes_optimization.xlsx')
    history_df = pd.DataFrame(history)
    best_param_rows = [{'parameter': key, 'value': value} for key, value in best_result['params'].items()]
    best_score_df = pd.DataFrame(best_result['per_task_scores'])
    summary_df = pd.DataFrame([{
        'target_avg_R2': BAYES_TARGET_AVG_R2,
        'best_avg_R2': best_result['avg_R2'],
        'calls_used': best_result['calls_used'],
        'best_call': best_result['best_call'],
        'best_split_random_state': best_result['split_random_state'],
        'stopped_early': best_result['stopped_early'],
        'max_calls': BAYES_MAX_CALLS,
        'split_random_state_min': BAYES_SPLIT_RANDOM_STATE_MIN,
        'split_random_state_max': BAYES_SPLIT_RANDOM_STATE_MAX,
        **FIXED_SAMPLING_PARAMS,
    }])

    with pd.ExcelWriter(report_path, engine='openpyxl') as writer:
        summary_df.to_excel(writer, sheet_name='summary', index=False)
        pd.DataFrame(best_param_rows).to_excel(writer, sheet_name='best_params', index=False)
        best_score_df.to_excel(writer, sheet_name='best_task_scores', index=False)
        history_df.to_excel(writer, sheet_name='history', index=False)

    print(f'Bayesian optimization report saved: {report_path}')
    save_optimization_plot_data(history_df, best_result, output_dir)
    plot_optimization_history(history_df, best_result, output_dir)
    plot_task_r2_history(history_df, best_result, output_dir)
    plot_param_response_scatter(history_df, best_result, output_dir)
    print(f"Best avg Test R2: {best_result['avg_R2']:.6f}")
    print(f"Bayesian optimization calls used: {best_result['calls_used']}")
    print(f"Best result found at call: {best_result['best_call']}")
    save_best_params_json(best_result, output_dir)
    return best_result
