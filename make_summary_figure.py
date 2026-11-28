import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

from pipeline_config import MODEL_NAME, TARGET_ERROR_SCALE, get_paths
from plot_labels import target_label
from plot_style import configure_matplotlib

configure_matplotlib()
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

SOURCE_FILE = f'{MODEL_NAME}_train_test_predictions.xlsx'
OUT_NAME = f'{MODEL_NAME}_summary_true_vs_pred.png'

TOP_ORDER = ['delta-Eh', 'Ef', 'Eg']
BOTTOM_ORDER = ['Eeq', 'COHP', 'k_lattice', 'Eads']

TRAIN_COLOR = '#b3d9ff'
TEST_COLOR = '#ff8c33'
IDEAL_COLOR = '#0055aa'


def load_predictions(path):
    data = {}
    workbook = pd.ExcelFile(path)
    for sheet in workbook.sheet_names:
        frame = pd.read_excel(workbook, sheet_name=sheet)
        target = [c[:-5] for c in frame.columns if c.endswith('_true')][0]
        is_train = frame['dataset'] == 'Train'
        data[target] = {
            'train': (frame.loc[is_train, f'{target}_true'].to_numpy(),
                      frame.loc[is_train, f'{target}_pred'].to_numpy()),
            'test': (frame.loc[~is_train, f'{target}_true'].to_numpy(),
                     frame.loc[~is_train, f'{target}_pred'].to_numpy()),
        }
    return data


def draw_panel(ax, payload, target):
    scale = TARGET_ERROR_SCALE.get(target, 1.0)
    train_true, train_pred = (values * scale for values in payload['train'])
    test_true, test_pred = (values * scale for values in payload['test'])
    train_r2 = r2_score(train_true, train_pred)
    test_r2 = r2_score(test_true, test_pred)
    train_rmse = np.sqrt(mean_squared_error(train_true, train_pred))
    test_rmse = np.sqrt(mean_squared_error(test_true, test_pred))

    ax.scatter(train_true, train_pred, s=22, edgecolor='k', linewidths=0.4, facecolor=TRAIN_COLOR,
               label=f'Train: $R^2$ = {train_r2:.4f}  RMSE = {train_rmse:.4f}', zorder=3)
    ax.scatter(test_true, test_pred, s=22, edgecolor='k', linewidths=0.4, facecolor=TEST_COLOR,
               label=f'Test:  $R^2$ = {test_r2:.4f}  RMSE = {test_rmse:.4f}', zorder=3)

    low = min(train_true.min(), train_pred.min(), test_true.min(), test_pred.min())
    high = max(train_true.max(), train_pred.max(), test_true.max(), test_pred.max())
    pad = (high - low) * 0.05 or 1.0
    low, high = low - pad, high + pad
    ax.plot([low, high], [low, high], '-', color=IDEAL_COLOR, linewidth=1.6, label='Ideal', zorder=1)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)

    ax.set_xlabel('True Value', fontsize=9)
    ax.set_ylabel('Predicted Value', fontsize=9)
    ax.set_title(f'{target_label(target)} ({MODEL_NAME})', fontsize=11, pad=6)
    ax.tick_params(labelsize=8, direction='in', top=False, right=False, length=5, width=1.0)
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.legend(loc='upper left', fontsize=7.2, framealpha=0.9, borderpad=0.4, handletextpad=0.5)
    return test_r2


def main():
    _, output_dir, _ = get_paths()
    source_path = os.path.join(output_dir, SOURCE_FILE)
    data = load_predictions(source_path)

    fig = plt.figure(figsize=(13.34, 6.60))
    grid = GridSpec(2, 12, figure=fig, hspace=0.30, wspace=0.50,
                    left=0.022, right=0.986, top=0.945, bottom=0.085)

    title_ax = fig.add_subplot(grid[0, 0:3])
    title_ax.axis('off')
    title_ax.text(0.47, 0.55, 'Extreme Gradient Boosting\n(XGB)', ha='center', va='center',
                  fontsize=15, linespacing=1.9)

    scores = {}
    for position, target in enumerate(TOP_ORDER):
        ax = fig.add_subplot(grid[0, 3 + position * 3:6 + position * 3])
        scores[target] = draw_panel(ax, data[target], target)
    for position, target in enumerate(BOTTOM_ORDER):
        ax = fig.add_subplot(grid[1, position * 3:(position + 1) * 3])
        scores[target] = draw_panel(ax, data[target], target)

    save_path = os.path.join(output_dir, OUT_NAME)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f'Summary figure saved: {save_path}')
    print('Test R2: ' + '  '.join(f'{k}={v:.4f}' for k, v in scores.items()))


if __name__ == '__main__':
    main()
