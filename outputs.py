import os

import numpy as np
import pandas as pd
from PIL import Image

from data_preprocessing import make_safe_name
from pipeline_config import MODEL_NAME
from plot_labels import target_label
from plot_style import configure_matplotlib

configure_matplotlib()
import matplotlib.pyplot as plt


def write_summary_workbook(results, output_dir):
    metrics_df = pd.DataFrame([metric for result in results for metric in result['metrics']])
    metrics_path = os.path.join(output_dir, f'{MODEL_NAME}_metrics.xlsx')
    metrics_df.to_excel(metrics_path, sheet_name='metrics', index=False)

    source_path = os.path.join(output_dir, f'{MODEL_NAME}_source_data_predictions.xlsx')
    with pd.ExcelWriter(source_path, engine='openpyxl') as writer:
        for result in results:
            result['source_predictions'].to_excel(writer, sheet_name=make_safe_name(result['sheet'])[:31], index=False)

    split_path = os.path.join(output_dir, f'{MODEL_NAME}_train_test_predictions.xlsx')
    with pd.ExcelWriter(split_path, engine='openpyxl') as writer:
        for result in results:
            result['train_test_predictions'].to_excel(writer, sheet_name=make_safe_name(result['target'])[:31], index=False)

    print(f'Metrics workbook saved: {metrics_path}')
    print(f'Source data predictions workbook saved: {source_path}')
    print(f'Train/test predictions workbook saved: {split_path}')


def write_combined_result_figure(results, output_dir, shap_dir):
    row_specs = [
        ('Fit', lambda safe_target: os.path.join(output_dir, f'{MODEL_NAME}_{safe_target}_true_vs_pred.png')),
        ('Gain', lambda safe_target: os.path.join(output_dir, f'{MODEL_NAME}_{safe_target}_gain_importance.png')),
        ('SHAP', lambda safe_target: os.path.join(shap_dir, f'{MODEL_NAME}_{safe_target}_shap_summary.png')),
    ]

    fig, axes = plt.subplots(len(row_specs), len(results), figsize=(4.2 * len(results), 10.5))
    if len(results) == 1:
        axes = np.asarray(axes).reshape(len(row_specs), 1)

    for col_index, result in enumerate(results):
        target = result['target']
        safe_target = result['safe_target']
        for row_index, (row_label, path_builder) in enumerate(row_specs):
            ax = axes[row_index, col_index]
            image_path = path_builder(safe_target)
            ax.axis('off')

            if os.path.exists(image_path):
                with Image.open(image_path) as image:
                    ax.imshow(np.asarray(image))
            else:
                ax.text(0.5, 0.5, f'Missing\n{os.path.basename(image_path)}', ha='center', va='center', fontsize=10)

            if row_index == 0:
                ax.set_title(target_label(target), fontsize=14, pad=8)
            if col_index == 0:
                ax.text(
                    -0.08,
                    0.5,
                    row_label,
                    transform=ax.transAxes,
                    rotation=90,
                    ha='center',
                    va='center',
                    fontsize=14,
                    fontweight='bold',
                )

    plt.tight_layout(w_pad=0.2, h_pad=0.7)
    combined_path = os.path.join(output_dir, f'{MODEL_NAME}_combined_fit_gain_shap_5x3.png')
    plt.savefig(combined_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Combined 5x3 figure saved: {combined_path}')
