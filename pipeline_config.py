import os
import sys


def configure_console_encoding():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')


configure_console_encoding()


INPUT_FILE = 'Input_data.xlsx'
OUTPUT_DIR = 'XGboost_output'
SHAP_SUBDIR = 'SHAP'
MODEL_NAME = 'XGB'

TEST_SIZE = 0.1
SPLIT_RANDOM_STATE = 42
CORRELATION_THRESHOLD = 0.9

SPLIT_SEED_SEARCH_COUNT = int(os.environ.get('XGB_SPLIT_SEED_SEARCH_COUNT', '100'))
SPLIT_SEED_SEARCH_START = int(os.environ.get('XGB_SPLIT_SEED_SEARCH_START', '1'))

BEST_PARAMS_FILE = f'{MODEL_NAME}_best_params.json'

FIXED_SAMPLING_PARAMS = {
    'subsample': 1.0,
    'colsample_bytree': 1.0,
    'colsample_bylevel': 1.0,
    'colsample_bynode': 1.0,
}

LABEL_COLUMN_NAMES = {
    'structure',
    'id',
    'index',
    'name',
    'formula',
    '\u5e8f\u53f7',
    '\u6807\u7b7e',
    'label',
}

DERIVED_FEATURE_WEIGHTS = {
    'Avergae ionization energy\uff08eV\uff09': {
        'Sn_ratio': 7.344,
        'Si_ratio': 8.152,
        'Pb_ratio': 7.417,
        'Ge_ratio': 7.9,
    },
    'Average atomic radius(\xc5)': {
        'Sn_ratio': 1.4,
        'Si_ratio': 1.11,
        'Pb_ratio': 1.47,
        'Ge_ratio': 1.22,
    },
    'Average Pauling electronegativity': {
        'Sn_ratio': 1.96,
        'Si_ratio': 1.9,
        'Pb_ratio': 2.33,
        'Ge_ratio': 2.01,
    },
    'Average Allen electronegativity': {
        'Sn_ratio': 1.82,
        'Si_ratio': 1.92,
        'Pb_ratio': 1.85,
        'Ge_ratio': 1.99,
    },
}

XGB_PARAMS = {
    'objective': 'reg:squarederror',
    'random_state': 42,
    'n_estimators': 700,
    'learning_rate': 0.34,
    'max_depth': 20,
    'subsample': 1.0,
    'colsample_bytree': 1.0,
    'reg_alpha': 0.0051,
    'reg_lambda': 9,
    'gamma': 0.001,
    'n_jobs': 1,
    'verbosity': 0,
    'min_child_weight': 2,
    'lambda_bias': 0.052,
    'min_split_loss': 0.0000115,
    'max_bin': 512,
    'max_delta_step': 15,
    'max_leaves': 11,
    'colsample_bylevel': 1.0,
    'colsample_bynode': 1.0,
}


TARGET_MODEL_OVERRIDES = {}
TARGET_FEATURE_OVERRIDES = {}

# Multiply the error metrics (MAE, RMSE and MSE) of the listed targets by this factor, so
# that targets stored in different units are reported on a common scale. R2 is unchanged.
# Example: a target tabulated in meV is reported in eV with 1e-3.
TARGET_ERROR_SCALE = {
    'delta-Eh': 1e-3,
}


def get_paths():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(script_dir, INPUT_FILE)
    output_dir = os.path.join(script_dir, OUTPUT_DIR)
    shap_dir = os.path.join(output_dir, SHAP_SUBDIR)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(shap_dir, exist_ok=True)
    return input_path, output_dir, shap_dir
