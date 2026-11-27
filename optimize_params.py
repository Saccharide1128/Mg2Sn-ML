from data_preprocessing import prepare_task_data
from optimization import BAYES_MAX_CALLS, BAYES_TARGET_AVG_R2, bayesian_optimize_xgb_params
from pipeline_config import get_paths


def main():
    input_path, output_dir, _ = get_paths()
    task_data_list = prepare_task_data(input_path, output_dir)
    print(
        f'Starting Bayesian optimization: target avg Test R2 >= {BAYES_TARGET_AVG_R2}, '
        f'max calls = {BAYES_MAX_CALLS}'
    )
    bayesian_optimize_xgb_params(task_data_list, output_dir)


if __name__ == '__main__':
    main()
