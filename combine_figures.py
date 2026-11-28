from data_preprocessing import load_all_task_data
from outputs import write_combined_result_figure
from pipeline_config import get_paths


def main():
    input_path, output_dir, shap_dir = get_paths()
    task_data_list = load_all_task_data(input_path)
    write_combined_result_figure(task_data_list, output_dir, shap_dir)


if __name__ == '__main__':
    main()
