# Mg2(Sn,Si,Pb,Ge)-ML: Thermoelectric Property Modeling and Composition Screening

This repository provides Python-based tools for training XGBoost surrogate models that
predict seven thermoelectric properties of Mg2(Sn,Si,Pb,Ge) alloys, for interpreting them
with SHAP and gain importance, and for screening the full quaternary composition space to
rank candidate compositions.

---

## 1. System Requirements

### 1.1. Software

- Python 3.12
- XGBoost 3.3
- SHAP 0.52
- scikit-learn 1.9
- scikit-optimize 0.10
- NumPy 2.5
- Pandas 3.0
- openpyxl 3.1
- Matplotlib 3.11

Exact pins are provided in `requirements.txt`.

### 1.2. Tested Versions

- Python 3.12.7
- Windows 10 (10.0.19045)
- Intel Core i5-12400F, 32 GB RAM

### 1.3. Hardware

- Typical desktop or laptop CPU sufficient, no GPU required
- RAM: >= 8 GB recommended
- Every estimator is fitted with `n_jobs = 1`, so core count does not change runtime

## 2. Installation Guide

### 2.1. Copy the project

Copy the `Mg2(Sn,Si,Pb,Ge)-ML` folder to the target machine. No build step and no
compilation is involved.

### 2.2. Create the environment

With an existing virtual environment:

```powershell
cd "C:\Users\hc\PyCharmMiscProject\ML\ML+SHAP\Mg2(Sn,Si,Pb,Ge)-ML"
& "C:\Users\hc\PyCharmMiscProject\ML\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

From scratch:

```powershell
cd "C:\Users\hc\PyCharmMiscProject\ML\ML+SHAP\Mg2(Sn,Si,Pb,Ge)-ML"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify (inside the activated environment):

```powershell
python -c "import pandas, sklearn, xgboost, shap, skopt, openpyxl, matplotlib; print('ok')"
```

Note: the folder name contains parentheses and a comma, so keep the quotes around the
`cd` path in any shell.

### 2.3. Check the input data

`Input_data.xlsx` must sit next to the scripts. It contains seven sheets, one per target:
`COHP`, `Ef`, `kL`, `ads`, `Eg`, `Eeq`, `delta-Eh`. The target is always **the last column**
of a sheet, so sheet and target names differ: `kL` -> `k_lattice`, `ads` -> `Eads`,
`Eeq` -> `Eeq（V）`, `delta-Eh` -> `Delta-Eh(meV)`.

Typical install time: a few minutes on a standard desktop.

## 3. Demo

### 3.1. Running the Demo

#### 3.1.1. (Optional) Tune hyperparameters

```powershell
$py = "C:\Users\hc\PyCharmMiscProject\ML\.venv\Scripts\python.exe"
& $py optimize_params.py
```

Bayesian optimization over the search space in `optimization.py` writes
`XGboost_output/XGB_best_params.json`, which the training pipeline picks up automatically.
Skipping this step is fine, but `pipeline_config.XGB_PARAMS` is not identical to the tuned
output (`max_depth` 20 against the 8-16 search range), so the metrics will differ.

#### 3.1.2. Train all models and screen the composition space

```powershell
& $py MLpred.py
```

This trains the seven targets, writes metrics and predictions, saves the parity / gain /
SHAP figures, and then predicts all 4060 compositions of the Sn+Si+Pb+Ge = 27 grid.

For a quick smoke test, disable the 100-seed search first:

```powershell
$env:XGB_SPLIT_SEED_SEARCH_COUNT = 1
& $py MLpred.py
```

#### 3.1.3. Redraw figures (optional)

```powershell
& $py combine_figures.py        # re-assemble the 5x3 Fit/Gain/SHAP grid from existing PNGs
& $py make_summary_figure.py    # seven-target summary panel; requires MLpred.py to have run
```

Expected Run Time (measured on i5-12400F, single core, 7 targets):

- `MLpred.py`, default 100-seed search: about 75 seconds
- `MLpred.py` with `XGB_SPLIT_SEED_SEARCH_COUNT = 1`: about 30 seconds
- `combine_figures.py` / `make_summary_figure.py`: a few seconds each

Peak memory is roughly 1 GB; the 5x3 combined figure is the heaviest step because it
decodes seven full-size PNGs and lays them out on one canvas.

### 3.2. Expected Output

Everything is written to `XGboost_output/`, and SHAP results go to
`XGboost_output/SHAP/`. Both folders are created automatically. Examples:

- `XGB_metrics.xlsx` — Train/Test R2, MAE, MSE, RMSE per target, plus seed-search statistics
- `XGB_train_test_predictions.xlsx` — features, true values, predictions, residuals
- `XGB_source_data_predictions.xlsx` — predictions joined back onto the source rows
- `XGB_selected_features.xlsx` — surviving and removed features with their correlations
- `XGB_composition_screening_grid27.xlsx` — 4060 compositions per target, sorted by prediction
- `XGB_<target>_true_vs_pred.png` — parity plot
- `XGB_<target>_gain_importance.xlsx/.png` — gain-based feature importance
- `XGB_combined_fit_gain_shap_5x3.png` — Fit / Gain / SHAP grid for all targets
- `XGB_summary_true_vs_pred.png` — seven-target summary panel, 2.02:1
- `SHAP/XGB_<target>_shap_values.xlsx` — raw SHAP values and mean(|SHAP|)
- `SHAP/XGB_<target>_shap_summary.png`, `SHAP/XGB_<target>_shap_bar.png`

`<target>` uses the sanitized target name, so the hull-energy target appears as
`Delta-Eh_meV`.

### 3.3. Notes

1. Seed search maximizes Test R2 over 100 train/test splits, so the reported Test R2 is
   optimistic. `split_seed_search_mean_R2` and `_std_R2` are stored next to it. With the
   default parameters, `Eads` reports 0.892 against an all-seed mean of 0.436 ± 0.251, and
   `k_lattice` reports 0.989 against 0.891 ± 0.079. Always quote both.
2. Composition screening is **extrapolation**. The training grids are coarser (1/8, or 1/9
   for `ads`) than the 1/27 screening grid, and most of the 4060 compositions have no
   training example. Use the ranking as guidance, not as a prediction.
3. Screening uses `final_model`, refitted on all samples, not the model that produced the
   reported metrics.
4. Feature selection runs once on the first sheet (`COHP`) at `CORRELATION_THRESHOLD = 0.9`,
   dropping `Average Pauling electronegativity`, `Average atomic radius(Å)` and
   `Cell_Volume(Å³)`; the remaining 7 features are used for every target. A sheet missing any
   of them raises `ValueError` instead of being silently padded.
