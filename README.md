# MachineGuard

MachineGuard is a local educational prototype with a scikit-learn classifier and a separate experimental RUL regression module.

## Problem statement

The project studies whether measurements in an AI4I 2020 record are associated with the dataset's `Machine failure` label. It is a binary, same-record classification task. Given one row of operating measurements, the fitted model returns an uncalibrated model score and a threshold-based class decision.

The AI4I classifier does **not** predict whether a machine will fail in a future time window, estimate the time of a breakdown, or estimate remaining useful life (RUL). A separate experimental FD001 module estimates RUL from simulated turbofan engine data and is available on its own page in the app.

## Dataset and attribution

The bundled `ai4i2020.csv` is the [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i). UCI describes it as synthetic and provides 10,000 records. The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); attribute the dataset to the UCI Machine Learning Repository and cite the dataset page when redistributing or presenting it.

Because labels and measurements are synthetic, results are evidence about this dataset and its label-generation process. They do not establish performance on real industrial equipment.

## Target and input features

Target: `Machine failure`.

Inputs:

- `Type` (categorical)
- `Air temperature [K]`
- `Process temperature [K]`
- `Rotational speed [rpm]`
- `Torque [Nm]`
- `Tool wear [min]`

Excluded columns: `UDI` and `Product ID` are identifiers; `Machine failure` is the target; `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are failure-mode labels that would reveal components of the target. The primary model does not add derived features intended to reconstruct the documented failure rules.

## Training and evaluation

Run `train_baseline.py` to:

1. Read the bundled CSV and select the documented input features.
2. Make a stratified random row split: 70% training, 15% validation, and 15% test, using random seed 42.
3. Fit scaling and one-hot encoding inside a scikit-learn pipeline on training data only.
4. Compare a prior-probability `DummyClassifier` baseline and four scikit-learn classifiers using validation Average Precision.
5. Select the highest-AP model and choose a threshold by maximizing F1 on validation data.
6. Evaluate the chosen model once on the held-out test partition and save its model, configuration, and evaluation report under `models/`.

The split is random by row, not chronological. It estimates performance on a stratified random holdout and is not evidence of future-period generalization. Test-set results are not used to select a model or threshold.

### Metrics

- **Average Precision** summarizes precision–recall performance across model-score thresholds; it is useful when failure records are a minority.
- **Precision** is the fraction of flagged test rows that are positive.
- **Recall** is the fraction of positive test rows that are flagged.
- **F1** combines precision and recall at the validation-selected threshold.
- **ROC-AUC** measures ranking across thresholds and is secondary to the precision–recall view for this imbalanced target.
- The confusion matrix uses actual classes as rows and predictions as columns.

The model score is **not calibrated** as a real-world failure probability. Feature importance describes predictive behavior and does not establish causation.

## Experimental C-MAPSS FD001 RUL module

Run `python train_rul.py` to train and evaluate two regression pipelines on the local NASA C-MAPSS FD001 files in `data/raw/CMAPSSData/`. The script:

1. Reads the whitespace-separated, headerless training and test files and assigns the 26 documented column names.
2. Defines each training row's RUL as that engine's maximum observed cycle minus the row's cycle, then caps training targets at 125 cycles. The cap is an experimental modeling choice.
3. Splits training engines by `unit_number` into disjoint 80/20 training and validation groups using seed 42. Every row from the 80 training engines is used to fit candidate models.
4. Creates one validation sample per held-out engine by reproducibly choosing an available observed cycle in the inclusive 50%-90% lifespan range, strictly before the engine's final cycle (NumPy generator seed 2026). Its target is remaining cycles to the final observed cycle, capped at 125. This matches the one-row-per-engine structure of official test evaluation more closely than scoring every validation row.
5. Compares the existing 300-tree Random Forest, three compact Random Forest configurations (100/16/2, 75/12/4, and 50/10/8 for tree count/depth/minimum leaf size), and `HistGradientBoostingRegressor` by MAE on those 20 validation samples. The final model is selected solely by validation MAE. Median imputation, when needed, is fitted within each training pipeline.
6. Refits the validation-selected model on all official training engines, then evaluates exactly one prediction per test engine using that engine's last observed row and the matching uncapped value from `RUL_FD001.txt`.

The official test report includes MAE, RMSE, and the asymmetric NASA score (sum across engines; lower is better). Underestimates use an exponential scale of 13 cycles and overestimates a scale of 10 cycles. Test labels are reserved for this final evaluation and are not used to select the model.
The evaluation JSON also records the saved pipeline's size in bytes and MiB.

Generated files:

- `models/rul_pipeline.joblib`
- `models/rul_config.json`
- `models/rul_evaluation.json`

This is a simulated-dataset experiment, not evidence of performance on real engines. The 125-cycle cap applies to training labels only; official test RUL values are evaluated as supplied.

### Using the RUL Estimation page

Start the app and choose **RUL Estimation** in the sidebar. The built-in demonstration loads `data/raw/CMAPSSData/test_FD001.txt`; select an engine ID to estimate RUL from its latest observed cycle. The page does not load or use `RUL_FD001.txt` labels.

Alternatively, upload a comma-separated telemetry CSV containing these columns:

```text
unit_number,time_in_cycles,op_setting_1,op_setting_2,op_setting_3,sensor_1,...,sensor_21
```

Engine IDs and cycle numbers must be positive whole numbers. All required measurements must be numeric and finite, and each `(unit_number, time_in_cycles)` pair must be unique. After validation, select an engine; the app predicts from its latest available row and displays the readings and sensor trends across its available cycles. Extra CSV columns are ignored and are not passed to the model.

The estimate is a result from the NASA C-MAPSS FD001 simulation, not a real-world engine guarantee. It does not predict a failure date, and it should not be used as a maintenance or safety decision without validation on suitable real-world data.

### Using the Fleet Health page

Choose **Fleet Health** in the sidebar and use either the built-in FD001 telemetry or upload a CSV with the same required 26-column telemetry schema described above. The app validates the file, identifies the latest available row for each engine, and calls the saved RUL pipeline once for the fleet. The full assessment remains ranked by predicted RUL (lowest first), with the latest cycle and a configurable priority label. Fleet RUL distribution, priority counts, summary KPIs, and a downloadable complete assessment CSV are provided.

The maintenance worklist can be filtered to **All**, **Critical**, **High**, or **Monitor**. Its ranked list shows engine ID, predicted RUL, latest observed cycle, and priority, with a separate CSV export for the current filter. The full-fleet assessment and its CSV export remain available regardless of that filter. Select an engine to review its prediction, priority, latest available cycle, operating settings, sensor readings, a historical predicted-RUL trace, and historical sensor trends. Choose a subset of sensors to plot; the default is three.

The default priority heuristics are **Critical** at or below 20 cycles, **High** above 20 and at or below 50 cycles, and **Monitor** above 50 cycles. Set positive whole-number thresholds from 1 to 1000; the High threshold must be greater than the Critical threshold. Lower predicted RUL maps to a higher priority under these configurable demonstration rules. RUL is the model estimate; priority is a separate threshold heuristic. Neither is a validated safety threshold, a maintenance recommendation, or a guarantee. The historical predicted-RUL trace evaluates each observed row independently with the saved model; it is not a temporal sequence model. Training RUL labels were capped at 125 cycles, so the trace is not an unrestricted remaining-life estimate. Sensor trends are descriptive and do not identify causes of a prediction or failure.

Fleet and individual engine estimates use the latest *available* observation in that engine's input. For uploaded data this may not be the engine's true final cycle. The app does not load official `RUL_FD001.txt` labels for either built-in or uploaded fleet estimates. Predictions and trends should be interpreted only within the NASA C-MAPSS FD001 simulation context; they do not establish performance on real engines.

The historical predicted-RUL trace passes each available row through the saved pipeline as an independent prediction; the estimator is not a temporal sequence model. Rows are sorted by observed cycle, and only operating-setting/sensor columns are used as model inputs. Missing or invalid cycles and duplicate engine-cycle records are rejected by telemetry validation. The 125-cycle training target cap is shown beside the trace, so it must not be interpreted as unrestricted remaining life. A selected engine without telemetry history is handled without indexing an empty table; in normal operation this state is prevented by selecting engines from validated telemetry.

### Persistent fleet snapshots

The Fleet Health page can save an assessment to a local SQLite database. Saving requires an explicit fleet name and form submission. A snapshot contains its UTC save time, fleet name, engine count, summary metrics and priority thresholds, the selected model name, SHA-256 fingerprints of the saved model and configuration (including the active priority thresholds), and one latest-cycle/RUL/priority record per engine. Raw telemetry and sensor readings are not saved.

On Windows, the default database is `%LOCALAPPDATA%\MachineGuard\fleet_history.sqlite3` (normally under the current user's local application data). On other platforms it uses `$XDG_DATA_HOME/MachineGuard/fleet_history.sqlite3`, falling back to `~/.local/share/MachineGuard/fleet_history.sqlite3`. To choose another local path, set `MACHINEGUARD_HISTORY_DB` before starting Streamlit; for example, in PowerShell:

```powershell
$env:MACHINEGUARD_HISTORY_DB = "$env:LOCALAPPDATA\MachineGuard\fleet_history.sqlite3"
streamlit run app.py
```

Snapshot history is shown newest first. Select a saved snapshot to inspect its engine records, or explicitly confirm deletion; deleting a snapshot removes only its summary and saved assessment records, not current telemetry or model files. Two snapshots can be compared for fleet counts, priority summaries, and per-engine predicted-RUL/priority changes. For matching model and configuration fingerprints, a higher later predicted RUL is labelled **Improved** and a lower one **Worsened**; these labels describe model outputs only and do not establish actual mechanical change. If fingerprints differ, common-engine changes are labelled not directly comparable and the UI warns against a like-for-like interpretation. This local history is not encrypted; protect access to the computer and database file accordingly.

Run the app regression, RUL-trace, and temporary-database snapshot tests from the project folder:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

## Installation and execution

Use Python 3.11 or newer. From this folder in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app loads the existing saved model artifacts and does not train either model when launched. Ensure the classifier artifacts, RUL artifacts, and built-in FD001 telemetry file are present in their documented locations. The Streamlit app provides individual classification, batch CSV analysis, model/evaluation information, single-engine RUL estimation, and fleet prioritization. Classifier batch input must include all six listed AI4I feature columns. The classifier training script generates these classifier files:

- `models/machineguard_pipeline.joblib`
- `models/model_config.json`
- `models/evaluation.json`

Do not load Joblib model files from untrusted sources: Joblib uses Python serialization and loading an untrusted artifact can execute code.

## Limitations

- AI4I 2020 is synthetic; the project has no validation on real machines.
- The target is associated with the recorded row, not a future prediction horizon.
- The random row split is not a chronological validation design.
- The threshold maximizes validation F1, which is a project decision rule and not a maintenance-cost optimum.
- Scores are uncalibrated and feature importance is not causal.
- Correlated rows and the dataset's simulator-generated labels may make random-holdout results more favorable than performance on new operating periods or equipment.
- This project is an educational prototype, not a certified industrial safety system.
