<div align="center">
  <img src="docs/visuals/hero.svg" alt="MachineGuard — industrial machine health and fleet insights" width="100%" />
  <p>
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
    <img src="https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
    <img src="https://img.shields.io/badge/Project-Educational%20prototype-16866B" alt="Educational prototype" />
  </p>
  <strong>Industrial failure assessment and simulated engine life estimation</strong>
  <p><a href="#quick-start">Quick start</a> · <a href="#features">Features</a> · <a href="#system-architecture">Architecture</a> · <a href="#model-evaluation">Evaluation</a> · <a href="docs/PROJECT_GUIDE.md">Technical guide</a></p>
</div>

## Overview

MachineGuard is a local-first Streamlit prototype for exploring machine operating measurements and prioritizing simulated engine investigations. It combines two independent scikit-learn workflows: AI4I same-record failure classification and NASA C-MAPSS FD001 remaining useful life (RUL) estimation.

## Features

| Workspace | What you can do |
|---|---|
| System Overview | Explore the project and saved model results. |
| Individual Assessment | Enter operating measurements and inspect a classification score and decision. |
| Batch CSV Analysis | Validate and score multiple AI4I-style records. |
| RUL Estimation | Select an engine or upload telemetry to inspect bounded RUL estimates and intervals. |
| Fleet Health | Rank engines, filter worklists, inspect telemetry, compare local snapshots and export reports. |
| Model Information | Review methodology, evaluation and limitations in the app. |

## System architecture

<img src="docs/visuals/architecture.svg" alt="Measurements pass through validation and saved pipelines to Streamlit reports" width="100%" />

The classifier and RUL regressor use separate inputs and saved pipelines. The app loads artifacts for inference without retraining. Fleet priorities apply configurable demonstration thresholds to predicted RUL. Local snapshots store assessment summaries in SQLite.

## Quick start

Requires Python 3.11 or newer. From the repository folder:

**Windows PowerShell**

~~~powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

**macOS / Linux**

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

Open the local URL printed by Streamlit, usually http://localhost:8501. Saved models and built-in FD001 demo telemetry are included. Training datasets are downloaded separately only when retraining.

## Model evaluation

| Workflow | Evaluation design | Saved report |
|---|---|---|
| AI4I classification | Stratified random row holdout, validation-selected model and F1 threshold | [Evaluation JSON](models/evaluation.json) |
| FD001 RUL | Engine-disjoint fit, validation and calibration groups, official test evaluation | [RUL evaluation JSON](models/rul_evaluation.json) |

The AI4I saved test report records precision **0.712**, recall **0.824**, F1 **0.764**, ROC-AUC **0.964** and average precision **0.827**. These are synthetic-data random-holdout results. See the reports for full precision, confusion matrix and RUL metrics.

## Interpretation and limitations

- AI4I classifies the failure label associated with the current synthetic record. It does not forecast a future breakdown. Scores are not calibrated real-world probabilities.
- FD001 uses simulated turbofan trajectories. RUL targets and displayed estimates are capped at 125 cycles. Intervals are calibrated on 20 separate engines and depend on sampling assumptions. They do not guarantee coverage for an individual engine.
- Fleet priorities are demonstration rules. Sensor trends and feature importance do not establish causation.
- This educational prototype is not validated for industrial safety or maintenance decisions.

## Project structure

~~~text
app.py                     Streamlit application
fleet_history.py           Local snapshot storage and comparisons
rul_uncertainty.py         Bounded interval calculations
train_baseline.py          AI4I training and evaluation
train_rul.py               FD001 training and evaluation
models/                    Saved pipelines, configurations and reports
data/raw/CMAPSSData/       Built-in FD001 demo telemetry
assets/                    Interface imagery
docs/                      Technical guide and project status
tests/                     Automated regression tests
~~~

## Testing

~~~bash
python -m unittest discover -s tests -p "test_*.py" -v
~~~

## Data and reproducibility

- [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i) — synthetic data, CC BY 4.0.
- [NASA Prognostics Center of Excellence data repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) — C-MAPSS simulation data.

Raw training files are excluded from Git. The [technical guide](docs/PROJECT_GUIDE.md) explains required files, features, split procedures, metrics, exports, snapshot storage and optional deployment. Retraining uses `python train_baseline.py` or `python train_rul.py` after obtaining the relevant datasets.

## Further reading

- [Project status](docs/PROJECT_STATUS.md)
- [Detailed project guide](docs/PROJECT_GUIDE.md)
- [Classifier configuration](models/model_config.json)
- [RUL configuration](models/rul_config.json)
