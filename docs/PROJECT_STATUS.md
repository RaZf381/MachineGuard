# MachineGuard — Project Status and Agent Handoff

Last updated: 15 December 2026

## Overview

MachineGuard is an educational Streamlit application with two separate predictive-maintenance experiments:

- The AI4I 2020 module classifies failure-associated conditions in a recorded machine row. It does not predict a future failure time.
- The NASA C-MAPSS FD001 module estimates bounded remaining useful life (RUL) and provides an empirical prediction interval using simulated turbofan data.

Neither module establishes performance or safety for real industrial equipment.

## Architecture and technology

- Python with Streamlit for the local web application.
- scikit-learn pipelines, serialized with Joblib, for classification and RUL regression.
- Pandas and NumPy for data preparation and metrics.
- Python standard-library SQLite for local fleet snapshot persistence.
- Streamlit's built-in charts and tables for visualization.
- `unittest` tests, including Streamlit `AppTest`.

The README requires Python 3.11 or newer. `requirements.txt` pins pandas 3.1.2, scikit-learn 1.10.0, joblib 1.6.0, and Streamlit 1.68.0. NumPy is used by the project and is installed as a scikit-learn dependency.

## Implemented functionality

### Failure prediction

- Individual AI4I machine assessment.
- Batch CSV classification with input validation.
- Saved classifier, configuration, and evaluation report.
- The AI4I task is same-record classification on synthetic data, not a future-horizon failure forecast.

### NASA C-MAPSS FD001 RUL

- `train_rul.py` builds and evaluates a regression pipeline from local FD001 data.
- Training engines are separated into disjoint fit, model-selection validation, and calibration groups (60/20/20 for the current 100-engine training set).
- Model selection uses validation MAE. Calibration uses a separate engine group and does not fit or select the estimator.
- RUL predictions and interval endpoints are bounded to 0–125 cycles.
- The split-conformal-style interval uses absolute residuals from 20 calibration engines, with a nominal 90% target.
- The official FD001 test set is reserved for final evaluation.

The interval is an aggregate uncertainty aid, not an individual-engine guarantee. The calibration sample is small, and its truncated observations may differ from final-observation test conditions. The simulator data and possible distribution mismatch limit coverage interpretation and real-world applicability.

### Fleet Health and history

- Built-in FD001 demonstration telemetry and validated telemetry CSV upload.
- Latest-row fleet predictions, configurable priority heuristics, ranking, worklists, charts, and CSV export.
- Per-engine sensor trends and historical predicted-RUL traces. Each trace point is an independent row prediction, not a temporal sequence prediction.
- Persistent SQLite fleet snapshots with summary and per-engine results, inspection, deletion, and comparison. Raw telemetry and sensor readings are not saved.

Priority labels are configurable heuristics, not validated maintenance or safety thresholds. Snapshot prediction changes do not prove mechanical degradation or improvement.

## Latest verified milestone

- Phase 5 Task 3: calibrated RUL prediction intervals.
- Latest reported commit: `e56a52b` — “Add calibrated RUL prediction intervals”.
- The owner-provided Git status showed branch `main` aligned with `origin/main`; untracked `.github/` and `CLAUDE.md` were present. This is a point-in-time report; check Git status before any work.
- The owner reported 26 tests passing after this milestone. These tests have **not** been independently rerun during the session in which this document was created.

## Remaining priorities

1. Check consistency between application behavior, model configuration/evaluation metadata, tests, and documentation as features evolve.
2. Improve engineering quality and reproducibility with focused changes, including test automation where appropriate.
3. Polish the UI/UX without replacing the existing Streamlit architecture.
4. Prepare deployment and competition presentation materials, preserving clear statements of scope and limitations.

Verify the current repository before selecting work; do not assume these priorities are still outstanding.

## Multi-agent handoff

- Treat the current repository as the source of truth. Before work, read the root `AGENTS.md` if present, this status file, relevant implementation and tests, and inspect current Git status and recent commits.
- Preserve existing uncommitted changes. If unexplained changes conflict with the task, stop and ask the owner.
- Keep changes focused, avoid unnecessary dependencies and rewrites, and do not retrain or replace models without a clear reason.
- Run relevant tests when permitted; report only commands actually run and results actually observed. Update this document after meaningful project milestones.
- The owner controls Git commits, pushes, remote configuration, and repository visibility. Do not commit, push, change remotes, force-push, or rewrite history. Provide commands for the owner to run when needed.
- Never add datasets, credentials, environment files, local databases, or generated temporary files to Git unless the owner explicitly approves them.
