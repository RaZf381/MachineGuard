"""Train and evaluate a capped-RUL regression baseline on NASA C-MAPSS FD001."""

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "raw" / "CMAPSSData"
MODEL_DIR = BASE_DIR / "models"
RANDOM_SEED = 42
VALIDATION_TRUNCATION_SEED = 2026
VALIDATION_TRUNCATION_FRACTION_RANGE = (0.5, 0.9)
RUL_CAP = 125

COLUMNS = [
    "unit_number",
    "time_in_cycles",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{number}" for number in range(1, 22)]
FEATURE_COLUMNS = COLUMNS[2:]
SPLIT_STRATEGY = (
    "80/20 split of distinct training unit_number values using "
    "train_test_split(random_state=42); no engine is shared between groups."
)
VALIDATION_SAMPLING_METHOD = (
    "For each validation engine, uniformly sample one available observed cycle "
    "whose fraction of that engine's final cycle is within the inclusive "
    "50%-90% range, strictly before its final cycle."
)
NASA_SCORE_DEFINITION = (
    "For error d=prediction-actual: expm1(-d/13) when d<0, otherwise "
    "expm1(d/10); reported NASA score is the sum over test engines "
    "(lower is better)."
)


def read_engine_file(path):
    """Read one headerless FD001 engine file and validate its numeric data."""
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file was not found: {path}")

    try:
        frame = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=COLUMNS,
            on_bad_lines="error",
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"Could not parse FD001 data file {path}: {error}") from error

    if frame.empty:
        raise ValueError(f"FD001 data file is empty: {path}")

    numeric = pd.DataFrame(index=frame.index)
    for column in COLUMNS:
        converted = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & converted.isna()
        if invalid.any():
            examples = frame.loc[invalid, column].head(3).tolist()
            raise ValueError(
                f"Non-numeric values in {path.name}, column {column}: {examples}"
            )
        numeric[column] = converted

    for column in ("unit_number", "time_in_cycles"):
        if numeric[column].isna().any():
            raise ValueError(
                f"{path.name} has missing {column} values; engine grouping "
                "and cycle ordering require these values."
            )
        if (numeric[column] <= 0).any():
            raise ValueError(f"{path.name} contains non-positive {column} values.")
        if not np.equal(numeric[column], np.floor(numeric[column])).all():
            raise ValueError(f"{path.name} contains non-integer {column} values.")

    values = numeric.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError(f"{path.name} contains infinite values.")
    if numeric.duplicated(["unit_number", "time_in_cycles"]).any():
        raise ValueError(
            f"{path.name} contains duplicate unit_number/time_in_cycles rows."
        )
    return numeric


def read_test_rul(path):
    """Read the official one-value-per-test-engine RUL file."""
    if not path.is_file():
        raise FileNotFoundError(f"Required ground-truth file was not found: {path}")

    try:
        frame = pd.read_csv(
            path,
            sep=r"\s+",
            header=None,
            names=["RUL"],
            on_bad_lines="error",
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise ValueError(f"Could not parse RUL file {path}: {error}") from error

    if frame.empty:
        raise ValueError(f"RUL ground-truth file is empty: {path}")

    targets = pd.to_numeric(frame["RUL"], errors="coerce")
    if targets.isna().any() or not np.isfinite(targets.to_numpy(dtype=float)).all():
        raise ValueError(f"{path.name} contains missing or invalid RUL values.")
    if (targets < 0).any():
        raise ValueError(f"{path.name} contains negative RUL values.")
    if not np.equal(targets, np.floor(targets)).all():
        raise ValueError(f"{path.name} contains non-integer RUL values.")
    return targets.astype(int)


def make_regression_pipeline(regressor):
    """Impute missing sensor values using medians learned from fit data only."""
    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("regressor", regressor),
        ]
    )


def make_models():
    """Return the baseline and compact forest candidates plus HistGradientBoosting."""
    return {
        "RandomForestRegressor_baseline": RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "RandomForestRegressor_compact_100_depth16_leaf2": RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "RandomForestRegressor_compact_75_depth12_leaf4": RandomForestRegressor(
            n_estimators=75,
            max_depth=12,
            min_samples_leaf=4,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "RandomForestRegressor_compact_50_depth10_leaf8": RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            min_samples_leaf=8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=200,
            random_state=RANDOM_SEED,
            early_stopping=False,
        ),
    }


def nasa_score(actual, predicted):
    """Compute the asymmetric NASA score; underestimates use the 13-cycle scale."""
    errors = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    penalties = np.where(errors < 0, np.expm1(-errors / 13.0), np.expm1(errors / 10.0))
    return float(np.sum(penalties))


def package_versions():
    """Return versions of the runtime packages used by this script."""
    packages = {}
    for package in ("numpy", "pandas", "scikit-learn", "joblib"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "unknown"
    return {"python": platform.python_version(), **packages}


def main():
    train_path = DATA_DIR / "train_FD001.txt"
    test_path = DATA_DIR / "test_FD001.txt"
    rul_path = DATA_DIR / "RUL_FD001.txt"

    train_data = read_engine_file(train_path)
    test_data = read_engine_file(test_path)
    official_test_rul = read_test_rul(rul_path)
    raw_train_shape = train_data.shape
    raw_test_shape = test_data.shape

    train_engine_ids = sorted(train_data["unit_number"].unique().tolist())
    if len(train_engine_ids) < 2:
        raise ValueError("At least two training engines are required for a split.")

    train_ids, validation_ids = train_test_split(
        train_engine_ids,
        test_size=0.2,
        random_state=RANDOM_SEED,
    )
    train_ids = sorted(train_ids)
    validation_ids = sorted(validation_ids)

    if set(train_ids).intersection(validation_ids):
        raise RuntimeError("Training/validation engine split contains overlapping IDs.")

    last_train_cycles = train_data.groupby("unit_number")["time_in_cycles"].transform(
        "max"
    )
    train_data["RUL"] = last_train_cycles - train_data["time_in_cycles"]
    train_data["RUL_capped"] = train_data["RUL"].clip(upper=RUL_CAP)
    train_rows = train_data[train_data["unit_number"].isin(train_ids)]

    truncation_rng = np.random.default_rng(VALIDATION_TRUNCATION_SEED)
    validation_sample_indices = []
    validation_sample_details = []
    minimum_fraction, maximum_fraction = VALIDATION_TRUNCATION_FRACTION_RANGE
    for engine_id in validation_ids:
        engine_rows = train_data[train_data["unit_number"] == engine_id]
        final_cycle = int(engine_rows["time_in_cycles"].max())
        cycle_fractions = engine_rows["time_in_cycles"] / final_cycle
        eligible_rows = engine_rows[
            (cycle_fractions >= minimum_fraction)
            & (cycle_fractions <= maximum_fraction)
            & (engine_rows["time_in_cycles"] < final_cycle)
        ].sort_values("time_in_cycles")
        if eligible_rows.empty:
            raise ValueError(
                f"Validation engine {engine_id} has no observed cycles in the "
                f"{minimum_fraction:.0%}-{maximum_fraction:.0%} truncation range."
            )

        selected_index = int(
            truncation_rng.choice(eligible_rows.index.to_numpy())
        )
        selected_row = train_data.loc[selected_index]
        selected_cycle = int(selected_row["time_in_cycles"])
        remaining_cycles = final_cycle - selected_cycle
        validation_sample_indices.append(selected_index)
        validation_sample_details.append(
            {
                "unit_number": int(engine_id),
                "selected_cycle": selected_cycle,
                "engine_final_cycle": final_cycle,
                "truncation_fraction": selected_cycle / final_cycle,
                "validation_rul_target_capped": min(remaining_cycles, RUL_CAP),
            }
        )

    validation_rows = (
        train_data.loc[validation_sample_indices]
        .sort_values("unit_number")
        .reset_index(drop=True)
    )
    if len(validation_rows) != len(validation_ids):
        raise RuntimeError(
            "Validation sampling must produce exactly one row per validation engine."
        )
    if set(validation_rows["unit_number"].astype(int)) != set(validation_ids):
        raise RuntimeError("Validation samples do not match the held-out engine IDs.")

    test_engine_ids = sorted(test_data["unit_number"].unique().tolist())
    expected_test_ids = list(range(1, len(test_engine_ids) + 1))
    if test_engine_ids != expected_test_ids:
        raise ValueError(
            "FD001 test unit numbers must be 1..N so official RUL rows can be "
            "matched by ascending unit_number."
        )
    if len(test_engine_ids) != len(official_test_rul):
        raise ValueError(
            "The number of official RUL labels does not match the number of "
            f"test engines ({len(official_test_rul)} labels, "
            f"{len(test_engine_ids)} engines)."
        )

    test_last_rows = (
        test_data.sort_values(["unit_number", "time_in_cycles"])
        .groupby("unit_number", sort=True, as_index=False)
        .tail(1)
        .sort_values("unit_number")
        .reset_index(drop=True)
    )
    if len(test_last_rows) != len(test_engine_ids):
        raise RuntimeError("Could not produce exactly one final row per test engine.")

    train_missing = int(train_rows[FEATURE_COLUMNS].isna().sum().sum())
    validation_missing = int(validation_rows[FEATURE_COLUMNS].isna().sum().sum())
    test_missing = int(test_last_rows[FEATURE_COLUMNS].isna().sum().sum())
    print("Dataset shapes:")
    print(f"  Raw training (assigned columns): {raw_train_shape}")
    print(f"  Raw official test (assigned columns): {raw_test_shape}")
    print(f"  Official test RUL labels: {official_test_rul.shape}")
    print(f"  Feature count: {len(FEATURE_COLUMNS)}")
    print(f"  Last-observation test matrix: {test_last_rows[FEATURE_COLUMNS].shape}")
    print("\nEngine split:")
    print(f"  Training engines: {len(train_ids)}")
    print(f"  Validation engines: {len(validation_ids)}")
    print(f"  Validation samples: {len(validation_rows)}")
    print(
        "  Training/validation engine overlap: "
        f"{len(set(train_ids).intersection(validation_ids))}"
    )
    print(f"  Official test engines: {len(test_engine_ids)}")
    print(
        "  Missing feature values (train/validation/test last rows): "
        f"{train_missing}/{validation_missing}/{test_missing}; "
        "the pipeline imputes medians learned on its fit data."
    )

    X_train = train_rows[FEATURE_COLUMNS]
    y_train = train_rows["RUL_capped"]
    X_validation = validation_rows[FEATURE_COLUMNS]
    y_validation = validation_rows["RUL_capped"]

    validation_results = []
    for name, regressor in make_models().items():
        pipeline = make_regression_pipeline(regressor)
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_validation)
        mae = float(mean_absolute_error(y_validation, predictions))
        validation_results.append(
            {
                "model_name": name,
                "validation_mae": mae,
                "pipeline": pipeline,
            }
        )
        print(f"{name}: validation MAE = {mae:.4f} cycles")

    validation_results.sort(key=lambda result: result["validation_mae"])
    selected_result = validation_results[0]
    selected_name = selected_result["model_name"]
    selected_mae = selected_result["validation_mae"]
    print(f"\nSelected model by validation MAE: {selected_name}")

    # Refit the selected model on all official training engines after selection.
    final_pipeline = make_regression_pipeline(make_models()[selected_name])
    final_pipeline.fit(train_data[FEATURE_COLUMNS], train_data["RUL_capped"])
    test_predictions = final_pipeline.predict(test_last_rows[FEATURE_COLUMNS])
    actual_test_rul = official_test_rul.to_numpy(dtype=float)
    if len(test_predictions) != len(actual_test_rul):
        raise RuntimeError(
            "Official test evaluation must have one prediction per RUL label."
        )

    errors = test_predictions - actual_test_rul
    test_mae = float(mean_absolute_error(actual_test_rul, test_predictions))
    test_rmse = float(np.sqrt(mean_squared_error(actual_test_rul, test_predictions)))
    test_nasa_score = nasa_score(actual_test_rul, test_predictions)
    test_nasa_score_mean = test_nasa_score / len(actual_test_rul)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "rul_pipeline.joblib"
    joblib.dump(final_pipeline, model_path)
    model_size_bytes = model_path.stat().st_size
    model_size_mib = model_size_bytes / (1024 * 1024)

    print("\n--- OFFICIAL FD001 TEST RESULTS ---")
    print(f"Predictions / test engines: {len(test_predictions)} / {len(test_engine_ids)}")
    print(f"MAE: {test_mae:.4f} cycles")
    print(f"RMSE: {test_rmse:.4f} cycles")
    print(f"NASA score (sum; lower is better): {test_nasa_score:.4f}")
    print(f"NASA score (mean per engine): {test_nasa_score_mean:.4f}")
    print(f"Saved model size: {model_size_mib:.2f} MiB ({model_size_bytes:,} bytes)")
    print(
        "\nEvaluation: validation MAE selected the model using disjoint training "
        "engines. The selected model was then refit on all official training "
        "engines. Final metrics compare one prediction from each test engine's "
        "last observed cycle with its corresponding uncapped RUL_FD001.txt label. "
        "Training targets are capped at 125 cycles; this is an experimental "
        "choice, not a physical limit."
    )

    comparison = [
        {
            "model_name": result["model_name"],
            "validation_mae": result["validation_mae"],
            "model_parameters": result["pipeline"].named_steps[
                "regressor"
            ].get_params(deep=False),
        }
        for result in validation_results
    ]
    config = {
        "dataset": "NASA C-MAPSS FD001",
        "target": "remaining useful life (RUL) in cycles",
        "training_target_definition": (
            "max observed time_in_cycles for the engine minus current "
            "time_in_cycles"
        ),
        "training_target_cap_cycles": RUL_CAP,
        "test_target": (
            "uncapped official RUL_FD001.txt value at the end of each test "
            "engine's observed sequence"
        ),
        "input_features": FEATURE_COLUMNS,
        "excluded_input_features": ["unit_number", "time_in_cycles"],
        "missing_value_handling": (
            "Median imputation in a scikit-learn pipeline, fitted only on each "
            "model's training data."
        ),
        "split_strategy": SPLIT_STRATEGY,
        "random_seed": RANDOM_SEED,
        "validation_sampling_method": VALIDATION_SAMPLING_METHOD,
        "validation_truncation_seed": VALIDATION_TRUNCATION_SEED,
        "validation_engine_count": len(validation_ids),
        "validation_sample_count": len(validation_rows),
        "validation_truncation_fraction_range": {
            "minimum_inclusive": minimum_fraction,
            "maximum_inclusive": maximum_fraction,
        },
        "validation_samples": validation_sample_details,
        "selected_model": selected_name,
        "selected_model_parameters": final_pipeline.named_steps[
            "regressor"
        ].get_params(deep=False),
        "selected_model_validation_mae_cycles": selected_mae,
        "final_fit": "Selected model refit on all official FD001 training engines.",
    }
    evaluation = {
        "dataset": "NASA C-MAPSS FD001",
        "raw_shapes": {
            "training_rows": int(raw_train_shape[0]),
            "training_columns": int(raw_train_shape[1]),
            "official_test_rows": int(raw_test_shape[0]),
            "official_test_columns": int(raw_test_shape[1]),
            "official_test_rul_labels": int(len(official_test_rul)),
            "test_engines_evaluated": int(len(test_engine_ids)),
            "test_predictions": int(len(test_predictions)),
            "input_features": len(FEATURE_COLUMNS),
        },
        "engine_counts": {
            "training_split": len(train_ids),
            "validation_split": len(validation_ids),
            "official_test": len(test_engine_ids),
        },
        "engine_split": {
            "training_engine_ids": train_ids,
            "validation_engine_ids": validation_ids,
            "overlap_count": len(set(train_ids).intersection(validation_ids)),
        },
        "row_counts": {
            "training_split": int(len(train_rows)),
            "validation_split": int(len(validation_rows)),
            "official_training_total": int(len(train_data)),
        },
        "missing_feature_values": {
            "training_split": train_missing,
            "validation_split": validation_missing,
            "test_last_observations": test_missing,
        },
        "training_target_cap_cycles": RUL_CAP,
        "split_strategy": SPLIT_STRATEGY,
        "random_seed": RANDOM_SEED,
        "training_validation_engine_overlap_count": len(
            set(train_ids).intersection(validation_ids)
        ),
        "validation_sampling": {
            "method": VALIDATION_SAMPLING_METHOD,
            "seed": VALIDATION_TRUNCATION_SEED,
            "validation_engine_count": len(validation_ids),
            "sample_count": len(validation_rows),
            "truncation_fraction_range": {
                "minimum_inclusive": minimum_fraction,
                "maximum_inclusive": maximum_fraction,
            },
            "sampled_engines": validation_sample_details,
        },
        "validation_model_comparison": comparison,
        "selected_model": selected_name,
        "selected_model_validation_mae_cycles": selected_mae,
        "model_artifact_size_bytes": model_size_bytes,
        "model_artifact_size_mib": model_size_mib,
        "official_test_metrics": {
            "mae_cycles": test_mae,
            "rmse_cycles": test_rmse,
            "nasa_score_sum": test_nasa_score,
            "nasa_score_mean_per_engine": test_nasa_score_mean,
            "nasa_score_definition": NASA_SCORE_DEFINITION,
            "nasa_score_direction": "lower is better",
            "mean_prediction_error_cycles": float(np.mean(errors)),
        },
        "evaluation_notes": [
            "Model selection used validation MAE only; official test labels were not used for selection.",
            "The test input is the final observed row for each engine, ordered by unit_number to match the official RUL file.",
            "Training RUL labels are capped at 125 cycles; official test labels remain uncapped.",
            "This is a simulated C-MAPSS FD001 benchmark and does not establish performance on real engines.",
        ],
        "package_versions": package_versions(),
    }

    (MODEL_DIR / "rul_config.json").write_text(
        json.dumps(config, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (MODEL_DIR / "rul_evaluation.json").write_text(
        json.dumps(evaluation, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\nSaved RUL pipeline, config, and evaluation under: {MODEL_DIR}")


if __name__ == "__main__":
    main()
