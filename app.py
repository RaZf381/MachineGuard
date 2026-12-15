"""Local Streamlit interface for the MachineGuard baseline model."""

import io
import json
import math
from pathlib import Path
import sqlite3

import fleet_history
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from rul_uncertainty import bounded_intervals


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "machineguard_pipeline.joblib"
CONFIG_PATH = BASE_DIR / "models" / "model_config.json"
EVALUATION_PATH = BASE_DIR / "models" / "evaluation.json"
RUL_MODEL_PATH = BASE_DIR / "models" / "rul_pipeline.joblib"
RUL_CONFIG_PATH = BASE_DIR / "models" / "rul_config.json"
FD001_TEST_PATH = BASE_DIR / "data" / "raw" / "CMAPSSData" / "test_FD001.txt"
EXPECTED_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURES = EXPECTED_FEATURES[1:]
REQUIRED_CONFIG_FIELDS = {
    "model_name",
    "threshold",
    "threshold_selection_rule",
    "dataset",
    "target",
    "input_features",
    "random_state",
    "split_strategy",
}
REQUIRED_EVALUATION_FIELDS = {
    "model_name",
    "dataset",
    "target",
    "record_counts",
    "class_distribution",
    "validation_average_precision",
    "selected_threshold",
    "threshold_selection_rule",
    "validation_f1",
    "test_metrics",
    "confusion_matrix",
    "feature_importance",
    "random_seed",
    "split_strategy",
}
RUL_COLUMNS = [
    "unit_number",
    "time_in_cycles",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
] + [f"sensor_{number}" for number in range(1, 22)]
RUL_FEATURE_COLUMNS = RUL_COLUMNS[2:]
RUL_OPERATING_COLUMNS = RUL_COLUMNS[2:5]
RUL_SENSOR_COLUMNS = RUL_COLUMNS[5:]


def validate_artifacts(model, config, evaluation):
    """Check artifact metadata and model input schema before prediction."""
    missing_config = REQUIRED_CONFIG_FIELDS - set(config)
    missing_evaluation = REQUIRED_EVALUATION_FIELDS - set(evaluation)
    if missing_config:
        raise ValueError(f"Model configuration is missing: {sorted(missing_config)}")
    if missing_evaluation:
        raise ValueError(f"Evaluation report is missing: {sorted(missing_evaluation)}")
    if config["input_features"] != EXPECTED_FEATURES:
        raise ValueError("Configured input features do not match this app's feature schema.")
    if config["model_name"] != evaluation["model_name"]:
        raise ValueError("The saved model configuration and evaluation report do not match.")
    if config["dataset"] != evaluation["dataset"]:
        raise ValueError("The dataset names in the model artifacts do not match.")
    if config["target"] != evaluation["target"]:
        raise ValueError("The target names in the model artifacts do not match.")
    if not math.isfinite(float(config["threshold"])) or not 0 <= float(config["threshold"]) <= 1:
        raise ValueError("The configured classification threshold is invalid.")
    if not math.isclose(
        float(config["threshold"]), float(evaluation["selected_threshold"]), rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("The configured threshold and evaluation report do not match.")
    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model does not support score output.")
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is None or list(model_features) != EXPECTED_FEATURES:
        raise ValueError("The saved model input schema does not match the application.")
    required_metrics = {"precision", "recall", "f1", "roc_auc", "average_precision"}
    if required_metrics - set(evaluation["test_metrics"]):
        raise ValueError("The evaluation report is missing one or more test metrics.")


@st.cache_resource
def load_artifacts():
    missing = [path.name for path in (MODEL_PATH, CONFIG_PATH, EVALUATION_PATH) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required model files are missing: " + ", ".join(missing)
            + ". Run `python train_baseline.py` from the project folder first."
        )
    model = joblib.load(MODEL_PATH)
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)
    with EVALUATION_PATH.open("r", encoding="utf-8") as file:
        evaluation = json.load(file)
    validate_artifacts(model, config, evaluation)
    return model, config, evaluation


def validate_machine_data(data, input_features):
    """Apply the same column, category, numeric, and finite-value checks to both inputs."""
    if not isinstance(data, pd.DataFrame):
        return None, "Input data could not be read as a table."
    if data.empty:
        return None, "No machine records were provided."

    missing_columns = [column for column in input_features if column not in data.columns]
    if missing_columns:
        return None, "Missing required columns: " + ", ".join(missing_columns)

    machine_data = data[input_features].copy()
    for column in NUMERIC_FEATURES:
        machine_data[column] = pd.to_numeric(machine_data[column], errors="coerce")
    machine_data["Type"] = machine_data["Type"].astype("string").str.strip()

    if machine_data.isna().any().any():
        return None, "Some required values are blank or not valid numbers. Check the input and try again."
    if not machine_data["Type"].isin(["L", "M", "H"]).all():
        return None, "Machine Type must be L, M, or H."
    if not all(
        math.isfinite(float(value))
        for column in NUMERIC_FEATURES
        for value in machine_data[column]
    ):
        return None, "Numeric measurements must be finite values."

    return machine_data, None


def assess_machine(model, threshold, data):
    scores = model.predict_proba(data)[:, 1]
    predictions = (scores >= threshold).astype(int)
    return scores, predictions


def validate_rul_telemetry(data):
    """Validate an engine telemetry table and return only the required fields."""
    if not isinstance(data, pd.DataFrame):
        return None, "Telemetry could not be read as a table."
    if data.empty:
        return None, "The telemetry table is empty."

    missing_columns = [column for column in RUL_COLUMNS if column not in data.columns]
    if missing_columns:
        return None, "Missing required columns: " + ", ".join(missing_columns)

    telemetry = data[RUL_COLUMNS].copy()
    for column in RUL_COLUMNS:
        telemetry[column] = pd.to_numeric(telemetry[column], errors="coerce")

    missing_values = telemetry.columns[telemetry.isna().any()].tolist()
    if missing_values:
        return None, (
            "Missing or non-numeric values in required columns: "
            + ", ".join(missing_values)
        )
    if not np.isfinite(telemetry.to_numpy(dtype=float)).all():
        return None, "Telemetry values must all be finite numbers."

    identifiers = telemetry[["unit_number", "time_in_cycles"]].to_numpy(dtype=float)
    if not np.equal(identifiers, np.floor(identifiers)).all():
        return None, "Engine IDs and cycle numbers must be whole numbers."
    if (identifiers <= 0).any():
        return None, "Engine IDs and cycle numbers must be positive."

    duplicate_rows = telemetry.duplicated(
        subset=["unit_number", "time_in_cycles"]
    )
    if duplicate_rows.any():
        return None, (
            "Duplicate engine-cycle rows found: "
            f"{int(duplicate_rows.sum())}. Remove duplicates and try again."
        )
    return telemetry, None


def validate_rul_artifacts(model, config):
    """Check that the saved RUL pipeline matches the telemetry feature schema."""
    required_fields = {
        "dataset",
        "input_features",
        "excluded_input_features",
        "training_target_cap_cycles",
        "selected_model",
        "prediction_interval",
    }
    missing_fields = required_fields - set(config)
    if missing_fields:
        raise ValueError(
            f"RUL configuration is missing: {sorted(missing_fields)}"
        )
    if config["dataset"] != "NASA C-MAPSS FD001":
        raise ValueError("The saved RUL model is not configured for FD001.")
    if config["input_features"] != RUL_FEATURE_COLUMNS:
        raise ValueError("RUL model features do not match the telemetry schema.")
    if config["excluded_input_features"] != ["unit_number", "time_in_cycles"]:
        raise ValueError("RUL configuration has an unexpected excluded-feature schema.")
    interval = config["prediction_interval"]
    interval_fields = {"method", "nominal_coverage", "radius_cycles", "lower_bound_cycles", "upper_bound_cycles"}
    if not isinstance(interval, dict) or interval_fields - set(interval):
        raise ValueError("RUL configuration has incomplete prediction-interval settings.")
    cap = float(config["training_target_cap_cycles"])
    if cap <= 0 or float(interval["lower_bound_cycles"]) != 0 or float(interval["upper_bound_cycles"]) != cap:
        raise ValueError("Prediction interval bounds must match the configured RUL cap.")
    if not math.isfinite(float(interval["radius_cycles"])) or float(interval["radius_cycles"]) < 0:
        raise ValueError("Configured prediction-interval radius is invalid.")
    if not callable(getattr(model, "predict", None)):
        raise ValueError("The saved RUL pipeline does not support predictions.")

    model_features = getattr(model, "feature_names_in_", None)
    if model_features is not None and list(model_features) != RUL_FEATURE_COLUMNS:
        raise ValueError("Saved RUL pipeline input columns do not match its config.")
    model_feature_count = getattr(model, "n_features_in_", None)
    if model_feature_count is not None and model_feature_count != len(RUL_FEATURE_COLUMNS):
        raise ValueError("Saved RUL pipeline expects an unexpected number of features.")


@st.cache_resource
def load_rul_artifacts():
    missing = [
        path.name
        for path in (RUL_MODEL_PATH, RUL_CONFIG_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required RUL artifacts are missing: " + ", ".join(missing)
        )

    model = joblib.load(RUL_MODEL_PATH)
    with RUL_CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = json.load(file)
    validate_rul_artifacts(model, config)
    return model, config


@st.cache_data
def load_builtin_fd001_test():
    """Load built-in test telemetry only; official RUL labels are not read."""
    if not FD001_TEST_PATH.is_file():
        raise FileNotFoundError(
            f"Built-in FD001 telemetry was not found: {FD001_TEST_PATH}"
        )
    try:
        data = pd.read_csv(
            FD001_TEST_PATH,
            sep=r"\s+",
            header=None,
            names=RUL_COLUMNS,
            on_bad_lines="error",
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not parse built-in FD001 telemetry: {error}") from error

    telemetry, error = validate_rul_telemetry(data)
    if error:
        raise ValueError(f"Built-in FD001 telemetry is invalid: {error}")
    return telemetry


def render_rul_estimation():
    """Render the independent NASA C-MAPSS FD001 estimation workflow."""
    st.header("RUL Estimation")
    st.write(
        "Estimate remaining useful life from one engine's latest available "
        "telemetry row. Choose the built-in FD001 demonstration data or upload "
        "a CSV containing engine-cycle measurements."
    )
    st.warning(
        "This estimate comes from a model trained on the simulated NASA "
        "C-MAPSS FD001 dataset. It is not a real-world engine guarantee."
    )

    try:
        model, config = load_rul_artifacts()
    except (FileNotFoundError, OSError, ValueError) as error:
        st.error(f"Could not load the saved FD001 RUL model: {error}")
        return

    input_method = st.radio(
        "Telemetry source",
        ["Built-in FD001 demonstration", "Upload telemetry CSV"],
        key="rul_input_method",
    )

    telemetry = None
    if input_method == "Built-in FD001 demonstration":
        try:
            telemetry = load_builtin_fd001_test()
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Could not load built-in FD001 telemetry: {error}")
            return
        st.caption(
            "Demonstration inputs are the FD001 test telemetry rows. "
            "Official RUL labels are not loaded or used by this page."
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload engine telemetry CSV",
            type=["csv"],
            key="rul_telemetry_csv",
        )
        if uploaded_file is None:
            st.info("Upload a telemetry CSV to continue.")
            return
        if not uploaded_file.getvalue():
            st.error("The uploaded CSV is empty.")
            return
        try:
            uploaded_data = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
        ) as error:
            st.error(f"Could not read the uploaded file as a CSV: {error}")
            return

        telemetry, error = validate_rul_telemetry(uploaded_data)
        if error:
            st.error(error)
            return

    engine_ids = sorted(telemetry["unit_number"].astype(int).unique().tolist())
    engine_id = st.selectbox("Engine ID", engine_ids, key="rul_engine_id")
    engine_rows = (
        telemetry[telemetry["unit_number"] == engine_id]
        .sort_values("time_in_cycles")
        .reset_index(drop=True)
    )
    latest_row = engine_rows.iloc[[-1]]
    latest_cycle = int(latest_row.iloc[0]["time_in_cycles"])
    predicted_values, lower_values, upper_values = bounded_intervals(
        model.predict(latest_row[RUL_FEATURE_COLUMNS]),
        config["prediction_interval"]["radius_cycles"],
        0,
        config["training_target_cap_cycles"],
    )
    predicted_rul, lower_rul, upper_rul = map(float, (predicted_values[0], lower_values[0], upper_values[0]))

    st.subheader("Estimate")
    engine_metric, cycle_metric, rul_metric = st.columns(3)
    engine_metric.metric("Engine ID", engine_id)
    cycle_metric.metric("Latest observed cycle", latest_cycle)
    rul_metric.metric("Predicted remaining useful life", f"{predicted_rul:.1f} cycles")
    st.caption(
        f"Model: {config['selected_model']}. Training RUL labels were capped "
        f"at {config['training_target_cap_cycles']} cycles."
    )
    interval = config["prediction_interval"]
    st.metric("Conformal-style interval", f"[{lower_rul:.1f}, {upper_rul:.1f}] cycles")
    st.info(
        f"Nominal {interval['nominal_coverage']:.0%} split conformal-style interval, "
        f"calibrated with {interval['calibration_engine_count']} separate training engines. "
        f"Calibration radius: ±{interval['radius_cycles']:.1f} cycles "
        f"(finite-sample rank {interval['quantile_rank_one_based']}). "
        "Coverage is an aggregate calibration target under exchangeability assumptions, "
        "not an individual-engine confidence guarantee; only 20 calibration engines are available."
    )

    readings = latest_row.iloc[0][RUL_OPERATING_COLUMNS + RUL_SENSOR_COLUMNS]
    readings_table = pd.DataFrame(
        {"Measurement": readings.index, "Latest reading": readings.values}
    )
    st.subheader("Operating settings and sensor readings")
    st.dataframe(readings_table, width="stretch", hide_index=True)

    st.subheader("Sensor trends across available cycles")
    st.line_chart(
        engine_rows.set_index("time_in_cycles")[RUL_SENSOR_COLUMNS],
        width="stretch",
        height=420,
    )
    st.caption(
        f"Showing {len(engine_rows)} available cycles for engine {engine_id}; "
        "each line represents one sensor."
    )


def assess_fleet(model, telemetry, critical_threshold, high_threshold, prediction_interval=None):
    """Return one threshold-prioritized prediction for each engine."""
    if critical_threshold < 1 or high_threshold <= critical_threshold:
        return None, "High-priority threshold must be greater than the positive critical threshold."
    if telemetry.empty:
        return None, "No engine telemetry records were provided."

    latest_rows = (
        telemetry.sort_values(["unit_number", "time_in_cycles"])
        .groupby("unit_number", sort=True, as_index=False)
        .tail(1)
        .sort_values("unit_number")
        .reset_index(drop=True)
    )
    if latest_rows.empty:
        return None, "No engines were found in the telemetry data."

    raw_predictions = np.asarray(model.predict(latest_rows[RUL_FEATURE_COLUMNS]), dtype=float)
    cap = float(prediction_interval["upper_bound_cycles"]) if prediction_interval else 125.0
    radius = float(prediction_interval["radius_cycles"]) if prediction_interval else 0.0
    predictions, lower, upper = bounded_intervals(raw_predictions, radius, 0, cap)
    if len(predictions) != len(latest_rows) or not np.isfinite(predictions).all():
        raise ValueError("The RUL model returned invalid fleet predictions.")

    assessment = pd.DataFrame(
        {
            "Engine ID": latest_rows["unit_number"].astype(int).to_numpy(),
            "Latest observed cycle": latest_rows["time_in_cycles"].astype(int).to_numpy(),
            "Predicted remaining useful life (cycles)": predictions,
            "RUL interval lower (cycles)": lower,
            "RUL interval upper (cycles)": upper,
        }
    )
    assessment["Maintenance priority"] = np.select(
        [
            assessment["Predicted remaining useful life (cycles)"]
            <= critical_threshold,
            assessment["Predicted remaining useful life (cycles)"]
            <= high_threshold,
        ],
        ["Critical", "High"],
        default="Monitor",
    )
    assessment = assessment.sort_values(
        ["Predicted remaining useful life (cycles)", "Engine ID"],
        ascending=[True, True],
    ).reset_index(drop=True)
    return assessment, None


def predict_engine_rul_history(model, engine_rows, prediction_interval=None):
    """Predict capped-training RUL independently for each validated engine row."""
    telemetry, error = validate_rul_telemetry(engine_rows)
    if error:
        return None, error
    if telemetry.empty:
        return None, "No usable telemetry history is available for this engine."
    if telemetry["unit_number"].nunique() != 1:
        return None, "Historical RUL trace requires rows from exactly one engine."

    ordered_rows = telemetry.sort_values("time_in_cycles").reset_index(drop=True)
    raw_predictions = np.asarray(model.predict(ordered_rows[RUL_FEATURE_COLUMNS]), dtype=float)
    cap = float(prediction_interval["upper_bound_cycles"]) if prediction_interval else 125.0
    radius = float(prediction_interval["radius_cycles"]) if prediction_interval else 0.0
    predictions, lower, upper = bounded_intervals(raw_predictions, radius, 0, cap)
    if len(predictions) != len(ordered_rows) or not np.isfinite(predictions).all():
        raise ValueError("The RUL model returned invalid historical predictions.")

    history = pd.DataFrame(
        {
            "Observed cycle": ordered_rows["time_in_cycles"].astype(int),
            "Predicted remaining useful life (cycles)": predictions,
            "Interval lower (cycles)": lower,
            "Interval upper (cycles)": upper,
        }
    )
    return history, None


def render_fleet_health():
    """Render fleet-wide FD001 estimates and configurable heuristic priorities."""
    st.header("Fleet Health")
    st.write(
        "Assess each engine from its latest available telemetry row using the "
        "saved NASA C-MAPSS FD001 RUL model."
    )
    st.warning(
        "Critical, High, and Monitor are configurable demonstration heuristics, "
        "not model predictions or validated maintenance/safety thresholds. "
        "All RUL estimates are based on simulated C-MAPSS FD001 data. Lower "
        "predicted RUL receives higher priority under the configured rules; "
        "this does not prescribe a maintenance action."
    )
    render_fleet_snapshot_history()

    try:
        model, config = load_rul_artifacts()
    except (FileNotFoundError, OSError, ValueError) as error:
        st.error(f"Could not load the saved FD001 RUL model: {error}")
        return

    input_method = st.radio(
        "Fleet telemetry source",
        ["Built-in FD001 demonstration", "Upload telemetry CSV"],
        key="fleet_input_method",
    )
    telemetry = None
    if input_method == "Built-in FD001 demonstration":
        try:
            telemetry = load_builtin_fd001_test()
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Could not load built-in FD001 telemetry: {error}")
            return
        st.caption(
            "Uses test_FD001.txt telemetry only. Official RUL labels are not "
            "loaded or used for fleet estimates."
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload fleet telemetry CSV",
            type=["csv"],
            key="fleet_telemetry_csv",
        )
        if uploaded_file is None:
            st.info("Upload a telemetry CSV to assess the fleet.")
            return
        if not uploaded_file.getvalue():
            st.error("The uploaded CSV is empty.")
            return
        try:
            uploaded_data = pd.read_csv(io.BytesIO(uploaded_file.getvalue()))
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            ValueError,
        ) as error:
            st.error(f"Could not read the uploaded file as a CSV: {error}")
            return
        telemetry, error = validate_rul_telemetry(uploaded_data)
        if error:
            st.error(error)
            return

    critical_col, high_col = st.columns(2)
    critical_threshold = critical_col.number_input(
        "Critical priority: RUL at or below (cycles)",
        min_value=1,
        max_value=1000,
        value=20,
        step=1,
        key="fleet_critical_threshold",
    )
    high_threshold = high_col.number_input(
        "High priority: RUL at or below (cycles)",
        min_value=1,
        max_value=1000,
        value=50,
        step=1,
        key="fleet_high_threshold",
    )
    st.caption(
        f"Priority rules: Critical ≤ {critical_threshold}; High > "
        f"{critical_threshold} and ≤ {high_threshold}; Monitor > {high_threshold}. "
        "The High threshold must exceed the Critical threshold. These are "
        "configurable priority heuristics, distinct from the model's RUL estimate."
    )
    if high_threshold <= critical_threshold:
        st.error(
            "Invalid priority thresholds: the High threshold must be greater "
            "than the Critical threshold."
        )
        return

    try:
        assessment, error = assess_fleet(
            model,
            telemetry,
            critical_threshold,
            high_threshold,
            config["prediction_interval"],
        )
    except (ValueError, TypeError) as error:
        st.error(f"Could not generate fleet estimates: {error}")
        return
    if error:
        st.error(error)
        return

    priority_order = ["Critical", "High", "Monitor"]
    priority_counts = (
        assessment["Maintenance priority"]
        .value_counts()
        .reindex(priority_order, fill_value=0)
    )
    total_col, critical_kpi, high_kpi, monitor_kpi = st.columns(4)
    total_col.metric("Total engines assessed", len(assessment))
    critical_kpi.metric("Critical-priority engines", int(priority_counts["Critical"]))
    high_kpi.metric("High-priority engines", int(priority_counts["High"]))
    monitor_kpi.metric("Monitor-priority engines", int(priority_counts["Monitor"]))

    st.subheader("Fleet RUL distribution")
    rul_values = assessment["Predicted remaining useful life (cycles)"].to_numpy()
    bin_count = min(10, max(1, len(rul_values)))
    bin_counts, bin_edges = np.histogram(rul_values, bins=bin_count)
    distribution = pd.DataFrame(
        {
            "RUL range (cycles)": [
                f"{bin_edges[index]:.0f}-{bin_edges[index + 1]:.0f}"
                for index in range(len(bin_counts))
            ],
            "Engine count": bin_counts,
        }
    )
    st.bar_chart(distribution, x="RUL range (cycles)", y="Engine count")

    st.subheader("Engines by maintenance priority")
    priority_chart = pd.DataFrame(
        {
            "Maintenance priority": priority_order,
            "Engine count": [int(priority_counts[priority]) for priority in priority_order],
        }
    )
    st.bar_chart(priority_chart, x="Maintenance priority", y="Engine count")

    st.subheader("Full fleet assessment")
    st.caption("Ranked by predicted RUL from lowest to highest; ties are ordered by engine ID.")
    display_assessment = assessment.copy()
    display_assessment["Predicted remaining useful life (cycles)"] = (
        display_assessment["Predicted remaining useful life (cycles)"].round(1)
    )
    st.dataframe(display_assessment, width="stretch", hide_index=True)
    st.download_button(
        "Download fleet assessment CSV",
        data=assessment.to_csv(index=False).encode("utf-8"),
        file_name="machineguard_fleet_assessment.csv",
        mime="text/csv",
    )

    st.subheader("Maintenance worklist")
    priority_filter = st.selectbox(
        "Filter by priority",
        ["All", "Critical", "High", "Monitor"],
        key="fleet_priority_filter",
    )
    if priority_filter == "All":
        worklist = assessment.copy()
    else:
        worklist = assessment[
            assessment["Maintenance priority"] == priority_filter
        ].copy()

    if worklist.empty:
        st.info(f"No engines currently match the {priority_filter} filter.")
    else:
        worklist_display = worklist.copy()
        worklist_display["Predicted remaining useful life (cycles)"] = (
            worklist_display["Predicted remaining useful life (cycles)"].round(1)
        )
        st.caption(
            "Filtered engines remain ranked by predicted RUL from lowest to "
            "highest; ties are ordered by engine ID."
        )
        st.dataframe(worklist_display, width="stretch", hide_index=True)
    st.download_button(
        "Download filtered worklist CSV",
        data=worklist.to_csv(index=False).encode("utf-8"),
        file_name="machineguard_filtered_worklist.csv",
        mime="text/csv",
        key="download_filtered_worklist",
    )

    st.subheader("Investigate an engine")
    engine_ids = sorted(telemetry["unit_number"].astype(int).unique().tolist())
    selected_engine_id = st.selectbox(
        "Engine ID",
        engine_ids,
        key="fleet_engine_selector",
    )
    engine_rows = (
        telemetry[telemetry["unit_number"] == selected_engine_id]
        .sort_values("time_in_cycles")
        .reset_index(drop=True)
    )
    if engine_rows.empty:
        st.info("This engine has no usable telemetry history to investigate.")
        return
    latest_row = engine_rows.iloc[-1]
    engine_assessment = assessment.loc[
        assessment["Engine ID"] == selected_engine_id
    ].iloc[0]
    latest_cycle = int(latest_row["time_in_cycles"])

    st.info(
        f"This estimate uses engine {selected_engine_id}'s latest available "
        f"observation at cycle {latest_cycle} ({len(engine_rows)} available rows)."
    )
    rul_col, cycle_col, priority_col = st.columns(3)
    rul_col.metric(
        "Predicted remaining useful life",
        f"{engine_assessment['Predicted remaining useful life (cycles)']:.1f} cycles",
    )
    cycle_col.metric("Latest observed cycle", latest_cycle)
    priority_col.metric("Configured priority", engine_assessment["Maintenance priority"])
    st.metric(
        "Conformal-style RUL interval",
        f"[{engine_assessment['RUL interval lower (cycles)']:.1f}, "
        f"{engine_assessment['RUL interval upper (cycles)']:.1f}] cycles",
    )
    st.caption(
        "The interval is calibrated on 20 separate simulated training engines; "
        "it is an aggregate estimate with substantial uncertainty, not an "
        "individual-engine confidence guarantee."
    )

    readings = latest_row[RUL_OPERATING_COLUMNS + RUL_SENSOR_COLUMNS]
    readings_table = pd.DataFrame(
        {"Measurement": readings.index, "Latest reading": readings.values}
    )
    st.subheader("Latest operating settings and sensor readings")
    st.dataframe(readings_table, width="stretch", hide_index=True)

    st.subheader("Historical predicted-RUL trace")
    rul_cap = config["training_target_cap_cycles"]
    st.warning(
        f"The model was trained with RUL targets capped at {rul_cap} cycles. "
        "Predictions are subject to this training target cap and must not be "
        "interpreted as unrestricted remaining engine life."
    )
    st.info(
        "Each plotted point is an independent single-row prediction using "
        "that cycle's operating settings and sensors. The model is not a "
        "temporal sequence model; earlier observations are not inputs to a "
        "later point's prediction."
    )
    try:
        rul_history, error = predict_engine_rul_history(
            model, engine_rows, config["prediction_interval"]
        )
    except (ValueError, TypeError) as error:
        st.error(f"Could not calculate the historical RUL trace: {error}")
        return
    if error:
        st.error(f"Could not calculate the historical RUL trace: {error}")
    else:
        st.line_chart(
            rul_history,
            x="Observed cycle",
            y=["Interval lower (cycles)", "Predicted remaining useful life (cycles)", "Interval upper (cycles)"],
            x_label="Observed cycle",
            y_label="Predicted remaining useful life (cycles)",
            width="stretch",
            height=360,
            alt=(
                "Predicted remaining useful life by observed engine cycle; "
                "each point is an independent row prediction."
            ),
        )

    st.subheader("Engine telemetry trends")
    selected_sensors = st.multiselect(
        "Sensors to plot (select a manageable subset)",
        options=RUL_SENSOR_COLUMNS,
        default=RUL_SENSOR_COLUMNS[:3],
        key="fleet_sensor_selection",
    )
    if not selected_sensors:
        st.info("Select at least one sensor to display its telemetry trend.")
    else:
        st.line_chart(
            engine_rows.set_index("time_in_cycles")[selected_sensors],
            width="stretch",
            height=420,
        )
        st.caption(
            f"Showing {len(engine_rows)} available observations for engine "
            f"{selected_engine_id}. Sensor trends are descriptive and do not "
            "identify causes of a prediction or failure."
        )
    st.caption(
        f"Model: {config['selected_model']}. Estimates are simulations-based "
        "RUL outputs, not guarantees of remaining service life."
    )

    render_fleet_snapshot_save(
        assessment,
        config,
        critical_threshold,
        high_threshold,
    )


def render_fleet_snapshot_save(assessment, config, critical_threshold, high_threshold):
    """Save an explicit snapshot of the current fleet assessment."""
    st.subheader("Save fleet snapshot")
    st.caption(
        "Snapshots save fleet-level metrics and per-engine assessment results "
        "only. Raw telemetry and sensor readings are not stored."
    )

    priority_counts = (
        assessment["Maintenance priority"]
        .value_counts()
        .reindex(["Critical", "High", "Monitor"], fill_value=0)
    )
    rul_values = assessment[
        "Predicted remaining useful life (cycles)"
    ].astype(float)
    summary_metrics = {
        "engine_count": int(len(assessment)),
        "critical_count": int(priority_counts["Critical"]),
        "high_count": int(priority_counts["High"]),
        "monitor_count": int(priority_counts["Monitor"]),
        "mean_predicted_rul_cycles": float(rul_values.mean()),
        "median_predicted_rul_cycles": float(rul_values.median()),
        "minimum_predicted_rul_cycles": float(rul_values.min()),
        "maximum_predicted_rul_cycles": float(rul_values.max()),
        "critical_threshold_cycles": int(critical_threshold),
        "high_threshold_cycles": int(high_threshold),
    }

    with st.form("fleet_snapshot_save_form"):
        fleet_name = st.text_input(
            "Fleet name or identifier",
            max_chars=100,
            placeholder="e.g. North workshop",
        )
        save_snapshot = st.form_submit_button("Save current fleet assessment")

    if save_snapshot:
        engine_records = [
            {
                "engine_id": int(row["Engine ID"]),
                "latest_cycle": int(row["Latest observed cycle"]),
                "predicted_rul_cycles": float(
                    row["Predicted remaining useful life (cycles)"]
                ),
                "priority": str(row["Maintenance priority"]),
            }
            for _, row in assessment.iterrows()
        ]
        try:
            snapshot_id = fleet_history.save_snapshot(
                fleet_name=fleet_name,
                engine_records=engine_records,
                summary_metrics=summary_metrics,
                model_name=str(config["selected_model"]),
                model_fingerprint=fleet_history.fingerprint_file(RUL_MODEL_PATH),
                config_fingerprint=fleet_history.fingerprint_configuration(
                    RUL_CONFIG_PATH,
                    {
                        "critical_priority_threshold_cycles": int(
                            critical_threshold
                        ),
                        "high_priority_threshold_cycles": int(high_threshold),
                    },
                ),
            )
        except ValueError as error:
            st.error(str(error))
        except (OSError, sqlite3.Error):
            st.error(
                "Fleet history could not be saved. Check the local database "
                "configuration and available disk permissions."
            )
        else:
            st.session_state["fleet_history_notice"] = (
                f"Saved fleet snapshot {snapshot_id}."
            )
            st.rerun()


def render_fleet_snapshot_history():
    """Display saved snapshots, per-engine details, deletion, and comparisons."""
    st.header("Persistent fleet snapshots")

    try:
        snapshots = fleet_history.list_snapshots()
    except (OSError, sqlite3.Error, ValueError):
        st.error(
            "Fleet history could not be read. The local database may be "
            "unavailable or corrupted; current fleet assessment is unaffected."
        )
        return

    history_notice = st.session_state.pop("fleet_history_notice", None)
    if history_notice:
        st.success(history_notice)

    if not snapshots:
        st.info("No fleet snapshots have been saved yet.")
        return

    def snapshot_label(snapshot_id):
        snapshot = next(
            item for item in snapshots if item["snapshot_id"] == snapshot_id
        )
        return (
            f"{snapshot['created_at']} — {snapshot['fleet_name']} "
            f"({snapshot['engine_count']} engines, ID {snapshot_id})"
        )

    history_rows = []
    for snapshot in snapshots:
        metrics = snapshot["summary_metrics"]
        history_rows.append(
            {
                "Snapshot ID": snapshot["snapshot_id"],
                "Saved at (UTC)": snapshot["created_at"],
                "Fleet name": snapshot["fleet_name"],
                "Engines": snapshot["engine_count"],
                "Critical": metrics.get("critical_count"),
                "High": metrics.get("high_count"),
                "Monitor": metrics.get("monitor_count"),
                "Mean predicted RUL (cycles)": metrics.get(
                    "mean_predicted_rul_cycles"
                ),
            }
        )
    st.subheader("Snapshot history")
    st.dataframe(
        pd.DataFrame(history_rows),
        width="stretch",
        hide_index=True,
    )

    snapshot_ids = [item["snapshot_id"] for item in snapshots]
    selected_snapshot_id = st.selectbox(
        "Inspect saved snapshot",
        snapshot_ids,
        format_func=snapshot_label,
        key="fleet_snapshot_inspect",
    )
    try:
        selected_snapshot = fleet_history.get_snapshot(selected_snapshot_id)
    except (OSError, sqlite3.Error, ValueError):
        st.error("The selected snapshot could not be read from fleet history.")
        selected_snapshot = None

    if selected_snapshot is not None:
        st.subheader(f"Engine records: {selected_snapshot['fleet_name']}")
        st.dataframe(
            pd.DataFrame(selected_snapshot["engines"]),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"Model: {selected_snapshot['model_name']}; "
            f"snapshot ID: {selected_snapshot['snapshot_id']}."
        )

        confirm_delete = st.checkbox(
            f"Confirm permanent deletion of snapshot {selected_snapshot_id}",
            key=f"fleet_snapshot_confirm_delete_{selected_snapshot_id}",
        )
        if st.button(
            "Delete selected snapshot",
            key="fleet_snapshot_delete_button",
        ):
            if not confirm_delete:
                st.warning("Confirm deletion before removing this snapshot.")
            else:
                try:
                    deleted = fleet_history.delete_snapshot(selected_snapshot_id)
                except (OSError, sqlite3.Error, ValueError):
                    st.error("The selected fleet snapshot could not be deleted.")
                else:
                    if deleted:
                        st.session_state["fleet_history_notice"] = (
                            f"Deleted fleet snapshot {selected_snapshot_id}."
                        )
                        st.rerun()

    if len(snapshots) < 2:
        st.info("Save at least two snapshots to compare fleet health over time.")
        return

    st.subheader("Compare snapshots")
    older_default_index = 1
    older_snapshot_id = st.selectbox(
        "Older snapshot",
        snapshot_ids,
        index=older_default_index,
        format_func=snapshot_label,
        key="fleet_snapshot_older",
    )
    newer_snapshot_id = st.selectbox(
        "Newer snapshot",
        snapshot_ids,
        index=0,
        format_func=snapshot_label,
        key="fleet_snapshot_newer",
    )
    if older_snapshot_id == newer_snapshot_id:
        st.warning("Choose two different snapshots to compare.")
        return

    try:
        comparison = fleet_history.compare_snapshots(
            older_snapshot_id,
            newer_snapshot_id,
        )
    except (LookupError, OSError, sqlite3.Error, ValueError):
        st.error("The selected snapshots could not be compared.")
        return

    if not comparison["model_comparable"]:
        st.warning(
            "These snapshots use different model or configuration fingerprints. "
            "The values are shown for reference, but this is not a direct "
            "like-for-like model comparison."
        )
    st.caption(
        "A predicted-RUL change is a change in model output, not proof of "
        "mechanical degradation or improvement."
    )
    older = comparison["older_snapshot"]
    newer = comparison["newer_snapshot"]
    count_columns = st.columns(2)
    count_columns[0].metric(
        "Older snapshot engines",
        older["engine_count"],
    )
    count_columns[1].metric(
        "Newer snapshot engines",
        newer["engine_count"],
        delta=newer["engine_count"] - older["engine_count"],
    )

    metric_labels = {
        "critical_count": "Critical engines",
        "high_count": "High engines",
        "monitor_count": "Monitor engines",
        "mean_predicted_rul_cycles": "Mean predicted RUL (cycles)",
        "median_predicted_rul_cycles": "Median predicted RUL (cycles)",
    }
    summary_comparison = []
    for key, label in metric_labels.items():
        old_value = older["summary_metrics"].get(key)
        new_value = newer["summary_metrics"].get(key)
        summary_comparison.append(
            {
                "Fleet metric": label,
                "Older snapshot": old_value,
                "Newer snapshot": new_value,
            }
        )
    st.dataframe(
        pd.DataFrame(summary_comparison),
        width="stretch",
        hide_index=True,
    )

    engine_comparison = pd.DataFrame(comparison["engine_comparisons"]).rename(
        columns={
            "engine_id": "Engine ID",
            "status": "Change classification",
            "older_predicted_rul_cycles": "Older predicted RUL (cycles)",
            "newer_predicted_rul_cycles": "Newer predicted RUL (cycles)",
            "predicted_rul_change_cycles": "Predicted RUL change (cycles)",
            "older_priority": "Older priority",
            "newer_priority": "Newer priority",
            "priority_changed": "Priority changed",
        }
    )
    st.dataframe(engine_comparison, width="stretch", hide_index=True)


st.set_page_config(page_title="MachineGuard", page_icon="⚙️", layout="wide")
st.title("⚙️ MachineGuard")
st.caption("Industrial Machine Failure Assessment, RUL Estimation, and Fleet Health")
st.write(
    "The AI4I page classifies failure-associated conditions in a recorded "
    "machine row. Separate RUL and Fleet Health pages use a simulated NASA "
    "C-MAPSS FD001 model."
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Individual Assessment",
        "Batch CSV Analysis",
        "About the Model",
        "RUL Estimation",
        "Fleet Health",
    ],
)

if page not in ("RUL Estimation", "Fleet Health"):
    try:
        model, config, evaluation = load_artifacts()
    except Exception:
        st.error(
            "MachineGuard could not load its model files. Check that the model, "
            "configuration, and evaluation report are valid, then run "
            "`python train_baseline.py` from the project folder."
        )
        st.stop()

    threshold = float(config["threshold"])
    input_features = config["input_features"]


if page == "Individual Assessment":
    st.header("Individual Machine Assessment")
    st.write("Enter the current operating measurements.")
    col1, col2 = st.columns(2)
    with col1:
        machine_type = st.selectbox("Machine Type", ["L", "M", "H"])
        air_temp = st.number_input("Air Temperature (K)", value=300.0)
        process_temp = st.number_input("Process Temperature (K)", value=310.0)
    with col2:
        speed = st.number_input("Rotational Speed (rpm)", value=1500.0)
        torque = st.number_input("Torque (Nm)", value=40.0)
        tool_wear = st.number_input("Tool Wear (min)", value=100.0)

    if st.button("Assess Machine", type="primary"):
        submitted = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }])
        machine_data, error = validate_machine_data(submitted, input_features)
        if error:
            st.error(error)
        else:
            scores, predictions = assess_machine(model, threshold, machine_data)
            st.subheader("Assessment Result")
            st.metric("Model score (uncalibrated)", f"{scores[0]:.4f}")
            if predictions[0] == 1:
                st.error("Failure-associated condition detected in this record")
            else:
                st.success("No failure-associated condition detected in this record")
            st.caption(
                f"Decision threshold: {threshold:.4f}. The score is not a "
                "calibrated failure probability or a forecast of future failure."
            )

elif page == "Batch CSV Analysis":
    st.header("Batch Machine Assessment")
    st.write(
        "Upload a CSV with the six operating features listed below. "
        "Each row is assessed independently as a current-record classification."
    )
    st.code(", ".join(input_features))
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            uploaded_data = pd.read_csv(uploaded_file)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
            st.error("The file could not be read as a CSV. Check its format and try again.")
        else:
            machine_data, error = validate_machine_data(uploaded_data, input_features)
            if error:
                st.error(error)
            else:
                scores, predictions = assess_machine(model, threshold, machine_data)
                results = uploaded_data.copy()
                results["Model score (uncalibrated)"] = scores
                results["Assessment"] = [
                    "Failure-associated condition detected" if prediction
                    else "No failure-associated condition detected"
                    for prediction in predictions
                ]
                st.caption(
                    f"Threshold: {threshold:.4f}. Scores are not calibrated "
                    "failure probabilities."
                )
                col1, col2, col3 = st.columns(3)
                col1.metric("Records", len(results))
                col2.metric("Flagged records", int(predictions.sum()))
                col3.metric("Other records", len(results) - int(predictions.sum()))
                st.dataframe(results, width="stretch")
                st.download_button(
                    "Download assessment results",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="machineguard_results.csv",
                    mime="text/csv",
                )

elif page == "RUL Estimation":
    render_rul_estimation()

elif page == "Fleet Health":
    render_fleet_health()

else:
    st.header("About the Model")
    st.write(f"**Selected model:** {evaluation['model_name']}")
    st.write(f"**Dataset:** {evaluation['dataset']}")
    st.write(f"**Target:** {config['target']}")
    st.write(f"**Threshold rule:** {evaluation['threshold_selection_rule']}")
    st.write(f"**Selected threshold:** {threshold:.6f}")
    st.write(f"**Split:** {evaluation['split_strategy']}")

    st.subheader("Dataset and evaluation")
    st.write(f"Record counts: {evaluation['record_counts']}")
    st.write(f"Class distribution: {evaluation['class_distribution']}")
    st.write(f"Validation Average Precision: {evaluation['validation_average_precision']:.4f}")
    st.write(f"Validation F1 at selected threshold: {evaluation['validation_f1']:.4f}")

    st.subheader("Final test performance")
    metric_labels = {
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "roc_auc": "ROC-AUC",
        "average_precision": "Average Precision",
    }
    metric_cols = st.columns(len(metric_labels))
    for col, (key, label) in zip(metric_cols, metric_labels.items()):
        col.metric(label, f"{evaluation['test_metrics'][key]:.4f}")
    st.caption("Precision, recall and F1 use the validation-selected threshold. ROC-AUC and Average Precision use model scores.")

    matrix_info = evaluation["confusion_matrix"]
    matrix = pd.DataFrame(
        matrix_info["rows_actual_columns_predicted"],
        index=["Actual: No failure", "Actual: Failure"],
        columns=["Predicted: No failure", "Predicted: Failure"],
    )
    st.subheader("Confusion matrix")
    st.dataframe(matrix, width="stretch")

    st.subheader("Validation model comparison")
    st.dataframe(pd.DataFrame(evaluation["model_comparison"]), width="stretch")
    if evaluation["feature_importance"]:
        st.subheader("Model feature importance")
        st.caption("Importance describes model behavior on this dataset; it does not establish physical causation.")
        st.dataframe(pd.DataFrame(evaluation["feature_importance"]), width="stretch")

    st.warning(
        "AI4I 2020 is synthetic. MachineGuard classifies failure-associated "
        "conditions in the recorded row; it does not predict future failure "
        "timing or remaining useful life. Test results on this dataset do not "
        "establish performance on real industrial machines. This educational "
        "prototype is not a certified safety system."
    )
