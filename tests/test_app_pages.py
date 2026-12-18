"""Smoke tests: every page renders without exceptions or error boxes."""

import ast
import numpy as np
import pandas as pd
from pathlib import Path
import os
import tempfile
import unittest

from streamlit.testing.v1 import AppTest


PROJECT_DIR = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_DIR / "app.py"
EXPECTED_PAGES = [
    "System Overview",
    "Fleet Health",
    "Individual Assessment",
    "Batch CSV Analysis",
    "RUL Estimation",
    "About the Model",
]
GLOSSARY_LABEL = "New to this? What the terms mean"
EXPECTED_FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]


def load_chart_function(name):
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    namespace = {
        "alt": __import__("altair"),
        "np": np,
        "pd": pd,
        "TYPICAL_RANGES": {},
        "FAILURE_TYPE_COLUMNS": {},
    }
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(target, "id", "") in ("TYPICAL_RANGES", "FAILURE_TYPE_COLUMNS")
            for target in node.targets
        ):
            exec(compile(ast.Module([node], []), "app_constants", "exec"), namespace)
        if isinstance(node, ast.FunctionDef) and node.name == name:
            exec(compile(ast.Module([node], []), "app_chart", "exec"), namespace)
            return namespace[name]
    raise AssertionError(f"{name} not found in app.py")


class PageSmokeTests(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self._old_db = os.environ.get("MACHINEGUARD_HISTORY_DB")
        os.environ["MACHINEGUARD_HISTORY_DB"] = str(
            Path(self._temp_dir.name) / "history.sqlite3"
        )

    def tearDown(self):
        if self._old_db is None:
            os.environ.pop("MACHINEGUARD_HISTORY_DB", None)
        else:
            os.environ["MACHINEGUARD_HISTORY_DB"] = self._old_db
        self._temp_dir.cleanup()

    def open_page(self, page):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        app.session_state["active_page"] = page
        app.run()
        return app

    def test_navigation_lists_every_page(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        labels = [button.label for button in app.sidebar.button]
        self.assertEqual(labels, EXPECTED_PAGES)

    def test_sidebar_navigation_button_changes_active_page(self):
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        fleet_button = next(
            button for button in app.sidebar.button if button.label == "Fleet Health"
        )
        fleet_button.click().run()
        self.assertEqual(app.session_state["active_page"], "Fleet Health")
        self.assertTrue(any("Fleet Health" in header.value for header in app.header))

    def test_every_page_renders_cleanly(self):
        for page in EXPECTED_PAGES:
            with self.subTest(page=page):
                app = self.open_page(page)
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.error), 0)

    def test_glossary_is_available_where_rul_terms_appear(self):
        for page in ("RUL Estimation", "Fleet Health"):
            with self.subTest(page=page):
                app = self.open_page(page)
                self.assertIn(GLOSSARY_LABEL, [e.label for e in app.expander])

    def test_fleet_priority_filters_do_not_break_the_page(self):
        app = self.open_page("Fleet Health")
        for choice in ("Critical", "High", "Monitor", "All"):
            with self.subTest(choice=choice):
                picker = [s for s in app.selectbox if s.label == "Filter by priority"][0]
                picker.set_value(choice).run()
                self.assertEqual(len(app.exception), 0)

    def test_model_page_states_scope_and_dataset_limits(self):
        app = self.open_page("About the Model")
        text = " ".join(element.value for element in app.info)
        self.assertIn("synthetic", text)
        self.assertIn("does not forecast", text)

    def test_batch_analytics_use_uploaded_values_and_optional_failure_labels(self):
        csv_data = pd.DataFrame(
            [
                ["L", 298.1, 308.6, 1551, 42.8, 0, 0, 0, 0, 0, 1],
                ["M", 300.4, 310.2, 1408, 46.3, 108, 1, 0, 0, 0, 0],
                ["H", 302.0, 311.5, 1900, 28.5, 210, 0, 1, 0, 0, 0],
            ],
            columns=[
                "Type",
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]",
                "TWF",
                "HDF",
                "PWF",
                "OSF",
                "RNF",
            ],
        )
        app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
        app.session_state["active_page"] = "Batch CSV Analysis"
        app.run()
        app.file_uploader[0].set_value(
            ("analytics.csv", csv_data.to_csv(index=False).encode("utf-8"), "text/csv")
        ).run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertGreaterEqual(len(app.get("vega_lite_chart")), 8)

        failure_chart = load_chart_function("build_failure_type_chart")(csv_data)
        self.assertIsNotNone(failure_chart)
        failure_counts = failure_chart.data.set_index("Failure type")[
            "Affected records"
        ].to_dict()
        self.assertEqual(failure_counts["Tool wear failure"], 1)
        self.assertEqual(failure_counts["Heat dissipation failure"], 1)
        self.assertEqual(failure_counts["Random failure"], 1)
        self.assertIsNone(
            load_chart_function("build_failure_type_chart")(csv_data[EXPECTED_FEATURES])
        )

    def test_prediction_distribution_chart_uses_exact_prediction_counts(self):
        chart = load_chart_function("build_prediction_distribution_chart")([0, 1, 1, 0, 1])
        counts = chart.data.set_index("Prediction")["Machine count"].to_dict()
        self.assertEqual(counts["No failure"], 2)
        self.assertEqual(counts["Failure"], 3)

    def test_machine_health_chart_leaves_title_space_to_streamlit_heading(self):
        chart = load_chart_function("build_machine_health_chart")(
            {"healthy": 9661, "faulty": 339}
        )
        self.assertNotIn("title", chart.to_dict())

    def test_rul_distribution_bins_are_unique_for_constant_and_narrow_values(self):
        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
        namespace = {"np": np, "pd": pd}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "build_rul_distribution":
                exec(compile(ast.Module([node], []), "app_fn", "exec"), namespace)
                break
        build_dist = namespace["build_rul_distribution"]

        constant_df = build_dist([125.0, 125.0, 125.0])
        self.assertEqual(len(constant_df), 1)
        self.assertEqual(int(constant_df["Engine count"].sum()), 3)

        narrow_df = build_dist([50.1, 50.2, 50.3, 50.4, 50.5])
        labels = narrow_df["RUL range (cycles)"].tolist()
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(int(narrow_df["Engine count"].sum()), 5)

    def test_oversized_engine_id_and_duplicate_rul_columns_are_rejected(self):
        tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
        namespace = {"np": np, "pd": pd}
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == "RUL_COLUMNS" for t in node.targets
            ):
                exec(compile(ast.Module([node], []), "app_const", "exec"), namespace)
            elif isinstance(node, ast.FunctionDef) and node.name == "validate_rul_telemetry":
                exec(compile(ast.Module([node], []), "app_fn", "exec"), namespace)
        validate_rul = namespace["validate_rul_telemetry"]
        cols = namespace["RUL_COLUMNS"]

        dup_frame = pd.DataFrame(
            [[1] + [1] + [0.1, 0.2, 100.0] + [500.0] * 21 + [500.0]],
            columns=cols + ["sensor_1"],
        )
        telemetry, error = validate_rul(dup_frame)
        self.assertIsNone(telemetry)
        self.assertIn("Duplicate required columns", error)

        big_frame = pd.DataFrame(
            [[1e20, 1, 0.1, 0.2, 100.0] + [500.0] * 21],
            columns=cols,
        )
        telemetry, error = validate_rul(big_frame)
        self.assertIsNone(telemetry)
        self.assertIn("too large", error)


if __name__ == "__main__":
    unittest.main()
