"""Unit tests for ahga_engine and end-to-end AppTest tests for streamlit_app."""

from __future__ import annotations

import io
import os
import sys
import unittest

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from ahga_engine import (
    BUILTIN_DATASETS,
    FitnessEvaluator,
    analyze_and_recommend,
    benchmark_all_models,
    build_custom_model,
    compute_feature_attribution,
    evaluate_model_metrics,
    export_pipeline_bytes,
    generate_builtin_dataset,
    preprocess_dataset,
    run_ahga_sa,
    run_ga_only,
    run_sa_only,
    transform_new_dataframe,
)


class TestAhgaEngine(unittest.TestCase):
    def test_builtin_datasets_and_diagnosis(self) -> None:
        expected_tasks = ["Klasifikasi", "Klasifikasi", "Regresi", "Regresi", "Klasifikasi"]
        for name, exp_task in zip(BUILTIN_DATASETS, expected_tasks):
            df = generate_builtin_dataset(name)
            self.assertGreater(len(df), 100)
            target = df.columns[-1]
            diag = analyze_and_recommend(df, target)
            self.assertEqual(diag["task"], exp_task)
            self.assertIn(diag["rec_model"], {
                "XGBoost Classifier", "SVC (Kernel RBF)", "SVR (Kernel RBF)", "XGBoost Regressor"
            })

    def test_zero_leakage_categorical_and_unseen_transform(self) -> None:
        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            "num_a": rng.normal(10, 2, size=80),
            "num_b": rng.normal(0, 1, size=80),
            "cat_c": rng.choice(["A", "B", "C"], size=80),
            "target": rng.choice([0, 1], size=80),
        })
        df.loc[0, "num_a"] = np.nan
        prep = preprocess_dataset(df, "target", [], "Klasifikasi", random_state=42)
        self.assertIn("cat_c", prep["cat_categories"])
        new_df = pd.DataFrame({
            "num_a": [11.0, np.nan],
            "num_b": [0.5, -0.2],
            "cat_c": ["A", "UNSEEN_CAT"],
        })
        X_t = transform_new_dataframe(new_df, prep)
        self.assertEqual(X_t.shape, (2, 3))
        self.assertFalse(np.isnan(X_t).any())

    def test_metaheuristics_and_pipeline_export_classification(self) -> None:
        df = generate_builtin_dataset(BUILTIN_DATASETS[0])
        target = df.columns[-1]
        prep = preprocess_dataset(df, target, [], "Klasifikasi", random_state=10)
        ev = FitnessEvaluator(
            prep["X_int_tr"], prep["y_int_tr"], prep["X_val"], prep["y_val"],
            task="Klasifikasi", model_name="XGBoost Classifier", metric_name="F1-Macro",
            cv_folds=3, parsimony_lambda=0.015,
            X_tr_full=prep["X_tr_full"], y_tr_full=prep["y_tr_full"],
        )
        ga_idx, _, ga_c = run_ga_only(ev, N=4, generations=2, seed=42)
        sa_idx, _, sa_c = run_sa_only(ev, max_iter=12, seed=42)
        ahga_idx, _, ahga_c, k_pre = run_ahga_sa(
            ev, use_preselect=True, n_pre_estimators=10, N=4,
            n_gen_stage1=1, n_gen_stage2=1, seed=42,
        )
        self.assertGreater(len(ga_idx), 0)
        self.assertGreater(len(sa_idx), 0)
        self.assertGreater(len(ahga_idx), 0)
        self.assertLessEqual(len(ahga_idx), k_pre)
        self.assertFalse(ga_c.empty or sa_c.empty or ahga_c.empty)

        mod = build_custom_model("XGBoost Classifier", "Klasifikasi")
        res = evaluate_model_metrics(
            mod, prep["X_tr_full"][:, ahga_idx], prep["y_tr_full"],
            prep["X_test"][:, ahga_idx], prep["y_test"],
            "Klasifikasi", "AHGA-SA", len(prep["feature_names"]), len(ahga_idx),
        )
        self.assertGreater(res["F1-Macro (%)"], 60.0)

        bench_df = benchmark_all_models(prep, ahga_idx, "AHGA-SA", "Klasifikasi")
        self.assertEqual(len(bench_df), 4)

        attr = compute_feature_attribution(
            res["_model"], "XGBoost Classifier", "Klasifikasi",
            prep["X_tr_full"][:, ahga_idx], prep["X_test"][:, ahga_idx],
            prep["y_test"], [prep["feature_names"][i] for i in ahga_idx],
        )
        self.assertEqual(len(attr["summary_df"]), len(ahga_idx))

        raw_bytes = export_pipeline_bytes(
            prep, ahga_idx, res["_model"], "XGBoost Classifier",
            "AHGA-SA", "Klasifikasi", target, res,
        )
        loaded = joblib.load(io.BytesIO(raw_bytes))
        self.assertEqual(loaded["selected_indices"], ahga_idx.tolist())

    def test_ahga_sa_regression(self) -> None:
        df = generate_builtin_dataset(BUILTIN_DATASETS[2])
        target = df.columns[-1]
        prep = preprocess_dataset(df, target, [], "Regresi", random_state=10)
        ev = FitnessEvaluator(
            prep["X_int_tr"], prep["y_int_tr"], prep["X_val"], prep["y_val"],
            task="Regresi", model_name="SVR (Kernel RBF)", metric_name="Neg-RMSE",
            cv_folds=3, parsimony_lambda=0.005,
            X_tr_full=prep["X_tr_full"], y_tr_full=prep["y_tr_full"],
        )
        ahga_idx, _, _, _ = run_ahga_sa(
            ev, use_preselect=True, n_pre_estimators=10, N=4,
            n_gen_stage1=1, n_gen_stage2=1, seed=42,
        )
        mod = build_custom_model("SVR (Kernel RBF)", "Regresi", params={"C": 25.0, "gamma": "scale"})
        res = evaluate_model_metrics(
            mod, prep["X_tr_full"][:, ahga_idx], prep["y_tr_full"],
            prep["X_test"][:, ahga_idx], prep["y_test"],
            "Regresi", "SVR + AHGA-SA", len(prep["feature_names"]), len(ahga_idx),
        )
        self.assertGreater(res["R2-Score"], 0.5)


class TestStreamlitAppEndToEnd(unittest.TestCase):
    def test_full_dashboard_workflow(self) -> None:
        app_path = os.path.join(PROJECT_DIR, "streamlit_app.py")
        at = AppTest.from_file(app_path, default_timeout=30).run()
        self.assertFalse(at.exception, f"Initial load exception: {at.exception}")

        # Trigger Tab 2 feature selection optimization
        at.button(key="run_fs_btn").click().run(timeout=60)
        self.assertFalse(at.exception, f"Tab 2 FS exception: {at.exception}")
        self.assertIn("sim_results", at.session_state)

        # Trigger Tab 3 Auto-Benchmark & Tuning
        at.button(key="run_bench_btn").click().run(timeout=45)
        self.assertFalse(at.exception, f"Tab 3 benchmark exception: {at.exception}")
        self.assertIn("bench_df", at.session_state)

        at.button(key="run_wb_btn").click().run(timeout=60)
        self.assertFalse(at.exception, f"Tab 3 tuning exception: {at.exception}")
        self.assertIn("latest_wb", at.session_state)

        # Trigger Tab 4 Interactive Simulator Prediction
        at.button(key="do_predict_btn").click().run(timeout=30)
        self.assertFalse(at.exception, f"Tab 4 predict exception: {at.exception}")


if __name__ == "__main__":
    unittest.main()
