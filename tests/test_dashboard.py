"""Unit and integration tests for dashboard.data_utils and dashboard.app."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard import app as dashboard_app
from dashboard.data_utils import (
    compute_overview_kpis,
    dataframe_to_csv_bytes,
    filter_comparison_df,
    filter_evaluation_df,
    filter_statistical_tests,
    flatten_statistical_tests,
    get_filter_options,
    load_dashboard_data,
)
from src.evaluator import evaluate_results


def _write_synthetic_raw_results(path: Path) -> None:
    rows = []
    for mid in ("qwen2.5-1.5b-instruct", "llama-3.2-3b-instruct"):
        for cat, gold in (("math_gsm8k", "18"), ("general_knowledge", "A")):
            for i in range(4):
                for strat in ("direct", "reasoning"):
                    correct = (strat == "reasoning") or (i < 2)
                    pred = gold if correct else ("17" if cat == "math_gsm8k" else "B")
                    rows.append(
                        {
                            "experiment_id": "syn_dash",
                            "question_id": f"{cat}_{i}",
                            "category": cat,
                            "model_id": mid,
                            "provider": "hosted_gpu",
                            "strategy": strat,
                            "prompt": "Prompt",
                            "raw_response": f"Final Answer: {pred}",
                            "extracted_final_answer": pred,
                            "correct_answer": gold,
                            "is_correct": correct,
                            "input_tokens": 100,
                            "output_tokens": 10 if strat == "direct" else 80,
                            "total_tokens": 110 if strat == "direct" else 180,
                            "client_response_latency_sec": 0.4 if strat == "direct" else 1.2,
                            "server_inference_duration_sec": 0.3 if strat == "direct" else 1.0,
                            "gpu_execution_time_sec": None,
                            "estimated_monetary_cost_usd": 0.001 if mid == "llama-3.2-3b-instruct" else None,
                            "finish_reason": "stop",
                            "is_truncated": False,
                            "timestamp_utc": "2026-12-01T00:00:00Z",
                            "dry_run": False,
                        }
                    )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestDashboardDataUtils(unittest.TestCase):
    """Test dynamic loading, empty-state detection, filtering, and exports."""

    def test_project_empty_state_has_no_actual_results(self) -> None:
        data = load_dashboard_data(project_root=PROJECT_ROOT)
        self.assertFalse(data.has_actual_results)
        self.assertTrue(data.evaluation_df.empty)
        self.assertTrue(data.comparison_df.empty)
        models, cats, strats = get_filter_options(data)
        self.assertEqual(models, [])
        self.assertEqual(cats, [])
        self.assertEqual(strats, [])

        kpis = compute_overview_kpis(data.evaluation_df)
        self.assertEqual(kpis["total_evaluations"], 0)
        self.assertIsNone(kpis["direct_accuracy_pct"])
        self.assertIsNone(kpis["total_estimated_cost_usd"])

    def test_dry_run_only_state_detected_and_not_shown_as_actual(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res_dir = tmp / "results"
            res_dir.mkdir()
            (res_dir / "dry_run_results.jsonl").write_text('{"dry_run": true}\n', encoding="utf-8")
            raw_path = res_dir / "raw_results.jsonl"
            raw_path.write_text('{"dry_run": true, "provider": "mock_dry_run"}\n', encoding="utf-8")
            evaluate_results(raw_results_path=raw_path, output_dir=res_dir)

            data = load_dashboard_data(project_root=PROJECT_ROOT, results_dir=res_dir)
            self.assertFalse(data.has_actual_results)
            self.assertTrue(data.has_dry_run_only)
            self.assertEqual(data.dry_run_record_count, 1)
            self.assertEqual(data.excluded_dry_run_count, 1)

    def test_populated_loading_filtering_kpis_and_csv_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_path = tmp / "raw_results.jsonl"
            _write_synthetic_raw_results(raw_path)
            evaluate_results(raw_results_path=raw_path, output_dir=tmp, n_bootstrap=200)

            data = load_dashboard_data(project_root=PROJECT_ROOT, results_dir=tmp)
            self.assertTrue(data.has_actual_results)
            self.assertFalse(data.has_dry_run_only)

            models, cats, strats = get_filter_options(data)
            self.assertEqual(models, ["llama-3.2-3b-instruct", "qwen2.5-1.5b-instruct"])
            self.assertEqual(cats, ["general_knowledge", "math_gsm8k"])
            self.assertEqual(strats, ["direct", "reasoning"])

            f_eval = filter_evaluation_df(
                data.evaluation_df,
                models=["qwen2.5-1.5b-instruct"],
                categories=["math_gsm8k"],
                strategies=["direct", "reasoning"],
            )
            self.assertEqual(len(f_eval), 2)

            kpis_no_cost = compute_overview_kpis(f_eval)
            self.assertEqual(kpis_no_cost["total_evaluations"], 8)
            self.assertEqual(kpis_no_cost["num_models"], 1)
            self.assertEqual(kpis_no_cost["num_categories"], 1)
            self.assertAlmostEqual(kpis_no_cost["direct_accuracy_pct"], 50.0)
            self.assertAlmostEqual(kpis_no_cost["reasoning_accuracy_pct"], 100.0)
            # Missing cost for qwen2.5-1.5b-instruct must remain None, never 0.0
            self.assertIsNone(kpis_no_cost["total_estimated_cost_usd"])

            f_comp = filter_comparison_df(
                data.comparison_df,
                models=["llama-3.2-3b-instruct"],
                categories=["general_knowledge"],
            )
            self.assertEqual(len(f_comp), 1)
            self.assertEqual(f_comp.iloc[0]["model_id"], "llama-3.2-3b-instruct")

            f_stats = filter_statistical_tests(
                data.statistical_tests,
                models=["llama-3.2-3b-instruct"],
                categories=["math_gsm8k"],
            )
            self.assertEqual(len(f_stats), 1)
            flat_stats = flatten_statistical_tests(f_stats)
            self.assertEqual(len(flat_stats), 1)
            self.assertIn("mcnemar_exact_p_value", flat_stats.columns)

            csv_bytes = dataframe_to_csv_bytes(f_eval)
            roundtrip = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
            self.assertEqual(len(roundtrip), 2)

    def test_dashboard_app_module_and_formatters(self) -> None:
        self.assertTrue(callable(dashboard_app.main))
        self.assertEqual(
            dashboard_app._format_category("math_gsm8k"),
            "Mathematical Reasoning (GSM8K)",
        )
        self.assertEqual(dashboard_app._fmt_pct(75.125), "75.12%")
        self.assertEqual(dashboard_app._fmt_pct(None), "N/A")
        self.assertEqual(dashboard_app._fmt_cost(None), "N/A")
        self.assertEqual(dashboard_app._fmt_cost(0.001234), "$0.001234")


if __name__ == "__main__":
    unittest.main()
