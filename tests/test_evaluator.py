"""Unit and integration tests for src.evaluator."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import (
    COMPARISON_SUMMARY_COLUMNS,
    EVALUATION_SUMMARY_COLUMNS,
    bootstrap_accuracy_diff_ci,
    evaluate_record_correctness,
    evaluate_results,
    extract_gsm8k_numeric_answer,
    normalize_multiple_choice_answer,
    normalize_numeric_answer,
    rescore_results_jsonl,
    run_mcnemar_test,
)


def _make_record(
    *,
    qid: str,
    category: str,
    model_id: str,
    strategy: str,
    extracted: str | None,
    correct: str,
    in_tok: int | None = 100,
    out_tok: int | None = 10,
    lat: float = 0.5,
    srv_dur: float | None = None,
    gpu_time: float | None = None,
    cost: float | None = 0.001,
    dry_run: bool = False,
    provider: str = "hosted_gpu",
) -> dict:
    tot_tok = (
        in_tok + out_tok
        if (in_tok is not None and out_tok is not None)
        else None
    )
    return {
        "experiment_id": "exp_synthetic",
        "question_id": qid,
        "category": category,
        "model_id": model_id,
        "provider": provider,
        "strategy": strategy,
        "prompt": "Synthetic prompt",
        "raw_response": f"Final Answer: {extracted}" if extracted is not None else "No tag",
        "extracted_final_answer": extracted,
        "correct_answer": correct,
        "is_correct": False,  # Evaluator recomputes cleanly
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": tot_tok,
        "client_response_latency_sec": lat,
        "server_inference_duration_sec": srv_dur,
        "gpu_execution_time_sec": gpu_time,
        "estimated_monetary_cost_usd": cost,
        "finish_reason": "stop",
        "is_truncated": False,
        "timestamp_utc": "2026-12-01T00:00:00Z",
        "dry_run": dry_run,
    }


class TestAnswerNormalizationAndCorrectness(unittest.TestCase):
    """Test answer normalization and ground-truth comparison."""

    def test_numerical_normalization_and_equivalences(self) -> None:
        self.assertEqual(extract_gsm8k_numeric_answer("2,280"), "2280")
        self.assertEqual(extract_gsm8k_numeric_answer("$18.00"), "18")
        self.assertEqual(extract_gsm8k_numeric_answer("-$18.50"), "-18.5")
        self.assertEqual(extract_gsm8k_numeric_answer("18 dollars."), "18")
        self.assertEqual(extract_gsm8k_numeric_answer("Calculation\n#### 2,280"), "2280")
        self.assertEqual(extract_gsm8k_numeric_answer("Final Answer: **42.0**"), "42")
        self.assertEqual(normalize_numeric_answer("3/4"), Fraction(3, 4))
        self.assertEqual(normalize_numeric_answer("0.75"), Fraction(3, 4))
        self.assertIsNone(extract_gsm8k_numeric_answer("cannot be determined"))

    def test_multiple_choice_normalization(self) -> None:
        self.assertEqual(normalize_multiple_choice_answer("a"), "A")
        self.assertEqual(normalize_multiple_choice_answer(" B. "), "B")
        self.assertEqual(normalize_multiple_choice_answer("(c)"), "C")
        self.assertEqual(normalize_multiple_choice_answer("Option D"), "D")
        self.assertEqual(normalize_multiple_choice_answer("A. Realism"), "A")
        self.assertEqual(normalize_multiple_choice_answer("Final Answer: **E**"), "E")
        self.assertIsNone(normalize_multiple_choice_answer("E", valid_options=["A", "B", "C", "D"]))
        self.assertIsNone(normalize_multiple_choice_answer("Unknown"))

    def test_correctness_and_incorrect_detection(self) -> None:
        self.assertTrue(
            evaluate_record_correctness(
                _make_record(
                    qid="m1",
                    category="math_gsm8k",
                    model_id="m",
                    strategy="direct",
                    extracted="$2,280.00",
                    correct="2280",
                )
            )
        )
        self.assertFalse(
            evaluate_record_correctness(
                _make_record(
                    qid="m2",
                    category="math_gsm8k",
                    model_id="m",
                    strategy="direct",
                    extracted="2281",
                    correct="2280",
                )
            )
        )
        self.assertTrue(
            evaluate_record_correctness(
                _make_record(
                    qid="g1",
                    category="general_knowledge",
                    model_id="m",
                    strategy="direct",
                    extracted="b.",
                    correct="B",
                )
            )
        )
        self.assertFalse(
            evaluate_record_correctness(
                _make_record(
                    qid="g2",
                    category="commonsense_reasoning",
                    model_id="m",
                    strategy="direct",
                    extracted=None,
                    correct="A",
                )
            )
        )


class TestStatisticalAnalysis(unittest.TestCase):
    """Test McNemar's test and paired bootstrap confidence intervals."""

    def test_mcnemar_significant_and_degenerate_cases(self) -> None:
        # 20 items: 5 both right, 10 reasoning-only right (c=10), 0 direct-only (b=0), 5 both wrong
        d = [True] * 5 + [False] * 10 + [False] * 5
        r = [True] * 5 + [True] * 10 + [False] * 5
        res = run_mcnemar_test(d, r)
        self.assertTrue(res["valid"])
        self.assertEqual(res["both_correct"], 5)
        self.assertEqual(res["direct_only_correct"], 0)
        self.assertEqual(res["reasoning_only_correct"], 10)
        self.assertTrue(res["significant_at_0_05"])
        self.assertLess(res["exact_p_value"], 0.01)

        # Zero discordant pairs -> invalid/unavailable
        same = [True, False, True]
        deg = run_mcnemar_test(same, same)
        self.assertFalse(deg["valid"])
        self.assertEqual(deg["reason"], "zero_discordant_pairs")
        self.assertIsNone(deg["exact_p_value"])

        # Empty -> invalid
        empty = run_mcnemar_test([], [])
        self.assertFalse(empty["valid"])
        self.assertEqual(empty["reason"], "no_paired_questions")

    def test_bootstrap_confidence_intervals(self) -> None:
        d = [True] * 4 + [False] * 12 + [False] * 4
        r = [True] * 4 + [True] * 12 + [False] * 4
        ci = bootstrap_accuracy_diff_ci(d, r, n_bootstrap=1000, seed=42)
        self.assertTrue(ci["valid"])
        self.assertEqual(ci["observed_diff_pp"], 60.0)
        self.assertLessEqual(ci["ci_lower_pp"], ci["observed_diff_pp"])
        self.assertGreaterEqual(ci["ci_upper_pp"], ci["observed_diff_pp"])
        self.assertTrue(ci["significant"])
        self.assertGreater(ci["ci_lower_pp"], 0.0)

        insufficient = bootstrap_accuracy_diff_ci([True], [False])
        self.assertFalse(insufficient["valid"])
        self.assertEqual(insufficient["reason"], "insufficient_paired_samples_for_bootstrap")


class TestEvaluationPipeline(unittest.TestCase):
    """Test end-to-end aggregation, comparisons, missing telemetry, and edge cases."""

    def test_full_synthetic_evaluation_comparison_and_missing_telemetry(self) -> None:
        records = []
        # 10 paired math questions: direct 4/10 (40%), reasoning 8/10 (80%)
        # + 40 pp improvement, +100% relative improvement
        for i in range(10):
            d_ans = "10" if i < 4 else "99"
            r_ans = "10" if i < 8 else "99"
            # Leave gpu_execution_time_sec=None across all records to verify null preservation
            records.append(
                _make_record(
                    qid=f"q_{i}",
                    category="math_gsm8k",
                    model_id="qwen2.5-1.5b-instruct",
                    strategy="direct",
                    extracted=d_ans,
                    correct="10",
                    in_tok=100,
                    out_tok=10,
                    lat=0.4,
                    srv_dur=0.3 if i % 2 == 0 else None,
                    gpu_time=None,
                    cost=0.001,
                )
            )
            records.append(
                _make_record(
                    qid=f"q_{i}",
                    category="math_gsm8k",
                    model_id="qwen2.5-1.5b-instruct",
                    strategy="reasoning",
                    extracted=r_ans,
                    correct="10",
                    in_tok=100,
                    out_tok=90,
                    lat=1.2,
                    srv_dur=1.0 if i % 2 == 0 else None,
                    gpu_time=None,
                    cost=0.005,
                )
            )

        # Add one unpaired direct-only question & one dry-run record that MUST be excluded
        records.append(
            _make_record(
                qid="q_unpaired",
                category="math_gsm8k",
                model_id="qwen2.5-1.5b-instruct",
                strategy="direct",
                extracted="10",
                correct="10",
                in_tok=None,
                out_tok=None,
                lat=0.5,
                cost=None,
            )
        )
        records.append(
            _make_record(
                qid="q_dry",
                category="math_gsm8k",
                model_id="qwen2.5-1.5b-instruct",
                strategy="direct",
                extracted="10",
                correct="10",
                dry_run=True,
                provider="mock_dry_run",
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_path = tmp / "raw_results.jsonl"
            raw_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n",
                encoding="utf-8",
            )

            outputs = evaluate_results(
                raw_results_path=raw_path,
                output_dir=tmp,
                n_bootstrap=500,
                seed=42,
            )

            self.assertEqual(outputs.records_loaded, 22)
            self.assertEqual(outputs.excluded_dry_run_records, 1)
            self.assertEqual(outputs.records_evaluated, 21)
            self.assertEqual(outputs.evaluation_rows, 2)
            self.assertEqual(outputs.comparison_rows, 1)

            eval_df = pd.read_csv(outputs.evaluation_summary_path)
            self.assertEqual(tuple(eval_df.columns), EVALUATION_SUMMARY_COLUMNS)
            direct_row = eval_df[eval_df["strategy"] == "direct"].iloc[0]
            reasoning_row = eval_df[eval_df["strategy"] == "reasoning"].iloc[0]

            # Direct has 11 questions (10 paired + 1 unpaired), 5/11 correct
            self.assertEqual(direct_row["total_questions"], 11)
            self.assertEqual(direct_row["correct_answers"], 5)
            self.assertEqual(direct_row["token_usage_available_count"], 10)
            # Missing tokens on q_unpaired must NOT be treated as 0 -> avg over 10 is still 10.0
            self.assertAlmostEqual(direct_row["avg_output_tokens"], 10.0)
            # Missing GPU timing for all rows -> must remain NaN/null, NEVER 0.0
            self.assertTrue(pd.isna(direct_row["avg_gpu_execution_time_sec"]))
            self.assertAlmostEqual(direct_row["total_estimated_monetary_cost_usd"], 0.01)

            self.assertEqual(reasoning_row["total_questions"], 10)
            self.assertEqual(reasoning_row["correct_answers"], 8)
            self.assertAlmostEqual(reasoning_row["accuracy_pct"], 80.0)
            self.assertAlmostEqual(reasoning_row["total_estimated_monetary_cost_usd"], 0.05)

            comp_df = pd.read_csv(outputs.comparison_summary_path)
            self.assertEqual(tuple(comp_df.columns), COMPARISON_SUMMARY_COLUMNS)
            comp = comp_df.iloc[0]
            self.assertEqual(comp["paired_questions"], 10)
            self.assertEqual(comp["direct_only_questions"], 1)
            self.assertEqual(comp["reasoning_only_questions"], 0)
            self.assertAlmostEqual(comp["direct_accuracy_pct"], 40.0)
            self.assertAlmostEqual(comp["reasoning_accuracy_pct"], 80.0)
            self.assertAlmostEqual(comp["accuracy_improvement_pp"], 40.0)
            self.assertAlmostEqual(comp["relative_accuracy_improvement_pct"], 100.0)
            self.assertAlmostEqual(comp["additional_output_tokens"], 80.0)
            # Total tokens: direct=110, reasoning=190 -> +72.7273%
            self.assertAlmostEqual(comp["token_overhead_pct"], 72.7273, places=3)
            # Latency: direct=0.4, reasoning=1.2 -> +200%
            self.assertAlmostEqual(comp["latency_overhead_pct"], 200.0)
            self.assertAlmostEqual(comp["additional_cost_usd"], 0.04)
            self.assertAlmostEqual(
                comp["accuracy_improvement_pp_per_additional_token"], 40.0 / 80.0
            )
            self.assertAlmostEqual(
                comp["accuracy_improvement_pp_per_additional_sec"], 40.0 / 0.8
            )

            stats = json.loads(outputs.statistical_tests_path.read_text(encoding="utf-8"))
            self.assertEqual(stats["status"], "completed")
            self.assertEqual(stats["excluded_dry_run_records"], 1)
            cat_stat = stats["by_model_and_category"][0]
            self.assertTrue(cat_stat["mcnemar_test"]["valid"])
            self.assertTrue(cat_stat["bootstrap_ci"]["valid"])

    def test_empty_results_file_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_path = tmp / "raw_results.jsonl"
            raw_path.write_text("", encoding="utf-8")

            outputs = evaluate_results(raw_results_path=raw_path, output_dir=tmp)
            self.assertEqual(outputs.records_evaluated, 0)
            self.assertEqual(outputs.evaluation_rows, 0)
            self.assertEqual(outputs.comparison_rows, 0)

            eval_df = pd.read_csv(outputs.evaluation_summary_path)
            comp_df = pd.read_csv(outputs.comparison_summary_path)
            self.assertEqual(tuple(eval_df.columns), EVALUATION_SUMMARY_COLUMNS)
            self.assertEqual(tuple(comp_df.columns), COMPARISON_SUMMARY_COLUMNS)

            stats = json.loads(outputs.statistical_tests_path.read_text(encoding="utf-8"))
            self.assertEqual(stats["status"], "no_non_dry_run_records")
            self.assertEqual(stats["records_evaluated"], 0)

    def test_offline_rescore_and_recalc_from_stored_raw_responses(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw_path = tmp / "pilot_raw_results.jsonl"
            stale_rows = [
                {
                    **_make_record(
                        qid="q_math_1",
                        category="math_gsm8k",
                        model_id="qwen2.5-1.5b-instruct",
                        strategy="direct",
                        extracted=None,
                        correct="1650",
                    ),
                    "raw_response": "<answer>1650",
                },
                {
                    **_make_record(
                        qid="q_math_2",
                        category="math_gsm8k",
                        model_id="qwen2.5-1.5b-instruct",
                        strategy="direct",
                        extracted=None,
                        correct="12",
                    ),
                    "raw_response": "12",
                },
                {
                    **_make_record(
                        qid="q_math_3",
                        category="math_gsm8k",
                        model_id="qwen2.5-1.5b-instruct",
                        strategy="direct",
                        extracted=None,
                        correct="2",
                    ),
                    "raw_response": "<answer>2 hours</answer>",
                },
                {
                    **_make_record(
                        qid="q_mc_1",
                        category="general_knowledge",
                        model_id="qwen2.5-1.5b-instruct",
                        strategy="direct",
                        extracted=None,
                        correct="B",
                    ),
                    "raw_response": "B. slurred speech",
                },
                {
                    **_make_record(
                        qid="q_mc_2",
                        category="commonsense_reasoning",
                        model_id="qwen2.5-1.5b-instruct",
                        strategy="direct",
                        extracted=None,
                        correct="A",
                    ),
                    "raw_response": "A. silent",
                },
                {
                    **_make_record(
                        qid="q_mc_3",
                        category="general_knowledge",
                        model_id="qwen2.5-1.5b-instruct",
                        strategy="direct",
                        extracted=None,
                        correct="D",
                    ),
                    "raw_response": "D.",
                },
            ]
            raw_path.write_text(
                "\n".join(json.dumps(r) for r in stale_rows) + "\n",
                encoding="utf-8",
            )

            # evaluate_results recalculates without modifying input JSONL or rerunning inference
            outputs = evaluate_results(raw_results_path=raw_path, output_dir=tmp / "eval")
            eval_df = pd.read_csv(outputs.evaluation_summary_path)
            self.assertEqual(int(eval_df["correct_answers"].sum()), 6)
            self.assertEqual(int(eval_df["unparsed_answer_count"].sum()), 0)

            # Offline JSONL rescore updates extracted_final_answer & is_correct while preserving raw_response
            summary = rescore_results_jsonl(raw_path, backup=True)
            self.assertEqual(summary["updated_records"], 6)
            self.assertTrue((tmp / "pilot_raw_results.jsonl.pre_rescore.bak").exists())

            reloaded = [
                json.loads(line)
                for line in raw_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(
                [r["extracted_final_answer"] for r in reloaded],
                ["1650", "12", "2 hours", "B. slurred speech", "A. silent", "D."],
            )
            self.assertTrue(all(r["is_correct"] is True for r in reloaded))
            self.assertEqual(
                [r["raw_response"] for r in reloaded],
                [r["raw_response"] for r in stale_rows],
            )


if __name__ == "__main__":
    unittest.main()
