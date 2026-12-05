"""Unit and integration tests for src.experiment_runner."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiment_runner import (
    REQUIRED_RESULT_FIELDS,
    evaluate_answer,
    load_category_datasets,
    load_completed_keys,
    load_project_config,
    run_experiment,
)
from src.inference_client import create_client


class TestExperimentRunner(unittest.TestCase):
    """Verify reproducible experiment execution, resume, dedup, and mocked inference."""

    def test_load_all_three_datasets_consistently(self) -> None:
        cfg = load_project_config(PROJECT_ROOT / "configs" / "config.yaml")
        all_records = load_category_datasets(project_root=PROJECT_ROOT, config=cfg)
        self.assertEqual(len(all_records), 1500)

        categories = {r["category"] for r in all_records}
        self.assertEqual(
            categories,
            {"math_gsm8k", "general_knowledge", "commonsense_reasoning"},
        )

        subset_a = load_category_datasets(
            project_root=PROJECT_ROOT, config=cfg, limit_per_category=3
        )
        subset_b = load_category_datasets(
            project_root=PROJECT_ROOT, config=cfg, limit_per_category=3
        )
        self.assertEqual(len(subset_a), 9)
        self.assertEqual(
            [r["question_id"] for r in subset_a],
            [r["question_id"] for r in subset_b],
        )

    def test_dry_run_both_strategies_required_fields_and_null_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            results_file = tmp / "raw_results.jsonl"
            metadata_file = tmp / "experiment_metadata.json"

            summary = run_experiment(
                project_root=PROJECT_ROOT,
                model_ids=["qwen2.5-1.5b-instruct"],
                limit_per_category=2,
                results_path=results_file,
                metadata_path=metadata_file,
                dry_run=True,
                experiment_id="test_dry_run_1",
            )

            self.assertTrue(summary.dry_run)
            self.assertEqual(summary.total_planned, 12)
            self.assertEqual(summary.executed, 12)
            self.assertEqual(summary.records_written, 12)
            self.assertEqual(summary.failed, 0)

            rows = [
                json.loads(line)
                for line in results_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 12)

            direct_qids = [r["question_id"] for r in rows if r["strategy"] == "direct"]
            reasoning_qids = [
                r["question_id"] for r in rows if r["strategy"] == "reasoning"
            ]
            self.assertEqual(len(direct_qids), 6)
            self.assertEqual(direct_qids, reasoning_qids)

            for row in rows:
                for field in REQUIRED_RESULT_FIELDS:
                    self.assertIn(field, row)
                # Missing telemetry must remain null (None), never fabricated
                self.assertIsNone(row["input_tokens"])
                self.assertIsNone(row["output_tokens"])
                self.assertIsNone(row["total_tokens"])
                self.assertIsNone(row["server_inference_duration_sec"])
                self.assertIsNone(row["gpu_execution_time_sec"])
                self.assertIsNone(row["estimated_monetary_cost_usd"])
                self.assertNotIn("####", row["prompt"])

            meta = json.loads(metadata_file.read_text(encoding="utf-8"))
            self.assertEqual(meta["latest_experiment_id"], "test_dry_run_1")
            self.assertEqual(meta["total_runs_recorded"], 1)
            self.assertEqual(meta["runs"][0]["executed_count"], 12)

    def test_resume_and_duplicate_prevention(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            results_file = tmp / "raw_results.jsonl"
            metadata_file = tmp / "experiment_metadata.json"

            first = run_experiment(
                project_root=PROJECT_ROOT,
                model_ids=["qwen2.5-1.5b-instruct"],
                limit_per_category=1,
                results_path=results_file,
                metadata_path=metadata_file,
                dry_run=True,
                resume=True,
                experiment_id="run_1",
            )
            self.assertEqual(first.executed, 6)
            self.assertEqual(first.skipped_existing, 0)

            # Expand limit to 2 per category with resume=True -> only 6 new rows added
            second = run_experiment(
                project_root=PROJECT_ROOT,
                model_ids=["qwen2.5-1.5b-instruct"],
                limit_per_category=2,
                results_path=results_file,
                metadata_path=metadata_file,
                dry_run=True,
                resume=True,
                experiment_id="run_2",
            )
            self.assertEqual(second.total_planned, 12)
            self.assertEqual(second.skipped_existing, 6)
            self.assertEqual(second.executed, 6)
            self.assertEqual(second.records_written, 6)

            # Even with resume=False on the same output file, duplicates must be prevented
            third = run_experiment(
                project_root=PROJECT_ROOT,
                model_ids=["qwen2.5-1.5b-instruct"],
                limit_per_category=2,
                results_path=results_file,
                metadata_path=metadata_file,
                dry_run=True,
                resume=False,
                experiment_id="run_3",
            )
            self.assertEqual(third.records_written, 0)

            lines = [
                json.loads(line)
                for line in results_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(lines), 12)
            unique_keys = {
                (r["model_id"], r["question_id"], r["strategy"]) for r in lines
            }
            self.assertEqual(len(unique_keys), 12)

    def test_mocked_http_client_and_prompt_leakage_and_scoring(self) -> None:
        # Prepare a tiny isolated project fixture with canary secrets to verify zero leakage
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "configs").mkdir()
            (tmp / "datasets").mkdir()
            (tmp / "prompts").mkdir()
            (tmp / "results").mkdir()

            # Copy real prompts and models config
            for p_name in ("direct_prompt.txt", "reasoning_prompt.txt"):
                (tmp / "prompts" / p_name).write_text(
                    (PROJECT_ROOT / "prompts" / p_name).read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            (tmp / "configs" / "models.yaml").write_text(
                (PROJECT_ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (tmp / "configs" / "config.yaml").write_text(
                (PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )

            math_rec = {
                "question_id": "canary_math_1",
                "category": "math_gsm8k",
                "question": "What is 10 + 15?",
                "options": None,
                "correct_answer": "25",
                "source_dataset": "openai/gsm8k",
                "metadata": {
                    "original_answer": "SECRET_TRACE_XYZ\n#### 25",
                    "reasoning_trace": "SECRET_TRACE_XYZ",
                },
            }
            mc_rec = {
                "question_id": "canary_mc_1",
                "category": "general_knowledge",
                "question": "Which option is CanaryCorrect?",
                "options": {"A": "WrongOne", "B": "RightOne", "C": "Other", "D": "None"},
                "correct_answer": "B",
                "source_dataset": "cais/mmlu",
                "metadata": {"subject": "SECRET_SUBJECT_XYZ"},
            }
            cs_rec = {
                "question_id": "canary_cs_1",
                "category": "commonsense_reasoning",
                "question": "Pick option C.",
                "options": {"A": "One", "B": "Two", "C": "Three", "D": "Four", "E": "Five"},
                "correct_answer": "C",
                "source_dataset": "tau/commonsense_qa",
                "metadata": {"question_concept": "SECRET_CONCEPT_XYZ"},
            }
            (tmp / "datasets" / "math_test.jsonl").write_text(
                json.dumps(math_rec) + "\n", encoding="utf-8"
            )
            (tmp / "datasets" / "general_knowledge_test.jsonl").write_text(
                json.dumps(mc_rec) + "\n", encoding="utf-8"
            )
            (tmp / "datasets" / "common_sense_test.jsonl").write_text(
                json.dumps(cs_rec) + "\n", encoding="utf-8"
            )

            seen_prompts: list[str] = []

            def handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                user_prompt = body["messages"][-1]["content"]
                seen_prompts.append(user_prompt)

                if "10 + 15" in user_prompt:
                    text = (
                        "Reasoning: 10 plus 15 equals 25.\nFinal Answer: 25"
                        if "Reasoning:" in user_prompt
                        else "Final Answer: 25"
                    )
                elif "CanaryCorrect" in user_prompt:
                    text = "Final Answer: B"
                else:
                    text = "Final Answer: A"  # Intentionally wrong for cs_rec

                return httpx.Response(
                    200,
                    json={
                        "model": "meta-llama/llama-3.2-3b-instruct",
                        "choices": [
                            {"message": {"content": text}, "finish_reason": "stop"}
                        ],
                        "usage": {
                            "prompt_tokens": 40,
                            "completion_tokens": 12,
                            "total_tokens": 52,
                        },
                    },
                )

            http_client = httpx.Client(transport=httpx.MockTransport(handler))

            def factory(mid: str, prov: str | None):
                return create_client(
                    model_id=mid,
                    provider=prov or "openrouter",
                    models_config_path=tmp / "configs" / "models.yaml",
                    load_env=False,
                    http_client=http_client,
                    sleep_fn=lambda _: None,
                )

            with patch.dict(os.environ, {"OPENROUTER_API_KEY": "dummy-key"}, clear=False):
                summary = run_experiment(
                    project_root=tmp,
                    model_ids=["llama-3.2-3b-instruct"],
                    provider="openrouter",
                    dry_run=False,
                    client_factory=factory,
                    experiment_id="mock_http_exp",
                )
            http_client.close()

            self.assertEqual(summary.executed, 6)
            self.assertEqual(len(seen_prompts), 6)
            for p in seen_prompts:
                self.assertNotIn("SECRET_TRACE_XYZ", p)
                self.assertNotIn("SECRET_SUBJECT_XYZ", p)
                self.assertNotIn("SECRET_CONCEPT_XYZ", p)
                self.assertNotIn("canary_math_1", p)

            rows = [
                json.loads(line)
                for line in (tmp / "results" / "raw_results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 6)
            by_key = {(r["question_id"], r["strategy"]): r for r in rows}

            self.assertTrue(by_key[("canary_math_1", "direct")]["is_correct"])
            self.assertTrue(by_key[("canary_math_1", "reasoning")]["is_correct"])
            self.assertEqual(
                by_key[("canary_math_1", "reasoning")]["raw_response"],
                "Reasoning: 10 plus 15 equals 25.\nFinal Answer: 25",
            )
            self.assertTrue(by_key[("canary_mc_1", "direct")]["is_correct"])
            self.assertFalse(by_key[("canary_cs_1", "direct")]["is_correct"])
            self.assertIsNone(by_key[("canary_math_1", "direct")]["gpu_execution_time_sec"])
            self.assertEqual(by_key[("canary_math_1", "direct")]["total_tokens"], 52)

    def test_answer_evaluation_edge_cases(self) -> None:
        self.assertTrue(evaluate_answer("2,280", "2280", None))
        self.assertTrue(evaluate_answer("$18.00", "18", None))
        self.assertTrue(evaluate_answer("2 hours", "2", None))
        self.assertTrue(evaluate_answer("1650", "1650", None))
        self.assertTrue(evaluate_answer("0.75", "3/4", None))
        self.assertFalse(evaluate_answer(None, "18", None))
        self.assertTrue(evaluate_answer("b.", "B", {"A": "x", "B": "y"}))
        self.assertTrue(evaluate_answer("(A)", "A", {"A": "x", "B": "y"}))
        self.assertTrue(evaluate_answer("B. slurred speech", "B", {"A": "x", "B": "slurred speech"}))
        self.assertTrue(evaluate_answer("A. silent", "A", {"A": "silent", "B": "loud"}))
        self.assertFalse(evaluate_answer("C", "A", {"A": "x", "B": "y"}))

    def test_dry_run_records_ignored_when_resuming_real_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            shared_results = tmp / "shared_results.jsonl"
            metadata_file = tmp / "experiment_metadata.json"

            # Direct unit test of load_completed_keys with mixed dry_run & real records
            shared_results.write_text(
                "\n".join(
                    [
                        json.dumps({"model_id": "m1", "question_id": "q1", "strategy": "direct", "dry_run": True}),
                        json.dumps({"model_id": "m1", "question_id": "q2", "strategy": "direct", "dry_run": False}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                load_completed_keys(shared_results, ignore_dry_run=True),
                {("m1", "q2", "direct")},
            )
            self.assertEqual(
                load_completed_keys(shared_results, ignore_dry_run=False),
                {("m1", "q1", "direct"), ("m1", "q2", "direct")},
            )

            # End-to-end: dry-run writes to shared_results; real run must NOT skip them
            fresh_results = tmp / "raw_results.jsonl"
            dry_summary = run_experiment(
                project_root=PROJECT_ROOT,
                model_ids=["llama-3.2-3b-instruct"],
                limit_per_category=1,
                results_path=fresh_results,
                metadata_path=metadata_file,
                dry_run=True,
                resume=True,
                experiment_id="dry_into_shared",
            )
            self.assertEqual(dry_summary.executed, 6)

            def handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={
                        "model": "meta-llama/llama-3.2-3b-instruct",
                        "choices": [{"message": {"content": "Final Answer: A"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                    },
                )

            http_client = httpx.Client(transport=httpx.MockTransport(handler))

            def factory(mid: str, prov: str | None):
                return create_client(
                    model_id=mid,
                    provider="openrouter",
                    models_config_path=PROJECT_ROOT / "configs" / "models.yaml",
                    load_env=False,
                    http_client=http_client,
                    sleep_fn=lambda _: None,
                )

            try:
                with patch.dict(os.environ, {"OPENROUTER_API_KEY": "dummy-key"}, clear=False):
                    real_first = run_experiment(
                        project_root=PROJECT_ROOT,
                        model_ids=["llama-3.2-3b-instruct"],
                        provider="openrouter",
                        limit_per_category=1,
                        results_path=fresh_results,
                        metadata_path=metadata_file,
                        dry_run=False,
                        resume=True,
                        client_factory=factory,
                        experiment_id="real_after_dry",
                    )
                    real_second = run_experiment(
                        project_root=PROJECT_ROOT,
                        model_ids=["llama-3.2-3b-instruct"],
                        provider="openrouter",
                        limit_per_category=1,
                        results_path=fresh_results,
                        metadata_path=metadata_file,
                        dry_run=False,
                        resume=True,
                        client_factory=factory,
                        experiment_id="real_resume",
                    )
            finally:
                http_client.close()

            self.assertEqual(real_first.skipped_existing, 0)
            self.assertEqual(real_first.executed, 6)
            self.assertEqual(real_second.skipped_existing, 6)
            self.assertEqual(real_second.executed, 0)

    def test_config_strategies_match_runner_names(self) -> None:
        cfg = load_project_config(PROJECT_ROOT / "configs" / "config.yaml")
        strategy_names = [s["name"] for s in cfg.get("strategies", [])]
        self.assertEqual(strategy_names, ["direct", "reasoning"])


if __name__ == "__main__":
    unittest.main()
