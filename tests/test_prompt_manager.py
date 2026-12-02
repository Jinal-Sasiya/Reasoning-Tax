"""Unit and integration tests for src.prompt_manager."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prompt_manager import (
    build_answer_instruction,
    build_prompt,
    format_options_section,
    load_prompt_template,
)


def _extract_shared_body(prompt: str) -> str:
    """Extract the Question -> answer-instruction slice shared by both strategies."""
    start = prompt.index("Question:\n")
    end = prompt.index("Respond strictly in this format:")
    return prompt[start:end]


class TestPromptManager(unittest.TestCase):
    """Verify prompt loading, formatting, consistency, and zero leakage."""

    def test_load_both_strategies_and_aliases(self) -> None:
        direct_tpl = load_prompt_template("direct")
        reasoning_tpl = load_prompt_template("reasoning")
        cot_tpl = load_prompt_template("cot")

        self.assertTrue(direct_tpl.strip())
        self.assertTrue(reasoning_tpl.strip())
        self.assertEqual(reasoning_tpl, cot_tpl)
        self.assertIn("Final Answer: <answer>", direct_tpl)
        self.assertIn("Final Answer: <answer>", reasoning_tpl)
        self.assertIn("Reasoning:", reasoning_tpl)
        self.assertNotIn("Reasoning:", direct_tpl)

        with self.assertRaises(ValueError):
            load_prompt_template("unknown_strategy")

    def test_math_question_without_options(self) -> None:
        record = {
            "question": "If a train travels 60 miles per hour for 2 hours, how many miles does it travel?",
            "options": None,
        }
        direct = build_prompt(record, "direct")
        reasoning = build_prompt(record, "reasoning")

        for prompt in (direct, reasoning):
            self.assertIn(record["question"], prompt)
            self.assertNotIn("Options:", prompt)
            self.assertIn("final numerical value", prompt)
            self.assertIn("Final Answer: <answer>", prompt)

        self.assertEqual(_extract_shared_body(direct), _extract_shared_body(reasoning))

    def test_multiple_choice_question_with_options(self) -> None:
        record = {
            "question": "Which planet is closest to the Sun?",
            "options": {
                "A": "Venus",
                "B": "Mercury",
                "C": "Mars",
                "D": "Earth",
            },
        }
        direct = build_prompt(record, "direct")
        reasoning = build_prompt(record, "cot")

        for prompt in (direct, reasoning):
            self.assertIn(record["question"], prompt)
            self.assertIn("Options:\nA. Venus\nB. Mercury\nC. Mars\nD. Earth", prompt)
            self.assertIn("single selected option letter (A, B, C, D)", prompt)
            self.assertIn("Final Answer: <answer>", prompt)

        self.assertEqual(_extract_shared_body(direct), _extract_shared_body(reasoning))

    def test_curly_braces_in_question_or_options_preserved(self) -> None:
        record = {
            "question": "What is the cardinality of the set {1, 2, 3} when evaluating \\frac{1}{2}?",
            "options": None,
        }
        direct = build_prompt(record, "direct")
        reasoning = build_prompt(record, "reasoning")
        self.assertIn("{1, 2, 3}", direct)
        self.assertIn("\\frac{1}{2}", reasoning)

    def test_canary_reference_answers_and_metadata_never_exposed(self) -> None:
        sentinels = [
            "SENTINEL_QID_999",
            "SENTINEL_CATEGORY_SECRET",
            "SENTINEL_SOURCE_SECRET",
            "SENTINEL_CORRECT_ANSWER_424242",
            "SENTINEL_ORIG_ANSWER_FULL",
            "SENTINEL_REASONING_TRACE_STEP1",
            "SENTINEL_SUBJECT_SECRET",
            "SENTINEL_CONCEPT_SECRET",
            "SENTINEL_ORIG_ID_XYZ",
            "SENTINEL_OPTION_TEXT_SECRET",
        ]

        canary_math = {
            "question_id": "SENTINEL_QID_999",
            "category": "SENTINEL_CATEGORY_SECRET",
            "question": "Compute 6 * 7.",
            "options": None,
            "correct_answer": "SENTINEL_CORRECT_ANSWER_424242",
            "source_dataset": "SENTINEL_SOURCE_SECRET",
            "metadata": {
                "original_index": 999,
                "original_answer": "SENTINEL_ORIG_ANSWER_FULL #### SENTINEL_CORRECT_ANSWER_424242",
                "reasoning_trace": "SENTINEL_REASONING_TRACE_STEP1",
            },
        }
        canary_mc = {
            "question_id": "SENTINEL_QID_999",
            "category": "SENTINEL_CATEGORY_SECRET",
            "question": "Pick the correct choice.",
            "options": {"A": "Alpha", "B": "Beta", "C": "Gamma", "D": "Delta"},
            "correct_answer": "SENTINEL_CORRECT_ANSWER_424242",
            "source_dataset": "SENTINEL_SOURCE_SECRET",
            "metadata": {
                "subject": "SENTINEL_SUBJECT_SECRET",
                "question_concept": "SENTINEL_CONCEPT_SECRET",
                "original_id": "SENTINEL_ORIG_ID_XYZ",
                "correct_option_text": "SENTINEL_OPTION_TEXT_SECRET",
            },
        }

        for rec in (canary_math, canary_mc):
            for strategy in ("direct", "reasoning"):
                prompt = build_prompt(rec, strategy)
                for sentinel in sentinels:
                    self.assertNotIn(sentinel, prompt)

    def test_prepared_datasets_consistency_and_no_trace_leakage(self) -> None:
        dataset_files = [
            PROJECT_ROOT / "datasets" / "math_test.jsonl",
            PROJECT_ROOT / "datasets" / "general_knowledge_test.jsonl",
            PROJECT_ROOT / "datasets" / "common_sense_test.jsonl",
        ]
        for path in dataset_files:
            if not path.exists():
                self.skipTest(f"Dataset file not present: {path}")

        for path in dataset_files:
            with path.open("r", encoding="utf-8") as handle:
                records = [json.loads(line) for line in handle]

            self.assertEqual(len(records), 500)
            for rec in records:
                direct = build_prompt(rec, "direct")
                reasoning = build_prompt(rec, "reasoning")

                # Identical question, options, and answer instruction across strategies
                self.assertEqual(
                    _extract_shared_body(direct),
                    _extract_shared_body(reasoning),
                )
                self.assertIn("Final Answer: <answer>", direct)
                self.assertIn("Final Answer: <answer>", reasoning)

                meta = rec.get("metadata", {})
                if rec["source_dataset"] == "openai/gsm8k":
                    trace = meta.get("reasoning_trace", "")
                    orig_answer = meta.get("original_answer", "")
                    if trace:
                        self.assertNotIn(trace, direct)
                        self.assertNotIn(trace, reasoning)
                    if orig_answer:
                        self.assertNotIn(orig_answer, direct)
                        self.assertNotIn(orig_answer, reasoning)
                    self.assertNotIn("####", direct)
                    self.assertNotIn("####", reasoning)

                if "original_id" in meta:
                    self.assertNotIn(meta["original_id"], direct)
                    self.assertNotIn(meta["original_id"], reasoning)

                self.assertNotIn(rec["question_id"], direct)
                self.assertNotIn(rec["question_id"], reasoning)

    def test_validation_errors_on_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            build_prompt("not a mapping", "direct")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_prompt({"question": "   ", "options": None}, "direct")
        with self.assertRaises(ValueError):
            format_options_section({"": "Empty label"})
        with self.assertRaises(ValueError):
            build_answer_instruction({"A": "  "})


if __name__ == "__main__":
    unittest.main()
