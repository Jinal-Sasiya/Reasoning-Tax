"""Evaluation and statistical comparison engine for The Reasoning Tax."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

try:
    from src.response_parser import extract_final_answer
except ImportError:  # pragma: no cover
    from response_parser import extract_final_answer

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVALUATION_SUMMARY_COLUMNS: tuple[str, ...] = (
    "model_id",
    "category",
    "strategy",
    "total_questions",
    "correct_answers",
    "accuracy_pct",
    "avg_input_tokens",
    "avg_output_tokens",
    "avg_total_tokens",
    "avg_client_response_latency_sec",
    "avg_server_inference_duration_sec",
    "avg_gpu_execution_time_sec",
    "total_estimated_monetary_cost_usd",
    "token_usage_available_count",
    "server_duration_available_count",
    "gpu_timing_available_count",
    "cost_available_count",
    "truncated_count",
    "unparsed_answer_count",
)

COMPARISON_SUMMARY_COLUMNS: tuple[str, ...] = (
    "model_id",
    "category",
    "paired_questions",
    "direct_only_questions",
    "reasoning_only_questions",
    "direct_accuracy_pct",
    "reasoning_accuracy_pct",
    "accuracy_improvement_pp",
    "relative_accuracy_improvement_pct",
    "direct_avg_output_tokens",
    "reasoning_avg_output_tokens",
    "additional_output_tokens",
    "direct_avg_total_tokens",
    "reasoning_avg_total_tokens",
    "token_overhead_pct",
    "direct_avg_latency_sec",
    "reasoning_avg_latency_sec",
    "additional_latency_sec",
    "latency_overhead_pct",
    "direct_total_cost_usd",
    "reasoning_total_cost_usd",
    "additional_cost_usd",
    "accuracy_improvement_pp_per_additional_token",
    "accuracy_improvement_pp_per_additional_sec",
)

_MC_PREFIX_RE = re.compile(
    r"^\s*(?:(?:option|choice)\s+)?[\(\[]?\s*([A-Ea-e])\s*[\)\]]?(?:\s*[\.:\-\)]\s*.*)?$",
    re.IGNORECASE,
)
_NUMERIC_CANDIDATE_RE = re.compile(
    r"^\s*[$€£]?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*\d+)?)\s*(?:%|[a-zA-Z]+)?[\.\,\;\:\!\?]*\s*$"
)
_TRAILING_NUMBER_RE = re.compile(
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*\d+)?)"
)


@dataclass(frozen=True)
class EvaluationOutputs:
    """Paths and summary metadata produced by evaluate_results()."""

    evaluation_summary_path: Path
    comparison_summary_path: Path
    statistical_tests_path: Path
    records_loaded: int
    records_evaluated: int
    excluded_dry_run_records: int
    evaluation_rows: int
    comparison_rows: int


def _is_valid_number(value: Any) -> bool:
    """Return True if value is a finite int/float (and not bool/NaN)."""
    if isinstance(value, bool) or value is None:
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def _mean_non_null(values: Sequence[Any]) -> float | None:
    """Compute arithmetic mean of valid numbers, returning None if none exist."""
    valid = [float(v) for v in values if _is_valid_number(v)]
    if not valid:
        return None
    return sum(valid) / len(valid)


def _sum_non_null(values: Sequence[Any]) -> float | None:
    """Compute sum of valid numbers, returning None if none exist."""
    valid = [float(v) for v in values if _is_valid_number(v)]
    if not valid:
        return None
    return sum(valid)


def _strip_outer_wrappers(text: str) -> str:
    """Strip whitespace and common markdown/punctuation wrappers."""
    cleaned = text.strip()
    for left, right in (("**", "**"), ("`", "`"), ('"', '"'), ("'", "'")):
        if len(cleaned) >= len(left) + len(right) and cleaned.startswith(left) and cleaned.endswith(right):
            cleaned = cleaned[len(left) : len(cleaned) - len(right)].strip()
    return cleaned


def normalize_multiple_choice_answer(
    answer: str | None,
    valid_options: Sequence[str] | Mapping[str, Any] | None = None,
) -> str | None:
    """Normalize a multiple-choice answer to an uppercase option letter."""
    if answer is None or not isinstance(answer, str):
        return None

    candidate = answer
    if "final answer" in candidate.lower():
        extracted = extract_final_answer(candidate)
        if extracted is None:
            return None
        candidate = extracted

    cleaned = _strip_outer_wrappers(candidate).rstrip(".,;:!?").strip()
    if not cleaned:
        return None

    match = _MC_PREFIX_RE.match(cleaned)
    if not match:
        return None

    letter = match.group(1).upper()
    if valid_options is not None:
        allowed = {str(k).strip().upper() for k in (valid_options.keys() if isinstance(valid_options, Mapping) else valid_options)}
        if letter not in allowed:
            return None
    return letter


def _to_exact_fraction(num_str: str) -> Fraction | None:
    """Convert normalized numeric or simple fraction string to exact Fraction."""
    compact = num_str.replace(",", "").replace(" ", "")
    if not compact:
        return None
    if "/" in compact:
        parts = compact.split("/")
        if len(parts) != 2:
            return None
        try:
            denom = Decimal(parts[1])
            if denom == 0:
                return None
            return Fraction(Decimal(parts[0])) / Fraction(denom)
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None
    try:
        dec = Decimal(compact)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    return Fraction(dec)


def extract_gsm8k_numeric_answer(text: str | None) -> str | None:
    """Extract a canonical numeric answer string from GSM8K text or Final Answer."""
    if text is None or not isinstance(text, str) or not text.strip():
        return None

    candidate = text.strip()
    if "####" in candidate:
        candidate = candidate.split("####")[-1].strip()
    elif "final answer" in candidate.lower():
        extracted = extract_final_answer(candidate)
        if extracted is None:
            return None
        candidate = extracted

    candidate = _strip_outer_wrappers(candidate)
    if not candidate:
        return None

    # Handle leading negative before currency symbol, e.g. "-$18.00"
    neg_currency = re.match(r"^\s*-\s*[$€£]\s*(.+)$", candidate)
    if neg_currency:
        candidate = "-" + neg_currency.group(1).strip()

    match = _NUMERIC_CANDIDATE_RE.match(candidate)
    if match:
        raw_num = match.group(1)
    else:
        # Handle simple phrase responses like "The answer is $18.00"
        found = _TRAILING_NUMBER_RE.findall(candidate)
        if not found:
            return None
        raw_num = found[-1]

    frac = _to_exact_fraction(raw_num)
    if frac is None:
        return None

    # Format exact integer/terminating decimal canonically; keep non-terminating as Fraction string
    if frac.denominator == 1:
        return str(frac.numerator)

    # Check if denominator factors are solely 2 and 5 for exact decimal formatting
    den = frac.denominator
    while den % 2 == 0:
        den //= 2
    while den % 5 == 0:
        den //= 5
    if den == 1:
        dec_val = (Decimal(frac.numerator) / Decimal(frac.denominator)).normalize()
        formatted = format(dec_val, "f")
        if "." in formatted:
            formatted = formatted.rstrip("0").rstrip(".")
        return "0" if formatted == "-0" else formatted
    return f"{frac.numerator}/{frac.denominator}"


def normalize_numeric_answer(answer: str | None) -> Fraction | None:
    """Normalize a numeric answer into an exact Fraction for equivalence checks."""
    canonical = extract_gsm8k_numeric_answer(answer)
    if canonical is None:
        return None
    return _to_exact_fraction(canonical)


def evaluate_record_correctness(record: Mapping[str, Any]) -> bool:
    """Evaluate correctness of a result record against its correct_answer."""
    correct_raw = record.get("correct_answer")
    if correct_raw is None or not str(correct_raw).strip():
        return False

    pred_raw = record.get("extracted_final_answer")
    needs_reextract = (
        pred_raw is None
        or not str(pred_raw).strip()
        or "<answer" in str(pred_raw).lower()
    )
    if needs_reextract and isinstance(record.get("raw_response"), str):
        pred_raw = extract_final_answer(record["raw_response"])
    elif isinstance(pred_raw, str) and "<answer" in pred_raw.lower():
        pred_raw = extract_final_answer(pred_raw) or pred_raw

    if pred_raw is None or not str(pred_raw).strip():
        return False

    category = str(record.get("category", "")).strip().lower()
    gold_str = str(correct_raw).strip()
    is_mc = category in ("general_knowledge", "commonsense_reasoning") or (
        category != "math_gsm8k" and bool(re.fullmatch(r"[A-Ea-e]", gold_str))
    )

    if is_mc:
        pred_mc = normalize_multiple_choice_answer(str(pred_raw))
        gold_mc = normalize_multiple_choice_answer(gold_str)
        return pred_mc is not None and gold_mc is not None and pred_mc == gold_mc

    pred_num = normalize_numeric_answer(str(pred_raw))
    gold_num = normalize_numeric_answer(gold_str)
    if pred_num is not None and gold_num is not None:
        return pred_num == gold_num

    return str(pred_raw).strip().lower() == gold_str.lower()


def load_raw_results(results_path: Path) -> tuple[list[dict[str, Any]], int]:
    """Load non-dry-run result records from JSONL, returning (records, excluded_dry_run_count)."""
    if not results_path.exists():
        return [], 0

    records: list[dict[str, Any]] = []
    excluded_dry_run = 0
    with results_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupted JSONL line at {results_path}:{line_num}"
                ) from exc

            if rec.get("dry_run") is True or rec.get("provider") == "mock_dry_run":
                excluded_dry_run += 1
                continue

            rec_copy = dict(rec)
            rec_copy["strategy"] = (
                "reasoning"
                if str(rec_copy.get("strategy", "")).strip().lower() == "cot"
                else str(rec_copy.get("strategy", "")).strip().lower()
            )
            existing_extracted = rec_copy.get("extracted_final_answer")
            if (
                existing_extracted is None
                or not str(existing_extracted).strip()
                or "<answer" in str(existing_extracted).lower()
            ) and isinstance(rec_copy.get("raw_response"), str):
                rec_copy["extracted_final_answer"] = extract_final_answer(
                    rec_copy["raw_response"]
                )
            rec_copy["evaluated_is_correct"] = evaluate_record_correctness(rec_copy)
            records.append(rec_copy)

    return records, excluded_dry_run


def rescore_results_jsonl(
    results_path: Path | str,
    *,
    backup: bool = True,
) -> dict[str, int]:
    """Recalculate extracted_final_answer and is_correct in JSONL from stored raw_response.

    Preserves raw_response, prompts, telemetry, and dry_run flags without rerunning inference.
    """
    path = Path(results_path)
    if not path.exists():
        raise FileNotFoundError(f"Results JSONL file not found: {path}")

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    updated_records: list[dict[str, Any]] = []
    total_records = 0
    non_dry_run_records = 0
    changed_records = 0

    for line_num, line in enumerate(raw_lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted JSONL line at {path}:{line_num}") from exc

        total_records += 1
        rec_copy = dict(rec)
        if rec_copy.get("dry_run") is not True and rec_copy.get("provider") != "mock_dry_run":
            non_dry_run_records += 1
            old_extracted = rec_copy.get("extracted_final_answer")
            old_correct = bool(rec_copy.get("is_correct"))
            if isinstance(rec_copy.get("raw_response"), str):
                rec_copy["extracted_final_answer"] = extract_final_answer(
                    rec_copy["raw_response"]
                )
            new_correct = evaluate_record_correctness(rec_copy)
            rec_copy["is_correct"] = new_correct
            if (
                rec_copy.get("extracted_final_answer") != old_extracted
                or new_correct != old_correct
            ):
                changed_records += 1
        updated_records.append(rec_copy)

    if backup:
        backup_path = path.with_suffix(path.suffix + ".pre_rescore.bak")
        shutil.copy2(path, backup_path)

    serialized = (
        "\n".join(json.dumps(r, ensure_ascii=False) for r in updated_records) + "\n"
        if updated_records
        else ""
    )
    path.write_text(serialized, encoding="utf-8")
    return {
        "total_records": total_records,
        "non_dry_run_records": non_dry_run_records,
        "updated_records": changed_records,
    }


def compute_evaluation_summary(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Aggregate accuracy, token, timing, and cost metrics by model, category, strategy."""
    if not records:
        return pd.DataFrame(columns=list(EVALUATION_SUMMARY_COLUMNS))

    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            str(rec["model_id"]),
            str(rec["category"]),
            str(rec["strategy"]),
        )
        grouped[key].append(rec)

    rows: list[dict[str, Any]] = []
    for (model_id, category, strategy) in sorted(grouped.keys()):
        items = grouped[(model_id, category, strategy)]
        total_q = len(items)
        correct_q = sum(1 for r in items if bool(r.get("evaluated_is_correct")))
        acc_pct = (100.0 * correct_q / total_q) if total_q > 0 else 0.0

        in_tokens = [r.get("input_tokens") for r in items]
        out_tokens = [r.get("output_tokens") for r in items]
        tot_tokens = [r.get("total_tokens") for r in items]
        latencies = [r.get("client_response_latency_sec") for r in items]
        srv_durs = [r.get("server_inference_duration_sec") for r in items]
        gpu_times = [r.get("gpu_execution_time_sec") for r in items]
        costs = [r.get("estimated_monetary_cost_usd") for r in items]

        rows.append(
            {
                "model_id": model_id,
                "category": category,
                "strategy": strategy,
                "total_questions": total_q,
                "correct_answers": correct_q,
                "accuracy_pct": round(acc_pct, 4),
                "avg_input_tokens": _mean_non_null(in_tokens),
                "avg_output_tokens": _mean_non_null(out_tokens),
                "avg_total_tokens": _mean_non_null(tot_tokens),
                "avg_client_response_latency_sec": _mean_non_null(latencies),
                "avg_server_inference_duration_sec": _mean_non_null(srv_durs),
                "avg_gpu_execution_time_sec": _mean_non_null(gpu_times),
                "total_estimated_monetary_cost_usd": _sum_non_null(costs),
                "token_usage_available_count": sum(1 for v in tot_tokens if _is_valid_number(v)),
                "server_duration_available_count": sum(1 for v in srv_durs if _is_valid_number(v)),
                "gpu_timing_available_count": sum(1 for v in gpu_times if _is_valid_number(v)),
                "cost_available_count": sum(1 for v in costs if _is_valid_number(v)),
                "truncated_count": sum(1 for r in items if bool(r.get("is_truncated"))),
                "unparsed_answer_count": sum(
                    1
                    for r in items
                    if r.get("extracted_final_answer") is None
                    or not str(r.get("extracted_final_answer")).strip()
                ),
            }
        )

    return pd.DataFrame(rows, columns=list(EVALUATION_SUMMARY_COLUMNS))


def _pair_by_question(
    items: Sequence[Mapping[str, Any]],
) -> tuple[
    list[tuple[Mapping[str, Any], Mapping[str, Any]]],
    list[Mapping[str, Any]],
    list[Mapping[str, Any]],
]:
    """Pair direct and reasoning records sharing question_id."""
    by_qid: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for rec in items:
        qid = str(rec["question_id"])
        strat = str(rec["strategy"])
        if strat in ("direct", "reasoning"):
            by_qid[qid][strat] = rec

    paired: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    direct_only: list[Mapping[str, Any]] = []
    reasoning_only: list[Mapping[str, Any]] = []

    for qid in sorted(by_qid.keys()):
        pair = by_qid[qid]
        has_d = "direct" in pair
        has_r = "reasoning" in pair
        if has_d and has_r:
            paired.append((pair["direct"], pair["reasoning"]))
        elif has_d:
            direct_only.append(pair["direct"])
        elif has_r:
            reasoning_only.append(pair["reasoning"])

    return paired, direct_only, reasoning_only


def compute_comparison_summary(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Compute paired Direct vs Reasoning comparative metrics per model and category."""
    if not records:
        return pd.DataFrame(columns=list(COMPARISON_SUMMARY_COLUMNS))

    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(str(rec["model_id"]), str(rec["category"]))].append(rec)

    rows: list[dict[str, Any]] = []
    for (model_id, category) in sorted(grouped.keys()):
        paired, direct_only, reasoning_only = _pair_by_question(grouped[(model_id, category)])
        if not paired:
            rows.append(
                {
                    "model_id": model_id,
                    "category": category,
                    "paired_questions": 0,
                    "direct_only_questions": len(direct_only),
                    "reasoning_only_questions": len(reasoning_only),
                    "direct_accuracy_pct": None,
                    "reasoning_accuracy_pct": None,
                    "accuracy_improvement_pp": None,
                    "relative_accuracy_improvement_pct": None,
                    "direct_avg_output_tokens": None,
                    "reasoning_avg_output_tokens": None,
                    "additional_output_tokens": None,
                    "direct_avg_total_tokens": None,
                    "reasoning_avg_total_tokens": None,
                    "token_overhead_pct": None,
                    "direct_avg_latency_sec": None,
                    "reasoning_avg_latency_sec": None,
                    "additional_latency_sec": None,
                    "latency_overhead_pct": None,
                    "direct_total_cost_usd": None,
                    "reasoning_total_cost_usd": None,
                    "additional_cost_usd": None,
                    "accuracy_improvement_pp_per_additional_token": None,
                    "accuracy_improvement_pp_per_additional_sec": None,
                }
            )
            continue

        d_items = [d for d, _ in paired]
        r_items = [r for _, r in paired]
        n = len(paired)

        d_acc_pct = 100.0 * sum(1 for d in d_items if d["evaluated_is_correct"]) / n
        r_acc_pct = 100.0 * sum(1 for r in r_items if r["evaluated_is_correct"]) / n
        acc_diff_pp = r_acc_pct - d_acc_pct
        rel_acc_pct = (
            ((r_acc_pct - d_acc_pct) / d_acc_pct) * 100.0 if d_acc_pct > 0 else None
        )

        d_out = _mean_non_null([d.get("output_tokens") for d in d_items])
        r_out = _mean_non_null([r.get("output_tokens") for r in r_items])
        add_out = (r_out - d_out) if (d_out is not None and r_out is not None) else None

        d_tot = _mean_non_null([d.get("total_tokens") for d in d_items])
        r_tot = _mean_non_null([r.get("total_tokens") for r in r_items])
        add_tot = (r_tot - d_tot) if (d_tot is not None and r_tot is not None) else None
        tok_overhead_pct = (
            ((r_tot - d_tot) / d_tot) * 100.0
            if (d_tot is not None and r_tot is not None and d_tot > 0)
            else None
        )

        d_lat = _mean_non_null([d.get("client_response_latency_sec") for d in d_items])
        r_lat = _mean_non_null([r.get("client_response_latency_sec") for r in r_items])
        add_lat = (r_lat - d_lat) if (d_lat is not None and r_lat is not None) else None
        lat_overhead_pct = (
            ((r_lat - d_lat) / d_lat) * 100.0
            if (d_lat is not None and r_lat is not None and d_lat > 0)
            else None
        )

        d_cost = _sum_non_null([d.get("estimated_monetary_cost_usd") for d in d_items])
        r_cost = _sum_non_null([r.get("estimated_monetary_cost_usd") for r in r_items])
        add_cost = (r_cost - d_cost) if (d_cost is not None and r_cost is not None) else None

        token_denom = add_out if add_out is not None else add_tot
        acc_per_tok = (
            acc_diff_pp / token_denom
            if (token_denom is not None and token_denom > 0)
            else None
        )
        acc_per_sec = (
            acc_diff_pp / add_lat
            if (add_lat is not None and add_lat > 0)
            else None
        )

        rows.append(
            {
                "model_id": model_id,
                "category": category,
                "paired_questions": n,
                "direct_only_questions": len(direct_only),
                "reasoning_only_questions": len(reasoning_only),
                "direct_accuracy_pct": round(d_acc_pct, 4),
                "reasoning_accuracy_pct": round(r_acc_pct, 4),
                "accuracy_improvement_pp": round(acc_diff_pp, 4),
                "relative_accuracy_improvement_pct": (
                    round(rel_acc_pct, 4) if rel_acc_pct is not None else None
                ),
                "direct_avg_output_tokens": d_out,
                "reasoning_avg_output_tokens": r_out,
                "additional_output_tokens": add_out,
                "direct_avg_total_tokens": d_tot,
                "reasoning_avg_total_tokens": r_tot,
                "token_overhead_pct": (
                    round(tok_overhead_pct, 4) if tok_overhead_pct is not None else None
                ),
                "direct_avg_latency_sec": d_lat,
                "reasoning_avg_latency_sec": r_lat,
                "additional_latency_sec": add_lat,
                "latency_overhead_pct": (
                    round(lat_overhead_pct, 4) if lat_overhead_pct is not None else None
                ),
                "direct_total_cost_usd": d_cost,
                "reasoning_total_cost_usd": r_cost,
                "additional_cost_usd": add_cost,
                "accuracy_improvement_pp_per_additional_token": acc_per_tok,
                "accuracy_improvement_pp_per_additional_sec": acc_per_sec,
            }
        )

    return pd.DataFrame(rows, columns=list(COMPARISON_SUMMARY_COLUMNS))


def run_mcnemar_test(
    direct_correct: Sequence[bool],
    reasoning_correct: Sequence[bool],
) -> dict[str, Any]:
    """Run exact and continuity-corrected McNemar's test on paired boolean outcomes."""
    if len(direct_correct) != len(reasoning_correct):
        raise ValueError("Paired accuracy lists must have equal length.")

    n = len(direct_correct)
    if n == 0:
        return {
            "valid": False,
            "reason": "no_paired_questions",
            "n_paired": 0,
            "both_correct": 0,
            "direct_only_correct": 0,
            "reasoning_only_correct": 0,
            "both_incorrect": 0,
            "chi2_continuity_corrected": None,
            "asymptotic_p_value": None,
            "exact_p_value": None,
            "significant_at_0_05": None,
        }

    n11 = sum(1 for d, r in zip(direct_correct, reasoning_correct) if d and r)
    n10 = sum(1 for d, r in zip(direct_correct, reasoning_correct) if d and not r)
    n01 = sum(1 for d, r in zip(direct_correct, reasoning_correct) if (not d) and r)
    n00 = sum(1 for d, r in zip(direct_correct, reasoning_correct) if (not d) and (not r))

    discordant = n10 + n01
    if discordant == 0:
        return {
            "valid": False,
            "reason": "zero_discordant_pairs",
            "n_paired": n,
            "both_correct": n11,
            "direct_only_correct": n10,
            "reasoning_only_correct": n01,
            "both_incorrect": n00,
            "chi2_continuity_corrected": None,
            "asymptotic_p_value": None,
            "exact_p_value": None,
            "significant_at_0_05": None,
        }

    abs_diff = abs(n10 - n01)
    chi2 = ((max(0, abs_diff - 1)) ** 2) / discordant
    asymptotic_p = math.erfc(math.sqrt(chi2 / 2.0))

    # Two-sided exact binomial test with p=0.5 over discordant pairs
    k_min = min(n10, n01)
    log_half_n = -discordant * math.log(2.0)
    tail_prob = sum(
        math.exp(
            math.lgamma(discordant + 1)
            - math.lgamma(k + 1)
            - math.lgamma(discordant - k + 1)
            + log_half_n
        )
        for k in range(k_min + 1)
    )
    exact_p = min(1.0, 2.0 * tail_prob)

    return {
        "valid": True,
        "reason": None,
        "n_paired": n,
        "both_correct": n11,
        "direct_only_correct": n10,
        "reasoning_only_correct": n01,
        "both_incorrect": n00,
        "discordant_pairs": discordant,
        "small_discordant_sample": discordant < 25,
        "chi2_continuity_corrected": round(chi2, 6),
        "asymptotic_p_value": round(asymptotic_p, 8),
        "exact_p_value": round(exact_p, 8),
        "significant_at_0_05": exact_p < 0.05,
    }


def bootstrap_accuracy_diff_ci(
    direct_correct: Sequence[bool],
    reasoning_correct: Sequence[bool],
    *,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap confidence interval for accuracy difference (pp)."""
    if len(direct_correct) != len(reasoning_correct):
        raise ValueError("Paired accuracy lists must have equal length.")

    n = len(direct_correct)
    if n < 2:
        return {
            "valid": False,
            "reason": "insufficient_paired_samples_for_bootstrap",
            "n_paired": n,
            "n_bootstrap": n_bootstrap,
            "confidence_level": confidence_level,
            "observed_diff_pp": (
                round(100.0 * (int(reasoning_correct[0]) - int(direct_correct[0])), 4)
                if n == 1
                else None
            ),
            "ci_lower_pp": None,
            "ci_upper_pp": None,
            "std_error_pp": None,
            "significant": None,
        }

    diffs = np.array(
        [100.0 * (int(r) - int(d)) for d, r in zip(direct_correct, reasoning_correct)],
        dtype=np.float64,
    )
    observed = float(np.mean(diffs))

    if np.all(diffs == diffs[0]):
        return {
            "valid": True,
            "reason": "zero_paired_difference_variance",
            "degenerate_zero_variance": True,
            "n_paired": n,
            "n_bootstrap": n_bootstrap,
            "confidence_level": confidence_level,
            "observed_diff_pp": round(observed, 4),
            "ci_lower_pp": round(observed, 4),
            "ci_upper_pp": round(observed, 4),
            "std_error_pp": 0.0,
            "significant": (observed > 0.0) or (observed < 0.0),
        }

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diffs[indices].mean(axis=1)

    alpha = 1.0 - confidence_level
    lower = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    std_err = float(np.std(boot_means, ddof=1))

    return {
        "valid": True,
        "reason": None,
        "degenerate_zero_variance": False,
        "n_paired": n,
        "n_bootstrap": n_bootstrap,
        "confidence_level": confidence_level,
        "observed_diff_pp": round(observed, 4),
        "ci_lower_pp": round(lower, 4),
        "ci_upper_pp": round(upper, 4),
        "std_error_pp": round(std_err, 4),
        "significant": (lower > 0.0) or (upper < 0.0),
    }


def compute_statistical_tests(
    records: Sequence[Mapping[str, Any]],
    *,
    excluded_dry_run_records: int = 0,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired McNemar and bootstrap CI tests per (model, category) and overall."""
    if not records:
        return {
            "status": "no_non_dry_run_records",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "records_evaluated": 0,
            "excluded_dry_run_records": excluded_dry_run_records,
            "bootstrap_resamples": n_bootstrap,
            "confidence_level": confidence_level,
            "random_seed": seed,
            "by_model_and_category": [],
            "overall_by_model": [],
        }

    by_model_cat: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    by_model: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for rec in records:
        mid = str(rec["model_id"])
        cat = str(rec["category"])
        by_model_cat[(mid, cat)].append(rec)
        by_model[mid].append(rec)

    def _run_pair_tests(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        paired, direct_only, reasoning_only = _pair_by_question(items)
        d_flags = [bool(d["evaluated_is_correct"]) for d, _ in paired]
        r_flags = [bool(r["evaluated_is_correct"]) for _, r in paired]
        return {
            "paired_questions": len(paired),
            "direct_only_questions": len(direct_only),
            "reasoning_only_questions": len(reasoning_only),
            "mcnemar_test": run_mcnemar_test(d_flags, r_flags),
            "bootstrap_ci": bootstrap_accuracy_diff_ci(
                d_flags,
                r_flags,
                n_bootstrap=n_bootstrap,
                confidence_level=confidence_level,
                seed=seed,
            ),
        }

    category_results: list[dict[str, Any]] = []
    for (mid, cat) in sorted(by_model_cat.keys()):
        res = _run_pair_tests(by_model_cat[(mid, cat)])
        res["model_id"] = mid
        res["category"] = cat
        category_results.append(res)

    overall_results: list[dict[str, Any]] = []
    for mid in sorted(by_model.keys()):
        res = _run_pair_tests(by_model[mid])
        res["model_id"] = mid
        overall_results.append(res)

    return {
        "status": "completed",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "records_evaluated": len(records),
        "excluded_dry_run_records": excluded_dry_run_records,
        "bootstrap_resamples": n_bootstrap,
        "confidence_level": confidence_level,
        "random_seed": seed,
        "by_model_and_category": category_results,
        "overall_by_model": overall_results,
    }


def evaluate_results(
    *,
    raw_results_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> EvaluationOutputs:
    """Evaluate raw JSONL results and export summary CSVs and statistical tests JSON."""
    results_file = (
        Path(raw_results_path)
        if raw_results_path is not None
        else DEFAULT_PROJECT_ROOT / "results" / "raw_results.jsonl"
    )
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else DEFAULT_PROJECT_ROOT / "results"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    records, excluded_dry_run = load_raw_results(results_file)
    eval_df = compute_evaluation_summary(records)
    comp_df = compute_comparison_summary(records)
    stats_payload = compute_statistical_tests(
        records,
        excluded_dry_run_records=excluded_dry_run,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
    )

    eval_path = out_dir / "evaluation_summary.csv"
    comp_path = out_dir / "comparison_summary.csv"
    stats_path = out_dir / "statistical_tests.json"

    eval_df.to_csv(eval_path, index=False)
    comp_df.to_csv(comp_path, index=False)
    stats_path.write_text(
        json.dumps(stats_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return EvaluationOutputs(
        evaluation_summary_path=eval_path,
        comparison_summary_path=comp_path,
        statistical_tests_path=stats_path,
        records_loaded=len(records) + excluded_dry_run,
        records_evaluated=len(records),
        excluded_dry_run_records=excluded_dry_run,
        evaluation_rows=len(eval_df),
        comparison_rows=len(comp_df),
    )


def main() -> None:
    """CLI entry point for running evaluation over raw_results.jsonl."""
    parser = argparse.ArgumentParser(
        description="Evaluate Direct vs Reasoning-Enabled LLM results."
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "results" / "raw_results.jsonl",
        help="Input raw results JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_PROJECT_ROOT / "results",
        help="Directory for evaluation_summary.csv, comparison_summary.csv, statistical_tests.json.",
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    outputs = evaluate_results(
        raw_results_path=args.results_path,
        output_dir=args.output_dir,
        n_bootstrap=args.bootstrap_resamples,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "records_loaded": outputs.records_loaded,
                "records_evaluated": outputs.records_evaluated,
                "excluded_dry_run_records": outputs.excluded_dry_run_records,
                "evaluation_rows": outputs.evaluation_rows,
                "comparison_rows": outputs.comparison_rows,
                "evaluation_summary_path": str(outputs.evaluation_summary_path),
                "comparison_summary_path": str(outputs.comparison_summary_path),
                "statistical_tests_path": str(outputs.statistical_tests_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
