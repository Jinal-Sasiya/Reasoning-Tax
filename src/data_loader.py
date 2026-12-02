"""Modular dataset download, normalization, sampling, and validation pipeline."""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset


REQUIRED_SCHEMA_FIELDS = (
    "question_id",
    "category",
    "question",
    "options",
    "correct_answer",
    "source_dataset",
    "metadata",
)

MMLU_LABELS = ("A", "B", "C", "D")


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML project configuration from disk."""
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _extract_gsm8k_final_answer(raw_answer: str) -> str | None:
    """Extract the final answer substring following '####' in GSM8K answers."""
    if not isinstance(raw_answer, str) or "####" not in raw_answer:
        return None
    final_part = raw_answer.split("####")[-1].strip()
    return final_part if final_part else None


def _normalize_gsm8k_record(
    row: dict[str, Any],
    original_index: int,
    category_id: str,
    source_dataset: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize one openai/gsm8k record; return (record, error_reason)."""
    question = row.get("question")
    raw_answer = row.get("answer")
    if not isinstance(question, str) or not question.strip():
        return None, "missing_or_empty_question"
    if not isinstance(raw_answer, str) or not raw_answer.strip():
        return None, "missing_or_empty_answer"

    final_answer = _extract_gsm8k_final_answer(raw_answer)
    if final_answer is None:
        return None, "missing_gsm8k_final_delimiter"

    reasoning_trace = raw_answer.split("####")[0].strip()
    record = {
        "question_id": f"gsm8k_test_{original_index}",
        "category": category_id,
        "question": question,
        "options": None,
        "correct_answer": final_answer,
        "source_dataset": source_dataset,
        "metadata": {
            "original_index": original_index,
            "original_answer": raw_answer,
            "reasoning_trace": reasoning_trace,
            "split": "test",
            "config": "main",
        },
    }
    return record, None


def _normalize_mmlu_record(
    row: dict[str, Any],
    original_index: int,
    category_id: str,
    source_dataset: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize one cais/mmlu record; return (record, error_reason)."""
    question = row.get("question")
    choices = row.get("choices")
    answer_idx = row.get("answer")
    subject = row.get("subject")

    if not isinstance(question, str) or not question.strip():
        return None, "missing_or_empty_question"
    if not isinstance(choices, list) or len(choices) != len(MMLU_LABELS):
        return None, "invalid_choices"
    if any(not isinstance(choice, str) or not choice.strip() for choice in choices):
        return None, "empty_choice_text"
    if not isinstance(answer_idx, int) or not (0 <= answer_idx < len(MMLU_LABELS)):
        return None, "invalid_answer_index"
    if not isinstance(subject, str) or not subject.strip():
        return None, "missing_subject"

    options = dict(zip(MMLU_LABELS, choices))
    answer_label = MMLU_LABELS[answer_idx]

    record = {
        "question_id": f"mmlu_{subject}_{original_index}",
        "category": category_id,
        "question": question,
        "options": options,
        "correct_answer": answer_label,
        "source_dataset": source_dataset,
        "metadata": {
            "original_index": original_index,
            "subject": subject,
            "original_answer_index": answer_idx,
            "correct_option_text": options[answer_label],
            "original_choices": list(choices),
            "split": "test",
            "config": "all",
        },
    }
    return record, None


def _normalize_commonsense_qa_record(
    row: dict[str, Any],
    original_index: int,
    category_id: str,
    source_dataset: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Normalize one tau/commonsense_qa record; return (record, error_reason)."""
    orig_id = row.get("id")
    question = row.get("question")
    choices = row.get("choices")
    answer_key = row.get("answerKey")
    question_concept = row.get("question_concept")

    if not isinstance(orig_id, str) or not orig_id.strip():
        return None, "missing_original_id"
    if not isinstance(question, str) or not question.strip():
        return None, "missing_or_empty_question"
    if not isinstance(choices, dict):
        return None, "invalid_choices_structure"

    labels = choices.get("label")
    texts = choices.get("text")
    if (
        not isinstance(labels, list)
        or not isinstance(texts, list)
        or len(labels) == 0
        or len(labels) != len(texts)
    ):
        return None, "mismatched_choices_labels_and_texts"
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        return None, "empty_choice_text"

    options = dict(zip(labels, texts))
    if not isinstance(answer_key, str) or answer_key not in options:
        return None, "missing_or_invalid_answer_key"

    record = {
        "question_id": f"csqa_val_{orig_id}",
        "category": category_id,
        "question": question,
        "options": options,
        "correct_answer": answer_key,
        "source_dataset": source_dataset,
        "metadata": {
            "original_index": original_index,
            "original_id": orig_id,
            "question_concept": question_concept,
            "original_answer_key": answer_key,
            "correct_option_text": options[answer_key],
            "original_choices": choices,
            "split": "validation",
            "config": "default",
        },
    }
    return record, None


NORMALIZERS = {
    "openai/gsm8k": _normalize_gsm8k_record,
    "cais/mmlu": _normalize_mmlu_record,
    "tau/commonsense_qa": _normalize_commonsense_qa_record,
}


def sample_uniform(
    records: list[dict[str, Any]],
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample records uniformly without replacement using a fixed random seed."""
    if len(records) <= sample_size:
        return list(records)
    rng = random.Random(seed)
    selected_indices = rng.sample(range(len(records)), sample_size)
    return [records[i] for i in selected_indices]


def sample_stratified_by_subject(
    records: list[dict[str, Any]],
    sample_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample records balanced across MMLU subjects using a fixed random seed."""
    if len(records) <= sample_size:
        return list(records)

    rng = random.Random(seed)
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_subject[rec["metadata"]["subject"]].append(rec)

    subjects = sorted(by_subject.keys())
    shuffled_pools: dict[str, list[dict[str, Any]]] = {}
    for subj in subjects:
        pool = list(by_subject[subj])
        rng.shuffle(pool)
        shuffled_pools[subj] = pool

    # Distribute target sample_size evenly across subjects, handling small groups safely.
    quotas: dict[str, int] = {subj: 0 for subj in subjects}
    remaining = sample_size
    active_subjects = list(subjects)
    rng.shuffle(active_subjects)

    while remaining > 0 and active_subjects:
        per_subj = max(1, remaining // len(active_subjects))
        next_active: list[str] = []
        for subj in active_subjects:
            if remaining == 0:
                break
            available = len(shuffled_pools[subj]) - quotas[subj]
            if available <= 0:
                continue
            take = min(per_subj, available, remaining)
            quotas[subj] += take
            remaining -= take
            if len(shuffled_pools[subj]) - quotas[subj] > 0:
                next_active.append(subj)
        active_subjects = next_active

    selected: list[dict[str, Any]] = []
    for subj in subjects:
        selected.extend(shuffled_pools[subj][: quotas[subj]])
    rng.shuffle(selected)
    return selected


def validate_prepared_records(
    records: list[dict[str, Any]],
    expected_count: int,
    source_dataset: str,
) -> dict[str, Any]:
    """Validate normalized records for count, completeness, IDs, and answer format."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    missing_fields_count = 0
    empty_questions_count = 0
    empty_answers_count = 0
    format_mismatch_count = 0

    if len(records) != expected_count:
        errors.append(
            f"Expected {expected_count} records, found {len(records)}."
        )

    for idx, rec in enumerate(records):
        if any(field not in rec for field in REQUIRED_SCHEMA_FIELDS):
            missing_fields_count += 1
            errors.append(f"Record {idx} is missing required schema fields.")
            continue

        qid = rec["question_id"]
        if qid in seen_ids:
            duplicate_ids.append(qid)
        seen_ids.add(qid)

        if not isinstance(rec["question"], str) or not rec["question"].strip():
            empty_questions_count += 1
        if not isinstance(rec["correct_answer"], str) or not rec["correct_answer"].strip():
            empty_answers_count += 1

        # Verify original answer format preservation per dataset
        meta = rec.get("metadata", {})
        if source_dataset == "openai/gsm8k":
            orig = meta.get("original_answer", "")
            extracted = _extract_gsm8k_final_answer(orig)
            if rec["options"] is not None or extracted != rec["correct_answer"]:
                format_mismatch_count += 1
        elif source_dataset == "cais/mmlu":
            opts = rec["options"]
            orig_idx = meta.get("original_answer_index")
            if (
                not isinstance(opts, dict)
                or tuple(opts.keys()) != MMLU_LABELS
                or not isinstance(orig_idx, int)
                or rec["correct_answer"] != MMLU_LABELS[orig_idx]
            ):
                format_mismatch_count += 1
        elif source_dataset == "tau/commonsense_qa":
            opts = rec["options"]
            orig_key = meta.get("original_answer_key")
            if (
                not isinstance(opts, dict)
                or rec["correct_answer"] not in opts
                or rec["correct_answer"] != orig_key
            ):
                format_mismatch_count += 1

    if duplicate_ids:
        errors.append(f"Found {len(duplicate_ids)} duplicate question_id(s).")
    if empty_questions_count:
        errors.append(f"Found {empty_questions_count} empty question(s).")
    if empty_answers_count:
        errors.append(f"Found {empty_answers_count} empty correct_answer(s).")
    if format_mismatch_count:
        errors.append(f"Found {format_mismatch_count} answer format mismatch(es).")

    return {
        "valid": len(errors) == 0,
        "record_count": len(records),
        "expected_count": expected_count,
        "unique_question_ids": len(seen_ids),
        "duplicate_ids_count": len(duplicate_ids),
        "missing_fields_count": missing_fields_count,
        "empty_questions_count": empty_questions_count,
        "empty_answers_count": empty_answers_count,
        "format_mismatch_count": format_mismatch_count,
        "errors": errors,
    }


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    """Write normalized records to a UTF-8 JSONL file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def prepare_datasets(project_root: Path, config_path: Path) -> dict[str, Any]:
    """Download, normalize, sample, validate, and save all configured datasets."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    config = load_config(config_path)
    seed = int(config["project"]["seed"])
    cache_dir = project_root / config["paths"]["datasets_cache_dir"]
    cache_dir.mkdir(parents=True, exist_ok=True)

    metadata_summary: dict[str, Any] = {
        "project": config["project"]["name"],
        "random_seed": seed,
        "cache_dir": str(config["paths"]["datasets_cache_dir"]),
        "normalized_schema": list(REQUIRED_SCHEMA_FIELDS),
        "datasets": {},
    }

    for cat_cfg in config["categories"]:
        source_dataset = cat_cfg["dataset"]
        hf_config = cat_cfg["hf_config"]
        split = cat_cfg["split"]
        sample_size = int(cat_cfg["sample_size"])
        sampling_strategy = cat_cfg.get("sampling_strategy", "uniform")
        category_id = cat_cfg["id"]
        output_rel_path = cat_cfg["output_file"]
        output_path = project_root / output_rel_path

        normalizer = NORMALIZERS.get(source_dataset)
        if normalizer is None:
            raise ValueError(f"Unsupported dataset: {source_dataset}")

        print(f"Loading {source_dataset} (config={hf_config}, split={split})...")
        dataset_split = load_dataset(
            source_dataset,
            hf_config,
            split=split,
            cache_dir=str(cache_dir),
        )

        available_columns = list(dataset_split.column_names)
        total_source_rows = len(dataset_split)

        normalized_records: list[dict[str, Any]] = []
        invalid_source_records: list[dict[str, Any]] = []

        for idx, row in enumerate(dataset_split):
            record, err_reason = normalizer(row, idx, category_id, source_dataset)
            if err_reason is not None or record is None:
                invalid_source_records.append(
                    {"original_index": idx, "reason": err_reason}
                )
            else:
                normalized_records.append(record)

        if invalid_source_records:
            print(
                f"WARNING: {source_dataset} ({split}) has "
                f"{len(invalid_source_records)} invalid source record(s): "
                f"{invalid_source_records[:10]}"
            )

        target_count = min(sample_size, len(normalized_records))
        if sampling_strategy == "stratified_by_subject":
            selected_records = sample_stratified_by_subject(
                normalized_records, target_count, seed
            )
        else:
            selected_records = sample_uniform(
                normalized_records, target_count, seed
            )

        validation = validate_prepared_records(
            selected_records, target_count, source_dataset
        )
        write_jsonl(selected_records, output_path)

        dataset_meta: dict[str, Any] = {
            "category_id": category_id,
            "category_name": cat_cfg["name"],
            "dataset_name": source_dataset,
            "hf_config": hf_config,
            "original_split": split,
            "available_columns": available_columns,
            "source_total_records": total_source_rows,
            "valid_source_records": len(normalized_records),
            "invalid_source_records_count": len(invalid_source_records),
            "invalid_source_records": invalid_source_records,
            "selected_records": len(selected_records),
            "sampling_strategy": sampling_strategy,
            "random_seed": seed,
            "output_file": output_rel_path,
            "validation": validation,
        }

        if source_dataset == "cais/mmlu":
            subject_counts = Counter(
                rec["metadata"]["subject"] for rec in selected_records
            )
            dataset_meta["subjects_covered"] = len(subject_counts)
            dataset_meta["subject_counts"] = dict(sorted(subject_counts.items()))

        metadata_summary["datasets"][category_id] = dataset_meta
        print(
            f"Saved {len(selected_records)} records to {output_rel_path} | "
            f"valid={validation['valid']}"
        )

    metadata_path = project_root / config["paths"]["datasets_metadata_file"]
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata_summary, handle, indent=2, ensure_ascii=False)

    print(f"Saved metadata summary to {config['paths']['datasets_metadata_file']}")
    return metadata_summary


def main() -> None:
    """CLI entry point for dataset preparation."""
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Download, normalize, sample, and validate benchmark datasets."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_root / "configs" / "config.yaml",
        help="Path to project configuration YAML.",
    )
    args = parser.parse_args()
    prepare_datasets(default_root, args.config)


if __name__ == "__main__":
    main()
