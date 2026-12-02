"""Reproducible experiment execution pipeline for The Reasoning Tax."""

from __future__ import annotations

import argparse
import json
import random
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import yaml

try:
    from src.inference_client import (
        BaseLLMClient,
        InferenceRequest,
        InferenceResponse,
        create_client,
        load_models_config,
    )
    from src.prompt_manager import build_prompt
except ImportError:  # pragma: no cover
    from inference_client import (
        BaseLLMClient,
        InferenceRequest,
        InferenceResponse,
        create_client,
        load_models_config,
    )
    from prompt_manager import build_prompt

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = DEFAULT_PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_MODELS_CONFIG_PATH = DEFAULT_PROJECT_ROOT / "configs" / "models.yaml"

SUPPORTED_STRATEGIES: tuple[str, ...] = ("direct", "reasoning")

REQUIRED_RESULT_FIELDS: tuple[str, ...] = (
    "experiment_id",
    "question_id",
    "category",
    "model_id",
    "provider",
    "strategy",
    "prompt",
    "raw_response",
    "extracted_final_answer",
    "correct_answer",
    "is_correct",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "client_response_latency_sec",
    "server_inference_duration_sec",
    "gpu_execution_time_sec",
    "estimated_monetary_cost_usd",
    "finish_reason",
    "is_truncated",
    "timestamp_utc",
)


@dataclass(frozen=True)
class ExperimentSummary:
    """Summary returned after an experiment runner invocation."""

    experiment_id: str
    dry_run: bool
    results_path: Path
    metadata_path: Path
    total_planned: int
    skipped_existing: int
    executed: int
    failed: int
    records_written: int


class MockedDryRunClient(BaseLLMClient):
    """Deterministic mocked client for dry-run pipeline verification.

    Never makes network calls and never fabricates token counts or GPU timings.
    """

    def __init__(self, model_id: str, provider_name: str = "mock_dry_run") -> None:
        self.model_id = model_id
        self.provider_name = provider_name

    def generate(self, request: InferenceRequest) -> InferenceResponse:
        start = time.perf_counter()
        is_mc = "single selected option letter" in request.prompt
        placeholder = "A" if is_mc else "0"
        if request.strategy == "reasoning":
            raw_text = (
                "Reasoning: Dry-run simulated step-by-step evaluation.\n"
                f"Final Answer: {placeholder}"
            )
        else:
            raw_text = f"Final Answer: {placeholder}"

        latency = round(time.perf_counter() - start, 6)
        return InferenceResponse(
            model_id=self.model_id,
            resolved_model_version=f"mock-dry-run/{self.model_id}",
            provider=self.provider_name,
            strategy=request.strategy,
            raw_text=raw_text,
            final_answer=placeholder,
            reasoning_text=(
                "Dry-run simulated step-by-step evaluation."
                if request.strategy == "reasoning"
                else None
            ),
            answer_extracted=True,
            finish_reason="stop",
            is_truncated=False,
            input_tokens=None,
            output_tokens=None,
            total_tokens=None,
            usage_available=False,
            client_response_latency_sec=latency,
            server_inference_duration_sec=None,
            gpu_execution_time_sec=None,
            estimated_monetary_cost_usd=None,
            question_id=request.question_id,
            attempts=1,
            raw_metadata={"dry_run": True},
        )

    def close(self) -> None:
        return None


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_project_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load the main project configuration YAML."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Project configuration not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def normalize_runner_strategies(
    strategies: Sequence[str] | None,
) -> list[str]:
    """Validate and normalize requested prompting strategies."""
    if strategies is None:
        return list(SUPPORTED_STRATEGIES)

    normalized: list[str] = []
    for item in strategies:
        val = item.strip().lower()
        if val == "cot":
            val = "reasoning"
        if val not in SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Unsupported strategy '{item}'. Supported: {SUPPORTED_STRATEGIES}."
            )
        if val not in normalized:
            normalized.append(val)
    if not normalized:
        raise ValueError("At least one prompting strategy must be selected.")
    return normalized


def load_category_datasets(
    *,
    project_root: Path,
    config: Mapping[str, Any],
    categories: Sequence[str] | None = None,
    limit_per_category: int | None = None,
    shuffle_with_seed: bool = False,
) -> list[dict[str, Any]]:
    """Load prepared benchmark JSONL datasets in deterministic question order."""
    if limit_per_category is not None and limit_per_category < 0:
        raise ValueError("limit_per_category must be non-negative.")

    configured_categories = config.get("categories", [])
    selected_ids = set(categories) if categories is not None else None
    if selected_ids is not None:
        known_ids = {c["id"] for c in configured_categories}
        unknown = selected_ids - known_ids
        if unknown:
            raise ValueError(f"Unknown category id(s): {sorted(unknown)}")

    seed = int(config.get("project", {}).get("seed", 42))
    all_records: list[dict[str, Any]] = []
    seen_qids: set[str] = set()

    for cat_cfg in configured_categories:
        cat_id = cat_cfg["id"]
        if selected_ids is not None and cat_id not in selected_ids:
            continue

        dataset_path = project_root / cat_cfg["output_file"]
        if not dataset_path.exists():
            raise FileNotFoundError(f"Prepared dataset file not found: {dataset_path}")

        cat_records: list[dict[str, Any]] = []
        with dataset_path.open("r", encoding="utf-8") as handle:
            for line_num, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                qid = record.get("question_id")
                if not qid or qid in seen_qids:
                    raise ValueError(
                        f"Missing or duplicate question_id '{qid}' at "
                        f"{dataset_path}:{line_num}"
                    )
                seen_qids.add(qid)
                cat_records.append(record)

        if shuffle_with_seed:
            rng = random.Random(seed)
            rng.shuffle(cat_records)

        if limit_per_category is not None:
            cat_records = cat_records[:limit_per_category]

        all_records.extend(cat_records)

    return all_records


def select_models(
    models_config: Mapping[str, Any],
    model_ids: Sequence[str] | None = None,
) -> list[str]:
    """Validate and return ordered list of configured model IDs to evaluate."""
    available = [m["id"] for m in models_config.get("models", [])]
    if model_ids is None:
        return available

    resolved: list[str] = []
    available_set = set(available)
    for mid in model_ids:
        if mid not in available_set:
            raise ValueError(f"Unknown model_id '{mid}'. Available: {available}.")
        if mid not in resolved:
            resolved.append(mid)
    if not resolved:
        raise ValueError("At least one model_id must be selected.")
    return resolved


def _parse_numeric_decimal(value: str) -> Decimal | None:
    """Parse a numeric answer string (stripping '$' and commas) into Decimal."""
    cleaned = value.strip().lstrip("$").replace(",", "").strip()
    if cleaned.endswith(".") and len(cleaned) > 1:
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        return None
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not dec.is_finite():
        return None
    return dec


def evaluate_answer(
    extracted_final_answer: str | None,
    correct_answer: str,
    options: Mapping[str, Any] | None,
) -> bool:
    """Compare extracted model answer against ground truth without mutating inputs."""
    if extracted_final_answer is None or not str(extracted_final_answer).strip():
        return False

    pred = str(extracted_final_answer).strip()
    gold = str(correct_answer).strip()

    if options is not None:
        pred_norm = pred.upper()
        if len(pred_norm) == 2 and pred_norm.endswith("."):
            pred_norm = pred_norm[0]
        elif len(pred_norm) == 3 and pred_norm.startswith("(") and pred_norm.endswith(")"):
            pred_norm = pred_norm[1]
        return pred_norm == gold.upper()

    pred_dec = _parse_numeric_decimal(pred)
    gold_dec = _parse_numeric_decimal(gold)
    if pred_dec is not None and gold_dec is not None:
        return pred_dec == gold_dec

    return pred.lower() == gold.lower()


def load_completed_keys(
    results_path: Path,
    *,
    ignore_dry_run: bool = True,
) -> set[tuple[str, str, str]]:
    """Load existing (model_id, question_id, strategy) keys for resume & dedup.

    When ignore_dry_run is True, records with dry_run=True are ignored so dry-run
    entries are never treated as completed real experiments.
    """
    completed: set[tuple[str, str, str]] = set()
    if not results_path.exists():
        return completed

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
            if ignore_dry_run and rec.get("dry_run") is True:
                continue
            key = (
                str(rec["model_id"]),
                str(rec["question_id"]),
                str(rec["strategy"]),
            )
            completed.add(key)
    return completed


def build_result_record(
    *,
    experiment_id: str,
    record: Mapping[str, Any],
    strategy: str,
    prompt: str,
    response: InferenceResponse,
    dry_run: bool,
) -> dict[str, Any]:
    """Assemble a complete result record containing all required telemetry fields."""
    is_correct = evaluate_answer(
        extracted_final_answer=response.final_answer,
        correct_answer=record["correct_answer"],
        options=record.get("options"),
    )
    return {
        "experiment_id": experiment_id,
        "question_id": record["question_id"],
        "category": record["category"],
        "model_id": response.model_id,
        "provider": response.provider,
        "strategy": strategy,
        "prompt": prompt,
        "raw_response": response.raw_text,
        "extracted_final_answer": response.final_answer,
        "correct_answer": record["correct_answer"],
        "is_correct": is_correct,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "total_tokens": response.total_tokens,
        "client_response_latency_sec": response.client_response_latency_sec,
        "server_inference_duration_sec": response.server_inference_duration_sec,
        "gpu_execution_time_sec": response.gpu_execution_time_sec,
        "estimated_monetary_cost_usd": response.estimated_monetary_cost_usd,
        "finish_reason": response.finish_reason,
        "is_truncated": response.is_truncated,
        "timestamp_utc": _utc_now_iso(),
        "resolved_model_version": response.resolved_model_version,
        "dry_run": dry_run,
    }


def _update_experiment_metadata(
    metadata_path: Path,
    run_entry: Mapping[str, Any],
) -> None:
    """Persist run metadata entry into experiment_metadata.json."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    if metadata_path.exists():
        raw = metadata_path.read_text(encoding="utf-8").strip()
        existing = json.loads(raw) if raw else {}
    else:
        existing = {}

    runs = existing.get("runs", [])
    if not isinstance(runs, list):
        runs = []
    runs.append(dict(run_entry))

    payload = {
        "project": run_entry.get("project", "The Reasoning Tax"),
        "required_result_fields": list(REQUIRED_RESULT_FIELDS),
        "latest_experiment_id": run_entry["experiment_id"],
        "total_runs_recorded": len(runs),
        "runs": runs,
    }
    metadata_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_experiment(
    *,
    project_root: Path | None = None,
    config_path: Path | str | None = None,
    models_config_path: Path | str | None = None,
    model_ids: Sequence[str] | None = None,
    provider: str | None = None,
    categories: Sequence[str] | None = None,
    strategies: Sequence[str] | None = None,
    limit_per_category: int | None = None,
    results_path: Path | str | None = None,
    metadata_path: Path | str | None = None,
    resume: bool = True,
    dry_run: bool = False,
    experiment_id: str | None = None,
    client_factory: Callable[[str, str | None], BaseLLMClient] | None = None,
) -> ExperimentSummary:
    """Execute reproducible Direct vs Reasoning evaluations across datasets and models."""
    root = project_root if project_root is not None else DEFAULT_PROJECT_ROOT
    cfg_path = Path(config_path) if config_path is not None else root / "configs" / "config.yaml"
    mcfg_path = (
        Path(models_config_path)
        if models_config_path is not None
        else root / "configs" / "models.yaml"
    )

    project_cfg = load_project_config(cfg_path)
    models_cfg = load_models_config(mcfg_path)

    selected_models = select_models(models_cfg, model_ids)
    selected_strategies = normalize_runner_strategies(strategies)
    seed = int(project_cfg.get("project", {}).get("seed", 42))
    prompts_dir = root / project_cfg.get("paths", {}).get("prompts_dir", "prompts")
    results_dir = root / project_cfg.get("paths", {}).get("results_dir", "results")

    out_results_path = (
        Path(results_path)
        if results_path is not None
        else results_dir / ("dry_run_results.jsonl" if dry_run else "raw_results.jsonl")
    )
    out_metadata_path = (
        Path(metadata_path)
        if metadata_path is not None
        else results_dir
        / ("dry_run_metadata.json" if dry_run else "experiment_metadata.json")
    )

    records = load_category_datasets(
        project_root=root,
        config=project_cfg,
        categories=categories,
        limit_per_category=limit_per_category,
    )

    exp_id = experiment_id or (
        f"exp_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    )
    started_at = _utc_now_iso()

    completed_keys = (
        load_completed_keys(out_results_path, ignore_dry_run=not dry_run)
        if resume
        else set()
    )
    # Always guard against duplicate writes within the same file/run.
    existing_keys = (
        completed_keys
        if resume
        else load_completed_keys(out_results_path, ignore_dry_run=not dry_run)
    )

    out_results_path.parent.mkdir(parents=True, exist_ok=True)
    total_planned = len(selected_models) * len(records) * len(selected_strategies)
    skipped_existing = 0
    executed = 0
    failed = 0
    records_written = 0

    def _get_client(mid: str) -> BaseLLMClient:
        if client_factory is not None:
            return client_factory(mid, provider)
        if dry_run:
            return MockedDryRunClient(
                model_id=mid,
                provider_name=provider or "mock_dry_run",
            )
        return create_client(
            model_id=mid,
            provider=provider,
            models_config_path=mcfg_path,
        )

    with out_results_path.open("a", encoding="utf-8") as out_handle:
        for mid in selected_models:
            client = _get_client(mid)
            try:
                for rec in records:
                    qid = rec["question_id"]
                    for strategy in selected_strategies:
                        combo_key = (mid, qid, strategy)
                        if combo_key in existing_keys:
                            skipped_existing += 1
                            continue

                        prompt = build_prompt(
                            rec,
                            strategy=strategy,
                            prompts_dir=prompts_dir,
                        )
                        request = InferenceRequest(
                            prompt=prompt,
                            model_id=mid,
                            strategy=strategy,
                            provider=provider,
                            seed=seed,
                            question_id=qid,
                        )
                        try:
                            response = client.generate(request)
                        except Exception:
                            failed += 1
                            raise

                        result_row = build_result_record(
                            experiment_id=exp_id,
                            record=rec,
                            strategy=strategy,
                            prompt=prompt,
                            response=response,
                            dry_run=dry_run,
                        )
                        out_handle.write(
                            json.dumps(result_row, ensure_ascii=False) + "\n"
                        )
                        out_handle.flush()
                        existing_keys.add(combo_key)
                        executed += 1
                        records_written += 1
            finally:
                client.close()

    completed_at = _utc_now_iso()
    run_metadata = {
        "project": project_cfg.get("project", {}).get("name", "The Reasoning Tax"),
        "experiment_id": exp_id,
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "dry_run": dry_run,
        "resume_enabled": resume,
        "random_seed": seed,
        "models": selected_models,
        "provider_override": provider,
        "categories": (
            list(categories)
            if categories is not None
            else [c["id"] for c in project_cfg.get("categories", [])]
        ),
        "strategies": selected_strategies,
        "limit_per_category": limit_per_category,
        "total_planned_evaluations": total_planned,
        "skipped_existing_count": skipped_existing,
        "executed_count": executed,
        "failed_count": failed,
        "records_written_count": records_written,
        "results_file": str(out_results_path),
    }
    _update_experiment_metadata(out_metadata_path, run_metadata)

    return ExperimentSummary(
        experiment_id=exp_id,
        dry_run=dry_run,
        results_path=out_results_path,
        metadata_path=out_metadata_path,
        total_planned=total_planned,
        skipped_existing=skipped_existing,
        executed=executed,
        failed=failed,
        records_written=records_written,
    )


def main() -> None:
    """CLI entry point for running or dry-running experiments."""
    parser = argparse.ArgumentParser(
        description="Run reproducible Direct vs Reasoning-Enabled LLM evaluations."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Model IDs from configs/models.yaml (default: all configured models).",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Optional provider override (e.g., hosted_gpu, openrouter, local_ollama).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Category IDs from configs/config.yaml (default: all categories).",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=None,
        help="Prompting strategies to run (default: direct reasoning).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max questions per category (useful for dry runs).",
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=None,
        help="Custom output JSONL path.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Custom experiment metadata JSON path.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable skipping already-completed (model, question_id, strategy) entries.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline with mocked inference responses (no real API calls).",
    )
    args = parser.parse_args()

    summary = run_experiment(
        model_ids=args.models,
        provider=args.provider,
        categories=args.categories,
        strategies=args.strategies,
        limit_per_category=args.limit,
        results_path=args.results_path,
        metadata_path=args.metadata_path,
        resume=not args.no_resume,
        dry_run=args.dry_run,
    )
    print(json.dumps(
        {
            "experiment_id": summary.experiment_id,
            "dry_run": summary.dry_run,
            "total_planned": summary.total_planned,
            "skipped_existing": summary.skipped_existing,
            "executed": summary.executed,
            "failed": summary.failed,
            "records_written": summary.records_written,
            "results_path": str(summary.results_path),
            "metadata_path": str(summary.metadata_path),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
