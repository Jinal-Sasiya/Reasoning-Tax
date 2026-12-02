"""Data loading, filtering, aggregation, and export helpers for the Streamlit dashboard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import yaml

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DashboardDataset:
    """Container holding dynamically loaded evaluation artifacts and provenance state."""

    results_dir: Path
    evaluation_df: pd.DataFrame
    comparison_df: pd.DataFrame
    statistical_tests: dict[str, Any]
    experiment_metadata: dict[str, Any]
    models_config: dict[str, Any]
    project_config: dict[str, Any]
    has_actual_results: bool
    has_dry_run_only: bool
    dry_run_record_count: int
    excluded_dry_run_count: int


def _safe_read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file if present and non-empty, else return an empty DataFrame."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def _safe_read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file if present and non-empty, else return an empty dict."""
    if not path.exists() or path.stat().st_size == 0:
        return {}
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def _safe_read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file if present, else return an empty dict."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data if isinstance(data, dict) else {}


def _count_jsonl_lines(path: Path) -> int:
    """Count non-empty lines in a JSONL file."""
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def load_dashboard_data(
    *,
    project_root: Path | str | None = None,
    results_dir: Path | str | None = None,
) -> DashboardDataset:
    """Dynamically load evaluation summaries, stats, and configs from disk."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    res_dir = Path(results_dir) if results_dir is not None else root / "results"

    eval_df = _safe_read_csv(res_dir / "evaluation_summary.csv")
    comp_df = _safe_read_csv(res_dir / "comparison_summary.csv")
    stats = _safe_read_json(res_dir / "statistical_tests.json")
    exp_meta = _safe_read_json(res_dir / "experiment_metadata.json")
    models_cfg = _safe_read_yaml(root / "configs" / "models.yaml")
    project_cfg = _safe_read_yaml(root / "configs" / "config.yaml")

    dry_run_count = _count_jsonl_lines(res_dir / "dry_run_results.jsonl")
    excluded_dry_run = int(stats.get("excluded_dry_run_records", 0) or 0)
    has_actual = (not eval_df.empty) and int(stats.get("records_evaluated", len(eval_df))) > 0
    has_dry_run_only = (not has_actual) and (dry_run_count > 0 or excluded_dry_run > 0)

    return DashboardDataset(
        results_dir=res_dir,
        evaluation_df=eval_df,
        comparison_df=comp_df,
        statistical_tests=stats,
        experiment_metadata=exp_meta,
        models_config=models_cfg,
        project_config=project_cfg,
        has_actual_results=has_actual,
        has_dry_run_only=has_dry_run_only,
        dry_run_record_count=dry_run_count,
        excluded_dry_run_count=excluded_dry_run,
    )


def get_filter_options(data: DashboardDataset) -> tuple[list[str], list[str], list[str]]:
    """Return sorted unique (models, categories, strategies) available in evaluation data."""
    df = data.evaluation_df
    if df.empty:
        return [], [], []
    models = sorted(df["model_id"].dropna().astype(str).unique().tolist())
    categories = sorted(df["category"].dropna().astype(str).unique().tolist())
    strategies = sorted(df["strategy"].dropna().astype(str).unique().tolist())
    return models, categories, strategies


def filter_evaluation_df(
    df: pd.DataFrame,
    *,
    models: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    strategies: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Filter evaluation_summary DataFrame by model, category, and strategy."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)
    if models is not None:
        mask &= df["model_id"].astype(str).isin(list(models))
    if categories is not None:
        mask &= df["category"].astype(str).isin(list(categories))
    if strategies is not None:
        mask &= df["strategy"].astype(str).isin(list(strategies))
    return df.loc[mask].copy()


def filter_comparison_df(
    df: pd.DataFrame,
    *,
    models: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Filter comparison_summary DataFrame by model and category."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)
    if models is not None:
        mask &= df["model_id"].astype(str).isin(list(models))
    if categories is not None:
        mask &= df["category"].astype(str).isin(list(categories))
    return df.loc[mask].copy()


def filter_statistical_tests(
    stats: Mapping[str, Any],
    *,
    models: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter by_model_and_category statistical entries by model and category."""
    entries = stats.get("by_model_and_category", [])
    if not isinstance(entries, list):
        return []

    model_set = set(models) if models is not None else None
    cat_set = set(categories) if categories is not None else None

    filtered: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if model_set is not None and str(entry.get("model_id")) not in model_set:
            continue
        if cat_set is not None and str(entry.get("category")) not in cat_set:
            continue
        filtered.append(dict(entry))
    return filtered


def compute_overview_kpis(filtered_eval_df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level KPI metrics from a filtered evaluation DataFrame.

    Never treats missing cost values as zero; returns None if all costs are missing.
    """
    if filtered_eval_df.empty:
        return {
            "total_evaluations": 0,
            "num_models": 0,
            "num_categories": 0,
            "direct_accuracy_pct": None,
            "reasoning_accuracy_pct": None,
            "total_estimated_cost_usd": None,
        }

    total_evals = int(filtered_eval_df["total_questions"].sum())
    num_models = int(filtered_eval_df["model_id"].nunique())
    num_categories = int(filtered_eval_df["category"].nunique())

    def _strategy_acc(strategy_name: str) -> float | None:
        sub = filtered_eval_df[filtered_eval_df["strategy"] == strategy_name]
        if sub.empty:
            return None
        denom = float(sub["total_questions"].sum())
        if denom <= 0:
            return None
        return round(100.0 * float(sub["correct_answers"].sum()) / denom, 2)

    cost_series = pd.to_numeric(
        filtered_eval_df["total_estimated_monetary_cost_usd"], errors="coerce"
    ).dropna()
    total_cost = float(cost_series.sum()) if not cost_series.empty else None

    return {
        "total_evaluations": total_evals,
        "num_models": num_models,
        "num_categories": num_categories,
        "direct_accuracy_pct": _strategy_acc("direct"),
        "reasoning_accuracy_pct": _strategy_acc("reasoning"),
        "total_estimated_cost_usd": total_cost,
    }


def flatten_statistical_tests(entries: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Flatten statistical test entries into a clean tabular DataFrame for display/export."""
    rows: list[dict[str, Any]] = []
    for entry in entries:
        mc = entry.get("mcnemar_test", {}) or {}
        ci = entry.get("bootstrap_ci", {}) or {}
        rows.append(
            {
                "model_id": entry.get("model_id"),
                "category": entry.get("category"),
                "paired_questions": entry.get("paired_questions"),
                "direct_only_questions": entry.get("direct_only_questions"),
                "reasoning_only_questions": entry.get("reasoning_only_questions"),
                "mcnemar_valid": mc.get("valid"),
                "mcnemar_reason": mc.get("reason"),
                "both_correct": mc.get("both_correct"),
                "direct_only_correct": mc.get("direct_only_correct"),
                "reasoning_only_correct": mc.get("reasoning_only_correct"),
                "both_incorrect": mc.get("both_incorrect"),
                "mcnemar_exact_p_value": mc.get("exact_p_value"),
                "mcnemar_chi2": mc.get("chi2_continuity_corrected"),
                "mcnemar_significant_0_05": mc.get("significant_at_0_05"),
                "bootstrap_valid": ci.get("valid"),
                "bootstrap_reason": ci.get("reason"),
                "observed_diff_pp": ci.get("observed_diff_pp"),
                "ci_lower_pp": ci.get("ci_lower_pp"),
                "ci_upper_pp": ci.get("ci_upper_pp"),
                "bootstrap_std_error_pp": ci.get("std_error_pp"),
                "bootstrap_significant_95": ci.get("significant"),
            }
        )
    return pd.DataFrame(rows)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes for Streamlit download buttons."""
    return df.to_csv(index=False).encode("utf-8")
