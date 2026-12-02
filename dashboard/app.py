"""Interactive Streamlit research dashboard for The Reasoning Tax."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_utils import (
    DashboardDataset,
    compute_overview_kpis,
    dataframe_to_csv_bytes,
    filter_comparison_df,
    filter_evaluation_df,
    filter_statistical_tests,
    flatten_statistical_tests,
    get_filter_options,
    load_dashboard_data,
)

STRATEGY_COLORS = {
    "direct": "#2563EB",
    "reasoning": "#D97706",
}

CATEGORY_LABELS = {
    "math_gsm8k": "Mathematical Reasoning (GSM8K)",
    "general_knowledge": "General Knowledge (MMLU)",
    "commonsense_reasoning": "Common-Sense Reasoning (CommonsenseQA)",
}


def _apply_academic_theme() -> None:
    """Apply clean, minimal academic dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .section-caption {
            color: #475569;
            font-size: 0.92rem;
            margin-top: -0.5rem;
            margin-bottom: 0.9rem;
        }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.75rem 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _format_category(cat: str) -> str:
    return CATEGORY_LABELS.get(cat, cat)


def _fmt_pct(value: float | None) -> str:
    return f"{value:.2f}%" if value is not None and pd.notna(value) else "N/A"


def _fmt_cost(value: float | None) -> str:
    return f"${value:.6f}" if value is not None and pd.notna(value) else "N/A"


def _render_empty_state(data: DashboardDataset) -> None:
    """Display clear empty-state guidance when no actual experiments have been run."""
    st.warning(
        "**No actual experimental results are available yet.** "
        "The evaluation outputs in `results/` currently contain `0` evaluated non-dry-run records."
    )

    if data.has_dry_run_only:
        st.info(
            f"Note: `{data.dry_run_record_count}` dry-run / mocked record(s) exist in "
            "`results/dry_run_results.jsonl` (or were excluded by the evaluator). "
            "Dry-run and synthetic records are strictly excluded from research findings."
        )

    st.subheader("Configured Research Setup (Reference)")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("**Candidate Models (`configs/models.yaml`)**")
        models = data.models_config.get("models", [])
        if models:
            model_rows = [
                {
                    "Model ID": m.get("id"),
                    "Parameters (B)": m.get("parameters_b"),
                    "License": m.get("license_name") or m.get("license"),
                    "Primary Provider": m.get("primary_provider"),
                }
                for m in models
            ]
            st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("**Benchmark Categories (`configs/config.yaml`)**")
        cats = data.project_config.get("categories", [])
        if cats:
            cat_rows = [
                {
                    "Category ID": c.get("id"),
                    "Name": c.get("name"),
                    "Source Dataset": c.get("dataset"),
                    "Sample Size": c.get("sample_size"),
                }
                for c in cats
            ]
            st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

    st.markdown(
        """
        **Next Steps to Populate Dashboard:**
        1. Configure a hosted GPU OpenAI-compatible endpoint (`HOSTED_GPU_BASE_URL`, `HOSTED_GPU_API_KEY`) in `.env`.
        2. Run experiments via `python src/experiment_runner.py` to populate `results/raw_results.jsonl`.
        3. Compute metrics and statistical tests via `python src/evaluator.py`.
        4. Refresh this dashboard to explore results dynamically.
        """
    )


def _render_overview(
    filtered_eval: pd.DataFrame,
    data: DashboardDataset,
) -> None:
    st.header("A. Overview")
    st.markdown(
        '<p class="section-caption">High-level experimental coverage, strategy accuracy, and monetary cost across active filters.</p>',
        unsafe_allow_html=True,
    )

    kpis = compute_overview_kpis(filtered_eval)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Evaluations", f"{kpis['total_evaluations']:,}")
    c2.metric("Models", kpis["num_models"])
    c3.metric("Datasets", kpis["num_categories"])
    c4.metric("Direct Accuracy", _fmt_pct(kpis["direct_accuracy_pct"]))
    c5.metric("Reasoning Accuracy", _fmt_pct(kpis["reasoning_accuracy_pct"]))
    c6.metric("Total Estimated Cost", _fmt_cost(kpis["total_estimated_cost_usd"]))

    if data.excluded_dry_run_count > 0:
        st.caption(
            f"Data Integrity: {data.excluded_dry_run_count} dry-run/mocked record(s) were automatically excluded from analysis."
        )


def _render_accuracy_analysis(
    filtered_eval: pd.DataFrame,
    filtered_comp: pd.DataFrame,
) -> None:
    st.header("B. Accuracy Analysis")
    st.markdown(
        '<p class="section-caption">Paired comparison of Direct vs. Reasoning-Enabled accuracy, distinguishing percentage-point gains from relative improvements.</p>',
        unsafe_allow_html=True,
    )

    if filtered_eval.empty:
        st.info("No evaluation rows match the selected filters.")
        return

    plot_df = filtered_eval.copy()
    plot_df["category_label"] = plot_df["category"].map(_format_category)
    fig = px.bar(
        plot_df,
        x="category_label",
        y="accuracy_pct",
        color="strategy",
        barmode="group",
        facet_col="model_id",
        color_discrete_map=STRATEGY_COLORS,
        labels={
            "category_label": "Dataset Category",
            "accuracy_pct": "Accuracy (%)",
            "strategy": "Strategy",
        },
        title="Direct vs. Reasoning-Enabled Accuracy by Model and Category",
    )
    fig.update_yaxes(range=[0, 105])
    st.plotly_chart(fig, use_container_width=True)

    if not filtered_comp.empty:
        comp_plot = filtered_comp.copy()
        comp_plot["category_label"] = comp_plot["category"].map(_format_category)
        col1, col2 = st.columns(2)
        with col1:
            fig_pp = px.bar(
                comp_plot,
                x="category_label",
                y="accuracy_improvement_pp",
                color="model_id",
                barmode="group",
                labels={
                    "category_label": "Category",
                    "accuracy_improvement_pp": "Absolute Improvement (percentage points)",
                    "model_id": "Model",
                },
                title="Absolute Accuracy Improvement (Percentage Points)",
            )
            fig_pp.add_hline(y=0, line_dash="dash", line_color="#64748B")
            st.plotly_chart(fig_pp, use_container_width=True)

        with col2:
            rel_valid = comp_plot.dropna(subset=["relative_accuracy_improvement_pct"])
            if not rel_valid.empty:
                fig_rel = px.bar(
                    rel_valid,
                    x="category_label",
                    y="relative_accuracy_improvement_pct",
                    color="model_id",
                    barmode="group",
                    labels={
                        "category_label": "Category",
                        "relative_accuracy_improvement_pct": "Relative Improvement (%)",
                        "model_id": "Model",
                    },
                    title="Relative Accuracy Improvement (% over Direct Baseline)",
                )
                fig_rel.add_hline(y=0, line_dash="dash", line_color="#64748B")
                st.plotly_chart(fig_rel, use_container_width=True)
            else:
                st.info("Relative accuracy improvement unavailable (zero Direct baseline accuracy).")

        display_cols = [
            "model_id",
            "category",
            "paired_questions",
            "direct_accuracy_pct",
            "reasoning_accuracy_pct",
            "accuracy_improvement_pp",
            "relative_accuracy_improvement_pct",
        ]
        st.dataframe(filtered_comp[display_cols], use_container_width=True, hide_index=True)


def _render_token_analysis(
    filtered_eval: pd.DataFrame,
    filtered_comp: pd.DataFrame,
) -> None:
    st.header("C. Token Analysis")
    st.markdown(
        '<p class="section-caption">Average input/output token usage and the token overhead introduced by Chain-of-Thought reasoning.</p>',
        unsafe_allow_html=True,
    )

    if filtered_eval.empty:
        st.info("No evaluation rows match the selected filters.")
        return

    tok_valid = filtered_eval.dropna(subset=["avg_input_tokens", "avg_output_tokens"], how="all")
    if tok_valid.empty:
        st.info("Token usage telemetry is unavailable (`null`) for the filtered records.")
        return

    melted = tok_valid.melt(
        id_vars=["model_id", "category", "strategy"],
        value_vars=["avg_input_tokens", "avg_output_tokens"],
        var_name="token_type",
        value_name="avg_tokens",
    ).dropna(subset=["avg_tokens"])
    melted["group_label"] = melted["model_id"] + " | " + melted["category"]

    fig_tok = px.bar(
        melted,
        x="group_label",
        y="avg_tokens",
        color="strategy",
        barmode="group",
        facet_col="token_type",
        color_discrete_map=STRATEGY_COLORS,
        labels={
            "group_label": "Model | Category",
            "avg_tokens": "Average Tokens per Query",
            "strategy": "Strategy",
        },
        title="Average Input vs. Output Tokens",
    )
    st.plotly_chart(fig_tok, use_container_width=True)

    if not filtered_comp.empty:
        overhead_valid = filtered_comp.dropna(subset=["additional_output_tokens"])
        if not overhead_valid.empty:
            fig_ov = px.bar(
                overhead_valid,
                x="category",
                y="token_overhead_pct",
                color="model_id",
                barmode="group",
                text="additional_output_tokens",
                labels={
                    "category": "Category",
                    "token_overhead_pct": "Total Token Overhead (%)",
                    "model_id": "Model",
                },
                title="Token Overhead (%) and Additional Output Tokens",
            )
            st.plotly_chart(fig_ov, use_container_width=True)

        tok_cols = [
            "model_id",
            "category",
            "direct_avg_output_tokens",
            "reasoning_avg_output_tokens",
            "additional_output_tokens",
            "token_overhead_pct",
        ]
        st.dataframe(filtered_comp[tok_cols], use_container_width=True, hide_index=True)


def _render_latency_analysis(
    filtered_eval: pd.DataFrame,
    filtered_comp: pd.DataFrame,
) -> None:
    st.header("D. Latency Analysis")
    st.markdown(
        '<p class="section-caption">Client response latency includes network transit and queueing; server inference duration and GPU execution time are shown separately only when reported by the backend.</p>',
        unsafe_allow_html=True,
    )

    if filtered_eval.empty:
        st.info("No evaluation rows match the selected filters.")
        return

    timing_cols = [
        "avg_client_response_latency_sec",
        "avg_server_inference_duration_sec",
        "avg_gpu_execution_time_sec",
    ]
    melted = filtered_eval.melt(
        id_vars=["model_id", "category", "strategy"],
        value_vars=timing_cols,
        var_name="timing_metric",
        value_name="seconds",
    ).dropna(subset=["seconds"])

    if melted.empty:
        st.info("No latency telemetry is available for the selected filters.")
        return

    metric_labels = {
        "avg_client_response_latency_sec": "Client Response Latency (s)",
        "avg_server_inference_duration_sec": "Server Inference Duration (s)",
        "avg_gpu_execution_time_sec": "GPU Execution Time (s)",
    }
    melted["timing_label"] = melted["timing_metric"].map(metric_labels)
    melted["group_label"] = melted["model_id"] + " | " + melted["category"]

    fig_lat = px.bar(
        melted,
        x="group_label",
        y="seconds",
        color="strategy",
        barmode="group",
        facet_col="timing_label",
        color_discrete_map=STRATEGY_COLORS,
        labels={"group_label": "Model | Category", "seconds": "Seconds"},
        title="Client Latency vs. Server Duration vs. GPU Execution Time",
    )
    st.plotly_chart(fig_lat, use_container_width=True)

    missing_gpu = filtered_eval["avg_gpu_execution_time_sec"].isna().all()
    if missing_gpu:
        st.info(
            "GPU execution time is unavailable (`null`) for the current selection. "
            "Client response latency is never substituted for GPU execution time."
        )

    display_cols = [
        "model_id",
        "category",
        "strategy",
        "avg_client_response_latency_sec",
        "avg_server_inference_duration_sec",
        "avg_gpu_execution_time_sec",
        "server_duration_available_count",
        "gpu_timing_available_count",
    ]
    st.dataframe(filtered_eval[display_cols], use_container_width=True, hide_index=True)

    if not filtered_comp.empty:
        lat_cols = [
            "model_id",
            "category",
            "direct_avg_latency_sec",
            "reasoning_avg_latency_sec",
            "additional_latency_sec",
            "latency_overhead_pct",
        ]
        st.dataframe(filtered_comp[lat_cols], use_container_width=True, hide_index=True)


def _render_cost_analysis(
    filtered_eval: pd.DataFrame,
    filtered_comp: pd.DataFrame,
) -> None:
    st.header("E. Cost Analysis")
    st.markdown(
        '<p class="section-caption">Total estimated monetary cost per model, category, and prompting strategy, plus the incremental cost of reasoning.</p>',
        unsafe_allow_html=True,
    )

    cost_valid = filtered_eval.dropna(subset=["total_estimated_monetary_cost_usd"])
    if cost_valid.empty:
        st.info("Estimated monetary cost telemetry is unavailable (`null`) for the filtered records.")
        return

    c1, c2 = st.columns(2)
    with c1:
        by_model = (
            cost_valid.groupby(["model_id", "strategy"], as_index=False)[
                "total_estimated_monetary_cost_usd"
            ]
            .sum()
        )
        fig_m = px.bar(
            by_model,
            x="model_id",
            y="total_estimated_monetary_cost_usd",
            color="strategy",
            barmode="group",
            color_discrete_map=STRATEGY_COLORS,
            labels={"total_estimated_monetary_cost_usd": "Total Cost (USD)", "model_id": "Model"},
            title="Estimated Cost per Model and Strategy",
        )
        st.plotly_chart(fig_m, use_container_width=True)

    with c2:
        by_cat = (
            cost_valid.groupby(["category", "strategy"], as_index=False)[
                "total_estimated_monetary_cost_usd"
            ]
            .sum()
        )
        by_cat["category_label"] = by_cat["category"].map(_format_category)
        fig_c = px.bar(
            by_cat,
            x="category_label",
            y="total_estimated_monetary_cost_usd",
            color="strategy",
            barmode="group",
            color_discrete_map=STRATEGY_COLORS,
            labels={
                "total_estimated_monetary_cost_usd": "Total Cost (USD)",
                "category_label": "Category",
            },
            title="Estimated Cost per Category and Strategy",
        )
        st.plotly_chart(fig_c, use_container_width=True)

    if not filtered_comp.empty:
        cost_cols = [
            "model_id",
            "category",
            "direct_total_cost_usd",
            "reasoning_total_cost_usd",
            "additional_cost_usd",
        ]
        st.dataframe(filtered_comp[cost_cols], use_container_width=True, hide_index=True)


def _render_reasoning_efficiency(
    filtered_eval: pd.DataFrame,
    filtered_comp: pd.DataFrame,
) -> None:
    st.header("F. Reasoning Efficiency")
    st.markdown(
        '<p class="section-caption">Accuracy gains normalized by additional token consumption and additional latency to characterize the accuracy-cost trade-off.</p>',
        unsafe_allow_html=True,
    )

    if not filtered_eval.empty:
        tradeoff_df = filtered_eval.dropna(subset=["avg_total_tokens", "accuracy_pct"])
        if not tradeoff_df.empty:
            fig_scatter = px.scatter(
                tradeoff_df,
                x="avg_total_tokens",
                y="accuracy_pct",
                color="strategy",
                symbol="model_id",
                hover_data=["category", "total_estimated_monetary_cost_usd", "avg_client_response_latency_sec"],
                color_discrete_map=STRATEGY_COLORS,
                labels={
                    "avg_total_tokens": "Average Total Tokens per Query",
                    "accuracy_pct": "Accuracy (%)",
                },
                title="Accuracy vs. Token Consumption Trade-Off",
            )
            fig_scatter.update_traces(marker=dict(size=12))
            st.plotly_chart(fig_scatter, use_container_width=True)

    if not filtered_comp.empty:
        eff_cols = [
            "model_id",
            "category",
            "accuracy_improvement_pp",
            "additional_output_tokens",
            "additional_latency_sec",
            "additional_cost_usd",
            "accuracy_improvement_pp_per_additional_token",
            "accuracy_improvement_pp_per_additional_sec",
        ]
        st.dataframe(filtered_comp[eff_cols], use_container_width=True, hide_index=True)


def _render_statistical_analysis(filtered_stats: list[dict[str, Any]]) -> None:
    st.header("G. Statistical Analysis")
    st.markdown(
        '<p class="section-caption">Paired McNemar tests and bootstrap 95% confidence intervals for Reasoning vs. Direct accuracy differences.</p>',
        unsafe_allow_html=True,
    )

    if not filtered_stats:
        st.info("No paired statistical test results match the current filters.")
        return

    flat_df = flatten_statistical_tests(filtered_stats)
    valid_ci = flat_df[flat_df["bootstrap_valid"] == True].copy()  # noqa: E712

    if not valid_ci.empty:
        valid_ci["label"] = valid_ci["model_id"] + " | " + valid_ci["category"]
        valid_ci["err_plus"] = valid_ci["ci_upper_pp"] - valid_ci["observed_diff_pp"]
        valid_ci["err_minus"] = valid_ci["observed_diff_pp"] - valid_ci["ci_lower_pp"]
        valid_ci["sig_label"] = valid_ci["bootstrap_significant_95"].map(
            {True: "Significant (95% CI)", False: "Not Significant"}
        )

        fig_ci = go.Figure()
        for sig_state, color in (("Significant (95% CI)", "#0D9488"), ("Not Significant", "#64748B")):
            sub = valid_ci[valid_ci["sig_label"] == sig_state]
            if sub.empty:
                continue
            fig_ci.add_trace(
                go.Scatter(
                    x=sub["observed_diff_pp"],
                    y=sub["label"],
                    mode="markers",
                    name=sig_state,
                    marker=dict(size=10, color=color),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=sub["err_plus"],
                        arrayminus=sub["err_minus"],
                        color=color,
                    ),
                )
            )
        fig_ci.add_vline(x=0, line_dash="dash", line_color="#DC2626")
        fig_ci.update_layout(
            title="Bootstrap 95% Confidence Intervals for Accuracy Difference (Percentage Points)",
            xaxis_title="Reasoning - Direct Accuracy Difference (pp)",
            yaxis_title="Model | Category",
        )
        st.plotly_chart(fig_ci, use_container_width=True)

    st.dataframe(flat_df, use_container_width=True, hide_index=True)


def main() -> None:
    """Render the Streamlit dashboard."""
    st.set_page_config(
        page_title="The Reasoning Tax — Research Dashboard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _apply_academic_theme()

    st.title("The Reasoning Tax — Is Chain-of-Thought Worth the Extra Cost?")
    st.caption(
        "Empirical trade-off analysis comparing Direct Answering vs. Reasoning-Enabled (Chain-of-Thought) prompting across mathematical, general knowledge, and common-sense benchmarks."
    )

    data = load_dashboard_data(project_root=PROJECT_ROOT)

    with st.sidebar:
        st.header("Filters & Export")
        if st.button("Refresh Results", use_container_width=True):
            st.rerun()

        models, categories, strategies = get_filter_options(data)
        selected_models = st.multiselect(
            "Model",
            options=models,
            default=models,
            disabled=not data.has_actual_results,
        )
        selected_categories = st.multiselect(
            "Dataset Category",
            options=categories,
            default=categories,
            disabled=not data.has_actual_results,
        )
        selected_strategies = st.multiselect(
            "Prompting Strategy",
            options=strategies,
            default=strategies,
            disabled=not data.has_actual_results,
        )

        st.divider()
        st.subheader("Data Provenance")
        st.write(f"Results directory: `{data.results_dir}`")
        st.write(
            f"Status: **{'Actual Results Loaded' if data.has_actual_results else 'Awaiting Experimental Runs'}**"
        )
        if data.dry_run_record_count > 0:
            st.caption(
                f"Dry-run records detected (`{data.dry_run_record_count}`) in `dry_run_results.jsonl`; excluded from research analysis."
            )

    if not data.has_actual_results:
        _render_empty_state(data)
        return

    filtered_eval = filter_evaluation_df(
        data.evaluation_df,
        models=selected_models,
        categories=selected_categories,
        strategies=selected_strategies,
    )
    filtered_comp = filter_comparison_df(
        data.comparison_df,
        models=selected_models,
        categories=selected_categories,
    )
    filtered_stats = filter_statistical_tests(
        data.statistical_tests,
        models=selected_models,
        categories=selected_categories,
    )
    flat_stats_df = flatten_statistical_tests(filtered_stats)

    with st.sidebar:
        st.divider()
        st.subheader("Export Filtered Results")
        st.download_button(
            "Download Evaluation Summary CSV",
            data=dataframe_to_csv_bytes(filtered_eval),
            file_name="evaluation_summary_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            "Download Comparison Summary CSV",
            data=dataframe_to_csv_bytes(filtered_comp),
            file_name="comparison_summary_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            "Download Statistical Tests CSV",
            data=dataframe_to_csv_bytes(flat_stats_df),
            file_name="statistical_tests_filtered.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.download_button(
            "Download Statistical Tests JSON",
            data=json.dumps(data.statistical_tests, indent=2).encode("utf-8"),
            file_name="statistical_tests.json",
            mime="application/json",
            use_container_width=True,
        )

    _render_overview(filtered_eval, data)
    st.divider()
    _render_accuracy_analysis(filtered_eval, filtered_comp)
    st.divider()
    _render_token_analysis(filtered_eval, filtered_comp)
    st.divider()
    _render_latency_analysis(filtered_eval, filtered_comp)
    st.divider()
    _render_cost_analysis(filtered_eval, filtered_comp)
    st.divider()
    _render_reasoning_efficiency(filtered_eval, filtered_comp)
    st.divider()
    _render_statistical_analysis(filtered_stats)


if __name__ == "__main__":
    main()
