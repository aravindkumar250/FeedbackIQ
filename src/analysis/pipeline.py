"""End-to-end Stage 4 analytics and visualization runner for FeedbackIQ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from config.settings import PROCESSED_DATA_DIR, REPORTS_DIR
from src.analysis.metrics import (
    get_executive_summary,
    get_source_analysis,
    get_top_complaints,
)
from src.analysis.priority import calculate_priority_scores
from src.analysis.trends import (
    compare_before_after_update,
    compare_periods,
    detect_emerging_issues,
    get_sentiment_trends,
)
from src.analysis.visualizations import (
    plot_emerging_issues,
    plot_priority_scores,
    plot_release_before_after,
    plot_sentiment_trends,
    plot_source_breakdown,
    plot_top_complaints,
)


def run_analytics_pipeline(
    processed_dir: Optional[Path | str] = None,
    reports_dir: Optional[Path | str] = None,
    export_charts: bool = True,
) -> Dict[str, Any]:
    """Compute all Stage 4 analytics from processed CSVs and export JSON + Plotly HTML charts."""
    proc_path = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    rep_path = Path(reports_dir) if reports_dir is not None else REPORTS_DIR
    charts_dir = rep_path / "charts"
    rep_path.mkdir(parents=True, exist_ok=True)
    if export_charts:
        charts_dir.mkdir(parents=True, exist_ok=True)

    enriched_path = proc_path / "enriched_customer_feedback.csv"
    cleaned_path = proc_path / "cleaned_customer_feedback.csv"
    fb_path = enriched_path if enriched_path.exists() else cleaned_path

    fb_df = pd.read_csv(fb_path, dtype={"product_version": str, "feedback_id": str})
    upd_df = pd.read_csv(
        proc_path / "cleaned_product_updates.csv",
        dtype={"product_version": str, "release_id": str},
    )
    act_df = pd.read_csv(
        proc_path / "cleaned_product_actions.csv",
        dtype={"action_id": str},
    )

    executive = get_executive_summary(fb_df)
    top_complaints = get_top_complaints(fb_df, top_n=8)
    source_analysis = get_source_analysis(fb_df)
    sentiment_trends = get_sentiment_trends(fb_df, freq="M")
    emerging = detect_emerging_issues(fb_df, recent_days=60, baseline_days=120)
    priority = calculate_priority_scores(fb_df, recent_days=60, baseline_days=120)
    release_comp = compare_before_after_update(fb_df, upd_df, act_df, window_days=60)
    h1_vs_h2 = compare_periods(
        fb_df,
        period_a_start="2026-01-01",
        period_a_end="2026-06-30",
        period_b_start="2026-07-01",
        period_b_end="2026-11-26",
    )

    exported_charts: Dict[str, str] = {}
    if export_charts:
        chart_map = {
            "sentiment_trends.html": plot_sentiment_trends(sentiment_trends),
            "top_complaints.html": plot_top_complaints(top_complaints),
            "source_breakdown.html": plot_source_breakdown(source_analysis),
            "emerging_issues.html": plot_emerging_issues(emerging),
            "priority_scores.html": plot_priority_scores(priority),
            "release_before_after.html": plot_release_before_after(release_comp),
        }
        for filename, fig in chart_map.items():
            out_file = charts_dir / filename
            fig.write_html(str(out_file), include_plotlyjs="cdn")
            exported_charts[filename] = str(out_file)

    summary = {
        "executive_summary": executive,
        "top_complaints": top_complaints,
        "source_analysis": source_analysis,
        "sentiment_trends": sentiment_trends,
        "emerging_issues": emerging,
        "priority_scores": priority,
        "release_comparisons": release_comp,
        "period_comparison_h1_vs_h2": h1_vs_h2,
        "exported_charts": exported_charts,
    }
    (rep_path / "stage4_analytics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_analytics_pipeline()
    print("=== EXECUTIVE SUMMARY ===")
    print(json.dumps(out["executive_summary"], indent=2))
    print("\n=== TOP 3 PRIORITY ISSUES ===")
    print(json.dumps(out["priority_scores"]["priorities"][:3], indent=2))
    print("\n=== EMERGING ISSUES ===")
    print(json.dumps(out["emerging_issues"]["emerging_issues"], indent=2))
    print("\n=== RELEASE BEFORE/AFTER DELTAS ===")
    for c in out["release_comparisons"]["comparisons"]:
        print(
            f"  {c['release_id']} (v{c['product_version']} -> {c['target_issue_category']}): "
            f"before={c['target_category_before']['negative_daily_rate']}/day, "
            f"after={c['target_category_after']['negative_daily_rate']}/day, "
            f"delta={c['target_deltas']['negative_daily_rate_pct_change']}% | {c['observed_direction']}"
        )
