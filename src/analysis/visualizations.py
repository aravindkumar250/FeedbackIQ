"""Reusable interactive Plotly visualizations for FeedbackIQ (Stage 4 & Stage 8 Streamlit)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_sentiment_trends(trends_result: Dict[str, Any]) -> go.Figure:
    """Plot monthly daily feedback rate alongside average rating."""
    df = pd.DataFrame(trends_result.get("periods", []))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if df.empty:
        fig.update_layout(title="Monthly Sentiment & Volume Trends (No Data)")
        return fig

    bar_colors = [
        "#f0ad4e" if partial else "#4c78a8" for partial in df["is_partial_period"]
    ]
    fig.add_trace(
        go.Bar(
            x=df["period"],
            y=df["daily_feedback_rate"],
            name="Daily Feedback Rate (items/day)",
            marker_color=bar_colors,
            hovertemplate="Period: %{x}<br>Daily Rate: %{y:.2f}/day<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["period"],
            y=df["avg_rating"],
            name="Average Rating (1–5)",
            mode="lines+markers",
            line=dict(color="#2ca02c", width=3),
            hovertemplate="Period: %{x}<br>Avg Rating: %{y:.2f}<extra></extra>",
        ),
        secondary_y=True,
    )

    partial_note = (
        f" | Amber bar = partial period ({', '.join(trends_result['partial_periods'])})"
        if trends_result.get("partial_periods")
        else ""
    )
    fig.update_layout(
        title=f"Monthly Feedback Rate & Average Rating (Synthetic Data){partial_note}",
        xaxis_title="Period",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
        height=430,
    )
    fig.update_yaxes(title_text="Daily Feedback Rate (items/day)", secondary_y=False)
    fig.update_yaxes(title_text="Average Rating (1–5)", range=[1, 5], secondary_y=True)
    return fig


def plot_top_complaints(complaints_result: Dict[str, Any]) -> go.Figure:
    """Horizontal bar chart of negative complaint volume by issue category."""
    df = pd.DataFrame(complaints_result.get("categories", []))
    if df.empty:
        return go.Figure().update_layout(title="Top Customer Complaints (No Data)")

    df = df.sort_values("negative_count", ascending=True)
    fig = px.bar(
        df,
        x="negative_count",
        y="issue_category",
        orientation="h",
        color="avg_rating",
        color_continuous_scale="RdYlGn",
        range_color=[1.5, 4.0],
        text="negative_count",
        title="Top Customer Complaints by Issue Category (Negative Volume & Avg Rating)",
        labels={
            "negative_count": "Negative Feedback Count",
            "issue_category": "Issue Category",
            "avg_rating": "Avg Rating",
        },
        template="plotly_white",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(height=420)
    return fig


def plot_source_breakdown(source_result: Dict[str, Any]) -> go.Figure:
    """Stacked sentiment percentage breakdown across feedback channels."""
    df = pd.DataFrame(source_result.get("sources", []))
    if df.empty:
        return go.Figure().update_layout(title="Feedback Channel Analysis (No Data)")

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Negative %", x=df["source"], y=df["negative_pct"], marker_color="#d9534f"))
    fig.add_trace(go.Bar(name="Neutral %", x=df["source"], y=df["neutral_pct"], marker_color="#f0ad4e"))
    fig.add_trace(go.Bar(name="Positive %", x=df["source"], y=df["positive_pct"], marker_color="#5cb85c"))
    fig.update_layout(
        barmode="stack",
        title="Sentiment Mix by Feedback Channel (Synthetic Data)",
        xaxis_title="Feedback Channel",
        yaxis_title="Share of Channel Feedback (%)",
        template="plotly_white",
        height=400,
    )
    return fig


def plot_emerging_issues(emerging_result: Dict[str, Any]) -> go.Figure:
    """Diverging bar chart of recent vs. baseline daily complaint rate % change."""
    df = pd.DataFrame(emerging_result.get("all_categories", []))
    if df.empty:
        return go.Figure().update_layout(title="Emerging Issues (No Data)")

    df = df.sort_values("daily_rate_pct_change", ascending=True)
    colors = [
        "#d9534f" if v >= 10 else ("#5cb85c" if v <= -10 else "#7f8c8d")
        for v in df["daily_rate_pct_change"]
    ]
    windows = emerging_result.get("windows", {})
    subtitle = (
        f"Recent ({windows.get('recent_start')} to {windows.get('recent_end')}) vs. "
        f"Baseline ({windows.get('baseline_start')} to {windows.get('baseline_end')})"
    )
    fig = go.Figure(
        go.Bar(
            x=df["daily_rate_pct_change"],
            y=df["issue_category"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}%" for v in df["daily_rate_pct_change"]],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#333333")
    fig.update_layout(
        title=f"Emerging vs. Declining Complaint Categories<br><sup>{subtitle}</sup>",
        xaxis_title="Change in Daily Negative Complaint Rate (%)",
        yaxis_title="Issue Category",
        template="plotly_white",
        height=420,
    )
    return fig


def plot_priority_scores(priority_result: Dict[str, Any]) -> go.Figure:
    """Horizontal ranked bar chart of composite 0-100 Priority Scores."""
    df = pd.DataFrame(priority_result.get("priorities", []))
    if df.empty:
        return go.Figure().update_layout(title="Issue Priority Ranking (No Data)")

    df = df.sort_values("priority_score", ascending=True)
    tier_colors = {
        "P0 - Critical": "#c0392b",
        "P1 - High": "#e67e22",
        "P2 - Medium": "#f1c40f",
        "P3 - Monitor": "#2980b9",
    }
    fig = px.bar(
        df,
        x="priority_score",
        y="issue_category",
        orientation="h",
        color="priority_tier",
        color_discrete_map=tier_colors,
        text="priority_score",
        title="Product Issue Priority Ranking (0–100 Composite Score)",
        labels={
            "priority_score": "Priority Score (0–100)",
            "issue_category": "Issue Category",
            "priority_tier": "Priority Tier",
        },
        template="plotly_white",
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig.update_layout(xaxis_range=[0, 105], height=420)
    return fig


def plot_release_before_after(release_result: Dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing target-category daily negative rate before vs. after each release."""
    comparisons = release_result.get("comparisons", [])
    if not comparisons:
        return go.Figure().update_layout(title="Product Update Before/After Comparison (No Data)")

    labels = [
        f"{c['release_id']} (v{c['product_version']}: {c['target_issue_category']})"
        for c in comparisons
    ]
    before_rates = [c["target_category_before"]["negative_daily_rate"] for c in comparisons]
    after_rates = [c["target_category_after"]["negative_daily_rate"] for c in comparisons]

    fig = go.Figure(
        data=[
            go.Bar(name="Before Release (neg/day)", x=labels, y=before_rates, marker_color="#7f8c8d"),
            go.Bar(name="After Release (neg/day)", x=labels, y=after_rates, marker_color="#2980b9"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title=(
            "Target Category Negative Complaint Rate: Before vs. After Release"
            "<br><sup>Observational 60-day window — correlation only, not proof of causation (synthetic data)</sup>"
        ),
        xaxis_title="Product Update",
        yaxis_title="Negative Complaints per Day",
        template="plotly_white",
        height=430,
    )
    return fig
