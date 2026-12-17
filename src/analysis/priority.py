"""Transparent, reproducible issue priority scoring engine for FeedbackIQ.

Computes a 0-100 Priority Score per `issue_category` from actual observed metrics
rather than mirroring the static synthetic `priority_label` column:

    Priority Score = 100 * (
        0.35 * volume_norm        # Share of negative complaints relative to max category
      + 0.25 * severity_norm      # 50% low-rating severity + 50% negative sentiment rate
      + 0.25 * velocity_norm      # Recent vs. baseline daily complaint growth (clipped [-50%, +100%])
      + 0.15 * backlog_norm       # Unresolved (Open + In Progress) rate among negative feedback
    )
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.analysis.trends import detect_emerging_issues

PRIORITY_WEIGHTS = {
    "volume": 0.35,
    "severity": 0.25,
    "trend_velocity": 0.25,
    "backlog": 0.15,
}


def _assign_priority_tier(score: float) -> str:
    if score >= 70.0:
        return "P0 - Critical"
    if score >= 55.0:
        return "P1 - High"
    if score >= 40.0:
        return "P2 - Medium"
    return "P3 - Monitor"


def calculate_priority_scores(
    df: pd.DataFrame,
    recent_days: int = 60,
    baseline_days: int = 120,
) -> Dict[str, Any]:
    """Rank all issue categories by composite 0-100 Priority Score with transparent drivers."""
    if df.empty:
        return {"weights": PRIORITY_WEIGHTS, "priorities": []}

    emerging_info = detect_emerging_issues(
        df, recent_days=recent_days, baseline_days=baseline_days
    )
    velocity_map = {
        row["issue_category"]: row for row in emerging_info["all_categories"]
    }

    neg_counts = (
        df[df["sentiment_label"] == "Negative"]
        .groupby("issue_category")["feedback_id"]
        .count()
        .to_dict()
    )
    max_neg = max(neg_counts.values()) if neg_counts else 1

    scored: List[Dict[str, Any]] = []
    for cat, group in df.groupby("issue_category"):
        cat_str = str(cat)
        total_n = int(len(group))
        neg_n = int(neg_counts.get(cat_str, 0))
        neg_rate = neg_n / total_n if total_n else 0.0

        avg_rating = (
            float(group["rating"].dropna().mean())
            if group["rating"].notna().any()
            else 3.0
        )
        # Low-rating severity in [0, 1]: 1-star -> 1.0, 5-star -> 0.0
        rating_severity = max(0.0, min(1.0, (5.0 - avg_rating) / 4.0))
        severity_norm = 0.5 * rating_severity + 0.5 * neg_rate

        volume_norm = neg_n / max_neg if max_neg > 0 else 0.0

        vel_row = velocity_map.get(cat_str, {})
        pct_change = float(vel_row.get("daily_rate_pct_change", 0.0))
        # Map [-50%, +100%] growth smoothly into [0.0, 1.0]
        clipped = max(-50.0, min(100.0, pct_change))
        velocity_norm = (clipped + 50.0) / 150.0

        neg_sub = group[group["sentiment_label"] == "Negative"]
        backlog_norm = (
            float(neg_sub["resolution_status"].isin(["Open", "In Progress"]).mean())
            if not neg_sub.empty
            else 0.0
        )

        composite = 100.0 * (
            PRIORITY_WEIGHTS["volume"] * volume_norm
            + PRIORITY_WEIGHTS["severity"] * severity_norm
            + PRIORITY_WEIGHTS["trend_velocity"] * velocity_norm
            + PRIORITY_WEIGHTS["backlog"] * backlog_norm
        )
        score = round(composite, 2)

        scored.append({
            "issue_category": cat_str,
            "priority_score": score,
            "priority_tier": _assign_priority_tier(score),
            "negative_count": neg_n,
            "total_mentions": total_n,
            "avg_rating": round(avg_rating, 2),
            "negative_rate_pct": round(neg_rate * 100, 2),
            "recent_velocity_pct_change": round(pct_change, 2),
            "trend_status": vel_row.get("trend_status", "Stable"),
            "unresolved_negative_pct": round(backlog_norm * 100, 2),
            "component_scores": {
                "volume_norm": round(volume_norm, 3),
                "severity_norm": round(severity_norm, 3),
                "velocity_norm": round(velocity_norm, 3),
                "backlog_norm": round(backlog_norm, 3),
            },
        })

    scored.sort(key=lambda r: r["priority_score"], reverse=True)
    for rank, row in enumerate(scored, start=1):
        row["rank"] = rank

    return {
        "weights": PRIORITY_WEIGHTS,
        "formula": (
            "100 * (0.35*volume + 0.25*severity + 0.25*trend_velocity + 0.15*unresolved_backlog)"
        ),
        "windows": emerging_info["windows"],
        "priorities": scored,
    }
