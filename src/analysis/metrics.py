"""Core descriptive feedback analytics: executive summary, top complaints, and channel analysis."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd


def _prepare_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "_date_dt" not in out.columns:
        out["_date_dt"] = pd.to_datetime(out["feedback_date"], errors="coerce")
    return out


def filter_feedback(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    source: Optional[str] = None,
    issue_category: Optional[str] = None,
    product_version: Optional[str] = None,
) -> pd.DataFrame:
    """Filter feedback records by optional date range, channel, category, or version."""
    filtered = _prepare_dates(df)
    if start_date:
        filtered = filtered[filtered["_date_dt"] >= pd.to_datetime(start_date)]
    if end_date:
        filtered = filtered[filtered["_date_dt"] <= pd.to_datetime(end_date)]
    if source:
        filtered = filtered[filtered["source"].str.lower() == source.strip().lower()]
    if issue_category:
        filtered = filtered[
            filtered["issue_category"].str.lower() == issue_category.strip().lower()
        ]
    if product_version:
        filtered = filtered[
            filtered["product_version"].astype(str).str.strip()
            == str(product_version).strip()
        ]
    return filtered


def get_executive_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute high-level KPIs for the executive summary."""
    working = _prepare_dates(df)
    total = int(len(working))
    if total == 0:
        return {
            "total_feedback": 0,
            "is_synthetic_dataset": False,
            "note": "No feedback records match the current filter.",
        }

    sent_counts = working["sentiment_label"].value_counts().to_dict()
    neg_count = int(sent_counts.get("Negative", 0))
    neu_count = int(sent_counts.get("Neutral", 0))
    pos_count = int(sent_counts.get("Positive", 0))

    unresolved_mask = working["resolution_status"].isin(["Open", "In Progress"])
    avg_rating = (
        round(float(working["rating"].dropna().mean()), 3)
        if working["rating"].notna().any()
        else None
    )
    avg_polarity = (
        round(float(working["sentiment_polarity_score"].dropna().mean()), 4)
        if "sentiment_polarity_score" in working.columns
        and working["sentiment_polarity_score"].notna().any()
        else None
    )

    is_synthetic = (
        bool((working["is_synthetic"] == True).all())  # noqa: E712
        if "is_synthetic" in working.columns
        else False
    )

    return {
        "total_feedback": total,
        "unique_customers": int(working["customer_id"].nunique()),
        "date_range": {
            "start": str(working["_date_dt"].min().date()),
            "end": str(working["_date_dt"].max().date()),
            "active_days": int(working["_date_dt"].dt.date.nunique()),
        },
        "average_rating": avg_rating,
        "average_ml_polarity": avg_polarity,
        "sentiment_distribution": {
            "Negative": {"count": neg_count, "pct": round(neg_count / total * 100, 2)},
            "Neutral": {"count": neu_count, "pct": round(neu_count / total * 100, 2)},
            "Positive": {"count": pos_count, "pct": round(pos_count / total * 100, 2)},
        },
        "unresolved_backlog": {
            "count": int(unresolved_mask.sum()),
            "pct": round(float(unresolved_mask.mean() * 100), 2),
        },
        "rating_sentiment_mismatches": (
            int(working["rating_sentiment_mismatch"].sum())
            if "rating_sentiment_mismatch" in working.columns
            else 0
        ),
        "is_synthetic_dataset": is_synthetic,
    }


def get_top_complaints(
    df: pd.DataFrame,
    top_n: int = 8,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    source: Optional[str] = None,
) -> Dict[str, Any]:
    """Rank issue categories and specific recurring complaint phrases by negative volume."""
    working = filter_feedback(df, start_date=start_date, end_date=end_date, source=source)
    total_rows = int(len(working))
    if total_rows == 0:
        return {"total_feedback": 0, "total_negative": 0, "categories": [], "top_phrases": []}

    neg_df = working[working["sentiment_label"] == "Negative"]
    total_neg = int(len(neg_df))

    category_rows: List[Dict[str, Any]] = []
    for cat, group in working.groupby("issue_category"):
        cat_total = int(len(group))
        cat_neg = int((group["sentiment_label"] == "Negative").sum())
        cat_unresolved_neg = int(
            (
                (group["sentiment_label"] == "Negative")
                & group["resolution_status"].isin(["Open", "In Progress"])
            ).sum()
        )
        avg_rating = (
            round(float(group["rating"].dropna().mean()), 2)
            if group["rating"].notna().any()
            else None
        )
        neg_phrases = (
            group.loc[group["sentiment_label"] == "Negative", "feedback_text"]
            .value_counts()
            .head(2)
            .to_dict()
        )
        category_rows.append({
            "issue_category": str(cat),
            "total_mentions": cat_total,
            "negative_count": cat_neg,
            "share_of_all_negative_pct": round(
                (cat_neg / total_neg * 100) if total_neg else 0.0, 2
            ),
            "negative_rate_within_category_pct": round(cat_neg / cat_total * 100, 2),
            "avg_rating": avg_rating,
            "unresolved_negative_count": cat_unresolved_neg,
            "unresolved_negative_pct": round(
                (cat_unresolved_neg / cat_neg * 100) if cat_neg else 0.0, 2
            ),
            "top_complaint_phrases": [
                {"text": k, "count": int(v)} for k, v in neg_phrases.items()
            ],
        })

    category_rows.sort(
        key=lambda r: (r["negative_count"], r["total_mentions"]), reverse=True
    )

    phrase_counts = (
        neg_df.groupby(["feedback_text", "issue_category"])
        .agg(
            count=("feedback_id", "count"),
            avg_rating=("rating", "mean"),
        )
        .reset_index()
        .sort_values("count", ascending=False)
        .head(top_n)
    )
    top_phrases = [
        {
            "feedback_text": str(row["feedback_text"]),
            "issue_category": str(row["issue_category"]),
            "negative_count": int(row["count"]),
            "avg_rating": round(float(row["avg_rating"]), 2) if pd.notna(row["avg_rating"]) else None,
        }
        for _, row in phrase_counts.iterrows()
    ]

    return {
        "total_feedback": total_rows,
        "total_negative": total_neg,
        "categories": category_rows[:top_n],
        "top_phrases": top_phrases,
    }


def get_source_analysis(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute volume, rating, sentiment mix, and top issue per feedback channel."""
    working = filter_feedback(df, start_date=start_date, end_date=end_date)
    total = int(len(working))
    if total == 0:
        return {"total_feedback": 0, "sources": []}

    rows: List[Dict[str, Any]] = []
    for src, group in working.groupby("source"):
        n = int(len(group))
        neg_n = int((group["sentiment_label"] == "Negative").sum())
        neu_n = int((group["sentiment_label"] == "Neutral").sum())
        pos_n = int((group["sentiment_label"] == "Positive").sum())
        unresolved_n = int(group["resolution_status"].isin(["Open", "In Progress"]).sum())

        neg_sub = group[group["sentiment_label"] == "Negative"]
        top_cat = (
            str(neg_sub["issue_category"].value_counts().index[0])
            if not neg_sub.empty
            else "None"
        )
        rows.append({
            "source": str(src),
            "feedback_count": n,
            "volume_share_pct": round(n / total * 100, 2),
            "avg_rating": round(float(group["rating"].dropna().mean()), 2)
            if group["rating"].notna().any()
            else None,
            "negative_count": neg_n,
            "negative_pct": round(neg_n / n * 100, 2),
            "neutral_pct": round(neu_n / n * 100, 2),
            "positive_pct": round(pos_n / n * 100, 2),
            "unresolved_pct": round(unresolved_n / n * 100, 2),
            "top_negative_category": top_cat,
        })

    rows.sort(key=lambda r: r["feedback_count"], reverse=True)
    return {"total_feedback": total, "sources": rows}
