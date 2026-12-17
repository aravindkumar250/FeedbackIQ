"""Temporal analytics: sentiment trends, period comparisons, emerging issues, and release analysis.

Important methodological rules enforced here:
1. Partial-period awareness: normalize counts by calendar days / active days so
   partial months (e.g., Nov 2026 ending Nov 26) do not create false drop signals.
2. Correlation vs. Causation: before/after product update comparisons always emit
   explicit `analytical_limitations` explaining why observational pre/post shifts
   cannot prove that a release caused an improvement or regression.
"""

from __future__ import annotations

import calendar
from typing import Any, Dict, List, Optional

import pandas as pd

from src.analysis.metrics import _prepare_dates, filter_feedback


CAUSAL_LIMITATIONS_NOTE = [
    "Observational before-and-after comparisons show temporal correlation only, not causation.",
    "Confounders such as seasonality, order-volume spikes, channel mix changes, or concurrent operational fixes are not controlled.",
    "Release windows near the end of the dataset may be shorter than the nominal window_days.",
    "The supplied dataset is synthetic; treat metrics as a demonstration of analytical methodology, not real-world evidence.",
]


def get_sentiment_trends(
    df: pd.DataFrame,
    freq: str = "M",
    issue_category: Optional[str] = None,
    source: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute time-series sentiment, rating, and daily-rate trends (monthly 'M' or weekly 'W')."""
    working = filter_feedback(df, source=source, issue_category=issue_category)
    if working.empty:
        return {"freq": freq, "periods": [], "partial_periods": []}

    period_code = "M" if freq.upper().startswith("M") else "W"
    working["period"] = working["_date_dt"].dt.to_period(period_code).astype(str)

    global_min = working["_date_dt"].min()
    global_max = working["_date_dt"].max()

    periods: List[Dict[str, Any]] = []
    partial_periods: List[str] = []

    for period_label, group in working.groupby("period", sort=True):
        n = int(len(group))
        neg_n = int((group["sentiment_label"] == "Negative").sum())
        neu_n = int((group["sentiment_label"] == "Neutral").sum())
        pos_n = int((group["sentiment_label"] == "Positive").sum())
        active_days = int(group["_date_dt"].dt.date.nunique())
        min_d = group["_date_dt"].min()
        max_d = group["_date_dt"].max()

        if period_code == "M":
            year, month = int(min_d.year), int(min_d.month)
            days_in_calendar_period = calendar.monthrange(year, month)[1]
            observed_span_days = int((min(global_max, pd.Timestamp(year, month, days_in_calendar_period)) - max(global_min, pd.Timestamp(year, month, 1))).days) + 1
            is_partial = observed_span_days < days_in_calendar_period
        else:
            observed_span_days = 7
            is_partial = (max_d - min_d).days < 6 and (max_d == global_max or min_d == global_min)

        if is_partial:
            partial_periods.append(str(period_label))

        avg_rating = (
            round(float(group["rating"].dropna().mean()), 3)
            if group["rating"].notna().any()
            else None
        )
        avg_polarity = (
            round(float(group["sentiment_polarity_score"].dropna().mean()), 4)
            if "sentiment_polarity_score" in group.columns
            and group["sentiment_polarity_score"].notna().any()
            else None
        )

        periods.append({
            "period": str(period_label),
            "feedback_count": n,
            "observed_calendar_days": observed_span_days,
            "active_days": active_days,
            "daily_feedback_rate": round(n / max(observed_span_days, 1), 3),
            "negative_count": neg_n,
            "negative_daily_rate": round(neg_n / max(observed_span_days, 1), 3),
            "negative_pct": round(neg_n / n * 100, 2),
            "neutral_pct": round(neu_n / n * 100, 2),
            "positive_pct": round(pos_n / n * 100, 2),
            "avg_rating": avg_rating,
            "avg_ml_polarity": avg_polarity,
            "is_partial_period": is_partial,
        })

    return {
        "freq": period_code,
        "filters": {"issue_category": issue_category, "source": source},
        "periods": periods,
        "partial_periods": partial_periods,
        "caveat": (
            f"Partial period(s) detected: {partial_periods}. Use daily_feedback_rate "
            "or percentage metrics rather than raw counts when comparing partial periods."
            if partial_periods
            else "All observed periods span full calendar windows."
        ),
    }


def compare_periods(
    df: pd.DataFrame,
    period_a_start: str,
    period_a_end: str,
    period_b_start: str,
    period_b_end: str,
) -> Dict[str, Any]:
    """Compare two date windows (Period A vs. Period B) using normalized daily rates."""
    a_start_dt = pd.to_datetime(period_a_start)
    a_end_dt = pd.to_datetime(period_a_end)
    b_start_dt = pd.to_datetime(period_b_start)
    b_end_dt = pd.to_datetime(period_b_end)

    days_a = max(int((a_end_dt - a_start_dt).days) + 1, 1)
    days_b = max(int((b_end_dt - b_start_dt).days) + 1, 1)

    df_a = filter_feedback(df, start_date=period_a_start, end_date=period_a_end)
    df_b = filter_feedback(df, start_date=period_b_start, end_date=period_b_end)

    def _summarize(sub: pd.DataFrame, cal_days: int) -> Dict[str, Any]:
        n = int(len(sub))
        neg = int((sub["sentiment_label"] == "Negative").sum()) if n else 0
        pos = int((sub["sentiment_label"] == "Positive").sum()) if n else 0
        avg_r = (
            round(float(sub["rating"].dropna().mean()), 3)
            if n and sub["rating"].notna().any()
            else None
        )
        return {
            "feedback_count": n,
            "calendar_days": cal_days,
            "daily_feedback_rate": round(n / cal_days, 3),
            "negative_count": neg,
            "negative_daily_rate": round(neg / cal_days, 3),
            "negative_pct": round(neg / n * 100, 2) if n else 0.0,
            "positive_pct": round(pos / n * 100, 2) if n else 0.0,
            "avg_rating": avg_r,
        }

    sum_a = _summarize(df_a, days_a)
    sum_b = _summarize(df_b, days_b)

    rate_a = sum_a["daily_feedback_rate"]
    rate_b = sum_b["daily_feedback_rate"]
    rate_pct_change = (
        round((rate_b - rate_a) / rate_a * 100, 2) if rate_a > 0 else None
    )

    neg_rate_a = sum_a["negative_daily_rate"]
    neg_rate_b = sum_b["negative_daily_rate"]
    neg_rate_pct_change = (
        round((neg_rate_b - neg_rate_a) / neg_rate_a * 100, 2) if neg_rate_a > 0 else None
    )

    rating_delta = (
        round(sum_b["avg_rating"] - sum_a["avg_rating"], 3)
        if sum_a["avg_rating"] is not None and sum_b["avg_rating"] is not None
        else None
    )

    # Category-level shifts (negative daily rate)
    all_cats = sorted(
        set(df_a["issue_category"].dropna().unique())
        | set(df_b["issue_category"].dropna().unique())
    )
    category_shifts: List[Dict[str, Any]] = []
    for cat in all_cats:
        ca = int(((df_a["issue_category"] == cat) & (df_a["sentiment_label"] == "Negative")).sum())
        cb = int(((df_b["issue_category"] == cat) & (df_b["sentiment_label"] == "Negative")).sum())
        ra = ca / days_a
        rb = cb / days_b
        pct_chg = round((rb - ra) / ra * 100, 2) if ra > 0 else (100.0 if rb > 0 else 0.0)
        category_shifts.append({
            "issue_category": str(cat),
            "period_a_negative_count": ca,
            "period_b_negative_count": cb,
            "period_a_neg_daily_rate": round(ra, 4),
            "period_b_neg_daily_rate": round(rb, 4),
            "neg_daily_rate_pct_change": pct_chg,
        })
    category_shifts.sort(key=lambda r: r["neg_daily_rate_pct_change"], reverse=True)

    return {
        "period_a": {"start": period_a_start, "end": period_a_end, **sum_a},
        "period_b": {"start": period_b_start, "end": period_b_end, **sum_b},
        "deltas": {
            "daily_feedback_rate_pct_change": rate_pct_change,
            "negative_daily_rate_pct_change": neg_rate_pct_change,
            "negative_pct_point_change": round(
                sum_b["negative_pct"] - sum_a["negative_pct"], 2
            ),
            "avg_rating_delta": rating_delta,
        },
        "category_shifts": category_shifts,
    }


def detect_emerging_issues(
    df: pd.DataFrame,
    recent_days: int = 60,
    baseline_days: int = 120,
    min_recent_negative: int = 5,
) -> Dict[str, Any]:
    """Identify accelerating complaint categories by comparing recent vs. baseline daily rates.

    Anchored dynamically to the dataset's actual latest timestamp (`max(feedback_date)`).
    """
    working = _prepare_dates(df)
    if working.empty:
        return {"emerging_issues": [], "all_categories": []}

    anchor_end = working["_date_dt"].max()
    recent_start = anchor_end - pd.Timedelta(days=recent_days - 1)
    baseline_end = recent_start - pd.Timedelta(days=1)
    baseline_start = max(
        working["_date_dt"].min(),
        baseline_end - pd.Timedelta(days=baseline_days - 1),
    )

    actual_recent_days = max(int((anchor_end - recent_start).days) + 1, 1)
    actual_baseline_days = max(int((baseline_end - baseline_start).days) + 1, 1)

    recent_df = working[
        (working["_date_dt"] >= recent_start) & (working["_date_dt"] <= anchor_end)
    ]
    baseline_df = working[
        (working["_date_dt"] >= baseline_start) & (working["_date_dt"] <= baseline_end)
    ]

    recent_neg_total = max(int((recent_df["sentiment_label"] == "Negative").sum()), 1)
    base_neg_total = max(int((baseline_df["sentiment_label"] == "Negative").sum()), 1)

    rows: List[Dict[str, Any]] = []
    for cat in sorted(working["issue_category"].dropna().unique()):
        r_neg = int(
            ((recent_df["issue_category"] == cat) & (recent_df["sentiment_label"] == "Negative")).sum()
        )
        b_neg = int(
            ((baseline_df["issue_category"] == cat) & (baseline_df["sentiment_label"] == "Negative")).sum()
        )
        r_rate = r_neg / actual_recent_days
        b_rate = b_neg / actual_baseline_days
        pct_change = round((r_rate - b_rate) / b_rate * 100, 2) if b_rate > 0 else (100.0 if r_rate > 0 else 0.0)

        r_share = r_neg / recent_neg_total * 100
        b_share = b_neg / base_neg_total * 100
        share_delta_pp = round(r_share - b_share, 2)

        if r_neg >= min_recent_negative and pct_change >= 10.0:
            trend_status = "Emerging / Increasing"
        elif pct_change <= -10.0:
            trend_status = "Declining"
        else:
            trend_status = "Stable"

        rows.append({
            "issue_category": str(cat),
            "baseline_negative_count": b_neg,
            "recent_negative_count": r_neg,
            "baseline_neg_daily_rate": round(b_rate, 4),
            "recent_neg_daily_rate": round(r_rate, 4),
            "daily_rate_pct_change": pct_change,
            "baseline_negative_share_pct": round(b_share, 2),
            "recent_negative_share_pct": round(r_share, 2),
            "share_delta_pp": share_delta_pp,
            "trend_status": trend_status,
        })

    rows.sort(key=lambda r: (r["daily_rate_pct_change"], r["recent_negative_count"]), reverse=True)
    emerging_only = [r for r in rows if r["trend_status"] == "Emerging / Increasing"]

    return {
        "windows": {
            "baseline_start": str(baseline_start.date()),
            "baseline_end": str(baseline_end.date()),
            "baseline_days": actual_baseline_days,
            "recent_start": str(recent_start.date()),
            "recent_end": str(anchor_end.date()),
            "recent_days": actual_recent_days,
        },
        "emerging_issues": emerging_only,
        "all_categories": rows,
    }


def compare_before_after_update(
    feedback_df: pd.DataFrame,
    updates_df: pd.DataFrame,
    actions_df: Optional[pd.DataFrame] = None,
    release_id: Optional[str] = None,
    window_days: int = 60,
) -> Dict[str, Any]:
    """Compare target-category and overall feedback before vs. after each product update.

    Uses both fixed calendar windows around `release_date` and explicit limitation
    metadata so callers never overstate correlation as causation.
    """
    fb = _prepare_dates(feedback_df)
    upd = updates_df.copy()
    upd["_release_dt"] = pd.to_datetime(upd["release_date"], errors="coerce")

    if release_id:
        upd = upd[upd["release_id"].str.upper() == release_id.strip().upper()]
        if upd.empty:
            return {
                "error": f"Release ID '{release_id}' not found.",
                "comparisons": [],
                "analytical_limitations": CAUSAL_LIMITATIONS_NOTE,
            }

    global_min = fb["_date_dt"].min()
    global_max = fb["_date_dt"].max()

    comparisons: List[Dict[str, Any]] = []
    for _, rel in upd.sort_values("_release_dt").iterrows():
        rel_dt = rel["_release_dt"]
        target_cat = str(rel["target_issue_category"])
        version = str(rel["product_version"])

        # Before window: [release_date - window_days + 1, release_date]
        pre_start = max(global_min, rel_dt - pd.Timedelta(days=window_days - 1))
        pre_end = rel_dt
        # After window: [release_date + 1 day, release_date + window_days]
        post_start = rel_dt + pd.Timedelta(days=1)
        post_end = min(global_max, rel_dt + pd.Timedelta(days=window_days))

        pre_days = max(int((pre_end - pre_start).days) + 1, 1)
        post_days = max(int((post_end - post_start).days) + 1, 1)

        pre_all = fb[(fb["_date_dt"] >= pre_start) & (fb["_date_dt"] <= pre_end)]
        post_all = fb[(fb["_date_dt"] >= post_start) & (fb["_date_dt"] <= post_end)]

        pre_target = pre_all[pre_all["issue_category"] == target_cat]
        post_target = post_all[post_all["issue_category"] == target_cat]

        def _slice_stats(sub: pd.DataFrame, cal_days: int) -> Dict[str, Any]:
            n = int(len(sub))
            neg = int((sub["sentiment_label"] == "Negative").sum()) if n else 0
            avg_r = (
                round(float(sub["rating"].dropna().mean()), 3)
                if n and sub["rating"].notna().any()
                else None
            )
            return {
                "count": n,
                "calendar_days": cal_days,
                "daily_rate": round(n / cal_days, 4),
                "negative_count": neg,
                "negative_daily_rate": round(neg / cal_days, 4),
                "negative_pct": round(neg / n * 100, 2) if n else 0.0,
                "avg_rating": avg_r,
            }

        pre_t_stats = _slice_stats(pre_target, pre_days)
        post_t_stats = _slice_stats(post_target, post_days)

        pre_rate = pre_t_stats["negative_daily_rate"]
        post_rate = post_t_stats["negative_daily_rate"]
        neg_rate_change_pct = (
            round((post_rate - pre_rate) / pre_rate * 100, 2) if pre_rate > 0 else None
        )

        if neg_rate_change_pct is not None and neg_rate_change_pct <= -10.0:
            observed_direction = "Negative complaint rate decreased post-release (correlational)"
        elif neg_rate_change_pct is not None and neg_rate_change_pct >= 10.0:
            observed_direction = "Negative complaint rate increased post-release (correlational)"
        else:
            observed_direction = "Minimal change in negative complaint rate post-release"

        # Match related product action if supplied
        related_action = None
        if actions_df is not None and not actions_df.empty:
            act_matches = actions_df[actions_df["issue_category"] == target_cat]
            if not act_matches.empty:
                act_row = act_matches.iloc[0]
                related_action = {
                    "action_id": str(act_row["action_id"]),
                    "action_date": str(act_row["action_date"]),
                    "action_description": str(act_row["action_description"]),
                    "status": str(act_row["status"]),
                }

        comparisons.append({
            "release_id": str(rel["release_id"]),
            "product_version": version,
            "release_date": str(rel_dt.date()),
            "target_issue_category": target_cat,
            "change_description": str(rel["change_description"]),
            "related_action": related_action,
            "window_days_requested": window_days,
            "before_window": {"start": str(pre_start.date()), "end": str(pre_end.date())},
            "after_window": {"start": str(post_start.date()), "end": str(post_end.date())},
            "target_category_before": pre_t_stats,
            "target_category_after": post_t_stats,
            "target_deltas": {
                "negative_daily_rate_pct_change": neg_rate_change_pct,
                "avg_rating_delta": (
                    round(post_t_stats["avg_rating"] - pre_t_stats["avg_rating"], 3)
                    if pre_t_stats["avg_rating"] is not None
                    and post_t_stats["avg_rating"] is not None
                    else None
                ),
            },
            "overall_before": _slice_stats(pre_all, pre_days),
            "overall_after": _slice_stats(post_all, post_days),
            "observed_direction": observed_direction,
        })

    return {
        "comparisons": comparisons,
        "analytical_limitations": CAUSAL_LIMITATIONS_NOTE,
    }
