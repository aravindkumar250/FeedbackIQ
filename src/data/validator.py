"""Schema, data-quality, and cross-table integrity validation for FeedbackIQ."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd

from config.settings import (
    RATING_MAX,
    RATING_MIN,
    REQUIRED_ACTIONS_COLUMNS,
    REQUIRED_FEEDBACK_COLUMNS,
    REQUIRED_UPDATES_COLUMNS,
    VALID_SENTIMENTS,
)


@dataclass
class ValidationReport:
    """Structured outcome of a dataset validation check."""

    dataset_name: str
    row_count: int
    is_valid: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        self.is_valid = False
        self.errors.append(message)

    def add_warning(self, message: str) -> None:
        self.warnings.append(message)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "row_count": self.row_count,
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "metrics": self.metrics,
        }


def _check_required_columns(
    df: pd.DataFrame, required: List[str], report: ValidationReport
) -> bool:
    missing = [col for col in required if col not in df.columns]
    if missing:
        report.add_error(f"Missing required columns: {missing}")
        return False
    return True


def validate_feedback_df(df: pd.DataFrame) -> ValidationReport:
    """Validate customer feedback DataFrame schema, values, dates, and anomalies."""
    report = ValidationReport(dataset_name="customer_feedback", row_count=len(df))
    if df.empty:
        report.add_error("Feedback DataFrame is empty.")
        return report

    if not _check_required_columns(df, REQUIRED_FEEDBACK_COLUMNS, report):
        return report

    # Null audit
    null_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    report.metrics["null_counts"] = null_counts
    for critical_col in ("feedback_text", "feedback_date"):
        if null_counts.get(critical_col, 0) > 0:
            report.add_warning(
                f"{null_counts[critical_col]} rows have missing '{critical_col}' "
                "and will be quarantined during cleaning."
            )

    # Blank text audit
    non_null_text = df["feedback_text"].dropna().astype(str)
    blank_text_count = int((non_null_text.str.strip() == "").sum())
    report.metrics["blank_text_rows"] = blank_text_count
    if blank_text_count > 0:
        report.add_warning(f"{blank_text_count} rows contain blank/whitespace-only feedback_text.")

    # Duplicate audit
    exact_dups = int(df.duplicated().sum())
    id_dups = int(df["feedback_id"].dropna().duplicated().sum())
    report.metrics["exact_duplicate_rows"] = exact_dups
    report.metrics["duplicate_feedback_ids"] = id_dups
    if exact_dups > 0:
        report.add_warning(f"{exact_dups} exact duplicate rows detected.")
    if id_dups > 0:
        report.add_warning(f"{id_dups} duplicate feedback_id values detected.")

    # Date parseability audit
    parsed_dates = pd.to_datetime(df["feedback_date"], errors="coerce")
    bad_dates = int((parsed_dates.isna() & df["feedback_date"].notna()).sum())
    report.metrics["invalid_feedback_dates"] = bad_dates
    if bad_dates > 0:
        report.add_warning(f"{bad_dates} rows have unparseable feedback_date values.")

    if "feedback_timestamp" in df.columns:
        parsed_ts = pd.to_datetime(df["feedback_timestamp"], errors="coerce")
        bad_ts = int((parsed_ts.isna() & df["feedback_timestamp"].notna()).sum())
        report.metrics["invalid_feedback_timestamps"] = bad_ts
        if bad_ts > 0:
            report.add_warning(f"{bad_ts} rows have unparseable feedback_timestamp values.")

        both_valid = parsed_dates.notna() & parsed_ts.notna()
        date_ts_mismatch = int(
            (parsed_dates[both_valid].dt.date != parsed_ts[both_valid].dt.date).sum()
        )
        report.metrics["date_timestamp_mismatches"] = date_ts_mismatch
        if date_ts_mismatch > 0:
            report.add_warning(
                f"{date_ts_mismatch} rows have feedback_date != date(feedback_timestamp)."
            )

    # Rating range audit
    if "rating" in df.columns:
        numeric_ratings = pd.to_numeric(df["rating"], errors="coerce")
        out_of_range = int(
            numeric_ratings.dropna()
            .apply(lambda r: r < RATING_MIN or r > RATING_MAX)
            .sum()
        )
        report.metrics["out_of_range_ratings"] = out_of_range
        if out_of_range > 0:
            report.add_warning(
                f"{out_of_range} rows have ratings outside [{RATING_MIN}, {RATING_MAX}]."
            )

        # Stage 1 catch: 4-5 star rating paired with Negative sentiment_label
        if "sentiment_label" in df.columns:
            mismatch_mask = (numeric_ratings >= 4) & (
                df["sentiment_label"].astype(str).str.strip().str.lower() == "negative"
            )
            mismatch_count = int(mismatch_mask.sum())
            report.metrics["rating_sentiment_mismatches"] = mismatch_count
            if mismatch_count > 0:
                report.add_warning(
                    f"{mismatch_count} rows have rating >= 4 paired with Negative sentiment_label "
                    "(flagged via 'rating_sentiment_mismatch', not dropped)."
                )

    # Sentiment enum check
    if "sentiment_label" in df.columns:
        observed = set(df["sentiment_label"].dropna().astype(str).str.strip().unique())
        unexpected = sorted(observed - VALID_SENTIMENTS)
        if unexpected:
            report.add_warning(f"Unexpected sentiment_label values: {unexpected}")

    # Synthetic provenance check
    if "is_synthetic" in df.columns:
        synth_pct = float((df["is_synthetic"] == True).mean() * 100)  # noqa: E712
        report.metrics["synthetic_pct"] = round(synth_pct, 2)

    return report


def validate_product_updates_df(df: pd.DataFrame) -> ValidationReport:
    """Validate product updates/releases DataFrame."""
    report = ValidationReport(dataset_name="product_updates", row_count=len(df))
    if df.empty:
        report.add_warning("Product updates DataFrame is empty.")
        return report

    if not _check_required_columns(df, REQUIRED_UPDATES_COLUMNS, report):
        return report

    dup_ids = int(df["release_id"].duplicated().sum())
    report.metrics["duplicate_release_ids"] = dup_ids
    if dup_ids > 0:
        report.add_error(f"{dup_ids} duplicate release_id values detected.")

    parsed_dates = pd.to_datetime(df["release_date"], errors="coerce")
    bad_dates = int(parsed_dates.isna().sum())
    report.metrics["invalid_release_dates"] = bad_dates
    if bad_dates > 0:
        report.add_error(f"{bad_dates} rows have invalid release_date values.")

    return report


def validate_product_actions_df(df: pd.DataFrame) -> ValidationReport:
    """Validate product actions DataFrame."""
    report = ValidationReport(dataset_name="product_actions", row_count=len(df))
    if df.empty:
        report.add_warning("Product actions DataFrame is empty.")
        return report

    if not _check_required_columns(df, REQUIRED_ACTIONS_COLUMNS, report):
        return report

    dup_ids = int(df["action_id"].duplicated().sum())
    report.metrics["duplicate_action_ids"] = dup_ids
    if dup_ids > 0:
        report.add_error(f"{dup_ids} duplicate action_id values detected.")

    parsed_dates = pd.to_datetime(df["action_date"], errors="coerce")
    bad_dates = int(parsed_dates.isna().sum())
    report.metrics["invalid_action_dates"] = bad_dates
    if bad_dates > 0:
        report.add_error(f"{bad_dates} rows have invalid action_date values.")

    return report


def validate_cross_table_integrity(
    feedback_df: pd.DataFrame,
    updates_df: pd.DataFrame,
    actions_df: pd.DataFrame,
) -> ValidationReport:
    """Verify foreign-key and category alignment across all three FeedbackIQ tables."""
    report = ValidationReport(
        dataset_name="cross_table_integrity",
        row_count=len(feedback_df) + len(updates_df) + len(actions_df),
    )

    if "issue_category" in feedback_df.columns:
        fb_cats = set(feedback_df["issue_category"].dropna().astype(str).str.strip().unique())
        if "target_issue_category" in updates_df.columns:
            upd_cats = set(updates_df["target_issue_category"].dropna().astype(str).str.strip().unique())
            orphan_upd_cats = sorted(upd_cats - fb_cats)
            report.metrics["orphan_update_categories"] = orphan_upd_cats
            if orphan_upd_cats:
                report.add_warning(
                    f"product_updates target categories not found in feedback: {orphan_upd_cats}"
                )

        if "issue_category" in actions_df.columns:
            act_cats = set(actions_df["issue_category"].dropna().astype(str).str.strip().unique())
            orphan_act_cats = sorted(act_cats - fb_cats)
            report.metrics["orphan_action_categories"] = orphan_act_cats
            if orphan_act_cats:
                report.add_warning(
                    f"product_actions categories not found in feedback: {orphan_act_cats}"
                )

    if "product_version" in feedback_df.columns and "product_version" in updates_df.columns:
        fb_versions = set(feedback_df["product_version"].dropna().astype(str).str.strip().unique())
        upd_versions = set(updates_df["product_version"].dropna().astype(str).str.strip().unique())
        baseline_versions = sorted(fb_versions - upd_versions)
        report.metrics["feedback_versions_without_release_entry"] = baseline_versions
        if baseline_versions:
            report.add_warning(
                f"Feedback versions without a product_updates row (expected for baseline): {baseline_versions}"
            )

    return report
