"""Reusable data cleaning and preprocessing pipeline for FeedbackIQ.

Design principles:
1. Preserve raw `feedback_text` untouched for display and auditability; write
   normalized NLP-ready text to `clean_text`.
2. Quarantine (do not silently discard) rows missing critical fields
   (`feedback_text` or valid `feedback_date`).
3. Enforce string typing for semantic versions (`product_version`).
4. Flag cross-field anomalies (`rating_sentiment_mismatch`) non-destructively.
5. Emit a structured JSON preprocessing report alongside cleaned CSVs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from config.settings import (
    CHANNEL_ALIASES,
    OPTIONAL_FEEDBACK_DEFAULTS,
    PROCESSED_DATA_DIR,
    RATING_MAX,
    RATING_MIN,
    RAW_DATA_DIR,
)
from src.data.loader import load_all_raw_datasets
from src.data.validator import (
    validate_cross_table_integrity,
    validate_feedback_df,
    validate_product_actions_df,
    validate_product_updates_df,
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_PRINTABLE_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_PUNCT_EDGE_RE = re.compile(r"[^\w\s'!?.,-]")


def normalize_text(text: Any) -> str:
    """Normalize feedback text for NLP while preserving basic punctuation cues.

    Removes HTML tags, URLs, control characters, and repeated whitespace, and
    lowercases the string. Raw text remains preserved in `feedback_text`.
    """
    if pd.isna(text):
        return ""
    cleaned = str(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _NON_PRINTABLE_RE.sub(" ", cleaned)
    cleaned = cleaned.lower().strip()
    cleaned = _PUNCT_EDGE_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _standardize_channel(value: Any) -> str:
    if pd.isna(value) or str(value).strip() == "":
        return "Unknown"
    raw = str(value).strip()
    return CHANNEL_ALIASES.get(raw.lower(), raw)


def _strip_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
    return df


def clean_feedback_df(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean and normalize the customer feedback DataFrame.

    Returns:
        cleaned_df: Ready for ML, analytics, and SQLite ingestion.
        quarantined_df: Rows dropped due to missing critical fields or invalid dates,
            with a `quarantine_reason` column explaining why each row was removed.
        summary: Audit dictionary of row counts and transformations applied.
    """
    working = _strip_string_columns(df)
    initial_rows = len(working)
    quarantine_frames = []

    # 1. Drop exact full-row duplicates
    exact_dups = int(working.duplicated().sum())
    if exact_dups > 0:
        working = working.drop_duplicates(keep="first").reset_index(drop=True)

    # 2. Ensure optional columns exist with safe defaults
    for col, default_val in OPTIONAL_FEEDBACK_DEFAULTS.items():
        if col not in working.columns:
            working[col] = default_val
        elif isinstance(default_val, str):
            working[col] = working[col].fillna(default_val)
            working.loc[working[col].astype(str).str.strip() == "", col] = default_val
        elif isinstance(default_val, bool):
            working[col] = working[col].fillna(default_val).astype(bool)

    # 3. Guarantee string typing for product_version & IDs
    working["product_version"] = working["product_version"].astype(str).str.strip()
    working.loc[working["product_version"].isin(["", "nan", "None"]), "product_version"] = "Unknown"

    if "feedback_id" in working.columns:
        missing_id_mask = working["feedback_id"].isna() | (
            working["feedback_id"].astype(str).str.strip() == ""
        )
        if missing_id_mask.any():
            generated_ids = [f"GEN{idx:05d}" for idx in range(1, int(missing_id_mask.sum()) + 1)]
            working.loc[missing_id_mask, "feedback_id"] = generated_ids
        working["feedback_id"] = working["feedback_id"].astype(str).str.strip()

    # 4. Quarantine rows with missing/blank feedback_text
    blank_text_mask = working["feedback_text"].isna() | (
        working["feedback_text"].astype(str).str.strip() == ""
    )
    if blank_text_mask.any():
        q_text = working.loc[blank_text_mask].copy()
        q_text["quarantine_reason"] = "missing_or_blank_feedback_text"
        quarantine_frames.append(q_text)
        working = working.loc[~blank_text_mask].reset_index(drop=True)

    # 5. Parse and standardize dates & timestamps; quarantine unparseable feedback_date
    parsed_date = pd.to_datetime(working["feedback_date"], errors="coerce")
    bad_date_mask = parsed_date.isna()
    if bad_date_mask.any():
        q_date = working.loc[bad_date_mask].copy()
        q_date["quarantine_reason"] = "invalid_or_missing_feedback_date"
        quarantine_frames.append(q_date)
        working = working.loc[~bad_date_mask].reset_index(drop=True)
        parsed_date = parsed_date.loc[~bad_date_mask].reset_index(drop=True)

    working["feedback_date"] = parsed_date.dt.strftime("%Y-%m-%d")

    if "feedback_timestamp" in working.columns:
        parsed_ts = pd.to_datetime(working["feedback_timestamp"], errors="coerce")
        parsed_ts = parsed_ts.fillna(parsed_date)
    else:
        parsed_ts = parsed_date
    working["feedback_timestamp"] = parsed_ts.dt.strftime("%Y-%m-%dT%H:%M:%S")

    # Derived temporal columns for Stage 4 trend & partial-month analysis
    working["year_month"] = parsed_date.dt.to_period("M").astype(str)
    working["day_of_week"] = parsed_date.dt.day_name()

    # 6. Deduplicate on feedback_id (keep latest timestamp if duplicates exist)
    id_dups = int(working["feedback_id"].duplicated().sum())
    if id_dups > 0:
        working = (
            working.sort_values("feedback_timestamp")
            .drop_duplicates(subset=["feedback_id"], keep="last")
            .reset_index(drop=True)
        )

    # 7. Standardize channel names and categorical labels
    working["source"] = working["source"].apply(_standardize_channel)
    working["sentiment_label"] = (
        working["sentiment_label"].astype(str).str.strip().str.title()
    )
    working["priority_label"] = (
        working["priority_label"].astype(str).str.strip().str.title()
    )

    # 8. Validate/clean numeric rating (coerce out-of-range to NA rather than corrupting averages)
    out_of_range_ratings = 0
    if "rating" in working.columns:
        ratings = pd.to_numeric(working["rating"], errors="coerce")
        invalid_rating_mask = ratings.notna() & ((ratings < RATING_MIN) | (ratings > RATING_MAX))
        out_of_range_ratings = int(invalid_rating_mask.sum())
        ratings.loc[invalid_rating_mask] = pd.NA
        working["rating"] = ratings.astype("Int64")
    else:
        working["rating"] = pd.Series([pd.NA] * len(working), dtype="Int64")

    # 9. Normalize text into `clean_text` and compute text length features
    working["clean_text"] = working["feedback_text"].apply(normalize_text)
    working["word_count"] = working["clean_text"].apply(lambda s: len(s.split()) if s else 0)
    working["char_count"] = working["feedback_text"].astype(str).str.len()

    # 10. Non-destructive data-quality flag: 4-5 star rating paired with Negative label
    working["rating_sentiment_mismatch"] = (
        working["rating"].notna()
        & (working["rating"] >= 4)
        & (working["sentiment_label"] == "Negative")
    )

    # Sort chronologically for reproducible downstream splits & SQLite insertion
    working = working.sort_values(["feedback_timestamp", "feedback_id"]).reset_index(drop=True)

    quarantined_df = (
        pd.concat(quarantine_frames, ignore_index=True)
        if quarantine_frames
        else pd.DataFrame(columns=list(df.columns) + ["quarantine_reason"])
    )

    summary = {
        "initial_rows": initial_rows,
        "cleaned_rows": len(working),
        "quarantined_rows": len(quarantined_df),
        "exact_duplicates_removed": exact_dups,
        "duplicate_ids_removed": id_dups,
        "out_of_range_ratings_nullified": out_of_range_ratings,
        "rating_sentiment_mismatches_flagged": int(working["rating_sentiment_mismatch"].sum()),
        "date_min": working["feedback_date"].min() if not working.empty else None,
        "date_max": working["feedback_date"].max() if not working.empty else None,
        "unique_clean_texts": int(working["clean_text"].nunique()) if not working.empty else 0,
    }
    return working, quarantined_df, summary


def clean_product_updates_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize product updates table."""
    cleaned = _strip_string_columns(df).drop_duplicates(subset=["release_id"], keep="last")
    cleaned["product_version"] = cleaned["product_version"].astype(str).str.strip()
    parsed = pd.to_datetime(cleaned["release_date"], errors="coerce")
    cleaned = cleaned.loc[parsed.notna()].copy()
    cleaned["release_date"] = parsed.loc[parsed.notna()].dt.strftime("%Y-%m-%d")
    return cleaned.sort_values("release_date").reset_index(drop=True)


def clean_product_actions_df(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize product actions table."""
    cleaned = _strip_string_columns(df).drop_duplicates(subset=["action_id"], keep="last")
    parsed = pd.to_datetime(cleaned["action_date"], errors="coerce")
    cleaned = cleaned.loc[parsed.notna()].copy()
    cleaned["action_date"] = parsed.loc[parsed.notna()].dt.strftime("%Y-%m-%d")
    if "notes" in cleaned.columns:
        cleaned["notes"] = cleaned["notes"].fillna("")
    return cleaned.sort_values("action_date").reset_index(drop=True)


def run_preprocessing_pipeline(
    raw_dir: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Execute end-to-end Stage 2 ingestion, validation, cleaning, and export."""
    raw_path = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
    out_path = Path(output_dir) if output_dir is not None else PROCESSED_DATA_DIR
    out_path.mkdir(parents=True, exist_ok=True)

    raw_tables = load_all_raw_datasets(raw_path)

    # Validate raw tables before cleaning
    validation_reports = {
        "feedback": validate_feedback_df(raw_tables["feedback"]).to_dict(),
        "product_updates": validate_product_updates_df(raw_tables["product_updates"]).to_dict(),
        "product_actions": validate_product_actions_df(raw_tables["product_actions"]).to_dict(),
        "cross_table": validate_cross_table_integrity(
            raw_tables["feedback"],
            raw_tables["product_updates"],
            raw_tables["product_actions"],
        ).to_dict(),
    }

    # Clean tables
    cleaned_feedback, quarantined_feedback, feedback_summary = clean_feedback_df(
        raw_tables["feedback"]
    )
    cleaned_updates = clean_product_updates_df(raw_tables["product_updates"])
    cleaned_actions = clean_product_actions_df(raw_tables["product_actions"])

    # Persist cleaned outputs
    cleaned_feedback.to_csv(out_path / "cleaned_customer_feedback.csv", index=False)
    cleaned_updates.to_csv(out_path / "cleaned_product_updates.csv", index=False)
    cleaned_actions.to_csv(out_path / "cleaned_product_actions.csv", index=False)
    if not quarantined_feedback.empty:
        quarantined_feedback.to_csv(out_path / "quarantined_feedback.csv", index=False)

    report = {
        "raw_dir": str(raw_path),
        "output_dir": str(out_path),
        "validation": validation_reports,
        "cleaning_summary": {
            "feedback": feedback_summary,
            "product_updates_rows": len(cleaned_updates),
            "product_actions_rows": len(cleaned_actions),
        },
    }
    report_path = out_path / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_preprocessing_pipeline()
    print(json.dumps(result["cleaning_summary"], indent=2))
