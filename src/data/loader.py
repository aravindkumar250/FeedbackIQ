"""Flexible CSV data loader for FeedbackIQ.

Enforces string typing for semantic version columns (preventing float corruption
such as '2.10' -> 2.1) and supports column aliasing so real customer review
datasets can be ingested alongside or instead of the synthetic hackathon CSVs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from config.settings import (
    FEEDBACK_COLUMN_ALIASES,
    FEEDBACK_FILENAME,
    PRODUCT_ACTIONS_FILENAME,
    PRODUCT_UPDATES_FILENAME,
    RAW_DATA_DIR,
)


def _normalize_column_names(df: pd.DataFrame, apply_aliases: bool = False) -> pd.DataFrame:
    """Strip whitespace from column headers and optionally apply schema aliases."""
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    if apply_aliases:
        rename_map = {}
        existing = set(df.columns)
        for col in df.columns:
            lower = col.lower()
            target = FEEDBACK_COLUMN_ALIASES.get(lower)
            if target and target not in existing and target not in rename_map.values():
                rename_map[col] = target
        if rename_map:
            df = df.rename(columns=rename_map)
    return df


def _check_file_exists(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required dataset file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got directory: {path}")
    return path


def load_feedback_csv(
    file_path: Optional[Path | str] = None,
    apply_aliases: bool = True,
    default_is_synthetic: bool = False,
) -> pd.DataFrame:
    """Load customer feedback CSV with safe string typing for IDs and versions."""
    path = _check_file_exists(
        Path(file_path) if file_path is not None else RAW_DATA_DIR / FEEDBACK_FILENAME
    )
    df = pd.read_csv(
        path,
        dtype={
            "feedback_id": str,
            "customer_id": str,
            "product_version": str,
            "version": str,
            "app_version": str,
        },
        keep_default_na=True,
    )
    df = _normalize_column_names(df, apply_aliases=apply_aliases)

    if "is_synthetic" not in df.columns:
        df["is_synthetic"] = default_is_synthetic
    return df


def load_product_updates_csv(file_path: Optional[Path | str] = None) -> pd.DataFrame:
    """Load product updates/releases CSV with string product_version."""
    path = _check_file_exists(
        Path(file_path)
        if file_path is not None
        else RAW_DATA_DIR / PRODUCT_UPDATES_FILENAME
    )
    df = pd.read_csv(
        path,
        dtype={"release_id": str, "product_version": str},
        keep_default_na=True,
    )
    return _normalize_column_names(df, apply_aliases=False)


def load_product_actions_csv(file_path: Optional[Path | str] = None) -> pd.DataFrame:
    """Load product actions/monitoring CSV."""
    path = _check_file_exists(
        Path(file_path)
        if file_path is not None
        else RAW_DATA_DIR / PRODUCT_ACTIONS_FILENAME
    )
    df = pd.read_csv(
        path,
        dtype={"action_id": str},
        keep_default_na=True,
    )
    return _normalize_column_names(df, apply_aliases=False)


def load_all_raw_datasets(raw_dir: Optional[Path | str] = None) -> Dict[str, pd.DataFrame]:
    """Load all three FeedbackIQ raw CSV tables from a directory."""
    base_dir = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
    return {
        "feedback": load_feedback_csv(base_dir / FEEDBACK_FILENAME),
        "product_updates": load_product_updates_csv(base_dir / PRODUCT_UPDATES_FILENAME),
        "product_actions": load_product_actions_csv(base_dir / PRODUCT_ACTIONS_FILENAME),
    }
