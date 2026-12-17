"""SQLite persistence layer for FeedbackIQ.

Stores cleaned/enriched customer feedback, product updates, product actions, and
a lightweight `memory_audit_log` tracking distilled insights retained in Hindsight.
Raw feedback records live here (and in CSV); Hindsight stores only high-value
summaries, retrospectives, and decisions.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import DATA_DIR, PROCESSED_DATA_DIR

DEFAULT_DB_PATH = DATA_DIR / "feedbackiq.db"


class FeedbackDatabase:
    """SQLite repository for FeedbackIQ operational tables and memory audit logs."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        """Create indexes and audit table if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT,
                    context TEXT NOT NULL,
                    bank_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def initialize_from_processed_csvs(
        self, processed_dir: Optional[Path | str] = None
    ) -> Dict[str, int]:
        """Load processed CSVs into SQLite tables with proper indexing."""
        proc = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
        enriched = proc / "enriched_customer_feedback.csv"
        cleaned = proc / "cleaned_customer_feedback.csv"
        fb_path = enriched if enriched.exists() else cleaned
        if not fb_path.exists():
            raise FileNotFoundError(f"Processed feedback CSV not found in {proc}")

        fb_df = pd.read_csv(fb_path, dtype={"product_version": str, "feedback_id": str})
        upd_df = pd.read_csv(
            proc / "cleaned_product_updates.csv",
            dtype={"product_version": str, "release_id": str},
        )
        act_path = proc / "cleaned_product_actions.csv"
        act_df = (
            pd.read_csv(act_path, dtype={"action_id": str})
            if act_path.exists()
            else pd.DataFrame()
        )

        self.init_schema()
        with self._connect() as conn:
            fb_df.to_sql("customer_feedback", conn, if_exists="replace", index=False)
            upd_df.to_sql("product_updates", conn, if_exists="replace", index=False)
            if not act_df.empty:
                act_df.to_sql("product_actions", conn, if_exists="replace", index=False)

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fb_date ON customer_feedback(feedback_date)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fb_cat ON customer_feedback(issue_category)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_fb_ver ON customer_feedback(product_version)"
            )
            conn.commit()

        return {
            "customer_feedback": len(fb_df),
            "product_updates": len(upd_df),
            "product_actions": len(act_df),
        }

    def load_feedback(self) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query("SELECT * FROM customer_feedback", conn)
        if "product_version" in df.columns:
            df["product_version"] = df["product_version"].astype(str)
        if "is_synthetic" in df.columns:
            df["is_synthetic"] = df["is_synthetic"].astype(bool)
        if "rating_sentiment_mismatch" in df.columns:
            df["rating_sentiment_mismatch"] = df["rating_sentiment_mismatch"].astype(bool)
        return df

    def load_product_updates(self) -> pd.DataFrame:
        with self._connect() as conn:
            df = pd.read_sql_query("SELECT * FROM product_updates", conn)
        if "product_version" in df.columns:
            df["product_version"] = df["product_version"].astype(str)
        return df

    def load_product_actions(self) -> pd.DataFrame:
        with self._connect() as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "product_actions" not in tables:
                return pd.DataFrame()
            return pd.read_sql_query("SELECT * FROM product_actions", conn)

    def log_memory_event(
        self,
        bank_id: str,
        context: str,
        document_id: Optional[str] = None,
        status: str = "retained",
    ) -> None:
        self.init_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_audit_log (document_id, context, bank_id, status, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    context,
                    bank_id,
                    status,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()

    def get_memory_audit_log(self, limit: int = 50) -> List[Dict[str, Any]]:
        self.init_schema()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memory_audit_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]


if __name__ == "__main__":
    db = FeedbackDatabase()
    counts = db.initialize_from_processed_csvs()
    print(f"Initialized SQLite database at {db.db_path}: {counts}")
