"""Automated test suite for Stage 2: Data Loading, Validation & Preprocessing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from config.settings import RAW_DATA_DIR
from src.data.loader import load_feedback_csv
from src.data.validator import validate_feedback_df
from src.preprocessing.cleaner import (
    clean_feedback_df,
    normalize_text,
    run_preprocessing_pipeline,
)


class TestStage2Preprocessing(unittest.TestCase):
    """Verify Stage 2 on both the supplied synthetic dataset and dirty edge cases."""

    def test_normalize_text_strips_html_urls_and_whitespace(self) -> None:
        raw = "  <b>App Crashed!!</b> See https://example.com/bug   NOW\n\t "
        self.assertEqual(normalize_text(raw), "app crashed!! see now")

    def test_dirty_data_quarantine_dedup_and_imputation(self) -> None:
        dirty_df = pd.DataFrame([
            # Valid row
            {
                "feedback_id": "FB1",
                "customer_id": "C1",
                "feedback_date": "2026-05-01",
                "feedback_timestamp": "2026-05-01T10:00",
                "source": "app store",
                "product_area": None,
                "product_version": "2.10",
                "rating": 5,
                "feedback_text": "  Payment failed twice!  ",
                "issue_category": "Payment",
                "sentiment_label": "Negative",
                "priority_label": "High",
                "resolution_status": None,
                "is_synthetic": False,
            },
            # Exact duplicate of FB1
            {
                "feedback_id": "FB1",
                "customer_id": "C1",
                "feedback_date": "2026-05-01",
                "feedback_timestamp": "2026-05-01T10:00",
                "source": "app store",
                "product_area": None,
                "product_version": "2.10",
                "rating": 5,
                "feedback_text": "  Payment failed twice!  ",
                "issue_category": "Payment",
                "sentiment_label": "Negative",
                "priority_label": "High",
                "resolution_status": None,
                "is_synthetic": False,
            },
            # Duplicate feedback_id with newer timestamp (should replace older FB1)
            {
                "feedback_id": "FB1",
                "customer_id": "C1",
                "feedback_date": "2026-05-01",
                "feedback_timestamp": "2026-05-01T12:30",
                "source": "app store",
                "product_area": "Checkout",
                "product_version": "2.10",
                "rating": 5,
                "feedback_text": "Payment failed twice after retry!",
                "issue_category": "Payment",
                "sentiment_label": "Negative",
                "priority_label": "High",
                "resolution_status": "Open",
                "is_synthetic": False,
            },
            # Missing feedback_text -> should be quarantined
            {
                "feedback_id": "FB2",
                "customer_id": "C2",
                "feedback_date": "2026-05-02",
                "feedback_timestamp": "2026-05-02T09:00",
                "source": "Website",
                "product_area": "Website",
                "product_version": "2.1",
                "rating": 2,
                "feedback_text": "   ",
                "issue_category": "Delivery",
                "sentiment_label": "Negative",
                "priority_label": "High",
                "resolution_status": "Open",
                "is_synthetic": False,
            },
            # Invalid date -> should be quarantined
            {
                "feedback_id": "FB3",
                "customer_id": "C3",
                "feedback_date": "not-a-date",
                "feedback_timestamp": "invalid",
                "source": "Email",
                "product_area": "Website",
                "product_version": "2.1",
                "rating": 99,
                "feedback_text": "Slow search results",
                "issue_category": "Search & Discovery",
                "sentiment_label": "Negative",
                "priority_label": "Medium",
                "resolution_status": "Open",
                "is_synthetic": False,
            },
            # Out-of-range rating on otherwise valid row -> rating becomes NA
            {
                "feedback_id": "FB4",
                "customer_id": "C4",
                "feedback_date": "2026-05-03",
                "feedback_timestamp": "2026-05-03T15:00",
                "source": "twitter",
                "product_area": "",
                "product_version": None,
                "rating": 7,
                "feedback_text": "Love the new UI!",
                "issue_category": "Search & Discovery",
                "sentiment_label": "Positive",
                "priority_label": "Low",
                "resolution_status": "Resolved",
                "is_synthetic": False,
            },
        ])

        val_report = validate_feedback_df(dirty_df)
        self.assertTrue(val_report.is_valid)
        self.assertGreater(len(val_report.warnings), 0)

        cleaned, quarantined, summary = clean_feedback_df(dirty_df)

        self.assertEqual(summary["cleaned_rows"], 2)
        self.assertEqual(summary["quarantined_rows"], 2)
        self.assertEqual(summary["exact_duplicates_removed"], 1)
        self.assertEqual(summary["duplicate_ids_removed"], 1)
        self.assertEqual(summary["out_of_range_ratings_nullified"], 1)

        fb1 = cleaned.loc[cleaned["feedback_id"] == "FB1"].iloc[0]
        self.assertEqual(fb1["product_version"], "2.10")
        self.assertEqual(fb1["source"], "App Store Review")
        self.assertEqual(fb1["feedback_text"], "Payment failed twice after retry!")
        self.assertEqual(fb1["clean_text"], "payment failed twice after retry!")
        self.assertTrue(bool(fb1["rating_sentiment_mismatch"]))

        fb4 = cleaned.loc[cleaned["feedback_id"] == "FB4"].iloc[0]
        self.assertEqual(fb4["source"], "Social Media")
        self.assertEqual(fb4["product_area"], "Unknown")
        self.assertEqual(fb4["product_version"], "Unknown")
        self.assertTrue(pd.isna(fb4["rating"]))

        reasons = set(quarantined["quarantine_reason"].tolist())
        self.assertEqual(
            reasons,
            {"missing_or_blank_feedback_text", "invalid_or_missing_feedback_date"},
        )

    def test_external_real_csv_column_aliasing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "real_reviews.csv"
            pd.DataFrame([
                {
                    "review_id": "R101",
                    "date": "2026-10-15",
                    "channel": "play store",
                    "review_text": "Checkout crashed on Android 15.",
                    "app_version": "3.10",
                    "stars": 1,
                }
            ]).to_csv(csv_path, index=False)

            loaded = load_feedback_csv(csv_path)
            self.assertIn("feedback_id", loaded.columns)
            self.assertIn("feedback_text", loaded.columns)
            self.assertFalse(bool(loaded.loc[0, "is_synthetic"]))
            self.assertEqual(loaded.loc[0, "product_version"], "3.10")

            cleaned, quarantined, _ = clean_feedback_df(loaded)
            self.assertEqual(len(cleaned), 1)
            self.assertEqual(len(quarantined), 0)
            self.assertEqual(cleaned.loc[0, "source"], "App Store Review")
            self.assertEqual(cleaned.loc[0, "product_version"], "3.10")

    def test_end_to_end_pipeline_on_supplied_synthetic_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            report = run_preprocessing_pipeline(raw_dir=RAW_DATA_DIR, output_dir=out_dir)

            fb_summary = report["cleaning_summary"]["feedback"]
            self.assertEqual(fb_summary["initial_rows"], 1200)
            self.assertEqual(fb_summary["cleaned_rows"], 1200)
            self.assertEqual(fb_summary["quarantined_rows"], 0)
            self.assertEqual(fb_summary["rating_sentiment_mismatches_flagged"], 92)
            self.assertEqual(fb_summary["date_min"], "2026-01-01")
            self.assertEqual(fb_summary["date_max"], "2026-11-26")

            self.assertEqual(report["cleaning_summary"]["product_updates_rows"], 3)
            self.assertEqual(report["cleaning_summary"]["product_actions_rows"], 3)

            self.assertTrue((out_dir / "cleaned_customer_feedback.csv").exists())
            self.assertTrue((out_dir / "cleaned_product_updates.csv").exists())
            self.assertTrue((out_dir / "cleaned_product_actions.csv").exists())
            self.assertTrue((out_dir / "preprocessing_report.json").exists())

            cleaned_fb = pd.read_csv(
                out_dir / "cleaned_customer_feedback.csv", dtype={"product_version": str}
            )
            self.assertIn("clean_text", cleaned_fb.columns)
            self.assertIn("year_month", cleaned_fb.columns)
            self.assertIn("rating_sentiment_mismatch", cleaned_fb.columns)
            self.assertEqual(
                sorted(cleaned_fb["product_version"].unique().tolist()),
                ["2.0", "2.1", "2.2", "2.3"],
            )


if __name__ == "__main__":
    unittest.main()
