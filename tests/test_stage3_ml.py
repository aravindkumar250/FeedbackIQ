"""Automated test suite for Stage 3: Sentiment, Issue Categorization & Theme Discovery."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from config.settings import PROCESSED_DATA_DIR
from src.ml.classifier import IssueClassifier
from src.ml.pipeline import run_ml_pipeline
from src.ml.sentiment import SentimentAnalyzer, chronological_split
from src.ml.themes import ThemeDiscoverer


class TestStage3MLPipeline(unittest.TestCase):
    """Verify leakage-safe evaluation, model persistence, and inference on unseen texts."""

    @classmethod
    def setUpClass(cls) -> None:
        cleaned_path = PROCESSED_DATA_DIR / "cleaned_customer_feedback.csv"
        cls.df = pd.read_csv(cleaned_path, dtype={"product_version": str, "feedback_id": str})

    def test_chronological_split_has_no_future_leakage(self) -> None:
        train_df, test_df = chronological_split(self.df, train_ratio=0.8)
        self.assertEqual(len(train_df) + len(test_df), len(self.df))
        self.assertLessEqual(
            train_df["feedback_timestamp"].max(),
            test_df["feedback_timestamp"].min(),
        )

    def test_sentiment_analyzer_eval_save_load_and_unseen_inference(self) -> None:
        model = SentimentAnalyzer(random_state=42)
        eval_res = model.evaluate(self.df)

        # Phrase-grouped CV must have zero phrase overlap between train and val folds
        self.assertEqual(eval_res["phrase_grouped_cv"]["max_train_val_phrase_overlap"], 0)
        self.assertGreater(eval_res["chronological_split"]["accuracy"], 0.80)

        model.fit(self.df)
        unseen = [
            "Payment failed twice and money was deducted without order confirmation.",
            "Fast delivery and great packaging, very happy with the order!",
        ]
        preds_before = model.predict_texts(unseen)
        self.assertEqual(len(preds_before), 2)
        self.assertTrue(
            (
                (preds_before["sentiment_polarity_score"] >= -1.0)
                & (preds_before["sentiment_polarity_score"] <= 1.0)
            ).all()
        )
        self.assertEqual(preds_before.loc[0, "predicted_sentiment"], "Negative")

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = model.save(Path(tmpdir) / "sentiment.joblib")
            reloaded = SentimentAnalyzer.load(saved_path)
            preds_after = reloaded.predict_texts(unseen)
            pd.testing.assert_frame_equal(preds_before, preds_after)

    def test_issue_classifier_eval_save_load_and_unseen_inference(self) -> None:
        clf = IssueClassifier(random_state=42)
        eval_res = clf.evaluate(self.df)

        self.assertEqual(eval_res["phrase_grouped_cv"]["max_train_val_phrase_overlap"], 0)
        self.assertGreater(eval_res["chronological_split"]["macro_f1"], 0.90)

        clf.fit(self.df)
        unseen = [
            "The courier delayed my delivery and tracking has not updated.",
            "My refund has not arrived after my return was accepted.",
        ]
        preds_before = clf.predict_texts(unseen)
        self.assertEqual(preds_before.loc[0, "predicted_category"], "Delivery")
        self.assertEqual(preds_before.loc[1, "predicted_category"], "Returns & Refunds")

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = clf.save(Path(tmpdir) / "issue_clf.joblib")
            reloaded = IssueClassifier.load(saved_path)
            preds_after = reloaded.predict_texts(unseen)
            pd.testing.assert_frame_equal(preds_before, preds_after)

    def test_theme_discoverer_deduplicated_fit_and_persistence(self) -> None:
        td = ThemeDiscoverer(n_clusters=8, random_state=42)
        td.fit(self.df)

        self.assertIsNotNone(td.unique_silhouette_score_)
        self.assertEqual(len(td.theme_labels_), 8)

        summaries = td.summarize_themes(self.df)
        self.assertEqual(sum(item["feedback_count"] for item in summaries), len(self.df))

        sample = ["App freezes on search page and takes forever to load."]
        before = td.transform_texts(sample)
        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = td.save(Path(tmpdir) / "themes.joblib")
            reloaded = ThemeDiscoverer.load(saved_path)
            after = reloaded.transform_texts(sample)
            pd.testing.assert_frame_equal(before, after)

    def test_end_to_end_stage3_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            report = run_ml_pipeline(
                cleaned_feedback_path=PROCESSED_DATA_DIR / "cleaned_customer_feedback.csv",
                models_dir=tmp / "models",
                output_dir=tmp / "processed",
                n_themes=8,
            )

            self.assertTrue((tmp / "models" / "sentiment_model.joblib").exists())
            self.assertTrue((tmp / "models" / "issue_classifier.joblib").exists())
            self.assertTrue((tmp / "models" / "theme_model.joblib").exists())
            self.assertTrue((tmp / "models" / "evaluation_report.json").exists())
            self.assertTrue((tmp / "processed" / "enriched_customer_feedback.csv").exists())

            enriched = pd.read_csv(tmp / "processed" / "enriched_customer_feedback.csv")
            self.assertEqual(len(enriched), 1200)
            for col in (
                "predicted_sentiment",
                "sentiment_confidence",
                "sentiment_polarity_score",
                "predicted_category",
                "category_confidence",
                "theme_id",
                "theme_label",
            ):
                self.assertIn(col, enriched.columns)
            self.assertEqual(report["theme_discovery"]["n_clusters"], 8)


if __name__ == "__main__":
    unittest.main()
