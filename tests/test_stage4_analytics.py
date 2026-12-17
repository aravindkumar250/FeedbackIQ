"""Automated test suite for Stage 4: Feedback Analytics, Trends, Priority & Visualizations."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from config.settings import PROCESSED_DATA_DIR
from src.analysis.metrics import (
    get_executive_summary,
    get_source_analysis,
    get_top_complaints,
)
from src.analysis.pipeline import run_analytics_pipeline
from src.analysis.priority import PRIORITY_WEIGHTS, calculate_priority_scores
from src.analysis.trends import (
    compare_before_after_update,
    compare_periods,
    detect_emerging_issues,
    get_sentiment_trends,
)
from src.analysis.visualizations import (
    plot_emerging_issues,
    plot_priority_scores,
    plot_release_before_after,
    plot_sentiment_trends,
    plot_source_breakdown,
    plot_top_complaints,
)


class TestStage4Analytics(unittest.TestCase):
    """Verify deterministic analytics computations, caveats, and Plotly visualizations."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fb = pd.read_csv(
            PROCESSED_DATA_DIR / "enriched_customer_feedback.csv",
            dtype={"product_version": str, "feedback_id": str},
        )
        cls.upd = pd.read_csv(
            PROCESSED_DATA_DIR / "cleaned_product_updates.csv",
            dtype={"product_version": str, "release_id": str},
        )
        cls.act = pd.read_csv(
            PROCESSED_DATA_DIR / "cleaned_product_actions.csv",
            dtype={"action_id": str},
        )

    def test_executive_summary_and_top_complaints(self) -> None:
        summary = get_executive_summary(self.fb)
        self.assertEqual(summary["total_feedback"], 1200)
        self.assertTrue(summary["is_synthetic_dataset"])
        self.assertAlmostEqual(summary["average_rating"], 2.437, places=2)

        complaints = get_top_complaints(self.fb, top_n=8)
        self.assertEqual(complaints["total_negative"], 891)
        self.assertEqual(complaints["categories"][0]["issue_category"], "Delivery")
        self.assertEqual(complaints["categories"][0]["negative_count"], 264)

    def test_source_analysis_sums_to_total(self) -> None:
        src = get_source_analysis(self.fb)
        self.assertEqual(len(src["sources"]), 5)
        self.assertEqual(sum(s["feedback_count"] for s in src["sources"]), 1200)

    def test_sentiment_trends_flags_partial_november(self) -> None:
        trends = get_sentiment_trends(self.fb, freq="M")
        self.assertEqual(len(trends["periods"]), 11)
        self.assertIn("2026-11", trends["partial_periods"])
        nov = [p for p in trends["periods"] if p["period"] == "2026-11"][0]
        self.assertTrue(nov["is_partial_period"])
        self.assertEqual(nov["feedback_count"], 74)

    def test_compare_periods_normalizes_by_calendar_days(self) -> None:
        comp = compare_periods(
            self.fb,
            period_a_start="2026-01-01",
            period_a_end="2026-03-31",
            period_b_start="2026-09-01",
            period_b_end="2026-11-26",
        )
        self.assertEqual(comp["period_a"]["calendar_days"], 90)
        self.assertEqual(comp["period_b"]["calendar_days"], 87)
        self.assertGreater(len(comp["category_shifts"]), 0)

    def test_emerging_issues_and_priority_scores(self) -> None:
        self.assertAlmostEqual(sum(PRIORITY_WEIGHTS.values()), 1.0, places=5)

        emerging = detect_emerging_issues(self.fb, recent_days=60, baseline_days=120)
        self.assertEqual(emerging["windows"]["recent_end"], "2026-11-26")
        self.assertEqual(len(emerging["all_categories"]), 8)

        priority = calculate_priority_scores(self.fb, recent_days=60, baseline_days=120)
        self.assertEqual(len(priority["priorities"]), 8)
        scores = [p["priority_score"] for p in priority["priorities"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0.0 <= s <= 100.0 for s in scores))
        self.assertEqual(priority["priorities"][0]["issue_category"], "Delivery")

    def test_before_after_update_includes_causal_limitations(self) -> None:
        res = compare_before_after_update(self.fb, self.upd, self.act, window_days=60)
        self.assertEqual(len(res["comparisons"]), 3)
        self.assertGreaterEqual(len(res["analytical_limitations"]), 3)
        self.assertTrue(
            any("causation" in note.lower() for note in res["analytical_limitations"])
        )

        # Single-release lookup
        rel1 = compare_before_after_update(
            self.fb, self.upd, self.act, release_id="REL001", window_days=60
        )
        self.assertEqual(len(rel1["comparisons"]), 1)
        self.assertEqual(rel1["comparisons"][0]["target_issue_category"], "Payment")

    def test_plotly_charts_and_end_to_end_stage4_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rep = run_analytics_pipeline(
                processed_dir=PROCESSED_DATA_DIR,
                reports_dir=Path(tmpdir),
                export_charts=True,
            )
            self.assertTrue((Path(tmpdir) / "stage4_analytics_summary.json").exists())
            self.assertEqual(len(rep["exported_charts"]), 6)
            for path_str in rep["exported_charts"].values():
                self.assertTrue(Path(path_str).exists())

            # Smoke test direct figure constructors
            self.assertGreater(len(plot_sentiment_trends(rep["sentiment_trends"]).data), 0)
            self.assertGreater(len(plot_top_complaints(rep["top_complaints"]).data), 0)
            self.assertGreater(len(plot_source_breakdown(rep["source_analysis"]).data), 0)
            self.assertGreater(len(plot_emerging_issues(rep["emerging_issues"]).data), 0)
            self.assertGreater(len(plot_priority_scores(rep["priority_scores"]).data), 0)
            self.assertGreater(len(plot_release_before_after(rep["release_comparisons"]).data), 0)


if __name__ == "__main__":
    unittest.main()
