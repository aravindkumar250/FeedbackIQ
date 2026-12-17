"""End-to-end Stage 3 ML/NLP training, evaluation, and dataset enrichment runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from config.settings import MODELS_DIR, PROCESSED_DATA_DIR
from src.ml.classifier import IssueClassifier
from src.ml.sentiment import SentimentAnalyzer
from src.ml.themes import ThemeDiscoverer


def run_ml_pipeline(
    cleaned_feedback_path: Optional[Path | str] = None,
    models_dir: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = None,
    n_themes: int = 8,
) -> Dict[str, Any]:
    """Train, evaluate, and save all Stage 3 ML/NLP models and enrich feedback data."""
    input_path = (
        Path(cleaned_feedback_path)
        if cleaned_feedback_path is not None
        else PROCESSED_DATA_DIR / "cleaned_customer_feedback.csv"
    )
    model_root = Path(models_dir) if models_dir is not None else MODELS_DIR
    out_root = Path(output_dir) if output_dir is not None else PROCESSED_DATA_DIR

    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned feedback file not found at {input_path}. Run Stage 2 first."
        )

    model_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, dtype={"product_version": str, "feedback_id": str})

    # 1. Sentiment Analysis
    sentiment_model = SentimentAnalyzer(random_state=42)
    sentiment_eval = sentiment_model.evaluate(df)
    sentiment_model.fit(df)
    sentiment_path = sentiment_model.save(model_root / "sentiment_model.joblib")
    sentiment_preds = sentiment_model.predict_texts(
        df["clean_text"].tolist(), already_normalized=True
    )

    # 2. Issue Categorization
    issue_model = IssueClassifier(random_state=42)
    issue_eval = issue_model.evaluate(df)
    issue_model.fit(df)
    issue_path = issue_model.save(model_root / "issue_classifier.joblib")
    issue_preds = issue_model.predict_texts(
        df["clean_text"].tolist(), already_normalized=True
    )

    # 3. Unsupervised Theme Discovery
    theme_model = ThemeDiscoverer(n_clusters=n_themes, random_state=42)
    theme_model.fit(df)
    theme_path = theme_model.save(model_root / "theme_model.joblib")
    theme_preds = theme_model.transform_texts(
        df["clean_text"].tolist(), already_normalized=True
    )
    theme_summaries = theme_model.summarize_themes(df)

    # Enrich cleaned feedback without overwriting ground-truth labels
    enriched = pd.concat(
        [df.reset_index(drop=True), sentiment_preds, issue_preds, theme_preds],
        axis=1,
    )
    enriched_path = out_root / "enriched_customer_feedback.csv"
    enriched.to_csv(enriched_path, index=False)

    report = {
        "data_provenance_warning": (
            "Models were trained and evaluated on synthetic demonstration data (40 unique phrases "
            "repeated across 1,200 rows). Metrics demonstrate pipeline correctness, not real-world "
            "generalization."
        ),
        "artifacts": {
            "sentiment_model": str(sentiment_path),
            "issue_classifier": str(issue_path),
            "theme_model": str(theme_path),
            "enriched_feedback_csv": str(enriched_path),
        },
        "sentiment_evaluation": sentiment_eval,
        "issue_classifier_evaluation": issue_eval,
        "theme_discovery": {
            "n_clusters": theme_model.n_clusters,
            "unique_text_cosine_silhouette": theme_model.unique_silhouette_score_,
            "themes": theme_summaries,
        },
    }
    report_path = model_root / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_ml_pipeline()
    compact = {
        "sentiment_time_acc": summary["sentiment_evaluation"]["chronological_split"]["accuracy"],
        "sentiment_time_macro_f1": summary["sentiment_evaluation"]["chronological_split"]["macro_f1"],
        "sentiment_group_cv_acc": summary["sentiment_evaluation"]["phrase_grouped_cv"]["mean_accuracy"],
        "sentiment_group_cv_macro_f1": summary["sentiment_evaluation"]["phrase_grouped_cv"]["mean_macro_f1"],
        "issue_time_acc": summary["issue_classifier_evaluation"]["chronological_split"]["accuracy"],
        "issue_time_macro_f1": summary["issue_classifier_evaluation"]["chronological_split"]["macro_f1"],
        "issue_group_cv_acc": summary["issue_classifier_evaluation"]["phrase_grouped_cv"]["mean_accuracy"],
        "issue_group_cv_macro_f1": summary["issue_classifier_evaluation"]["phrase_grouped_cv"]["mean_macro_f1"],
        "theme_unique_cosine_silhouette": summary["theme_discovery"]["unique_text_cosine_silhouette"],
        "n_themes": summary["theme_discovery"]["n_clusters"],
    }
    print(json.dumps(compact, indent=2))
