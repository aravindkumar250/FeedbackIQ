"""Issue Categorization ML module for FeedbackIQ.

Uses TF-IDF (unigrams + bigrams, sublinear TF) + class-balanced Logistic Regression
inside an isolated Scikit-learn Pipeline to prevent vectorizer data leakage.

Evaluates using:
1. Chronological 80/20 time split (tracks performance on recurring phrasing).
2. 5-fold StratifiedGroupKFold grouped by `clean_text` (holds out 1 completely
   unseen phrase per category per fold to expose true unseen-text generalization).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.ml.sentiment import chronological_split
from src.preprocessing.cleaner import normalize_text


def build_issue_classifier_pipeline(random_state: int = 42) -> Pipeline:
    """Create a fresh TF-IDF + LogisticRegression issue-category classifier."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                stop_words="english",
                min_df=1,
                max_features=5000,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
    ])


class IssueClassifier:
    """Reusable multi-class issue categorizer with leakage-safe evaluation."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.pipeline: Pipeline = build_issue_classifier_pipeline(random_state=random_state)
        self.classes_: List[str] = []
        self.is_fitted_: bool = False

    def evaluate(
        self,
        df: pd.DataFrame,
        text_col: str = "clean_text",
        label_col: str = "issue_category",
        date_col: str = "feedback_timestamp",
        n_splits: int = 5,
    ) -> Dict[str, Any]:
        """Evaluate on chronological split and phrase-grouped CV (zero phrase leakage)."""
        labeled = df[df[label_col].notna() & (df[label_col] != "Unclassified")].copy()
        if labeled.empty:
            raise ValueError("No valid issue_category labels found for evaluation.")

        # 1. Chronological 80/20 split
        train_df, test_df = chronological_split(labeled, date_col=date_col, train_ratio=0.8)
        time_model = build_issue_classifier_pipeline(random_state=self.random_state)
        time_model.fit(train_df[text_col], train_df[label_col])
        time_preds = time_model.predict(test_df[text_col])

        train_texts = set(train_df[text_col].unique())
        test_texts = set(test_df[text_col].unique())
        phrase_overlap_pct = round(
            len(train_texts & test_texts) / max(len(test_texts), 1) * 100, 2
        )

        time_metrics = {
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_end_date": str(train_df["feedback_date"].max()),
            "test_start_date": str(test_df["feedback_date"].min()),
            "test_phrase_overlap_with_train_pct": phrase_overlap_pct,
            "accuracy": round(float(accuracy_score(test_df[label_col], time_preds)), 4),
            "macro_f1": round(
                float(f1_score(test_df[label_col], time_preds, average="macro", zero_division=0)),
                4,
            ),
            "weighted_f1": round(
                float(f1_score(test_df[label_col], time_preds, average="weighted", zero_division=0)),
                4,
            ),
            "per_class_report": classification_report(
                test_df[label_col], time_preds, output_dict=True, zero_division=0
            ),
        }

        # 2. Phrase-grouped StratifiedGroupKFold (zero phrase overlap between train & val)
        min_phrases_per_class = int(labeled.groupby(label_col)[text_col].nunique().min())
        effective_splits = max(2, min(n_splits, min_phrases_per_class))
        sgkf = StratifiedGroupKFold(n_splits=effective_splits)

        X = labeled[text_col].reset_index(drop=True)
        y = labeled[label_col].reset_index(drop=True)
        groups = labeled[text_col].reset_index(drop=True)

        fold_accs: List[float] = []
        fold_macro_f1s: List[float] = []
        max_phrase_leakage = 0

        for train_idx, val_idx in sgkf.split(X, y, groups):
            overlap = len(set(groups.iloc[train_idx]) & set(groups.iloc[val_idx]))
            max_phrase_leakage = max(max_phrase_leakage, overlap)

            fold_model = build_issue_classifier_pipeline(random_state=self.random_state)
            fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
            preds = fold_model.predict(X.iloc[val_idx])
            fold_accs.append(float(accuracy_score(y.iloc[val_idx], preds)))
            fold_macro_f1s.append(
                float(f1_score(y.iloc[val_idx], preds, average="macro", zero_division=0))
            )

        group_cv_metrics = {
            "n_splits": effective_splits,
            "max_train_val_phrase_overlap": max_phrase_leakage,
            "mean_accuracy": round(float(np.mean(fold_accs)), 4),
            "std_accuracy": round(float(np.std(fold_accs)), 4),
            "mean_macro_f1": round(float(np.mean(fold_macro_f1s)), 4),
            "std_macro_f1": round(float(np.std(fold_macro_f1s)), 4),
        }

        return {
            "chronological_split": time_metrics,
            "phrase_grouped_cv": group_cv_metrics,
            "limitations_note": (
                "The synthetic dataset has only 5 unique phrases per category (40 total) repeated "
                "across all 11 months. Chronological accuracy (~1.00) reflects template memorization; "
                "phrase-grouped CV holds out unseen templates and gives an honest lower-bound view of "
                "generalization until real, diverse customer reviews are added."
            ),
        }

    def fit(
        self,
        df: pd.DataFrame,
        text_col: str = "clean_text",
        label_col: str = "issue_category",
    ) -> "IssueClassifier":
        """Train the final reusable issue classifier on all labeled records."""
        labeled = df[df[label_col].notna() & (df[label_col] != "Unclassified")].copy()
        if labeled.empty:
            raise ValueError("Cannot fit IssueClassifier on empty labeled data.")
        self.pipeline.fit(labeled[text_col], labeled[label_col])
        self.classes_ = list(self.pipeline.classes_)
        self.is_fitted_ = True
        return self

    def predict_texts(self, texts: List[str], already_normalized: bool = False) -> pd.DataFrame:
        """Predict issue_category and confidence for new feedback texts."""
        if not self.is_fitted_:
            raise RuntimeError("IssueClassifier must be fitted or loaded before prediction.")

        processed = texts if already_normalized else [normalize_text(t) for t in texts]
        probs = self.pipeline.predict_proba(processed)
        classes = list(self.pipeline.classes_)
        pred_indices = np.argmax(probs, axis=1)
        preds = [classes[i] for i in pred_indices]
        confidences = np.max(probs, axis=1)

        return pd.DataFrame({
            "predicted_category": preds,
            "category_confidence": np.round(confidences, 4),
        })

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted_:
            raise RuntimeError("Cannot save an unfitted IssueClassifier.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pipeline": self.pipeline, "classes": self.classes_, "random_state": self.random_state},
            target,
        )
        return target

    @classmethod
    def load(cls, path: Path | str) -> "IssueClassifier":
        payload = joblib.load(Path(path))
        instance = cls(random_state=payload.get("random_state", 42))
        instance.pipeline = payload["pipeline"]
        instance.classes_ = payload["classes"]
        instance.is_fitted_ = True
        return instance
