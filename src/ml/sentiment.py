"""Text-based Sentiment Analysis module for FeedbackIQ.

Uses a Scikit-learn Pipeline (TF-IDF bigrams + Logistic Regression) trained
strictly on `clean_text` (no star-rating leakage, since real social media or
support-ticket feedback often arrives without ratings).

Note on class weighting: `class_weight=None` is chosen intentionally over
`"balanced"` because 19 negative complaint phrases overlap with `Neutral`
(whenever `rating == 3`). Up-weighting `Neutral` flips those complaints to
`Neutral`, dropping accuracy from ~88.8% to ~61.7%.

Evaluates with BOTH:
1. Chronological 80/20 time split (tracks temporal stability).
2. Group-aware StratifiedGroupKFold grouped by `clean_text` (zero phrase overlap
   between train and test folds, measuring honest unseen-phrase generalization).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.preprocessing.cleaner import normalize_text


def build_sentiment_pipeline(random_state: int = 42) -> Pipeline:
    """Create a fresh TF-IDF + LogisticRegression sentiment pipeline."""
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
                max_features=5000,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                class_weight=None,
                random_state=random_state,
            ),
        ),
    ])


def chronological_split(
    df: pd.DataFrame,
    date_col: str = "feedback_timestamp",
    train_ratio: float = 0.8,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame strictly in time order to prevent future leakage."""
    ordered = df.sort_values([date_col, "feedback_id"]).reset_index(drop=True)
    split_idx = int(len(ordered) * train_ratio)
    if split_idx <= 0 or split_idx >= len(ordered):
        raise ValueError("Dataset is too small for the requested chronological split.")
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


class SentimentAnalyzer:
    """Reusable sentiment classifier with leakage-safe evaluation and persistence."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.pipeline: Pipeline = build_sentiment_pipeline(random_state=random_state)
        self.classes_: List[str] = []
        self.is_fitted_: bool = False

    def evaluate(
        self,
        df: pd.DataFrame,
        text_col: str = "clean_text",
        label_col: str = "sentiment_label",
        date_col: str = "feedback_timestamp",
        n_splits: int = 5,
    ) -> Dict[str, Any]:
        """Run both chronological split and phrase-grouped CV evaluations."""
        labeled = df[df[label_col].isin(["Negative", "Neutral", "Positive"])].copy()
        if labeled.empty:
            raise ValueError("No valid sentiment labels found for evaluation.")

        # 1. Chronological 80/20 split
        train_df, test_df = chronological_split(labeled, date_col=date_col, train_ratio=0.8)
        time_model = build_sentiment_pipeline(random_state=self.random_state)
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

        # 2. Phrase-grouped StratifiedGroupKFold (zero phrase leakage between folds)
        n_unique_groups = labeled[text_col].nunique()
        effective_splits = min(n_splits, n_unique_groups)
        sgkf = StratifiedGroupKFold(n_splits=effective_splits)

        fold_accs: List[float] = []
        fold_macro_f1s: List[float] = []
        max_phrase_leakage = 0

        X = labeled[text_col].reset_index(drop=True)
        y = labeled[label_col].reset_index(drop=True)
        groups = labeled[text_col].reset_index(drop=True)

        for train_idx, val_idx in sgkf.split(X, y, groups):
            overlap = len(set(groups.iloc[train_idx]) & set(groups.iloc[val_idx]))
            max_phrase_leakage = max(max_phrase_leakage, overlap)

            fold_model = build_sentiment_pipeline(random_state=self.random_state)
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
                "In this synthetic dataset, all 147 Neutral labels occur strictly when rating == 3, "
                "causing 19 negative complaint phrases to split between Negative and Neutral. "
                "A text-only classifier therefore cannot separate those identical strings without rating, "
                "and chronological accuracy reflects repeated phrase templates rather than unseen wording."
            ),
        }

    def fit(
        self,
        df: pd.DataFrame,
        text_col: str = "clean_text",
        label_col: str = "sentiment_label",
    ) -> "SentimentAnalyzer":
        """Train the final reusable model on all labeled records."""
        labeled = df[df[label_col].isin(["Negative", "Neutral", "Positive"])].copy()
        if labeled.empty:
            raise ValueError("Cannot fit SentimentAnalyzer on empty labeled data.")
        self.pipeline.fit(labeled[text_col], labeled[label_col])
        self.classes_ = list(self.pipeline.classes_)
        self.is_fitted_ = True
        return self

    def predict_texts(self, texts: List[str], already_normalized: bool = False) -> pd.DataFrame:
        """Predict sentiment label, confidence, and polarity score [-1, +1] for texts."""
        if not self.is_fitted_:
            raise RuntimeError("SentimentAnalyzer must be fitted or loaded before prediction.")

        processed = texts if already_normalized else [normalize_text(t) for t in texts]
        probs = self.pipeline.predict_proba(processed)
        classes = list(self.pipeline.classes_)
        pred_indices = np.argmax(probs, axis=1)
        preds = [classes[i] for i in pred_indices]
        confidences = np.max(probs, axis=1)

        pos_idx = classes.index("Positive") if "Positive" in classes else None
        neg_idx = classes.index("Negative") if "Negative" in classes else None
        pos_prob = probs[:, pos_idx] if pos_idx is not None else np.zeros(len(texts))
        neg_prob = probs[:, neg_idx] if neg_idx is not None else np.zeros(len(texts))
        polarity = pos_prob - neg_prob

        return pd.DataFrame({
            "predicted_sentiment": preds,
            "sentiment_confidence": np.round(confidences, 4),
            "sentiment_polarity_score": np.round(polarity, 4),
        })

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted_:
            raise RuntimeError("Cannot save an unfitted SentimentAnalyzer.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pipeline": self.pipeline, "classes": self.classes_, "random_state": self.random_state},
            target,
        )
        return target

    @classmethod
    def load(cls, path: Path | str) -> "SentimentAnalyzer":
        payload = joblib.load(Path(path))
        instance = cls(random_state=payload.get("random_state", 42))
        instance.pipeline = payload["pipeline"]
        instance.classes_ = payload["classes"]
        instance.is_fitted_ = True
        return instance
