"""Unsupervised Theme Discovery module for FeedbackIQ.

Uses TF-IDF + KMeans clustering fitted on *deduplicated unique feedback texts* so
repeated synthetic phrases cannot artificially inflate Silhouette Scores or bias
cluster centroids toward high-frequency templates. Once fitted, any feedback row
(including unseen real-world reviews) is mapped to its nearest semantic theme
with human-readable keywords.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

from src.preprocessing.cleaner import normalize_text


class ThemeDiscoverer:
    """Unsupervised TF-IDF + KMeans theme extractor with honest deduplicated scoring."""

    def __init__(self, n_clusters: int = 8, random_state: int = 42) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            max_features=3000,
        )
        self.kmeans: KMeans | None = None
        self.theme_keywords_: Dict[int, List[str]] = {}
        self.theme_labels_: Dict[int, str] = {}
        self.unique_silhouette_score_: float | None = None
        self.is_fitted_: bool = False

    def fit(self, df: pd.DataFrame, text_col: str = "clean_text") -> "ThemeDiscoverer":
        """Fit TF-IDF and KMeans on deduplicated unique texts."""
        unique_texts = (
            df[text_col]
            .dropna()
            .astype(str)
            .loc[lambda s: s.str.strip() != ""]
            .drop_duplicates()
            .tolist()
        )
        if len(unique_texts) < 2:
            raise ValueError("Need at least 2 unique non-empty texts for theme discovery.")

        effective_k = min(self.n_clusters, len(unique_texts) - 1)
        self.n_clusters = effective_k

        X_unique = self.vectorizer.fit_transform(unique_texts)
        self.kmeans = KMeans(
            n_clusters=effective_k,
            random_state=self.random_state,
            n_init=20,
        )
        labels = self.kmeans.fit_predict(X_unique)

        if len(set(labels)) > 1:
            self.unique_silhouette_score_ = round(
                float(silhouette_score(X_unique, labels, metric="cosine")), 4
            )
        else:
            self.unique_silhouette_score_ = 0.0

        feature_names = np.array(self.vectorizer.get_feature_names_out())
        centroids = self.kmeans.cluster_centers_
        self.theme_keywords_ = {}
        self.theme_labels_ = {}

        for cluster_id in range(effective_k):
            top_idx = centroids[cluster_id].argsort()[::-1][:5]
            keywords = [str(feature_names[i]) for i in top_idx if centroids[cluster_id][i] > 0]
            self.theme_keywords_[cluster_id] = keywords
            label_terms = ", ".join(keywords[:3]) if keywords else f"cluster_{cluster_id}"
            self.theme_labels_[cluster_id] = f"Theme {cluster_id + 1}: {label_terms}"

        self.is_fitted_ = True
        return self

    def transform_texts(self, texts: List[str], already_normalized: bool = False) -> pd.DataFrame:
        """Assign each text to its nearest discovered theme."""
        if not self.is_fitted_ or self.kmeans is None:
            raise RuntimeError("ThemeDiscoverer must be fitted or loaded before transform.")

        processed = texts if already_normalized else [normalize_text(t) for t in texts]
        X = self.vectorizer.transform(processed)
        cluster_ids = self.kmeans.predict(X)
        return pd.DataFrame({
            "theme_id": [int(cid) for cid in cluster_ids],
            "theme_label": [self.theme_labels_[int(cid)] for cid in cluster_ids],
        })

    def summarize_themes(self, df: pd.DataFrame, text_col: str = "clean_text") -> List[Dict[str, Any]]:
        """Produce a structured summary of discovered themes with volume & sample texts."""
        assigned = self.transform_texts(df[text_col].tolist(), already_normalized=True)
        combined = df.reset_index(drop=True).copy()
        combined["theme_id"] = assigned["theme_id"]
        combined["theme_label"] = assigned["theme_label"]

        summaries: List[Dict[str, Any]] = []
        for cluster_id in range(self.n_clusters):
            subset = combined[combined["theme_id"] == cluster_id]
            top_cat = (
                str(subset["issue_category"].mode().iloc[0])
                if "issue_category" in subset.columns and not subset.empty
                else "Unknown"
            )
            sample_texts = (
                subset["feedback_text"].drop_duplicates().head(2).tolist()
                if "feedback_text" in subset.columns
                else subset[text_col].drop_duplicates().head(2).tolist()
            )
            summaries.append({
                "theme_id": cluster_id,
                "theme_label": self.theme_labels_[cluster_id],
                "keywords": self.theme_keywords_[cluster_id],
                "feedback_count": int(len(subset)),
                "unique_phrase_count": int(subset[text_col].nunique()),
                "dominant_issue_category": top_cat,
                "sample_feedback": sample_texts,
            })

        summaries.sort(key=lambda item: item["feedback_count"], reverse=True)
        return summaries

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted_ or self.kmeans is None:
            raise RuntimeError("Cannot save an unfitted ThemeDiscoverer.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "n_clusters": self.n_clusters,
                "random_state": self.random_state,
                "vectorizer": self.vectorizer,
                "kmeans": self.kmeans,
                "theme_keywords": self.theme_keywords_,
                "theme_labels": self.theme_labels_,
                "unique_silhouette_score": self.unique_silhouette_score_,
            },
            target,
        )
        return target

    @classmethod
    def load(cls, path: Path | str) -> "ThemeDiscoverer":
        payload = joblib.load(Path(path))
        instance = cls(
            n_clusters=payload["n_clusters"],
            random_state=payload.get("random_state", 42),
        )
        instance.vectorizer = payload["vectorizer"]
        instance.kmeans = payload["kmeans"]
        instance.theme_keywords_ = payload["theme_keywords"]
        instance.theme_labels_ = payload["theme_labels"]
        instance.unique_silhouette_score_ = payload["unique_silhouette_score"]
        instance.is_fitted_ = True
        return instance
