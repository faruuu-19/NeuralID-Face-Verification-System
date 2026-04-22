"""
pair_classifier.py
==================
Utilities for pairwise comparison on top of face embeddings.

The default comparator is a small RBF SVM trained on pair features:
    [abs(e1 - e2), e1 * e2]

This gives the project a learned verification head instead of relying only
on a raw cosine threshold.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm


def make_pair_feature(embedding1: np.ndarray, embedding2: np.ndarray) -> np.ndarray:
    """Build a single pairwise feature vector from two embeddings."""
    emb1 = np.asarray(embedding1, dtype=np.float32).reshape(-1)
    emb2 = np.asarray(embedding2, dtype=np.float32).reshape(-1)

    if emb1.shape != emb2.shape:
        raise ValueError(
            f"Embedding shapes must match, got {emb1.shape} and {emb2.shape}"
        )

    return np.concatenate([np.abs(emb1 - emb2), emb1 * emb2]).astype(np.float32)


def make_pair_features(
    embeddings1: np.ndarray,
    embeddings2: np.ndarray,
) -> np.ndarray:
    """Vectorized version of ``make_pair_feature`` for batched embeddings."""
    emb1 = np.asarray(embeddings1, dtype=np.float32)
    emb2 = np.asarray(embeddings2, dtype=np.float32)

    if emb1.shape != emb2.shape:
        raise ValueError(
            f"Embedding array shapes must match, got {emb1.shape} and {emb2.shape}"
        )
    if emb1.ndim != 2:
        raise ValueError("Expected embedding arrays of shape (n_pairs, embedding_dim)")

    return np.concatenate([np.abs(emb1 - emb2), emb1 * emb2], axis=1).astype(
        np.float32
    )


class EmbeddingPairSVM:
    """Small wrapper around an SVM pair classifier."""

    name = "svm"
    score_label = "SVM Match Probability"

    def __init__(self, model: Pipeline | None = None, random_state: int = 42):
        self._model = model
        self.random_state = random_state

    def _build_model(self) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    def fit(
        self,
        embeddings1: np.ndarray,
        embeddings2: np.ndarray,
        labels: np.ndarray,
    ) -> "EmbeddingPairSVM":
        features = make_pair_features(embeddings1, embeddings2)
        return self.fit_features(features, labels)

    def fit_features(
        self,
        features: np.ndarray,
        labels: np.ndarray,
    ) -> "EmbeddingPairSVM":
        y = np.asarray(labels, dtype=np.int32).reshape(-1)
        if len(np.unique(y)) < 2:
            raise ValueError("The SVM comparator needs both positive and negative pairs")

        self._model = self._build_model()
        self._model.fit(np.asarray(features, dtype=np.float32), y)
        return self

    def score_features(self, features: np.ndarray) -> np.ndarray:
        self._require_fitted()
        probs = self._model.predict_proba(np.asarray(features, dtype=np.float32))
        return probs[:, 1].astype(np.float32)

    def predict_proba(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        feature = make_pair_feature(embedding1, embedding2).reshape(1, -1)
        return float(self.score_features(feature)[0])

    def predict(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
        threshold: float = 0.5,
    ) -> bool:
        return self.predict_proba(embedding1, embedding2) >= threshold

    def save(self, path: str | Path) -> Path:
        self._require_fitted()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as handle:
            pickle.dump(self, handle)
        return target

    @classmethod
    def load(cls, path: str | Path) -> "EmbeddingPairSVM":
        with Path(path).open("rb") as handle:
            model = pickle.load(handle)
        if not isinstance(model, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(model).__name__}")
        return model

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("SVM comparator is not fitted yet")


def build_or_load_pair_embeddings(
    pairs_df: pd.DataFrame,
    embedder,
    detector,
    cache_path: str | Path,
) -> Dict[str, object]:
    """
    Compute embeddings for each pair and cache them on disk.

    Returns a payload with:
      - pairs_df: filtered DataFrame with only successful detections
      - emb1: ndarray of first-image embeddings
      - emb2: ndarray of second-image embeddings
    """
    target = Path(cache_path)
    if target.exists():
        with target.open("rb") as handle:
            return pickle.load(handle)

    rows = []
    emb1_list = []
    emb2_list = []

    for _, row in tqdm(
        pairs_df.iterrows(),
        total=len(pairs_df),
        desc=f"Embedding pairs [{embedder.name}]",
    ):
        try:
            crop1 = detector.detect(row["img1_path"])
            crop2 = detector.detect(row["img2_path"])
            if crop1 is None or crop2 is None:
                continue

            emb1 = embedder.embed(crop1).astype(np.float32)
            emb2 = embedder.embed(crop2).astype(np.float32)
        except Exception:
            continue

        rows.append(row.to_dict())
        emb1_list.append(emb1)
        emb2_list.append(emb2)

    if not emb1_list:
        raise RuntimeError(
            "No valid pairs were embedded. Check the dataset path and detector setup."
        )

    payload = {
        "pairs_df": pd.DataFrame(rows).reset_index(drop=True),
        "emb1": np.stack(emb1_list),
        "emb2": np.stack(emb2_list),
    }

    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(payload, handle)

    return payload


def train_or_load_svm_comparator(
    pair_payload: Dict[str, object],
    model_path: str | Path,
) -> EmbeddingPairSVM:
    """Train the comparator once and cache it for later runs."""
    target = Path(model_path)
    if target.exists():
        return EmbeddingPairSVM.load(target)

    comparator = EmbeddingPairSVM()
    comparator.fit(
        pair_payload["emb1"],
        pair_payload["emb2"],
        pair_payload["pairs_df"]["label"].to_numpy(dtype=np.int32),
    )
    comparator.save(target)
    return comparator
