"""
verifier.py
===========
Core face-verification logic.

The verifier supports two decision modes:
1. Cosine thresholding on embeddings.
2. A learned pairwise SVM comparator on top of embedding features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union
import warnings

import numpy as np

from pair_classifier import EmbeddingPairSVM


@dataclass
class VerificationResult:
    """Result for a single verification attempt."""

    score: float
    score_label: str
    comparator_name: str
    similarity: float
    distance: float
    is_same_person: bool
    threshold: float
    confidence: float
    embedding1: Optional[np.ndarray] = None
    embedding2: Optional[np.ndarray] = None

    def __str__(self) -> str:
        verdict = "SAME PERSON" if self.is_same_person else "DIFFERENT PERSON"
        return (
            f"{verdict}\n"
            f"  {self.score_label}: {self.score:.4f}\n"
            f"  Raw Cosine Similarity: {self.similarity:.4f}\n"
            f"  Distance: {self.distance:.4f}\n"
            f"  Confidence: {self.confidence:.2%}\n"
            f"  Threshold: {self.threshold:.4f}"
        )


class FaceVerifier:
    """
    End-to-end face verification pipeline.

    Parameters
    ----------
    embedder : FaceEmbedder
        Embedder instance from ``embedder.py``.
    detector : FaceDetector | None
        Detector instance from ``face_detector.py``.
    threshold : float | None
        Decision boundary on the primary score.
    pair_comparator : EmbeddingPairSVM | None
        If provided, decisions use SVM match probability instead of cosine.
    """

    DEFAULT_THRESHOLDS = {
        "facenet": 0.75,
        "arcface": 0.68,
        "vggface": 0.60,
    }
    DEFAULT_SVM_THRESHOLD = 0.50

    def __init__(
        self,
        embedder,
        detector=None,
        threshold: Optional[float] = None,
        pair_comparator: Optional[EmbeddingPairSVM] = None,
    ):
        self.embedder = embedder
        self.pair_comparator = pair_comparator

        default_threshold = (
            self.DEFAULT_SVM_THRESHOLD
            if pair_comparator is not None
            else self.DEFAULT_THRESHOLDS.get(embedder.name, 0.70)
        )
        self.threshold = default_threshold if threshold is None else threshold

        if detector is None:
            from face_detector import get_detector

            self.detector = get_detector("mtcnn")
        else:
            self.detector = detector

    @property
    def score_label(self) -> str:
        if self.pair_comparator is not None:
            return self.pair_comparator.score_label
        return "Cosine Similarity"

    @property
    def comparator_name(self) -> str:
        if self.pair_comparator is not None:
            return self.pair_comparator.name
        return "cosine"

    def verify(
        self,
        img1: Union[str, Path, np.ndarray],
        img2: Union[str, Path, np.ndarray],
        threshold: Optional[float] = None,
    ) -> VerificationResult:
        """Verify whether ``img1`` and ``img2`` show the same person."""
        thr = self.threshold if threshold is None else threshold

        emb1 = self._safe_embed(img1)
        emb2 = self._safe_embed(img2)

        if emb1 is None or emb2 is None:
            return VerificationResult(
                score=0.0,
                score_label=self.score_label,
                comparator_name=self.comparator_name,
                similarity=0.0,
                distance=1.0,
                is_same_person=False,
                threshold=thr,
                confidence=0.0,
                embedding1=emb1,
                embedding2=emb2,
            )

        return self.verify_embeddings(emb1, emb2, threshold=thr)

    def verify_embeddings(
        self,
        emb1: np.ndarray,
        emb2: np.ndarray,
        threshold: Optional[float] = None,
    ) -> VerificationResult:
        """Verify using pre-computed embeddings."""
        thr = self.threshold if threshold is None else threshold
        similarity = cosine_similarity(emb1, emb2)
        distance = 1.0 - similarity

        if self.pair_comparator is None:
            score = similarity
            is_same_person = similarity >= thr
            confidence = self._cosine_confidence(similarity, thr)
        else:
            score = self.pair_comparator.predict_proba(emb1, emb2)
            is_same_person = score >= thr
            confidence = score if is_same_person else (1.0 - score)

        return VerificationResult(
            score=float(score),
            score_label=self.score_label,
            comparator_name=self.comparator_name,
            similarity=float(similarity),
            distance=float(distance),
            is_same_person=bool(is_same_person),
            threshold=float(thr),
            confidence=float(confidence),
            embedding1=emb1,
            embedding2=emb2,
        )

    def set_threshold(self, threshold: float) -> None:
        """Update the decision threshold."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be in [0, 1]")
        self.threshold = threshold

    def _safe_embed(self, image) -> Optional[np.ndarray]:
        """Embed with graceful failure."""
        try:
            return self.embedder.embed_from_path(image, detector=self.detector)
        except Exception as exc:
            warnings.warn(f"Embedding failed: {exc}")
            return None

    @staticmethod
    def _cosine_confidence(similarity: float, threshold: float) -> float:
        """Map cosine similarity to a soft confidence score."""
        steepness = 10.0
        scaled = steepness * (similarity - threshold)
        return float(1.0 / (1.0 + np.exp(-scaled)))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    vec_a = np.asarray(a, dtype=np.float32).reshape(-1)
    vec_b = np.asarray(b, dtype=np.float32).reshape(-1)

    norm_a = np.linalg.norm(vec_a) + 1e-10
    norm_b = np.linalg.norm(vec_b) + 1e-10
    return float(np.clip(np.dot(vec_a, vec_b) / (norm_a * norm_b), -1.0, 1.0))


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine distance."""
    return 1.0 - cosine_similarity(a, b)


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(__file__))

    from embedder import get_embedder
    from face_detector import get_detector

    if len(sys.argv) < 3:
        print("Usage: python verifier.py <img1> <img2>")
        raise SystemExit(0)

    detector = get_detector("mtcnn")
    embedder = get_embedder("facenet")
    verifier = FaceVerifier(embedder, detector)

    print(verifier.verify(sys.argv[1], sys.argv[2]))
