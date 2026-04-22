"""
backend_service.py
==================
Reusable service helpers for the face verification backend.

This layer keeps the existing verification pipeline intact and adds
small utilities for:
- normalising frontend model/detector labels,
- caching loaded verifiers,
- decoding uploads,
- returning detected face crops for the frontend.
"""

from __future__ import annotations

import base64
import io
import sys
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

warnings.filterwarnings("ignore")

APP_DIR = Path(__file__).parent
sys.path.insert(0, str(APP_DIR / "src"))

from data_loader import build_pairs, load_pairs, save_pairs
from embedder import get_embedder
from face_detector import get_detector
from pair_classifier import (
    EmbeddingPairSVM,
    build_or_load_pair_embeddings,
    train_or_load_svm_comparator,
)
from verifier import FaceVerifier, VerificationResult


MODEL_ALIASES = {
    "facenet": "facenet",
    "face net": "facenet",
    "FaceNet": "facenet",
    "arcface": "arcface",
    "ArcFace": "arcface",
    "vggface": "vggface",
    "vgg-face": "vggface",
    "VGG-Face": "vggface",
}

DETECTOR_ALIASES = {
    "mtcnn": "mtcnn",
    "MTCNN": "mtcnn",
    "MTCNN (recommended)": "mtcnn",
    "haar": "haar",
    "Haar": "haar",
    "Haar Cascade (fast)": "haar",
}


def normalize_model_name(model_name: str | None) -> str:
    if not model_name:
        return "facenet"
    return MODEL_ALIASES.get(model_name, MODEL_ALIASES.get(model_name.lower(), "facenet"))


def normalize_detector_name(detector_name: str | None) -> str:
    if not detector_name:
        return "mtcnn"
    return DETECTOR_ALIASES.get(
        detector_name,
        DETECTOR_ALIASES.get(detector_name.lower(), "mtcnn"),
    )


def normalize_threshold(value: float | str | None) -> float:
    if value is None or value == "":
        return 0.60

    threshold = float(value)
    if threshold > 1.0:
        threshold /= 100.0

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1, or 0 and 100.")
    return threshold


def find_lfw_root() -> Path | None:
    candidates = [
        APP_DIR / "data" / "lfw" / "lfw-deepfunneled",
        APP_DIR.parent / "lfw-deepfunneled",
        APP_DIR.parent / "data" / "lfw" / "lfw-deepfunneled",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue

        nested = candidate / "lfw-deepfunneled"
        if nested.exists() and any(child.is_dir() for child in nested.iterdir()):
            return nested

        if any(child.is_dir() for child in candidate.iterdir()):
            return candidate
    return None


@lru_cache(maxsize=6)
def load_verifier(model_key: str, detector_key: str) -> FaceVerifier:
    detector = get_detector(detector_key)
    embedder = get_embedder(model_key)

    output_dir = APP_DIR / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    comparator_path = output_dir / f"{model_key}_{detector_key}_app_svm.pkl"
    if comparator_path.exists():
        comparator = EmbeddingPairSVM.load(comparator_path)
        return FaceVerifier(embedder, detector, pair_comparator=comparator)

    lfw_root = find_lfw_root()
    if lfw_root is None:
        raise FileNotFoundError(
            "LFW dataset not found. Expected one of: "
            f"{APP_DIR / 'data' / 'lfw' / 'lfw-deepfunneled'} or "
            f"{APP_DIR.parent / 'lfw-deepfunneled'}"
        )

    pairs_csv = output_dir / f"{model_key}_{detector_key}_app_pairs.csv"
    if pairs_csv.exists():
        pairs_df = load_pairs(str(pairs_csv))
    else:
        pairs_df = build_pairs(lfw_root, n_pairs=300)
        save_pairs(pairs_df, str(pairs_csv))

    pair_cache = output_dir / f"cache_{model_key}_{detector_key}_app_pairs.pkl"
    pair_payload = build_or_load_pair_embeddings(
        pairs_df,
        embedder,
        detector,
        pair_cache,
    )
    comparator = train_or_load_svm_comparator(pair_payload, comparator_path)
    return FaceVerifier(embedder, detector, pair_comparator=comparator)


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as image:
        return np.array(image.convert("RGB"))


def image_to_data_url(image_array: np.ndarray | None) -> str | None:
    if image_array is None:
        return None

    image = Image.fromarray(np.asarray(image_array, dtype=np.uint8)).convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def detect_and_embed(
    image_array: np.ndarray,
    verifier: FaceVerifier,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    crop = verifier.detector.detect(image_array)
    if crop is None:
        return None, None

    try:
        embedding = verifier.embedder.embed(crop)
    except Exception as exc:
        warnings.warn(f"Embedding failed: {exc}")
        return crop, None

    return crop, embedding


def build_no_face_result(
    verifier: FaceVerifier,
    threshold: float,
    emb1: np.ndarray | None,
    emb2: np.ndarray | None,
) -> VerificationResult:
    return VerificationResult(
        score=0.0,
        score_label=verifier.score_label,
        comparator_name=verifier.comparator_name,
        similarity=0.0,
        distance=1.0,
        is_same_person=False,
        threshold=threshold,
        confidence=0.0,
        embedding1=emb1,
        embedding2=emb2,
    )


def run_verification(
    cnic_bytes: bytes,
    selfie_bytes: bytes,
    model_name: str | None = None,
    detector_name: str | None = None,
    threshold: float | str | None = None,
) -> dict[str, Any]:
    model_key = normalize_model_name(model_name)
    detector_key = normalize_detector_name(detector_name)
    normalized_threshold = normalize_threshold(threshold)

    verifier = load_verifier(model_key, detector_key)

    cnic_image = decode_image_bytes(cnic_bytes)
    selfie_image = decode_image_bytes(selfie_bytes)

    cnic_crop, cnic_embedding = detect_and_embed(cnic_image, verifier)
    selfie_crop, selfie_embedding = detect_and_embed(selfie_image, verifier)

    if cnic_embedding is None or selfie_embedding is None:
        result = build_no_face_result(
            verifier,
            normalized_threshold,
            cnic_embedding,
            selfie_embedding,
        )
    else:
        result = verifier.verify_embeddings(
            cnic_embedding,
            selfie_embedding,
            threshold=normalized_threshold,
        )

    return {
        "model": model_key,
        "detector": detector_key,
        "score": float(result.score),
        "scoreLabel": result.score_label,
        "comparatorName": result.comparator_name,
        "similarity": float(result.similarity),
        "distance": float(result.distance),
        "isSamePerson": bool(result.is_same_person),
        "threshold": float(result.threshold),
        "confidence": float(result.confidence),
        "cnicDetection": {
            "detected": cnic_crop is not None,
            "croppedDataUrl": image_to_data_url(cnic_crop),
        },
        "selfieDetection": {
            "detected": selfie_crop is not None,
            "croppedDataUrl": image_to_data_url(selfie_crop),
        },
    }
