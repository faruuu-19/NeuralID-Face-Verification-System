"""
app.py - Streamlit Face Verification UI
=======================================
Simulates a CNIC vs selfie verification flow.

The UI uses a learned SVM comparator on top of deep face embeddings.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import streamlit as st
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
from verifier import FaceVerifier


st.set_page_config(
    page_title="Face Verification System",
    page_icon="ID",
    layout="wide",
)

st.markdown(
    """
<style>
    .big-title   { font-size:2.2rem; font-weight:700; color:#1f4e79; }
    .sub-title   { font-size:1rem; color:#555; margin-bottom:1.5rem; }
    .result-same { background:#d4edda; border-left:6px solid #28a745;
                   padding:1rem 1.5rem; border-radius:8px; font-size:1.2rem; font-weight:600; }
    .result-diff { background:#f8d7da; border-left:6px solid #dc3545;
                   padding:1rem 1.5rem; border-radius:8px; font-size:1.2rem; font-weight:600; }
    .stProgress > div > div { background-color: #1f4e79 !important; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="big-title">Face Verification System</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="sub-title">CNIC (ID Document) vs Live Selfie - '
    "AI-powered biometric identity verification</p>",
    unsafe_allow_html=True,
)
st.divider()


MODEL_MAP = {"FaceNet": "facenet", "ArcFace": "arcface", "VGG-Face": "vggface"}
DETECTOR_MAP = {"MTCNN (recommended)": "mtcnn", "Haar Cascade (fast)": "haar"}


def find_lfw_root() -> Path | None:
    candidates = [
        APP_DIR / "data" / "lfw" / "lfw-deepfunneled",
        APP_DIR.parent / "lfw-deepfunneled",
        APP_DIR.parent / "data" / "lfw" / "lfw-deepfunneled",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue

        # Handle archives extracted as lfw-deepfunneled/lfw-deepfunneled/*
        nested = candidate / "lfw-deepfunneled"
        if nested.exists() and any(child.is_dir() for child in nested.iterdir()):
            return nested

        if any(child.is_dir() for child in candidate.iterdir()):
            return candidate
    return None


@st.cache_resource(show_spinner="Loading embedding model and SVM comparator...")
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


with st.sidebar:
    st.header("Settings")

    model_choice = st.selectbox(
        "Embedding Model",
        ["FaceNet", "ArcFace", "VGG-Face"],
        index=0,
        help="FaceNet is faster; ArcFace is usually stronger.",
    )
    detector_choice = st.selectbox(
        "Face Detector",
        ["MTCNN (recommended)", "Haar Cascade (fast)"],
        index=0,
    )
    threshold = st.slider(
        "Match Probability Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help=(
            "Predicted match probability >= threshold means same person.\n\n"
            "Higher threshold = stricter checks\n"
            "Lower threshold = easier acceptance"
        ),
    )

    st.divider()
    st.markdown("**Threshold Guide**")
    st.markdown("Strict: 0.75 - 0.90")
    st.markdown("Balanced: 0.50 - 0.75")
    st.markdown("Relaxed: 0.35 - 0.50")

    st.divider()
    st.caption("SVM Pair Feature")
    st.latex(r"f(e_1, e_2) = [|e_1 - e_2|,\ e_1 \odot e_2]")


model_key = MODEL_MAP[model_choice]
detector_key = DETECTOR_MAP[detector_choice]

verifier = None
verifier_error = None
try:
    verifier = load_verifier(model_key, detector_key)
    verifier.set_threshold(threshold)
except Exception as exc:
    verifier_error = str(exc)

if verifier_error:
    st.warning(verifier_error)


col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("CNIC / ID Document Photo")
    cnic_file = st.file_uploader(
        "Upload the ID card photo",
        type=["jpg", "jpeg", "png"],
        key="cnic",
    )
    if cnic_file:
        st.image(cnic_file, caption="CNIC Photo", use_container_width=True)

with col2:
    st.subheader("Live Selfie")
    selfie_file = st.file_uploader(
        "Upload the selfie",
        type=["jpg", "jpeg", "png"],
        key="selfie",
    )
    if selfie_file:
        st.image(selfie_file, caption="Selfie", use_container_width=True)


st.divider()
verify_btn = st.button(
    "Verify Identity",
    use_container_width=True,
    type="primary",
    disabled=not (cnic_file and selfie_file and verifier is not None),
)

if verify_btn and cnic_file and selfie_file and verifier is not None:
    with st.spinner("Detecting faces, extracting embeddings, and scoring the pair..."):
        cnic_img = Image.open(cnic_file).convert("RGB")
        selfie_img = Image.open(selfie_file).convert("RGB")
        result = verifier.verify(np.array(cnic_img), np.array(selfie_img))

    st.divider()
    st.subheader("Verification Result")

    if result.embedding1 is None or result.embedding2 is None:
        st.error(
            "Face not detected in one or both images. Please upload clearer, "
            "front-facing photos."
        )
    else:
        if result.is_same_person:
            st.markdown(
                '<div class="result-same">SAME PERSON - Identity Verified</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="result-diff">DIFFERENT PERSON - Identity Mismatch</div>',
                unsafe_allow_html=True,
            )

        st.write("")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric(result.score_label, f"{result.score:.4f}")
        with m2:
            st.metric("Raw Cosine Similarity", f"{result.similarity:.4f}")
        with m3:
            st.metric("Confidence", f"{result.confidence:.2%}")
        with m4:
            st.metric("Threshold Used", f"{result.threshold:.4f}")

        st.write("")
        st.markdown("**Match Probability**")
        st.progress(float(np.clip(result.score, 0, 1)))
        threshold_pct = int(result.threshold * 100)
        st.markdown(
            f"<small>0 -------- {threshold_pct}% (threshold) -------- 100%</small>",
            unsafe_allow_html=True,
        )

        with st.expander("How does this work?"):
            st.markdown(
                f"""
**Pipeline summary**

1. **Face Detection** ({detector_choice}) finds the main face in each image.
2. **Embedding Extraction** ({model_choice}) converts each face crop into a deep feature vector.
3. **Pair Feature Construction** builds a comparison vector using absolute difference and element-wise product.
4. **SVM Comparator** predicts a match probability from that pair feature.
5. **Decision** marks the pair as a match if the probability is at least **{result.threshold:.4f}**.

**Current result**

- SVM match probability: **{result.score:.4f}**
- Raw cosine similarity: **{result.similarity:.4f}**
- Verdict: **{"Same person" if result.is_same_person else "Different people"}**
"""
            )


st.divider()
st.caption(
    "Face Verification System - Deep embeddings with an SVM pair comparator - "
    "For academic use only"
)
