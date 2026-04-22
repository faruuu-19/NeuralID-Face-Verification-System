"""
face_detector.py
================
Detects and crops the primary face from an image using either
OpenCV's Haar-cascade (lightweight) or MTCNN (deep-learning, more accurate).
Returns a standardised 160×160 RGB crop ready for embedding extraction.
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, Union
import warnings

# ── Constants ──────────────────────────────────────────────────────────────────
TARGET_SIZE  = (160, 160)          # FaceNet/ArcFace standard input
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ══════════════════════════════════════════════════════════════════════════════
#  Base class
# ══════════════════════════════════════════════════════════════════════════════
class FaceDetector:
    """Abstract base — all detectors expose the same ``detect()`` interface."""

    def detect(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        return_landmarks: bool = False,
    ) -> Optional[np.ndarray]:
        """
        Detect the largest face in *image* and return a cropped, resized
        RGB numpy array of shape (H, W, 3).  Returns **None** when no face
        is found.
        """
        raise NotImplementedError

    # ── Shared helpers ────────────────────────────────────────────────────────
    @staticmethod
    def _load_image(image: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """Normalise any input type to an RGB uint8 numpy array."""
        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image))
            if bgr is None:
                raise FileNotFoundError(f"Cannot read image: {image}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if isinstance(image, Image.Image):
            return np.array(image.convert("RGB"))
        if isinstance(image, np.ndarray):
            if image.ndim == 2:                        # grayscale → RGB
                return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            if image.shape[2] == 4:                    # RGBA → RGB
                return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            return image
        raise TypeError(f"Unsupported image type: {type(image)}")

    @staticmethod
    def _crop_and_resize(
        rgb: np.ndarray,
        x: int, y: int, w: int, h: int,
        margin: float = 0.20,
    ) -> np.ndarray:
        """
        Crop a detected face box (with optional margin) and resize to
        TARGET_SIZE.  The margin is expressed as a fraction of the box
        dimension and helps include forehead / chin.
        """
        H, W = rgb.shape[:2]
        mx   = int(w * margin)
        my   = int(h * margin)
        x1   = max(0, x - mx)
        y1   = max(0, y - my)
        x2   = min(W, x + w + mx)
        y2   = min(H, y + h + my)
        crop = rgb[y1:y2, x1:x2]
        return cv2.resize(crop, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)


# ══════════════════════════════════════════════════════════════════════════════
#  OpenCV Haar-cascade detector (fast, no extra deps)
# ══════════════════════════════════════════════════════════════════════════════
class HaarDetector(FaceDetector):
    """
    Lightweight detector using OpenCV Haar cascades.
    Fast but less robust under extreme poses / lighting.
    """

    def __init__(self, min_neighbors: int = 5, scale_factor: float = 1.1):
        self._cascade = cv2.CascadeClassifier(CASCADE_PATH)
        self._min_neighbors = min_neighbors
        self._scale_factor  = scale_factor

    def detect(self, image, return_landmarks=False) -> Optional[np.ndarray]:
        rgb  = self._load_image(image)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor  = self._scale_factor,
            minNeighbors = self._min_neighbors,
            minSize      = (30, 30),
        )

        if len(faces) == 0:
            return None

        # Choose the largest detected face
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        return self._crop_and_resize(rgb, x, y, w, h)


# ══════════════════════════════════════════════════════════════════════════════
#  MTCNN detector (deep-learning, better accuracy)
# ══════════════════════════════════════════════════════════════════════════════
class MTCNNDetector(FaceDetector):
    """
    Deep-learning detector via facenet-pytorch's MTCNN.
    Handles wider pose / lighting variation than Haar.
    Requires:  pip install facenet-pytorch
    """

    def __init__(self, device: str = "cpu", keep_all: bool = False):
        try:
            from facenet_pytorch import MTCNN
            self._mtcnn = MTCNN(
                image_size  = TARGET_SIZE[0],
                margin      = 14,
                min_face_size = 20,
                keep_all    = keep_all,
                device      = device,
                post_process = False,
            )
        except ImportError:
            raise ImportError(
                "facenet-pytorch is required for MTCNNDetector.\n"
                "Install it with:  pip install facenet-pytorch"
            )

    def detect(self, image, return_landmarks=False) -> Optional[np.ndarray]:
        rgb = self._load_image(image)
        pil = Image.fromarray(rgb)

        # MTCNN returns a float32 tensor [3, H, W] in [0, 255]
        face_tensor = self._mtcnn(pil)

        if face_tensor is None:
            return None

        # Convert tensor → uint8 numpy [H, W, 3]
        face_np = face_tensor.permute(1, 2, 0).numpy().astype(np.uint8)
        return cv2.resize(face_np, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)


# ══════════════════════════════════════════════════════════════════════════════
#  Factory
# ══════════════════════════════════════════════════════════════════════════════
def get_detector(backend: str = "mtcnn", **kwargs) -> FaceDetector:
    """
    Return a detector by name.

    Parameters
    ----------
    backend : str
        ``"haar"`` — OpenCV Haar cascade (fast, no extra dep)
        ``"mtcnn"`` — MTCNN deep-learning (recommended)
    """
    backend = backend.lower()
    if backend == "haar":
        return HaarDetector(**kwargs)
    if backend in ("mtcnn", "deepface"):
        return MTCNNDetector(**kwargs)
    raise ValueError(f"Unknown detector backend: {backend!r}")


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path is None:
        print("Usage: python face_detector.py <image_path>")
        raise SystemExit(0)

    for backend in ("haar", "mtcnn"):
        det  = get_detector(backend)
        crop = det.detect(path)
        if crop is not None:
            out = f"/tmp/face_{backend}.jpg"
            cv2.imwrite(out, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
            print(f"[{backend}] face saved to {out}")
        else:
            print(f"[{backend}] no face detected")
