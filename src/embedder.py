"""
embedder.py
===========
Extracts fixed-length face embeddings (vectors) from face crops.

Supported backends
------------------
- ``"facenet"``  — InceptionResnet-V1 trained on VGGFace2 (facenet-pytorch)
- ``"arcface"``  — ResNet-100 trained on MS1MV3 (DeepFace wrapper)
- ``"deepface"`` — Convenience alias; uses DeepFace with VGG-Face

All embedders expose the same interface::

    embedder = get_embedder("facenet")
    vector   = embedder.embed(face_crop)       # np.ndarray, shape (512,)
    vector   = embedder.embed_from_path(path)  # convenience
"""

import numpy as np
from pathlib import Path
from typing import Union, Optional
from PIL import Image
import cv2
import warnings

# ── Type alias ────────────────────────────────────────────────────────────────
ImageInput = Union[str, Path, np.ndarray, Image.Image]


# ══════════════════════════════════════════════════════════════════════════════
#  Base class
# ══════════════════════════════════════════════════════════════════════════════
class FaceEmbedder:
    """Base: subclasses implement ``_extract(face_rgb)``."""

    name: str = "base"

    def embed(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        face_crop : np.ndarray
            RGB uint8 array, shape (H, W, 3).

        Returns
        -------
        np.ndarray
            L2-normalised embedding vector.
        """
        vec = self._extract(face_crop)
        return self._l2_normalise(vec)

    def embed_from_path(
        self,
        image_path: ImageInput,
        detector=None,
    ) -> Optional[np.ndarray]:
        """
        Full pipeline: load image → detect face → embed.

        Parameters
        ----------
        image_path : str | Path | ndarray | PIL.Image
        detector   : FaceDetector | None
            If None, a default MTCNNDetector is created on first call.

        Returns
        -------
        np.ndarray | None
            None if no face is detected.
        """
        if detector is None:
            if not hasattr(self, "_default_detector"):
                from face_detector import get_detector
                self._default_detector = get_detector("mtcnn")
            detector = self._default_detector

        crop = detector.detect(image_path)
        if crop is None:
            warnings.warn(f"No face detected in {image_path}")
            return None
        return self.embed(crop)

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _extract(self, face_rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _l2_normalise(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-10)


# ══════════════════════════════════════════════════════════════════════════════
#  FaceNet  (facenet-pytorch, InceptionResnet-V1)
# ══════════════════════════════════════════════════════════════════════════════
class FaceNetEmbedder(FaceEmbedder):
    """
    512-d embeddings from InceptionResnet-V1 (VGGFace2 weights).
    Requires:  pip install facenet-pytorch torch torchvision
    """

    name = "facenet"

    def __init__(self, device: str = "cpu"):
        try:
            import torch
            from facenet_pytorch import InceptionResnetV1
        except ImportError:
            raise ImportError(
                "facenet-pytorch is required.\n"
                "Install:  pip install facenet-pytorch torch torchvision"
            )

        self._device = device
        self._model  = (
            InceptionResnetV1(pretrained="vggface2")
            .eval()
            .to(device)
        )
        self._torch = __import__("torch")

    def _extract(self, face_rgb: np.ndarray) -> np.ndarray:
        import torch

        # Resize to 160×160 if needed
        if face_rgb.shape[:2] != (160, 160):
            face_rgb = cv2.resize(face_rgb, (160, 160))

        # HWC uint8 → CHW float32 normalised to [-1, 1]
        tensor = (
            self._torch.tensor(face_rgb, dtype=self._torch.float32)
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 127.5 - 1.0
        ).to(self._device)

        with self._torch.no_grad():
            embedding = self._model(tensor)

        return embedding.squeeze(0).cpu().numpy()


# ══════════════════════════════════════════════════════════════════════════════
#  ArcFace  (via DeepFace + tf)
# ══════════════════════════════════════════════════════════════════════════════
class ArcFaceEmbedder(FaceEmbedder):
    """
    512-d ArcFace embeddings via the DeepFace library.
    Requires:  pip install deepface tensorflow
    """

    name = "arcface"

    def __init__(self):
        try:
            from deepface import DeepFace
            self._DeepFace = DeepFace
        except ImportError:
            raise ImportError(
                "DeepFace is required.\n"
                "Install:  pip install deepface tensorflow"
            )

        # Trigger model weight download on init
        print("Initialising ArcFace model (first run downloads weights)…")
        _ = self._DeepFace.build_model("ArcFace")

    def _extract(self, face_rgb: np.ndarray) -> np.ndarray:
        # DeepFace expects a BGR numpy array or a file path
        bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
        result = self._DeepFace.represent(
            img_path       = bgr,
            model_name     = "ArcFace",
            enforce_detection = False,   # crop already done upstream
            detector_backend  = "skip",
        )
        return np.array(result[0]["embedding"])


# ══════════════════════════════════════════════════════════════════════════════
#  VGG-Face (via DeepFace) — lightweight comparison baseline
# ══════════════════════════════════════════════════════════════════════════════
class VGGFaceEmbedder(FaceEmbedder):
    """
    2622-d VGG-Face embeddings via DeepFace (fast baseline).
    """

    name = "vggface"

    def __init__(self):
        try:
            from deepface import DeepFace
            self._DeepFace = DeepFace
        except ImportError:
            raise ImportError("Install:  pip install deepface tensorflow")

        print("Initialising VGG-Face model…")
        _ = self._DeepFace.build_model("VGG-Face")

    def _extract(self, face_rgb: np.ndarray) -> np.ndarray:
        bgr    = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
        result = self._DeepFace.represent(
            img_path          = bgr,
            model_name        = "VGG-Face",
            enforce_detection = False,
            detector_backend  = "skip",
        )
        return np.array(result[0]["embedding"])


# ══════════════════════════════════════════════════════════════════════════════
#  Factory
# ══════════════════════════════════════════════════════════════════════════════
def get_embedder(model_name: str = "facenet", **kwargs) -> FaceEmbedder:
    """
    Instantiate an embedder by name.

    Parameters
    ----------
    model_name : str
        ``"facenet"`` | ``"arcface"`` | ``"vggface"``
    """
    model_name = model_name.lower()
    registry   = {
        "facenet":  FaceNetEmbedder,
        "arcface":  ArcFaceEmbedder,
        "vggface":  VGGFaceEmbedder,
    }
    if model_name not in registry:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from: {list(registry)}"
        )
    return registry[model_name](**kwargs)


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(__file__))

    from face_detector import get_detector

    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path is None:
        print("Usage: python embedder.py <image_path>")
        raise SystemExit(0)

    det = get_detector("mtcnn")
    for model in ("facenet",):          # extend to "arcface" if TF installed
        emb     = get_embedder(model)
        vector  = emb.embed_from_path(path, detector=det)
        if vector is not None:
            print(f"[{model}] embedding shape={vector.shape}  "
                  f"norm={np.linalg.norm(vector):.4f}")
        else:
            print(f"[{model}] no face / embedding")
