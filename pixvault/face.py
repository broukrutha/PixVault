"""
face.py
-------
Face detection, the face crop geometry, and face embeddings.

The default backend is facenet-pytorch: MTCNN for detection (Zhang et al.,
2016) and InceptionResnetV1 trained on VGGFace2 for 512-d embeddings
(Schroff et al., FaceNet, 2015). Both are injectable, so tests and other
models can plug in without downloading weights.

Two embedding paths exist on purpose:

* :meth:`FaceExtractor.embed_crop_tensor` is differentiable. The protectors
  optimise through it: crop (any size) -> antialiased resize to 160x160 ->
  standardise -> model.
* :meth:`FaceExtractor.embed_image` is what a third party would run: detect
  faces again on the (possibly protected) image, crop with PIL and embed. The
  reports and the evaluation use this path, so a protection is never scored
  by the same code it was optimised against.

Loading the pretrained weights safely
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
facenet-pytorch ships its weights as legacy pickles. PyTorch >= 2.6 refuses
to load those by default (``weights_only=True``) because unpickling can run
arbitrary code. Rather than turning that protection off globally, PixVault
allows the legacy loader only for files whose SHA-256 matches the published
facenet-pytorch weights listed in :data:`TRUSTED_WEIGHT_SHA256`. Any other file
is loaded with ``weights_only=True``.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

import numpy as np
from PIL import Image

TRUSTED_WEIGHT_SHA256: dict[str, str] = {
    "a2a71925e0b9996a42f63e47efc1ca19043e69558b5c523b978d611dfae49c8f": "MTCNN P-Net (pnet.pt)",
    "bbb937de72efc9ef83b186c49f5f558467a1d7e3453a8ece0d71a886633f6a86": "MTCNN R-Net (rnet.pt)",
    "165bfbe42940416ccfb977545cf0e976d5bf321f67083ae2aaaa5c764280118d": "MTCNN O-Net (onet.pt)",
    "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b": (
        "InceptionResnetV1 VGGFace2 (20180402-114759-vggface2.pt)"
    ),
    "7a67afdbbc995fce5e10128675e318799a70698c2f433ba75dd7eb9a2f096e7d": (
        "InceptionResnetV1 CASIA-WebFace (20180408-102900-casia-webface.pt)"
    ),
}

DEFAULT_IMAGE_SIZE = 160
DEFAULT_MARGIN = 20
DEFAULT_MIN_PROB = 0.90

_LOAD_LOCK = threading.Lock()


def _sha256_of(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextlib.contextmanager
def hash_pinned_torch_load() -> Iterator[None]:
    """Temporarily allow legacy-pickle loading, but only for pinned weight files."""
    import torch

    original = torch.load

    def guarded_load(f: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(f, (str, os.PathLike)) and _sha256_of(f) in TRUSTED_WEIGHT_SHA256:
            kwargs["weights_only"] = False
        else:
            kwargs.setdefault("weights_only", True)
        return original(f, *args, **kwargs)

    with _LOAD_LOCK:
        torch.load = guarded_load
        try:
            yield
        finally:
            torch.load = original


# ── detection ───────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class DetectedFace:
    """A face found by a detector, in original-image pixel coordinates."""

    box: tuple[float, float, float, float]
    prob: float
    landmarks: np.ndarray | None = field(default=None, compare=False)
    """(5, 2) points: left eye, right eye, nose, left and right mouth corner."""

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class FaceDetector(Protocol):
    def detect(self, image: Image.Image) -> list[DetectedFace]: ...


class MTCNNDetector:
    """facenet-pytorch MTCNN, returning every face with its 5 landmarks."""

    def __init__(self, device: str = "cpu", min_face_size: int = 20) -> None:
        from facenet_pytorch import MTCNN

        with hash_pinned_torch_load():
            self._mtcnn = MTCNN(
                keep_all=True,
                min_face_size=min_face_size,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                post_process=False,
                device=device,
            )

    def detect(self, image: Image.Image) -> list[DetectedFace]:
        boxes, probs, points = self._mtcnn.detect(image.convert("RGB"), landmarks=True)
        if boxes is None:
            return []
        faces = [
            DetectedFace(
                box=tuple(float(v) for v in box[:4]),
                prob=float(prob),
                landmarks=None if pts is None else np.asarray(pts, dtype=np.float32),
            )
            for box, prob, pts in zip(boxes, probs, points)
            if prob is not None
        ]
        return sorted(faces, key=lambda f: (f.prob, f.area), reverse=True)


def load_facenet(pretrained: str = "vggface2", device: str = "cpu") -> Any:
    """InceptionResnetV1 in eval mode with frozen parameters."""
    from facenet_pytorch import InceptionResnetV1

    with hash_pinned_torch_load():
        model = InceptionResnetV1(pretrained=pretrained).eval().to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


# ── geometry ────────────────────────────────────────────────────────────────
def face_region(
    box: Sequence[float],
    width: int,
    height: int,
    image_size: int = DEFAULT_IMAGE_SIZE,
    margin: int = DEFAULT_MARGIN,
) -> tuple[int, int, int, int]:
    """Crop box used to align a face, matching facenet-pytorch's ``extract_face``.

    ``margin`` is in pixels of the final ``image_size`` crop, so it scales with
    the face. The returned box is clipped to the image and is never empty.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    mx = margin * (x2 - x1) / (image_size - margin)
    my = margin * (y2 - y1) / (image_size - margin)
    left = int(max(x1 - mx / 2, 0))
    top = int(max(y1 - my / 2, 0))
    right = int(min(x2 + mx / 2, width))
    bottom = int(min(y2 + my / 2, height))
    right = max(right, min(left + 1, width))
    bottom = max(bottom, min(top + 1, height))
    left = min(left, right - 1)
    top = min(top, bottom - 1)
    return left, top, right, bottom


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def standardize(x01: Any) -> Any:
    """facenet-pytorch ``fixed_image_standardization`` for inputs in [0, 1]."""
    return (x01 * 255.0 - 127.5) / 128.0


# ── extractor ───────────────────────────────────────────────────────────────
class FaceExtractor:
    """Detects faces and turns face crops into unit-length embeddings."""

    def __init__(
        self,
        device: str = "cpu",
        *,
        detector: FaceDetector | None = None,
        embedder: Any = None,
        image_size: int = DEFAULT_IMAGE_SIZE,
        margin: int = DEFAULT_MARGIN,
        min_prob: float = DEFAULT_MIN_PROB,
        pretrained: str = "vggface2",
        name: str | None = None,
    ) -> None:
        self.device = device
        self.image_size = image_size
        self.margin = margin
        self.min_prob = min_prob
        self.detector = detector if detector is not None else MTCNNDetector(device=device)
        self.embedder = embedder if embedder is not None else load_facenet(pretrained, device)
        self.name = name or (f"facenet-{pretrained}" if embedder is None else type(embedder).__name__)

    # Older code called the embedding network ``resnet``.
    @property
    def resnet(self) -> Any:
        return self.embedder

    # detection ---------------------------------------------------------------
    def detect_faces(self, image: Image.Image) -> list[DetectedFace]:
        """Faces at or above ``min_prob``, most confident first."""
        return [f for f in self.detector.detect(image) if f.prob >= self.min_prob]

    def region(self, face: DetectedFace, width: int, height: int) -> tuple[int, int, int, int]:
        return face_region(face.box, width, height, self.image_size, self.margin)

    # embeddings --------------------------------------------------------------
    def embed_crop_tensor(self, crops01: Any) -> Any:
        """Differentiable: (N,3,H,W) crops in [0,1] -> (N,D) unit embeddings."""
        import torch
        import torch.nn.functional as F

        if crops01.dim() == 3:
            crops01 = crops01.unsqueeze(0)
        size = (self.image_size, self.image_size)
        if tuple(crops01.shape[-2:]) != size:
            crops01 = F.interpolate(
                crops01, size=size, mode="bilinear", align_corners=False, antialias=True
            )
        return self.embed_aligned(crops01.clamp(0.0, 1.0))

    def embed_aligned(self, aligned01: Any) -> Any:
        """Differentiable: (N,3,S,S) aligned faces in [0,1] -> (N,D) unit embeddings."""
        import torch.nn.functional as F

        emb = self.embedder(standardize(aligned01))
        return F.normalize(emb, dim=1)

    def embed_face(self, image: Image.Image, face: DetectedFace) -> np.ndarray:
        """Third-party path: PIL crop + bilinear resize, no gradients."""
        import torch

        region = self.region(face, image.width, image.height)
        crop = image.convert("RGB").crop(region).resize(
            (self.image_size, self.image_size), Image.BILINEAR
        )
        x = torch.from_numpy(np.asarray(crop, dtype=np.float32) / 255.0).permute(2, 0, 1)
        with torch.no_grad():
            emb = self.embed_aligned(x.unsqueeze(0).to(self.device))
        return emb.squeeze(0).cpu().numpy()

    def embed_image(self, image: Image.Image) -> list[tuple[DetectedFace, np.ndarray]]:
        """Detect every face in ``image`` and embed each one."""
        return [(face, self.embed_face(image, face)) for face in self.detect_faces(image)]

    def get_embedding(self, image: Image.Image) -> np.ndarray | None:
        """Embedding of the most confident face, or ``None`` if there is no face."""
        faces = self.detect_faces(image)
        return self.embed_face(image, faces[0]) if faces else None

    # helpers kept for older callers -----------------------------------------
    @staticmethod
    def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
        from pixvault.metrics import cosine_similarity

        value = cosine_similarity(emb1, emb2)
        return 0.0 if value is None else value

    @staticmethod
    def euclidean_distance(emb1: np.ndarray, emb2: np.ndarray) -> float:
        return float(np.linalg.norm(np.asarray(emb1) - np.asarray(emb2)))


def match_face(
    reference: DetectedFace, candidates: Sequence[tuple[DetectedFace, np.ndarray]], min_iou: float = 0.3
) -> tuple[DetectedFace, np.ndarray] | None:
    """The candidate whose box overlaps ``reference`` most (IoU >= ``min_iou``)."""
    best, best_iou = None, min_iou
    for face, emb in candidates:
        iou = box_iou(reference.box, face.box)
        if iou >= best_iou:
            best, best_iou = (face, emb), iou
    return best


@lru_cache(maxsize=4)
def get_default_extractor(device: str = "cpu", pretrained: str = "vggface2") -> FaceExtractor:
    """Process-wide cached extractor, so weights are loaded once, not per request."""
    return FaceExtractor(device=device, pretrained=pretrained)
