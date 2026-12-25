"""Face detection and the alignment each recogniser expects."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from . import models

DETECT_SIDE = 1280
MIN_CONFIDENCE = 0.95

# Where ArcFace-family encoders expect the eyes, nose and mouth corners in a 112 px crop.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]
)


@dataclass(frozen=True)
class Face:
    box: tuple[float, float, float, float]
    landmarks: np.ndarray  # (5, 2): left eye, right eye, nose, mouth corners
    confidence: float

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def area(self) -> float:
        return self.width * self.height


def detect(img: Image.Image) -> list[Face]:
    """Every confident face, largest first, in full-resolution coordinates."""
    small = img.copy()
    small.thumbnail((DETECT_SIDE, DETECT_SIDE), Image.Resampling.BILINEAR)
    sx, sy = img.width / small.width, img.height / small.height
    with torch.inference_mode():
        boxes, probs, points = models.detector().detect(small, landmarks=True)
    if boxes is None:
        return []
    found = []
    for box, prob, pts in zip(boxes, probs, points, strict=True):
        if prob is None or prob < MIN_CONFIDENCE:
            continue
        x1, y1 = max(0.0, box[0] * sx), max(0.0, box[1] * sy)
        x2, y2 = min(img.width, box[2] * sx), min(img.height, box[3] * sy)
        if x2 - x1 < 24 or y2 - y1 < 24:
            continue
        found.append(Face((float(x1), float(y1), float(x2), float(y2)), np.asarray(pts, dtype=float) * [sx, sy], float(prob)))
    return sorted(found, key=lambda f: f.area, reverse=True)


# Alignments are 2x3 matrices taking output-crop pixels to image pixels.


def facenet_matrix(face: Face, size: int = 160, margin: int = 20) -> np.ndarray:
    x1, y1, x2, y2 = face.box
    mx, my = margin * (x2 - x1) / (size - margin) / 2, margin * (y2 - y1) / (size - margin) / 2
    return np.array([[(x2 - x1 + 2 * mx) / size, 0, x1 - mx], [0, (y2 - y1 + 2 * my) / size, y1 - my]])


def arcface_matrix(face: Face) -> np.ndarray:
    """Least-squares similarity transform (scale, rotation, shift) from template to photo."""
    src, dst = ARCFACE_TEMPLATE, face.landmarks
    a = np.zeros((10, 4))
    a[0::2] = np.c_[src[:, 0], -src[:, 1], np.ones(5), np.zeros(5)]
    a[1::2] = np.c_[src[:, 1], src[:, 0], np.zeros(5), np.ones(5)]
    s, r, tx, ty = np.linalg.lstsq(a, dst.reshape(-1), rcond=None)[0]
    return np.array([[s, -r, tx], [r, s, ty]])
