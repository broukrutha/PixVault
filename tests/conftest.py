"""Shared fixtures: synthetic images and a tiny stand-in face model.

Nothing here downloads weights or touches the network. The stub detector
returns fixed boxes and the stub embedder is a small random CNN, so the
whole protection pipeline can be exercised in seconds on a CPU.
"""

from __future__ import annotations

import io
import os
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def make_face_image(width: int = 160, height: int = 128, seed: int = 0) -> Image.Image:
    """A textured background with a cartoon face. SYNTHETIC test image."""
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, size=(height, width, 3), dtype=np.uint8)
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    cx, cy = width // 2, height // 2
    draw.ellipse([cx - 40, cy - 50, cx + 40, cy + 50], fill=(224, 190, 160))
    draw.ellipse([cx - 25, cy - 20, cx - 10, cy - 8], fill=(40, 30, 20))
    draw.ellipse([cx + 10, cy - 20, cx + 25, cy - 8], fill=(40, 30, 20))
    draw.polygon([(cx, cy - 5), (cx - 7, cy + 12), (cx + 7, cy + 12)], fill=(200, 150, 130))
    draw.arc([cx - 18, cy + 15, cx + 18, cy + 35], start=0, end=180, fill=(150, 60, 60), width=3)
    return img


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def face_image() -> Image.Image:
    return make_face_image()


try:  # torch is optional for the pure image/hash tests
    import torch as _torch  # noqa: F401

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised only without torch
    HAS_TORCH = False


if HAS_TORCH:
    import torch
    import torch.nn as nn

    from pixvault.face import DetectedFace, FaceExtractor

    class StubEmbedder(nn.Module):
        """Tiny deterministic CNN: (N,3,S,S) -> (N,32)."""

        def __init__(self, seed: int = 0) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(seed)
            self.conv1 = nn.Conv2d(3, 8, 5, stride=2, padding=2)
            self.conv2 = nn.Conv2d(8, 16, 5, stride=2, padding=2)
            self.pool = nn.AdaptiveAvgPool2d(4)
            self.fc = nn.Linear(16 * 16, 32)
            for p in self.parameters():
                with torch.no_grad():
                    p.copy_(torch.randn(p.shape, generator=gen) * 0.3)
                p.requires_grad_(False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = torch.tanh(self.conv1(x))
            x = torch.tanh(self.conv2(x))
            return self.fc(self.pool(x).flatten(1))

    class StubDetector:
        """Returns the same faces for any image of the expected size."""

        def __init__(self, faces: list[DetectedFace]) -> None:
            self.faces = faces
            self.calls = 0

        def detect(self, image: Image.Image) -> list[DetectedFace]:
            self.calls += 1
            return [f for f in self.faces if f.box[2] <= image.width + 1 and f.box[3] <= image.height + 1]

    def face_at(x1: float, y1: float, x2: float, y2: float, prob: float = 0.99) -> DetectedFace:
        w, h = x2 - x1, y2 - y1
        landmarks = np.array(
            [
                [x1 + 0.3 * w, y1 + 0.38 * h],
                [x1 + 0.7 * w, y1 + 0.38 * h],
                [x1 + 0.5 * w, y1 + 0.55 * h],
                [x1 + 0.35 * w, y1 + 0.75 * h],
                [x1 + 0.65 * w, y1 + 0.75 * h],
            ],
            np.float32,
        )
        return DetectedFace(box=(x1, y1, x2, y2), prob=prob, landmarks=landmarks)

    def make_extractor(faces: list[DetectedFace] | None = None, seed: int = 0) -> FaceExtractor:
        faces = faces if faces is not None else [face_at(45, 20, 115, 108)]
        return FaceExtractor(
            detector=StubDetector(faces),
            embedder=StubEmbedder(seed),
            image_size=48,
            margin=6,
            name=f"stub-{seed}",
        )

    @pytest.fixture
    def stub_extractor() -> FaceExtractor:
        return make_extractor()

    @pytest.fixture(autouse=True)
    def _no_default_extractor(monkeypatch: pytest.MonkeyPatch) -> None:
        """Make any accidental use of the real (weights-downloading) model fail loudly."""
        import pixvault.face
        import pixvault.protectors.base
        import pixvault.service

        if os.environ.get("PIXVAULT_TEST_WEIGHTS") == "1":
            return

        def refuse(*_a: object, **_k: object) -> None:
            raise AssertionError("tests must inject a stub extractor")

        for module in (pixvault.face, pixvault.protectors.base, pixvault.service):
            monkeypatch.setattr(module, "get_default_extractor", refuse)
