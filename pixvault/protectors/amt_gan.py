"""
amt_gan.py
----------
Region-restricted targeted perturbation, inspired by AMT-GAN (Hu et al.,
"Protecting Facial Privacy: Generating Adversarial Identity Masks via
Style-robust Makeup Transfer", CVPR 2022).

AMT-GAN trains a GAN that transfers makeup from a reference photo so that
the made-up face is recognised as a chosen target identity. The changes sit
where makeup would (eyes, lips, cheeks) and look natural rather than noisy.

What is implemented here is much simpler and does NOT include a GAN or
makeup transfer: a targeted PGD perturbation whose budget is restricted to
eye, lip and cheek regions. Regions are placed from the detector's five
facial landmarks (fixed proportions of the crop are used only when no
landmarks are available). Expect it to be weaker than whole-face methods at
the same budget, because it changes fewer pixels.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from pixvault.protectors.attack import feather_mask, synthetic_target
from pixvault.protectors.base import AttackContext, BaseProtector


def _ellipse(h: int, w: int, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2 <= 1.0).astype(np.float32)


def makeup_region_mask(h: int, w: int, landmarks: np.ndarray | None) -> np.ndarray:
    """(H,W) float mask in [0,1] covering eyes, lips and cheeks."""
    mask = np.zeros((h, w), np.float32)
    if landmarks is not None and np.all(np.isfinite(landmarks)):
        left_eye, right_eye, nose, mouth_l, mouth_r = (np.asarray(p, np.float32) for p in landmarks)
        iod = float(np.linalg.norm(right_eye - left_eye)) or 0.3 * w
        for eye in (left_eye, right_eye):
            mask = np.maximum(mask, _ellipse(h, w, eye[0], eye[1] - 0.05 * iod, 0.38 * iod, 0.24 * iod))
        mouth = (mouth_l + mouth_r) / 2
        mouth_w = float(np.linalg.norm(mouth_r - mouth_l)) or 0.4 * iod
        mask = np.maximum(mask, _ellipse(h, w, mouth[0], mouth[1], 0.65 * mouth_w, 0.35 * mouth_w))
        for eye, corner in ((left_eye, mouth_l), (right_eye, mouth_r)):
            cheek = (eye + corner) / 2 + np.array([(corner[0] - nose[0]) * 0.4, 0.0], np.float32)
            mask = np.maximum(mask, 0.6 * _ellipse(h, w, cheek[0], cheek[1], 0.22 * iod, 0.18 * iod))
        sigma = max(1.0, 0.06 * iod)
    else:
        # Fallback: fixed proportions of an aligned face crop.
        def box(y0: float, y1: float, x0: float, x1: float, v: float = 1.0) -> None:
            mask[int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)] = v

        box(0.30, 0.42, 0.15, 0.42)  # left eye
        box(0.30, 0.42, 0.58, 0.85)  # right eye
        box(0.70, 0.82, 0.33, 0.67)  # lips
        box(0.50, 0.62, 0.10, 0.25, 0.6)  # cheeks
        box(0.50, 0.62, 0.75, 0.90, 0.6)
        sigma = max(1.0, 0.02 * w)
    return np.clip(gaussian_filter(mask, sigma), 0.0, 1.0)


class AMTGANProtector(BaseProtector):
    key = "amt_gan"
    name = "AMT-GAN-inspired region perturbation (no GAN)"

    def __init__(self, *args: object, target_cosine: float = -0.2, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.target_cosine = target_cosine

    def budget_map(self, height: int, width: int, ctx: AttackContext) -> torch.Tensor:
        region = torch.from_numpy(makeup_region_mask(height, width, ctx.landmarks)).view(1, 1, height, width)
        return feather_mask(height, width, self.feather) * region

    def prepare(self, x_orig: torch.Tensor, ctx: AttackContext) -> None:
        super().prepare(x_orig, ctx)
        ctx.cache["target"] = synthetic_target(ctx.cache["anchor"], self.target_cosine, ctx.generator)

    def loss(self, x_adv: torch.Tensor, ctx: AttackContext) -> torch.Tensor:
        return -self.cos_to(self.embed(x_adv), ctx.cache["target"]).mean()
