"""Image quality and pixel-change measurements."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Structural similarity on brightness, Gaussian-windowed (Wang et al. 2004)."""
    x, y = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).astype(np.float32) for i in (a, b))
    blur = lambda t: cv2.GaussianBlur(t, (11, 11), 1.5)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    return float((((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))).mean())


def psnr(a: np.ndarray, b: np.ndarray) -> float | None:
    """Signal-to-noise ratio in dB. None when the images are identical (infinite)."""
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return None if mse == 0 else 10 * float(np.log10(255**2 / mse))


def match_size(img: Image.Image, reference: Image.Image) -> Image.Image:
    return img if img.size == reference.size else img.resize(reference.size, Image.Resampling.LANCZOS)


def compare(before: Image.Image, after: Image.Image, threshold: int = 5) -> dict:
    a, b = np.asarray(before.convert("RGB")), np.asarray(match_size(after, before).convert("RGB"))
    diff = cv2.absdiff(a, b)
    peak = diff.max(axis=2)
    over = peak > threshold
    noise = psnr(a, b)
    return {
        "width": before.width,
        "height": before.height,
        "resized": after.size != before.size,
        "identical": noise is None,
        "ssim": round(ssim(a, b), 4),
        "psnr": None if noise is None else round(noise, 1),
        "threshold": threshold,
        "changed_pixels": int(over.sum()),
        "total_pixels": int(over.size),
        "changed_percent": round(float(over.mean()) * 100, 2),
        "mean_change": round(float(diff.mean()), 3),
        "max_change": int(peak.max()),
        "channel_means": [round(float(diff[..., c].mean()), 3) for c in range(3)],
    }


def amplified_difference(before: Image.Image, after: Image.Image, gain: int = 10) -> Image.Image:
    """The change itself on black, multiplied so it can be seen."""
    a, b = np.asarray(before.convert("RGB")), np.asarray(match_size(after, before).convert("RGB"))
    return Image.fromarray(np.clip(cv2.absdiff(a, b).astype(np.int32) * gain, 0, 255).astype(np.uint8))


def change_map(before: Image.Image, after: Image.Image, threshold: int = 5) -> Image.Image:
    """A dimmed photo with pixels that got darker in blue and brighter in orange."""
    a, b = np.asarray(before.convert("RGB")), np.asarray(match_size(after, before).convert("RGB"))
    signed = b.astype(np.int16).sum(2) - a.astype(np.int16).sum(2)
    over = cv2.absdiff(a, b).max(axis=2) > threshold
    grey = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    out = np.repeat((grey * 0.45).astype(np.uint8)[..., None], 3, 2)
    out[over & (signed < 0)] = (64, 156, 255)
    out[over & (signed >= 0)] = (255, 149, 41)
    return Image.fromarray(out)
