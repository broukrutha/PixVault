"""
metrics.py
----------
Image-quality and embedding metrics, plus the text report shown in the UIs.

Quality: PSNR, SSIM, L-infinity and mean absolute change, all on 0-255 pixels.
Protection: cosine similarity between the face embedding of the original and
of the protected image, as measured by a face-recognition model.

Reading the numbers honestly
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* PSNR over the whole photo looks better than the face alone, because the
  background is untouched. The report gives both.
* "Below threshold" means *this* model, with *this* threshold, would not match
  the protected face to the original. It says nothing certain about other
  models (commercial APIs, newer architectures). See ``evaluation.py`` for
  robustness and held-out-model checks.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

DEFAULT_MATCH_THRESHOLD = 0.40
"""Cosine similarity above which two faces are treated as the same person.

0.40 equals a squared L2 distance of 1.2 between unit-length embeddings, a
rough default for FaceNet-style models. It has NOT been calibrated on a
benchmark in this project: tune it for your model and data, and prefer the
raw cosine numbers when comparing methods. (Earlier versions used 0.7, which
called a face "protected" while a typical verifier would still match it.)"""


def _as_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return arr


def _luma(arr: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma, as float64 in 0-255."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    return arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114


def compute_ssim(original: np.ndarray, protected: np.ndarray) -> float:
    """Structural similarity of the luma channel, in [-1, 1] (1 = identical)."""
    a, b = _luma(_as_uint8(original)), _luma(_as_uint8(protected))
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    side = min(a.shape[:2])
    if side < 3:
        return 1.0 if np.array_equal(a, b) else 0.0
    win = min(7, side if side % 2 == 1 else side - 1)
    return round(float(structural_similarity(a, b, data_range=255.0, win_size=win)), 4)


def compute_psnr(original: np.ndarray, protected: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB. ``math.inf`` for identical images."""
    a, b = _as_uint8(original), _as_uint8(protected)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    if np.array_equal(a, b):
        return math.inf
    return round(float(peak_signal_noise_ratio(a, b, data_range=255)), 2)


def compute_mean_abs_change(original: np.ndarray, protected: np.ndarray) -> float:
    """Mean absolute per-channel change, in 0-255 units."""
    diff = np.abs(np.asarray(original, np.float32) - np.asarray(protected, np.float32))
    return round(float(diff.mean()), 4)


# Old name kept for callers; it always measured mean *absolute* change.
compute_l2_perturbation = compute_mean_abs_change


def compute_linf(original: np.ndarray, protected: np.ndarray) -> int:
    """Largest per-channel change, in 0-255 units (the L-infinity norm)."""
    diff = np.abs(np.asarray(original, np.int16) - np.asarray(protected, np.int16))
    return int(diff.max()) if diff.size else 0


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return None
    return float(np.dot(a, b) / (na * nb))


def compute_embedding_shift(orig_emb: np.ndarray | None, prot_emb: np.ndarray | None) -> dict[str, Any]:
    """How far the face embedding moved. Lower cosine = stronger protection."""
    cos = cosine_similarity(orig_emb, prot_emb)
    if cos is None:
        return {"cosine_similarity": None, "euclidean_distance": None, "shift_percentage": None}
    a = np.asarray(orig_emb, np.float64).ravel()
    b = np.asarray(prot_emb, np.float64).ravel()
    dist = float(np.linalg.norm(a - b))
    return {
        "cosine_similarity": round(cos, 4),
        "euclidean_distance": round(dist, 4),
        "shift_percentage": round(dist / (np.linalg.norm(a) + 1e-12) * 100.0, 2),
    }


def protection_success(cosine: float | None, threshold: float = DEFAULT_MATCH_THRESHOLD) -> bool:
    """True if the surrogate model would *not* match the two faces."""
    return cosine is not None and cosine < threshold


def quality_metrics(original: np.ndarray, protected: np.ndarray) -> dict[str, Any]:
    return {
        "ssim": compute_ssim(original, protected),
        "psnr_db": compute_psnr(original, protected),
        "mean_pixel_change": compute_mean_abs_change(original, protected),
        "linf": compute_linf(original, protected),
    }


def full_report(
    original_arr: np.ndarray,
    protected_arr: np.ndarray,
    orig_emb: np.ndarray | None,
    prot_emb: np.ndarray | None,
    method: str = "Unknown",
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    face_box: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Quality + protection report for one original/protected pair."""
    emb = compute_embedding_shift(orig_emb, prot_emb)
    cos = emb["cosine_similarity"]
    below = protection_success(cos, threshold)
    if cos is None:
        verdict = "NO FACE MEASURED (no face found in one of the images)"
    elif below:
        verdict = f"BELOW MATCH THRESHOLD for the surrogate model (cos {cos:.3f} < {threshold})"
    else:
        verdict = f"STILL MATCHES on the surrogate model (cos {cos:.3f} >= {threshold})"

    report: dict[str, Any] = {
        "method": method,
        "image_quality": quality_metrics(original_arr, protected_arr),
        "protection": {
            "original_vs_protected_cosine": cos,
            "embedding_euclidean_shift": emb["euclidean_distance"],
            "embedding_shift_percent": emb["shift_percentage"],
            "match_threshold": threshold,
            "below_match_threshold": below,
            # Kept for older callers; means the same as below_match_threshold.
            "face_recognition_fooled": below,
            "protection_accuracy": verdict,
        },
    }
    if face_box is not None:
        x1, y1, x2, y2 = (int(v) for v in face_box)
        report["face_region_quality"] = quality_metrics(
            np.asarray(original_arr)[y1:y2, x1:x2], np.asarray(protected_arr)[y1:y2, x1:x2]
        )
    return report


def json_safe(value: Any) -> Any:
    """Copy of ``value`` with NaN/inf floats replaced by None (they are not valid JSON)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    return value


def _fmt(value: Any, unit: str = "") -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float) and math.isinf(value):
        return "inf (identical)"
    return f"{value}{unit}"


def format_report(report: dict[str, Any]) -> str:
    """Human-readable report string."""
    iq = report["image_quality"]
    pr = report["protection"]
    lines = [
        "=" * 52,
        f"  Protection method : {report['method']}",
        "=" * 52,
        "  IMAGE QUALITY (whole image)",
        f"     SSIM              : {_fmt(iq['ssim'])} / 1.0",
        f"     PSNR              : {_fmt(iq['psnr_db'], ' dB')}",
        f"     Max change (Linf) : {_fmt(iq.get('linf'))} / 255",
        f"     Mean abs change   : {_fmt(iq['mean_pixel_change'])} / 255",
    ]
    face_q = report.get("face_region_quality")
    if face_q:
        lines += [
            "  IMAGE QUALITY (face region only)",
            f"     SSIM              : {_fmt(face_q['ssim'])} / 1.0",
            f"     PSNR              : {_fmt(face_q['psnr_db'], ' dB')}",
        ]
    lines += [
        "",
        "  EMBEDDING SHIFT (surrogate model, white-box)",
        f"     Cosine similarity : {_fmt(pr['original_vs_protected_cosine'])}",
        f"     Euclidean shift   : {_fmt(pr['embedding_euclidean_shift'])}",
        f"     Result            : {pr['protection_accuracy']}",
    ]
    faces = report.get("faces") or []
    if len(faces) > 1:
        lines.append(f"     Faces protected   : {len(faces)}")
        for i, face in enumerate(faces, 1):
            lines.append(f"       face {i}: cos {_fmt(face.get('cosine'))}")
    if report.get("elapsed_seconds") is not None:
        lines.append(f"     Time              : {report['elapsed_seconds']} s")
    lines += [
        "",
        "  This is measured on the model used to build the protection.",
        "  Other recognition systems may still match the face.",
        "=" * 52,
    ]
    return "\n".join(lines)
