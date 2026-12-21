"""
evaluation.py
-------------
Measure a protected image instead of trusting the optimiser's own numbers.

For an (original, protected) pair this reports

* **perceptual quality**: PSNR, SSIM, L-infinity and mean absolute change,
  for the whole image and for the face region alone;
* **protection strength**: cosine similarity between the face embedding of
  the original and of the protected image, for every recogniser you pass,
  after each of a set of "purification" transforms that platforms or an
  adversary apply anyway (JPEG re-compression, down-scaling, blur).

Each row also reports the same transform applied to the *original*
("control"). If JPEG alone dropped the cosine of an unprotected face to 0.6,
a protected cosine of 0.6 would mean nothing; the control shows that.

What this can and cannot tell you
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* Numbers for the recogniser the protection was optimised against are
  white-box and optimistic. A recogniser that was not used during
  optimisation ("held-out") is a fairer, but still limited, test: the
  facenet CASIA-WebFace model shares the same architecture.
* It cannot test commercial systems, newer architectures, adversarially
  trained models, or adaptive attackers who know the defence. Radiya-Dixit
  et al. ("Data Poisoning Won't Save You From Facial Recognition", ICLR 2022)
  show such recognisers can undo cloaks, including ones made today with
  models released later.
* Diffusion-based purification (e.g. DiffPure, Nie et al., ICML 2022) is a
  stronger attack than the simple transforms here and is not included.
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from pixvault.face import DetectedFace, FaceExtractor, match_face
from pixvault.imaging import pil_to_numpy, to_rgb
from pixvault.metrics import DEFAULT_MATCH_THRESHOLD, cosine_similarity, quality_metrics


@dataclass(frozen=True)
class Transform:
    name: str
    apply: Callable[[Image.Image], Image.Image]


def _jpeg(quality: int) -> Callable[[Image.Image], Image.Image]:
    def run(img: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        to_rgb(img).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    return run


def _rescale(factor: float) -> Callable[[Image.Image], Image.Image]:
    """Down-scale (as a platform would) and back up so face boxes stay comparable."""

    def run(img: Image.Image) -> Image.Image:
        w, h = img.size
        small = img.resize((max(1, round(w * factor)), max(1, round(h * factor))), Image.LANCZOS)
        return small.resize((w, h), Image.BICUBIC)

    return run


def _blur(radius: float) -> Callable[[Image.Image], Image.Image]:
    return lambda img: img.filter(ImageFilter.GaussianBlur(radius))


def _chain(*fns: Callable[[Image.Image], Image.Image]) -> Callable[[Image.Image], Image.Image]:
    def run(img: Image.Image) -> Image.Image:
        for fn in fns:
            img = fn(img)
        return img

    return run


DEFAULT_TRANSFORMS: tuple[Transform, ...] = (
    Transform("none", lambda img: img),
    Transform("jpeg_q90", _jpeg(90)),
    Transform("jpeg_q75", _jpeg(75)),
    Transform("jpeg_q50", _jpeg(50)),
    Transform("resize_x0.5", _rescale(0.5)),
    Transform("blur_r1", _blur(1.0)),
    Transform("resize_x0.75+jpeg_q75", _chain(_rescale(0.75), _jpeg(75))),
)


def _embed_matching(
    extractor: FaceExtractor, image: Image.Image, reference: DetectedFace
) -> np.ndarray | None:
    found = match_face(reference, extractor.embed_image(image))
    return None if found is None else found[1]


def evaluate_pair(
    original: Image.Image,
    protected: Image.Image,
    extractors: Sequence[FaceExtractor],
    transforms: Sequence[Transform] = DEFAULT_TRANSFORMS,
    threshold: float = DEFAULT_MATCH_THRESHOLD,
    white_box: Sequence[str] = (),
) -> dict[str, Any]:
    """Quality and robustness report for the most confident face in ``original``."""
    original, protected = to_rgb(original), to_rgb(protected)
    if original.size != protected.size:
        raise ValueError(f"Images differ in size: {original.size} vs {protected.size}")
    orig_arr, prot_arr = pil_to_numpy(original), pil_to_numpy(protected)
    result: dict[str, Any] = {
        "quality": quality_metrics(orig_arr, prot_arr),
        "threshold": threshold,
        "models": {},
    }

    for extractor in extractors:
        faces = extractor.detect_faces(original)
        if not faces:
            result["models"][extractor.name] = {"error": "no face detected in the original"}
            continue
        face = faces[0]
        if "face_quality" not in result:
            x1, y1, x2, y2 = extractor.region(face, original.width, original.height)
            result["face_quality"] = quality_metrics(orig_arr[y1:y2, x1:x2], prot_arr[y1:y2, x1:x2])
        reference = extractor.embed_face(original, face)
        rows = []
        for transform in transforms:
            control = _embed_matching(extractor, transform.apply(original), face)
            attacked = _embed_matching(extractor, transform.apply(protected), face)
            control_cos = cosine_similarity(reference, control)
            protected_cos = cosine_similarity(reference, attacked)
            rows.append(
                {
                    "transform": transform.name,
                    "control_cosine": None if control_cos is None else round(control_cos, 4),
                    "protected_cosine": None if protected_cos is None else round(protected_cos, 4),
                    "face_detected": attacked is not None,
                    "below_threshold": protected_cos is not None and protected_cos < threshold,
                }
            )
        measured = [r["protected_cosine"] for r in rows if r["protected_cosine"] is not None]
        result["models"][extractor.name] = {
            "role": "white-box (optimised against)" if extractor.name in white_box else "held-out",
            "rows": rows,
            "summary": {
                "mean_protected_cosine": round(float(np.mean(measured)), 4) if measured else None,
                "worst_protected_cosine": round(float(np.max(measured)), 4) if measured else None,
                "fraction_below_threshold": round(
                    sum(r["below_threshold"] for r in rows) / len(rows), 3
                ),
                "faces_lost": sum(not r["face_detected"] for r in rows),
            },
        }
    return result


def _cell(value: Any) -> str:
    if value is None:
        return "  n/a "
    if isinstance(value, float) and math.isinf(value):
        return "  inf "
    return f"{value:6.3f}" if isinstance(value, float) else str(value)


def format_evaluation(result: dict[str, Any]) -> str:
    q = result["quality"]
    lines = [
        "PIXVAULT EVALUATION",
        "=" * 64,
        f"Whole image : PSNR {q['psnr_db']} dB | SSIM {q['ssim']} | Linf {q['linf']}/255 | "
        f"mean |change| {q['mean_pixel_change']}/255",
    ]
    fq = result.get("face_quality")
    if fq:
        lines.append(f"Face region : PSNR {fq['psnr_db']} dB | SSIM {fq['ssim']}")
    lines.append(f"Match threshold (cosine): {result['threshold']}  (lower cosine = stronger protection)")
    for name, data in result["models"].items():
        lines += ["", f"Model: {name}  [{data.get('role', '')}]"]
        if "error" in data:
            lines.append(f"  {data['error']}")
            continue
        lines.append(f"  {'transform':<24}{'control':>9}{'protected':>11}  below-threshold")
        for row in data["rows"]:
            flag = "yes" if row["below_threshold"] else ("no face" if not row["face_detected"] else "no")
            lines.append(
                f"  {row['transform']:<24}{_cell(row['control_cosine']):>9}"
                f"{_cell(row['protected_cosine']):>11}  {flag}"
            )
        s = data["summary"]
        lines.append(
            f"  mean {_cell(s['mean_protected_cosine'])} | worst {_cell(s['worst_protected_cosine'])} | "
            f"below threshold in {s['fraction_below_threshold']:.0%} of transforms"
        )
    lines += [
        "",
        "Held-out numbers are the fairer estimate. None of this proves protection against",
        "commercial or future recognisers, or against adaptive purification.",
    ]
    return "\n".join(lines)
