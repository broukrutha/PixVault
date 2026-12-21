"""
analysis.py
-----------
Pixel-difference analysis shared by the Gradio app and the HTTP server:
difference statistics, an amplified difference image, a "dot map" of
changed pixels and a printable receipt.

These functions describe *how much the pixels changed*. They say nothing
about whether a face is protected; the receipt only makes protection claims
when it is given embedding measurements.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation

from pixvault.metrics import compute_psnr, compute_ssim

GREEN = (0, 255, 60)
RED = (255, 60, 60)


def align_pair(original: np.ndarray, protected: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return both as HxWx3 uint8. Resizes ``protected`` if sizes differ (flagged)."""
    orig = np.asarray(Image.fromarray(np.asarray(original, np.uint8)).convert("RGB"))
    prot = np.asarray(Image.fromarray(np.asarray(protected, np.uint8)).convert("RGB"))
    resized = orig.shape != prot.shape
    if resized:
        prot = np.asarray(Image.fromarray(prot).resize((orig.shape[1], orig.shape[0]), Image.LANCZOS))
    return orig, prot, resized


def diff_stats(original: np.ndarray, protected: np.ndarray, threshold: int = 5) -> dict[str, Any]:
    """Per-pixel L-infinity change statistics. ``threshold`` is in 0-255 levels."""
    orig, prot, resized = align_pair(original, protected)
    threshold = int(max(0, min(255, threshold)))
    diff = np.abs(orig.astype(np.int16) - prot.astype(np.int16))
    per_pixel = diff.max(axis=2)
    changed = per_pixel > threshold
    total = int(per_pixel.size)
    n_changed = int(changed.sum())
    signed = (prot.astype(np.int16) - orig.astype(np.int16)).mean(axis=2)
    psnr = compute_psnr(orig, prot)
    return {
        "threshold": threshold,
        "width": int(orig.shape[1]),
        "height": int(orig.shape[0]),
        "total_pixels": total,
        "changed": n_changed,
        "unchanged": total - n_changed,
        "pct_changed": round(n_changed / total * 100, 4) if total else 0.0,
        "mean_diff": round(float(per_pixel[changed].mean()), 3) if n_changed else 0.0,
        "median_diff": round(float(np.median(per_pixel[changed])), 3) if n_changed else 0.0,
        "max_diff": int(per_pixel.max()) if total else 0,
        "brighter": int((changed & (signed > 0)).sum()),
        "darker": int((changed & (signed < 0)).sum()),
        "r_mean": round(float(diff[..., 0].mean()), 3),
        "g_mean": round(float(diff[..., 1].mean()), 3),
        "b_mean": round(float(diff[..., 2].mean()), 3),
        "ssim": compute_ssim(orig, prot),
        "psnr": None if psnr == float("inf") else psnr,
        "identical": n_changed == 0 and int(per_pixel.max()) == 0,
        "resized_for_comparison": resized,
    }


def amplified_diff(original: np.ndarray, protected: np.ndarray, gain: int = 10) -> np.ndarray:
    """|original - protected| * gain, clipped to 0-255, for display."""
    orig, prot, _ = align_pair(original, protected)
    diff = np.abs(orig.astype(np.int16) - prot.astype(np.int16)) * int(gain)
    return np.clip(diff, 0, 255).astype(np.uint8)


def dot_map(
    original: np.ndarray,
    protected: np.ndarray,
    threshold: int = 5,
    region: tuple[int, int, int, int] | None = None,
    dilate: int = 1,
) -> np.ndarray:
    """Original image with changed pixels painted: RED = protected brighter, GREEN = darker.

    If ``region`` (x1, y1, x2, y2) is given, only changes inside it are shown.
    """
    orig, prot, _ = align_pair(original, protected)
    diff = np.abs(orig.astype(np.int16) - prot.astype(np.int16)).max(axis=2)
    signed = (prot.astype(np.int16) - orig.astype(np.int16)).mean(axis=2)
    changed = diff > int(threshold)
    if region is not None:
        x1, y1, x2, y2 = region
        inside = np.zeros_like(changed)
        inside[max(0, y1) : y2, max(0, x1) : x2] = True
        changed &= inside
    brighter, darker = changed & (signed > 0), changed & (signed <= 0)
    if dilate > 0:
        struct = np.ones((2 * dilate + 1, 2 * dilate + 1), dtype=bool)
        brighter = binary_dilation(brighter, structure=struct)
        darker = binary_dilation(darker, structure=struct) & ~brighter
    out = orig.copy()
    out[darker] = GREEN
    out[brighter] = RED
    return out


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "cour.ttf", "Menlo.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def annotate_dot_map(dots: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """Draw a legend on a dot map."""
    img = Image.fromarray(dots)
    draw = ImageDraw.Draw(img)
    size = max(12, img.width // 45)
    font = _font(size)
    lines = [
        (
            f"threshold {stats['threshold']} | changed {stats['changed']:,} px ({stats['pct_changed']:.2f}%)",
            (255, 255, 255),
        ),
        (f"RED   = protected pixel brighter ({stats['brighter']:,})", RED),
        (f"GREEN = protected pixel darker ({stats['darker']:,})", GREEN),
    ]
    y = 6
    for text, colour in lines:
        box = draw.textbbox((6, y), text, font=font)
        draw.rectangle([box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3], fill=(0, 0, 0))
        draw.text((6, y), text, fill=colour, font=font)
        y += size + 6
    return np.asarray(img)


def format_diff_report(stats: dict[str, Any]) -> str:
    psnr = "inf (identical)" if stats["psnr"] is None else f"{stats['psnr']} dB"
    lines = [
        "PIXEL DIFFERENCE REPORT",
        "=" * 44,
        f"  Resolution          : {stats['width']} x {stats['height']}",
        f"  Threshold (L-inf)   : {stats['threshold']} / 255 per channel",
        f"  Changed pixels      : {stats['changed']:,} ({stats['pct_changed']:.4f}%)",
        f"  Unchanged pixels    : {stats['unchanged']:,}",
        f"  Mean / median / max : {stats['mean_diff']} / {stats['median_diff']} / {stats['max_diff']}",
        f"  Brighter / darker   : {stats['brighter']:,} / {stats['darker']:,}",
        f"  Channel mean |diff| : R {stats['r_mean']}  G {stats['g_mean']}  B {stats['b_mean']}",
        f"  SSIM                : {stats['ssim']}",
        f"  PSNR                : {psnr}",
    ]
    if stats.get("resized_for_comparison"):
        lines.append("  Note: the images had different sizes; the second was resized,")
        lines.append("        so these per-pixel numbers are only approximate.")
    lines += [
        "",
        "  Dot map: RED = protected pixel brighter, GREEN = darker,",
        "  original colours = changed by no more than the threshold.",
        "  Pixel change says nothing by itself about protection strength;",
        "  use the evaluation (embedding cosine) for that.",
    ]
    return "\n".join(lines)


def _interpretation(stats: dict[str, Any], protection: dict[str, Any] | None) -> list[str]:
    lines = []
    if stats["identical"]:
        return ["The two images are pixel-identical."]
    psnr = stats["psnr"]
    if psnr is not None and psnr >= 40 and stats["ssim"] >= 0.98:
        lines.append(f"PSNR {psnr} dB and SSIM {stats['ssim']}: changes are very hard to see.")
    elif psnr is not None and psnr >= 33:
        lines.append(f"PSNR {psnr} dB, SSIM {stats['ssim']}: changes may be visible on close inspection.")
    else:
        lines.append(f"PSNR {psnr} dB, SSIM {stats['ssim']}: changes are likely visible.")
    lines.append(f"Largest change to any channel: {stats['max_diff']} of 255 levels.")
    if stats.get("resized_for_comparison"):
        lines.append("Images had different sizes; per-pixel figures are approximate.")
    if protection and protection.get("cosine") is not None:
        cos, thr = protection["cosine"], protection.get("threshold")
        lines.append(f"Face embedding cosine (surrogate model): {cos:.3f} (match threshold {thr}).")
        lines.append("This is a white-box measurement; other recognisers may still match the face.")
    else:
        lines.append("No embedding measurement attached: this receipt does not assess protection.")
    return lines


def render_receipt(
    original: np.ndarray,
    protected: np.ndarray,
    threshold: int = 5,
    method_label: str = "",
    region: tuple[int, int, int, int] | None = None,
    protection: dict[str, Any] | None = None,
) -> Image.Image:
    """A one-page PNG summary of the pixel analysis."""
    orig, prot, _ = align_pair(original, protected)
    stats = diff_stats(orig, prot, threshold)
    dots = dot_map(orig, prot, threshold, region)

    width, height = 900, 780
    bg, fg, dim, accent = (10, 14, 20), (230, 235, 240), (120, 130, 140), (202, 253, 0)
    canvas = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(canvas)
    f_title, f_head, f_body = _font(26), _font(16), _font(13)

    draw.rectangle([0, 0, width - 1, height - 1], outline=accent, width=2)
    y = 20
    draw.text((24, y), "PIXVAULT - PIXEL ANALYSIS RECEIPT", font=f_title, fill=accent)
    y += 38
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    draw.text((24, y), f"Generated {stamp}   Method: {method_label[:40] or 'n/a'}", font=f_body, fill=dim)
    y += 30

    thumb = (270, 220)
    tallest = 0
    for i, (label, arr) in enumerate(
        (("ORIGINAL", orig), ("PROTECTED", prot), (f"DOT MAP (threshold {stats['threshold']})", dots))
    ):
        x = 24 + i * 288
        draw.text((x, y), label, font=f_body, fill=dim)
        tile = Image.fromarray(arr)
        tile.thumbnail(thumb, Image.LANCZOS)
        canvas.paste(tile, (x, y + 18))
        tallest = max(tallest, tile.height)
    y += tallest + 34

    draw.text((24, y), "PIXEL STATISTICS", font=f_head, fill=accent)
    y += 26
    psnr = "inf" if stats["psnr"] is None else f"{stats['psnr']} dB"
    rows = [
        ("Resolution", f"{stats['width']} x {stats['height']}", "SSIM", f"{stats['ssim']}"),
        ("Changed pixels", f"{stats['changed']:,}", "PSNR", psnr),
        ("Changed share", f"{stats['pct_changed']:.3f}%", "Max change", f"{stats['max_diff']}/255"),
        ("Brighter (red)", f"{stats['brighter']:,}", "Mean change", f"{stats['mean_diff']}"),
        (
            "Darker (green)",
            f"{stats['darker']:,}",
            "R/G/B mean",
            f"{stats['r_mean']}/{stats['g_mean']}/{stats['b_mean']}",
        ),
    ]
    for k1, v1, k2, v2 in rows:
        draw.text((24, y), f"{k1}:", font=f_body, fill=dim)
        draw.text((210, y), v1, font=f_body, fill=fg)
        draw.text((470, y), f"{k2}:", font=f_body, fill=dim)
        draw.text((640, y), v2, font=f_body, fill=fg)
        y += 22
    y += 10

    bar_w = width - 48
    filled = int(bar_w * min(stats["pct_changed"], 100.0) / 100)
    draw.rectangle([24, y, 24 + bar_w, y + 18], outline=dim)
    if filled:
        draw.rectangle([24, y, 24 + filled, y + 18], fill=(70, 110, 0))
    draw.text(
        (30, y + 2), f"{stats['pct_changed']:.2f}% of pixels changed by more than the threshold", font=f_body, fill=fg
    )
    y += 36

    draw.text((24, y), "INTERPRETATION", font=f_head, fill=accent)
    y += 26
    for line in _interpretation(stats, protection):
        draw.text((24, y), "- " + line, font=f_body, fill=fg)
        y += 20

    draw.text(
        (24, height - 34),
        "Generated locally by PixVault. Pixel statistics are measured; no claim beyond them is implied.",
        font=f_body,
        fill=dim,
    )
    return canvas
