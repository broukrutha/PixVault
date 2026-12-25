"""A printable evidence page comparing a copy with its original or seal."""

from __future__ import annotations

import base64
import hashlib
from datetime import datetime, timezone
from html import escape

from PIL import Image

from . import __version__, imaging

VERDICTS = {
    "exact": ("Exact copy", "Every pixel is the same as the original."),
    "resaved": ("Same photo, re-saved", "The content matches. Differences are what re-saving, resizing or cropping causes."),
    "edited": ("Edited", "It is the same photo, but part of the picture was changed."),
    "different": ("Different photo", "The content does not match the original."),
    "mismatch": ("Not an exact copy", "A plain hash cannot tell a re-saved copy from an edited one."),
    "broken_seal": ("Seal is not valid", "The seal file was changed after it was made, so it proves nothing."),
}


def findings(result: dict) -> list[str]:
    """The result as plain sentences."""
    title, text = VERDICTS[result["verdict"]]
    lines = [f"{title}. {text}"]
    if result.get("face_edited"):
        lines.append("The changes affect a face.")
    if result.get("edited_percent"):
        lines.append(f"About {result['edited_percent']}% of the picture is in the changed areas.")
    if result.get("cropped"):
        lines.append("The copy was cropped.")
    if result.get("recoloured"):
        lines.append("A colour or brightness filter was applied to the whole picture.")
    return lines


def _data_uri(img: Image.Image, side: int = 900) -> str:
    small = img.convert("RGB").copy()
    small.thumbnail((side, side), Image.Resampling.LANCZOS)
    return "data:image/jpeg;base64," + base64.b64encode(imaging.encode(small, "JPEG", 88)).decode()


def render(copy: Image.Image, copy_bytes: bytes, result: dict, overlay: Image.Image | None,
           original: Image.Image | None = None, original_bytes: bytes | None = None, metrics: dict | None = None,
           label: str = "") -> str:
    figures = []
    if original is not None:
        figures.append(("Original", original))
    figures.append(("Copy being checked", copy))
    if overlay is not None and result["verdict"] == "edited":
        figures.append(("Changed areas", overlay))
    pics = "".join(f'<figure><img src="{_data_uri(i)}" alt="{escape(t)}"><figcaption>{escape(t)}</figcaption></figure>' for t, i in figures)

    rows = [("Copy, file SHA-256", hashlib.sha256(copy_bytes).hexdigest()), ("Copy, size", f"{copy.width} x {copy.height} px")]
    if original is not None and original_bytes is not None:
        rows += [("Original, file SHA-256", hashlib.sha256(original_bytes).hexdigest()), ("Original, size", f"{original.width} x {original.height} px")]
    if result.get("created"):
        rows.append(("Seal created (self-declared)", result["created"]))
    if result.get("signature") in ("yours", "other"):
        rows.append(("Seal signature", "Valid, made on this computer" if result["signature"] == "yours" else "Valid, made on another computer"))
    if result.get("match") is not None:
        rows.append(("Overall content match", f"{result['match'] * 100:.1f}%"))
    if metrics:
        rows.append(("Structural similarity (SSIM)", str(metrics["ssim"])))
        rows.append(("PSNR", "Identical" if metrics["psnr"] is None else f"{metrics['psnr']} dB"))
        rows.append((f"Pixels changed by more than {metrics['threshold']}/255", f"{metrics['changed_percent']}% ({metrics['changed_pixels']:,} of {metrics['total_pixels']:,})"))
        rows.append(("Largest change", f"{metrics['max_change']}/255"))
    if label:
        rows.append(("Note", label))
    table = "".join(f"<tr><th>{escape(k)}</th><td>{escape(v)}</td></tr>" for k, v in rows)
    title = escape(VERDICTS[result["verdict"]][0])
    items = "".join(f"<li>{escape(f)}</li>" for f in findings(result))
    made = datetime.now(timezone.utc).strftime("%d %B %Y, %H:%M UTC")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PixVault evidence report</title><style>
body{{font:15px/1.55 system-ui,sans-serif;color:#17201d;max-width:860px;margin:40px auto;padding:0 24px}}
h1{{font-size:28px;line-height:1.2;margin:0 0 4px}}h2{{font-size:17px;margin:32px 0 8px}}p,ul{{margin:8px 0}}ul{{padding-left:20px}}
.made{{color:#52605b}}.pics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;margin:24px 0}}
figure{{margin:0;break-inside:avoid}}img{{width:100%;border:1px solid #cfd8d4;border-radius:4px;display:block}}figcaption{{font-size:13px;color:#52605b;margin-top:6px}}
table{{width:100%;border-collapse:collapse}}th,td{{text-align:left;vertical-align:top;padding:8px 12px 8px 0;border-top:1px solid #dde4e1}}th{{font-weight:600;width:38%}}td{{overflow-wrap:anywhere;font-variant-numeric:tabular-nums}}
@media print{{body{{margin:0;max-width:none}}}}</style></head><body>
<h1>{title}</h1><p class="made">PixVault evidence report, {made}</p><ul>{items}</ul><div class="pics">{pics}</div>
<h2>Measurements</h2><table>{table}</table>
<h2>What this does and does not show</h2><p>This report compares pixels. It shows whether and where a copy differs from the original it was compared with. It does not show who made a change, when, or whether AI was used.</p>
<p class="made">Made with PixVault {__version__}.</p></body></html>"""
