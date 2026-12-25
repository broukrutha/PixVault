"""Safe image decoding, metadata inspection, and encoding."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

from . import config

ACCEPTED_FORMATS = ("JPEG", "PNG", "WEBP")
_GPS_IFD, _EXIF_IFD = 0x8825, 0x8769


class ImageError(ValueError):
    """The upload cannot be used. The message is written for the person who sent it."""


@dataclass
class Metadata:
    """What a photo file says about you besides the picture."""

    location: bool = False
    device: str | None = None
    taken_at: str | None = None
    other_tags: int = 0
    found: list[str] = field(default_factory=list)


def read_metadata(img: Image.Image) -> Metadata:
    meta = Metadata()
    try:
        exif = img.getexif()
        gps = exif.get_ifd(_GPS_IFD)
        detail = exif.get_ifd(_EXIF_IFD)
    except Exception:  # damaged EXIF must never block an upload
        return meta

    # A GPS block can exist without coordinates; only real coordinates are a leak.
    meta.location = bool(gps.get(2) and gps.get(4))
    make, model = (str(exif.get(t, "")).strip("\x00 ") for t in (0x010F, 0x0110))
    # Many cameras repeat the maker inside the model name.
    meta.device = (model if make and model.startswith(make) else f"{make} {model}".strip()) or None
    meta.taken_at = str(detail.get(0x9003) or exif.get(0x0132) or "") or None
    named = {0x8825, 0x8769, 0x010F, 0x0110, 0x0132, 0x0112}
    meta.other_tags = len([t for t in exif if t not in named]) + max(0, len(detail) - (0x9003 in detail))

    if meta.location:
        meta.found.append("GPS location")
    if meta.device:
        meta.found.append(f"Device: {meta.device}")
    if meta.taken_at:
        meta.found.append(f"Taken: {meta.taken_at}")
    if meta.other_tags:
        meta.found.append(f"{meta.other_tags} other camera tags")
    return meta


def decode(data: bytes) -> tuple[Image.Image, Metadata]:
    """Bytes to an upright RGB image that carries no metadata, plus what was removed."""
    if not data:
        raise ImageError("That file is empty.")
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise ImageError(f"That file is over {config.MAX_UPLOAD_BYTES // 1024 // 1024} MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data), formats=ACCEPTED_FORMATS)
            # Size comes from the header, so this runs before any pixels are unpacked.
            if img.width * img.height > config.MAX_PIXELS:
                raise ImageError(f"That image is over {config.MAX_PIXELS // 1_000_000} megapixels.")
            meta = read_metadata(img)
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
                rgba = img.convert("RGBA")
                img = Image.new("RGB", rgba.size, "white")
                img.paste(rgba, mask=rgba.getchannel("A"))
            else:
                img = img.convert("RGB")
    except ImageError:
        raise
    except Exception as exc:
        raise ImageError("That file is not a readable JPG, PNG or WebP image.") from exc
    return strip(img), meta


def strip(img: Image.Image) -> Image.Image:
    """Copy pixels only, so no EXIF, GPS or colour profile can follow the image out."""
    return Image.fromarray(np.asarray(img.convert("RGB")))


def encode(img: Image.Image, fmt: str = "PNG", quality: int = 95) -> bytes:
    buf = io.BytesIO()
    if fmt == "PNG":
        img.save(buf, "PNG", compress_level=4)
    else:
        img.save(buf, fmt, quality=quality, **({"subsampling": 0} if fmt == "JPEG" else {}))
    return buf.getvalue()


def as_shared(img: Image.Image, quality: int = 75, max_side: int = 1600) -> Image.Image:
    """Roughly what a chat app or social network does to an upload: shrink, then recompress."""
    out = img.copy()
    out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


__all__ = ["ImageError", "Metadata", "as_shared", "decode", "encode", "read_metadata", "strip"]
