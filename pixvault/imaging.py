"""
imaging.py
----------
Safe image loading, conversion and encoding.

Everything that turns untrusted bytes into pixels goes through
:func:`load_image`, which

* refuses files larger than a byte limit before decoding them,
* refuses images whose header declares more pixels than a limit
  (decompression bombs), and turns Pillow's bomb warning into an error,
* only accepts common photo formats,
* applies the EXIF orientation so the pixels match what the user sees, and
* returns a fresh RGB image with **no metadata** (EXIF, GPS, ICC, XMP, text
  chunks are all dropped). For a privacy tool, leaking the location a photo
  was taken at would undo the point of protecting the face in it.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, PngImagePlugin

from pixvault.config import Settings, load_settings

ALLOWED_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP", "TIFF", "MPO"})


class ImageLoadError(ValueError):
    """Raised when an upload is not an acceptable image."""


def _read_bounded(source: bytes | str | Path | BinaryIO, max_bytes: int) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    elif isinstance(source, (str, Path)):
        path = Path(source)
        size = path.stat().st_size
        if size > max_bytes:
            raise ImageLoadError(f"File is {size} bytes; the limit is {max_bytes} bytes.")
        data = path.read_bytes()
    else:
        data = source.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ImageLoadError(f"File is larger than the {max_bytes}-byte limit.")
    if not data:
        raise ImageLoadError("File is empty.")
    return data


def load_image(
    source: bytes | str | Path | BinaryIO,
    *,
    settings: Settings | None = None,
    max_bytes: int | None = None,
    max_pixels: int | None = None,
) -> Image.Image:
    """Decode an untrusted image into a metadata-free RGB :class:`PIL.Image.Image`."""
    settings = settings or load_settings()
    max_bytes = settings.max_upload_bytes if max_bytes is None else max_bytes
    max_pixels = settings.max_image_pixels if max_pixels is None else max_pixels

    data = _read_bounded(source, max_bytes)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data))
            if img.format not in ALLOWED_FORMATS:
                raise ImageLoadError(f"Unsupported image format: {img.format or 'unknown'}.")
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ImageLoadError("Image has no pixels.")
            if width * height > max_pixels:
                raise ImageLoadError(
                    f"Image is {width}x{height} ({width * height} pixels); "
                    f"the limit is {max_pixels} pixels."
                )
            img.load()
            img = ImageOps.exif_transpose(img)
            rgb = to_rgb(img)
    except ImageLoadError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageLoadError("Image is too large to decode safely.") from exc
    except Exception as exc:  # Pillow raises many exception types for corrupt files
        raise ImageLoadError("File is not a readable image.") from exc
    return rgb


def to_rgb(img: Image.Image) -> Image.Image:
    """Return a metadata-free RGB copy. Transparent areas are composited on white."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, rgba)
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return Image.fromarray(arr.copy(), mode="RGB")


def ensure_rgb_array(arr: np.ndarray, *, max_pixels: int | None = None) -> np.ndarray:
    """Validate an in-memory image array (e.g. from Gradio) and return HxWx3 uint8."""
    if arr is None:
        raise ImageLoadError("No image provided.")
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ImageLoadError(f"Expected an HxWx3 image, got shape {arr.shape}.")
    limit = load_settings().max_image_pixels if max_pixels is None else max_pixels
    if arr.shape[0] * arr.shape[1] > limit:
        raise ImageLoadError(f"Image has more than {limit} pixels.")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and float(np.nanmax(arr)) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.rint(np.nan_to_num(arr)), 0, 255).astype(np.uint8)
    if arr.shape[2] == 4:
        return np.asarray(to_rgb(Image.fromarray(arr, mode="RGBA")))
    return np.ascontiguousarray(arr)


def pil_to_numpy(pil_img: Image.Image) -> np.ndarray:
    """PIL Image -> HxWx3 uint8 RGB array."""
    return np.array(pil_img.convert("RGB"), dtype=np.uint8)


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    """HxWx3 array -> PIL RGB image. Floats are rounded (not truncated) to uint8."""
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def resize_to_match(img: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Resize an HxWx3 uint8 image to the target height and width (Lanczos)."""
    h, w = target_shape[:2]
    if img.shape[:2] == (h, w):
        return img
    return np.asarray(Image.fromarray(img).resize((w, h), Image.LANCZOS))


def encode_png(img: Image.Image, text: dict[str, str] | None = None) -> bytes:
    """Encode losslessly as PNG. Only the given text chunks are written; no EXIF."""
    info = None
    if text:
        info = PngImagePlugin.PngInfo()
        for key, value in text.items():
            info.add_itxt(key, value)
    buf = io.BytesIO()
    to_rgb(img).save(buf, format="PNG", pnginfo=info, optimize=False)
    return buf.getvalue()


def encode_jpeg(img: Image.Image, quality: int = 95) -> bytes:
    """Encode as JPEG without EXIF or other metadata."""
    buf = io.BytesIO()
    to_rgb(img).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def load_image_file(path: str | Path) -> Image.Image:
    """Load a local file with the same safety checks as an upload."""
    return load_image(Path(path))
