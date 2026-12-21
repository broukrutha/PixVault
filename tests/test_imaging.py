import io

import numpy as np
import pytest
from PIL import Image

from pixvault.imaging import (
    ImageLoadError,
    encode_jpeg,
    encode_png,
    ensure_rgb_array,
    load_image,
    numpy_to_pil,
    resize_to_match,
    to_rgb,
)
from tests.conftest import png_bytes


def test_load_png_roundtrip(face_image):
    out = load_image(png_bytes(face_image))
    assert out.mode == "RGB"
    assert np.array_equal(np.asarray(out), np.asarray(face_image))


def test_rejects_non_image():
    with pytest.raises(ImageLoadError):
        load_image(b"definitely not an image")


def test_rejects_empty():
    with pytest.raises(ImageLoadError):
        load_image(b"")


def test_rejects_oversized_bytes(face_image):
    data = png_bytes(face_image)
    with pytest.raises(ImageLoadError, match="limit"):
        load_image(data, max_bytes=len(data) - 1)


def test_rejects_too_many_pixels(face_image):
    with pytest.raises(ImageLoadError, match="pixels"):
        load_image(png_bytes(face_image), max_pixels=100)


def test_decompression_bomb_is_rejected_before_decoding():
    # 10000 x 10000 solid image compresses to a few KB but would decode to 300 MB.
    buf = io.BytesIO()
    Image.new("L", (10000, 10000)).save(buf, format="PNG")
    with pytest.raises(ImageLoadError):
        load_image(buf.getvalue(), max_pixels=1_000_000)


def test_rejects_disallowed_format(face_image):
    buf = io.BytesIO()
    face_image.save(buf, format="GIF")
    with pytest.raises(ImageLoadError, match="Unsupported"):
        load_image(buf.getvalue())


def test_strips_exif_and_gps(face_image):
    exif = Image.Exif()
    exif[0x010F] = "SecretCam"  # Make
    exif[0x8825] = {2: (12.0, 30.0, 0.0)}  # GPS IFD with latitude
    buf = io.BytesIO()
    face_image.save(buf, format="JPEG", exif=exif)
    raw = Image.open(io.BytesIO(buf.getvalue()))
    assert len(raw.getexif()) > 0  # the input really had metadata
    out = load_image(buf.getvalue())
    assert len(out.getexif()) == 0
    assert "exif" not in out.info
    reencoded = Image.open(io.BytesIO(encode_jpeg(out)))
    assert len(reencoded.getexif()) == 0


def test_applies_exif_orientation():
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise when displayed
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    out = load_image(buf.getvalue())
    assert out.size == (20, 40)


def test_alpha_is_composited_on_white():
    rgba = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    out = to_rgb(rgba)
    assert out.mode == "RGB"
    assert np.asarray(out).min() == 255


def test_numpy_to_pil_rounds_not_truncates():
    arr = np.full((2, 2, 3), 9.6, dtype=np.float32)
    assert np.asarray(numpy_to_pil(arr))[0, 0, 0] == 10


def test_ensure_rgb_array_handles_gray_float_and_rgba():
    gray = np.full((5, 6), 0.5, dtype=np.float32)
    out = ensure_rgb_array(gray)
    assert out.shape == (5, 6, 3) and out.dtype == np.uint8 and out[0, 0, 0] == 128
    rgba = np.zeros((3, 3, 4), dtype=np.uint8)
    assert ensure_rgb_array(rgba).shape == (3, 3, 3)
    with pytest.raises(ImageLoadError):
        ensure_rgb_array(np.zeros((2, 2, 2)))
    with pytest.raises(ImageLoadError):
        ensure_rgb_array(np.zeros((100, 100, 3), np.uint8), max_pixels=10)


def test_encode_png_writes_only_requested_text(face_image):
    data = encode_png(face_image, text={"pixvault:seal": "{}"})
    reread = Image.open(io.BytesIO(data))
    assert reread.text == {"pixvault:seal": "{}"}
    assert np.array_equal(np.asarray(reread.convert("RGB")), np.asarray(face_image))


def test_resize_to_match():
    arr = np.zeros((10, 20, 3), np.uint8)
    assert resize_to_match(arr, (5, 7, 3)).shape == (5, 7, 3)
    assert resize_to_match(arr, (10, 20)) is arr
