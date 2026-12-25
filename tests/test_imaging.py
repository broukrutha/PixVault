import io

import pytest
from PIL import Image

from pixvault import config, imaging, metrics


def jpeg_with_gps(img: Image.Image, orientation: int = 1) -> bytes:
    exif = Image.Exif()
    exif[0x0110] = "Test Phone"
    exif[0x0112] = orientation
    exif.get_ifd(0x8825).update({1: "N", 2: (12.0, 58.0, 0.0), 3: "E", 4: (77.0, 35.0, 0.0)})
    buf = io.BytesIO()
    img.save(buf, "JPEG", exif=exif)
    return buf.getvalue()


def test_location_is_reported_and_removed(scene):
    img, meta = imaging.decode(jpeg_with_gps(scene))
    assert meta.location
    assert meta.found
    again = Image.open(io.BytesIO(imaging.encode(img, "JPEG", 90)))
    assert len(again.getexif()) == 0


def test_rotated_phone_photos_are_turned_upright(scene):
    img, _ = imaging.decode(jpeg_with_gps(scene, orientation=6))
    assert img.size == (scene.height, scene.width)


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"0" * 50, b"<svg xmlns='http://www.w3.org/2000/svg'/>"])
def test_bad_files_get_a_clear_error(data):
    with pytest.raises(imaging.ImageError):
        imaging.decode(data)


def test_size_limits(scene, monkeypatch):
    monkeypatch.setattr(config, "MAX_PIXELS", 1000)
    with pytest.raises(imaging.ImageError):
        imaging.decode(imaging.encode(scene))


def test_metrics_on_identical_images(scene):
    result = metrics.compare(scene, scene)
    assert result["changed_pixels"] == 0
    assert result["psnr"] is None
    assert result["ssim"] == 1.0


def test_metrics_count_changed_pixels(scene):
    edited = scene.copy()
    edited.paste((255, 0, 255), (0, 0, 64, 48))
    result = metrics.compare(scene, edited, threshold=5)
    assert result["changed_percent"] == pytest.approx(1.0, abs=0.05)
    assert result["ssim"] < 1
