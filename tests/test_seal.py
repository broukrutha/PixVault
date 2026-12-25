import io
import json

import pytest
from PIL import Image, ImageDraw, ImageEnhance

from pixvault import seal
from pixvault.report import findings, render


def resave(img, quality=75, scale=1.0):
    if scale != 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


@pytest.fixture(scope="module")
def sealed(portrait):
    box = [170, 60, 280, 200]
    return seal.read(json.dumps(seal.create(portrait, {"method": "combined"}, [box])).encode())


def test_a_sealed_photo_matches_itself(portrait, sealed):
    """Version 1 failed this: it hashed the pixels before saving, so every photo looked tampered with."""
    result = seal.check(portrait, sealed)
    assert result.verdict == "exact"
    assert result.signature == "yours"


@pytest.mark.parametrize("quality,scale", [(75, 1), (40, 1), (75, 0.5), (90, 1.5)])
def test_resaving_is_not_called_editing(portrait, sealed, quality, scale):
    assert seal.check(resave(portrait, quality, scale), sealed).verdict == "resaved"


def test_a_filter_is_not_called_editing(portrait, sealed):
    result = seal.check(resave(ImageEnhance.Brightness(portrait).enhance(1.2)), sealed)
    assert result.verdict == "resaved"
    assert result.recoloured


def test_a_crop_is_not_called_editing(portrait, sealed):
    result = seal.check(resave(portrait.crop((40, 20, 460, 440))), sealed)
    assert result.verdict == "resaved"
    assert result.cropped


def test_a_changed_face_is_found_even_after_resaving(portrait, sealed):
    edited = portrait.copy()
    d = ImageDraw.Draw(edited)
    d.ellipse((205, 140, 250, 165), fill=(120, 20, 30))
    d.ellipse((190, 95, 212, 112), fill=(240, 240, 240))
    result = seal.check(resave(edited), sealed)
    assert result.verdict == "edited"
    assert result.face_edited
    x1, y1, x2, _ = result.regions[0]
    assert x1 < 230 / 512 < x2 and y1 < 160 / 512


def test_an_edit_outside_the_face_is_found(portrait, sealed):
    edited = portrait.copy()
    edited.paste((250, 250, 0), (380, 380, 500, 500))
    result = seal.check(resave(edited), sealed)
    assert result.verdict == "edited"
    assert not result.face_edited


def test_an_unrelated_photo_is_different(scene, sealed):
    assert seal.check(scene, sealed).verdict == "different"


def test_a_changed_seal_is_rejected(portrait, sealed):
    forged = {**sealed, "created": "2001-01-01T00:00:00+00:00"}
    result = seal.check(portrait, seal.read(json.dumps(forged).encode()))
    assert result.verdict == "broken_seal"


def test_a_plain_hash_never_claims_an_edit(portrait):
    digest = seal.pixel_hash(portrait)
    assert seal.check(portrait, seal.read(digest.encode())).verdict == "exact"
    assert seal.check(resave(portrait), seal.read(digest.encode())).verdict == "mismatch"


@pytest.mark.parametrize("raw", [b"", b"{}", b"[]", b"hello", b'{"version": 2}', b"\xff\xfe\x00", b"null", b'{"pixels": 5}'])
def test_unreadable_seals_raise(raw):
    with pytest.raises(seal.SealError):
        seal.read(raw)


def test_report_escapes_what_people_type(portrait, sealed):
    result = seal.check(portrait, sealed).as_dict()
    page = render(portrait, b"x", result, None, label="<script>alert(1)</script>")
    assert "<script>" not in page
    assert findings(result)[0].startswith("Exact copy")
