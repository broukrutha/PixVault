import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from pixvault.hashing import (
    Seal,
    compute_image_hash,
    format_verification_result,
    hashes_equal,
    normalize_hash,
    parse_seal_or_hash,
    save_with_hash,
    seal_image,
    verify_image,
    verify_image_hash,
)
from tests.conftest import ROOT


def test_sealed_png_verifies(tmp_path, face_image):
    info = save_with_hash(face_image, tmp_path / "out.jpg", method="test")
    assert info["saved_to"].endswith(".png"), "seals must be lossless"
    result = verify_image_hash(info["saved_to"])
    assert result["match"] is True and result["verified"] is True
    assert result["reference_source"] == "sidecar"
    assert "UNCHANGED" in result["verdict"]


def test_single_pixel_change_is_detected(tmp_path, face_image):
    info = save_with_hash(face_image, tmp_path / "out.png")
    arr = np.asarray(Image.open(info["saved_to"]).convert("RGB")).copy()
    arr[0, 0, 0] ^= 1
    tampered = tmp_path / "tampered.png"
    Image.fromarray(arr).save(tampered)
    result = verify_image(tampered, expected=info["pixel_hash"])
    assert result["match"] is False and result["verified"] is False
    assert "MODIFIED" in result["verdict"]


def test_jpeg_recompression_is_a_mismatch(tmp_path, face_image):
    info = save_with_hash(face_image, tmp_path / "out.png")
    jpg = tmp_path / "re.jpg"
    Image.open(info["saved_to"]).save(jpg, quality=95)
    assert verify_image(jpg, expected=Path_text(info["hash_file"]))["match"] is False


def Path_text(path):  # noqa: N802 - tiny helper
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def test_hash_binds_dimensions():
    data = np.arange(64 * 32 * 3, dtype=np.uint8).reshape(32, 64, 3)
    a = Image.fromarray(data)
    b = Image.fromarray(data.reshape(64, 32, 3))
    assert compute_image_hash(a, version=1) == compute_image_hash(b, version=1)  # the old weakness
    assert compute_image_hash(a) != compute_image_hash(b)


def test_v1_sidecar_still_verifies(tmp_path, face_image):
    path = tmp_path / "legacy.png"
    face_image.save(path)
    legacy = {"image_path": "legacy.png", "pixel_hash_sha256": compute_image_hash(face_image, version=1)}
    (tmp_path / "legacy.png.sha256").write_text(json.dumps(legacy))
    result = verify_image_hash(path)
    assert result["match"] is True


def test_embedded_seal_is_used_but_flagged(tmp_path, face_image):
    png, _ = seal_image(face_image, method="m")
    path = tmp_path / "embedded.png"
    path.write_bytes(png)
    result = verify_image(path)
    assert result["match"] is True
    assert result["reference_source"] == "embedded"
    assert any("rewrite" in w for w in result["warnings"])


def test_no_reference_is_unknown(tmp_path, face_image):
    path = tmp_path / "plain.png"
    face_image.save(path)
    result = verify_image(path)
    assert result["match"] is None and "UNKNOWN" in result["verdict"]


def test_signed_seal(tmp_path, face_image):
    key = b"correct horse battery staple"
    info = save_with_hash(face_image, tmp_path / "s.png", key=key)
    assert info["seal"]["signature_algorithm"] == "hmac-sha256"
    ok = verify_image_hash(info["saved_to"], key=key)
    assert ok["signature_valid"] is True and ok["verified"] is True
    wrong = verify_image_hash(info["saved_to"], key=b"other key")
    assert wrong["signature_valid"] is False and wrong["verified"] is False
    assert "UNTRUSTED" in wrong["verdict"]


def test_forged_seal_signature_fails(face_image):
    key = b"k"
    _, seal = seal_image(face_image, key=key)
    seal.protection_method = "something else"  # edit a signed field
    assert seal.signature_valid(key) is False


def test_invalid_reference_is_an_error(tmp_path, face_image):
    path = tmp_path / "x.png"
    face_image.save(path)
    result = verify_image(path, expected="not-a-hash")
    assert result["match"] is None and result["verdict"].startswith("ERROR")


def test_unreadable_image_is_an_error(tmp_path):
    path = tmp_path / "bad.png"
    path.write_bytes(b"garbage")
    assert verify_image(path)["verdict"].startswith("ERROR")


def test_normalize_and_compare():
    h = "A" * 64
    assert normalize_hash(f"  {h}\n") == "a" * 64
    assert normalize_hash("abc") is None
    assert normalize_hash(None) is None
    assert hashes_equal("a" * 64, "a" * 64)
    assert not hashes_equal("a" * 64, "b" * 64)


def test_parse_seal_or_hash():
    assert parse_seal_or_hash("f" * 64).pixel_hash_sha256 == "f" * 64
    seal = Seal(pixel_hash_sha256="e" * 64, protection_method="x", timestamp="t")
    assert parse_seal_or_hash(seal.to_json()).protection_method == "x"
    with pytest.raises(ValueError):
        parse_seal_or_hash("{}")
    with pytest.raises(ValueError):
        parse_seal_or_hash("nope")


def test_format_verification_result(tmp_path, face_image):
    info = save_with_hash(face_image, tmp_path / "f.png")
    text = format_verification_result(verify_image_hash(info["saved_to"]))
    assert "UNCHANGED" in text and "f.png" in text


def _run_check_hash(*args):
    env = dict(os.environ, PYTHONPATH=ROOT)
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "check_hash.py"), *args], capture_output=True, text=True, env=env
    )


def test_check_hash_exit_codes(tmp_path, face_image):
    info = save_with_hash(face_image, tmp_path / "c.png")
    assert _run_check_hash("--image", info["saved_to"]).returncode == 0

    arr = np.asarray(Image.open(info["saved_to"]).convert("RGB")).copy()
    arr[1, 1] = 255 - arr[1, 1]
    changed = tmp_path / "changed.png"
    Image.fromarray(arr).save(changed)
    assert _run_check_hash("--image", str(changed), "--hash", info["hash_file"]).returncode == 1

    plain = tmp_path / "plain.png"
    face_image.save(plain)
    assert _run_check_hash("--image", str(plain)).returncode == 2

    printed = _run_check_hash("--image", info["saved_to"], "--print-hash")
    assert printed.stdout.strip() == info["pixel_hash"]


def test_png_text_chunk_does_not_change_pixel_hash(face_image):
    png, seal = seal_image(face_image)
    assert compute_image_hash(Image.open(io.BytesIO(png))) == seal.pixel_hash_sha256
