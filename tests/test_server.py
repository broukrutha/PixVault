import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from tests.conftest import make_extractor, png_bytes  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    ext = make_extractor()
    monkeypatch.setattr(server, "get_extractor", lambda: ext)
    return TestClient(server.app)


def _upload(img, name="face.png"):
    return (name, png_bytes(img), "image/png")


def test_health_and_ui(client):
    assert client.get("/health").json()["status"] == "ok"
    page = client.get("/")
    assert page.status_code == 200 and "PixVault" in page.text


def test_protect_returns_sealed_png_that_verifies(client, face_image):
    res = client.post(
        "/protect/AMT-GAN", files={"file": _upload(face_image)}, data={"strength": "low", "add_hash": "true"}
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["method"] == "amt_gan" and body["metrics"]["linf"] <= 3
    png = base64.b64decode(body["image"])
    assert Image.open(io.BytesIO(png)).format == "PNG"
    assert body["seal"]["pixel_hash_sha256"] == body["hash"]["hash"]
    seal = json.dumps(body["seal"]).encode()
    check = client.post(
        "/verify", files={"file": ("p.png", png, "image/png"), "hash_file": ("p.sha256", seal, "application/json")}
    )
    assert check.status_code == 200 and check.json()["match"] is True


def test_protect_without_face_is_json_safe(client, monkeypatch, face_image):
    monkeypatch.setattr(server, "get_extractor", lambda: make_extractor(faces=[]))
    res = client.post("/protect/fawkes", files={"file": _upload(face_image)}, data={"strength": "low"})
    assert res.status_code == 200
    assert res.json()["metrics"]["psnr"] is None  # inf PSNR used to crash the JSON encoder


def test_protect_rejects_bad_input(client, face_image):
    assert client.post("/protect/magic", files={"file": _upload(face_image)}).status_code == 400
    assert (
        client.post("/protect/fawkes", files={"file": _upload(face_image)}, data={"strength": "x"}).status_code == 400
    )
    bad = client.post("/protect/fawkes", files={"file": ("x.png", b"not an image", "image/png")})
    assert bad.status_code == 400
    assert client.post("/protect/fawkes").status_code == 422


def test_upload_size_limit(client, monkeypatch, face_image):
    monkeypatch.setattr(server, "SETTINGS", server.SETTINGS.__class__(max_upload_bytes=100))
    assert client.post("/protect/fawkes", files={"file": _upload(face_image)}).status_code == 413


def test_verify_detects_change_and_bad_hash(client, face_image):
    from pixvault.hashing import compute_image_hash

    data = png_bytes(face_image)
    good = client.post(
        "/verify", files={"file": ("a.png", data, "image/png")}, data={"raw_hash": compute_image_hash(face_image)}
    )
    assert good.json()["match"] is True
    arr = np.asarray(face_image).copy()
    arr[3, 3] = 0
    changed = png_bytes(Image.fromarray(arr))
    bad = client.post(
        "/verify", files={"file": ("b.png", changed, "image/png")}, data={"raw_hash": compute_image_hash(face_image)}
    )
    assert bad.json()["match"] is False
    invalid = client.post("/verify", files={"file": ("a.png", data, "image/png")}, data={"raw_hash": "xyz"})
    assert invalid.status_code == 400


def test_verify_does_not_write_files(client, tmp_path, monkeypatch, face_image):
    monkeypatch.chdir(tmp_path)
    client.post("/verify", files={"file": ("../../evil.png", png_bytes(face_image), "image/png")})
    assert list(tmp_path.rglob("*")) == []


def test_analysis_endpoints(client, face_image):
    arr = np.asarray(face_image).copy()
    arr[10:20, 10:20] = np.clip(arr[10:20, 10:20].astype(int) + 8, 0, 255)
    files = {"original": _upload(face_image), "protected": _upload(Image.fromarray(arr))}
    cmp_ = client.post("/analysis/compare", files=files).json()
    assert cmp_["max_diff"] == 8 and cmp_["diff_image"]
    thr = client.post("/analysis/threshold", files=files, data={"threshold": "5"}).json()
    assert thr["changed"] == 100
    assert client.post("/analysis/threshold", files=files, data={"threshold": "999"}).status_code == 400
    rec = client.post("/analysis/receipt", files=files, data={"threshold": "5"}).json()
    assert Image.open(io.BytesIO(base64.b64decode(rec["receipt"]))).size == (900, 780)
    same = client.post("/analysis/compare", files={"original": _upload(face_image), "protected": _upload(face_image)})
    assert same.status_code == 200 and same.json()["psnr"] is None


@pytest.mark.parametrize("name", ["..%5Cserver.py", ".hidden", "a%2F..%2Fserver.py", "%2E%2E"])
def test_download_rejects_traversal_over_http(client, name):
    res = client.get(f"/download/{name}")
    assert res.status_code == 404 or "def download" not in res.text


@pytest.mark.parametrize("name", ["..", "../server.py", "..\\server.py", "/etc/passwd", ".env", "a/../../server.py"])
def test_download_handler_rejects_unsafe_names(name):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as err:
        server.download(name)
    assert err.value.status_code == 404


def test_download_serves_saved_output(client, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "SETTINGS", server.SETTINGS.__class__(output_dir=tmp_path))
    (tmp_path / "protected_x.png").write_bytes(b"\x89PNG")
    assert client.get("/download/protected_x.png").status_code == 200
    assert client.get("/download/missing.png").status_code == 404


def test_no_cors_by_default(client):
    res = client.options("/health", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
    assert "access-control-allow-origin" not in res.headers
