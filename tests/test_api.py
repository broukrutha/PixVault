import io
import json
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from pixvault import config, imaging, seal
from pixvault.api import create_app


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def png(img):
    return imaging.encode(img)


def test_home_page_has_a_strict_policy(client):
    r = client.get("/")
    assert r.status_code == 200
    policy = r.headers["content-security-policy"]
    assert "unsafe-inline" not in policy and "http" not in policy


def test_status(client):
    body = client.get("/api/status").json()
    assert body["local"] is True
    assert {s["key"] for s in body["strengths"]} == {"low", "medium", "high", "maximum"}


def test_other_websites_cannot_use_it(client):
    files = {"file": ("a.png", b"x")}
    assert client.post("/api/inspect", files=files, headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/status", headers={"host": "evil.example"}).status_code == 403
    assert "access-control-allow-origin" not in client.get("/api/status", headers={"origin": "https://evil.example"}).headers


@pytest.mark.parametrize("path", ["/../server.py", "/%2e%2e/server.py", "/..%2f..%2fserver.py", "/download?path=/etc/passwd"])
def test_files_outside_the_site_are_not_served(client, path):
    assert client.get(path).status_code == 404


def test_bad_uploads(client, monkeypatch):
    assert client.post("/api/inspect", files={"file": ("a.png", b"nope")}).status_code == 422
    assert client.post("/api/protect", files={"file": ("a.png", b"nope")}, data={"method": "x"}).status_code == 422
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 10)
    assert client.post("/api/inspect", files={"file": ("a.png", b"n" * 50)}).status_code == 422


def test_uploads_stay_in_memory(client, monkeypatch, portrait):
    """The page says photos are never saved to disk, so a large upload must not spill into a temp file."""
    import tempfile

    spilled = []
    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", lambda self: spilled.append(self))
    big = png(portrait.resize((1500, 1500)))
    assert len(big) > 1_100_000
    sealed = json.dumps(seal.create(portrait, {}, []))
    assert client.post("/api/check", files={"photo": ("c.png", big), "seal_file": ("s.json", sealed)}).status_code == 200
    assert spilled == []


def test_uploads_without_a_size_are_refused(client):
    assert client.post("/api/inspect", content=iter([b"x" * 10])).status_code == 411
    assert client.post("/api/inspect", content=b"x", headers={"content-length": "999999999"}).status_code == 413


def test_check_against_original(client, portrait):
    edited = portrait.copy()
    edited.paste((10, 200, 10), (300, 300, 480, 480))
    r = client.post("/api/check", files={"photo": ("c.png", png(edited)), "seal_file": ("s.json", json.dumps(seal.create(portrait, {}, [])))})
    body = r.json()
    assert body["verdict"] == "edited" and body["regions"]
    assert "pixels" not in body


def test_check_needs_something_to_compare_with(client, portrait):
    r = client.post("/api/check", files={"photo": ("c.png", png(portrait))})
    assert r.status_code == 422 and "original" in r.json()["detail"]


def test_report_from_a_seal(client, portrait):
    r = client.post("/api/report", files={"photo": ("c.png", png(portrait)), "seal_file": ("s.json", json.dumps(seal.create(portrait, {}, [])))},
                    data={"label": "<b>x</b>"})
    assert r.status_code == 200 and "Exact copy" in r.text and "<b>x</b>" not in r.text


def test_takedown(client):
    body = {"route": "eu", "name": "A", "email": "a@b.c", "platform": "P", "links": "https://x.example/1\nhttps://x.example/2", "confirmed": True}
    assert "2. https://x.example/2" in client.post("/api/takedown", json=body).json()["text"]
    r = client.post("/api/takedown", json={**body, "email": ""})
    assert r.status_code == 422 and set(r.json()["fields"]) == {"email"}
    assert client.post("/api/takedown", content=b"[]").status_code == 422


def test_unknown_job(client):
    assert client.get("/api/jobs/nope").status_code == 404


@pytest.mark.models
def test_protect_then_check(client, portrait_bytes):
    seen = client.post("/api/inspect", files={"file": ("a.jpg", portrait_bytes)}).json()
    assert len(seen["faces"]) == 1

    job = client.post("/api/protect", files={"file": ("a.jpg", portrait_bytes)}, data={"strength": "low"}).json()
    assert client.get(f"/api/jobs/{job['id']}/photo.png").status_code == 409
    for _ in range(240):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["state"] not in ("queued", "running"):
            break
        time.sleep(0.5)
    assert job["state"] == "done", job
    base = f"/api/jobs/{job['id']}"
    photo, sealed = client.get(base + "/photo.png").content, client.get(base + "/seal").content
    assert Image.open(io.BytesIO(photo)).size == (512, 512)
    assert client.get(base + "/change.png").status_code == 200

    r = client.post("/api/check", files={"photo": ("p.png", photo), "seal_file": ("s.json", sealed)}).json()
    assert r["verdict"] == "exact"
    jpg = client.get(base + "/photo.jpg").content
    r = client.post("/api/check", files={"photo": ("p.jpg", jpg), "original": ("o.png", photo)}).json()
    assert r["verdict"] == "resaved" and r["pixels"]["ssim"] > 0.95

    assert client.delete(base).status_code == 204
    assert client.get(base).status_code == 404


@pytest.mark.models
def test_no_face_fails_clearly(client, scene):
    job = client.post("/api/protect", files={"file": ("a.png", png(scene))}).json()
    for _ in range(60):
        job = client.get(f"/api/jobs/{job['id']}").json()
        if job["state"] == "failed":
            break
        time.sleep(0.5)
    assert job["state"] == "failed" and "No clear face" in job["error"]
