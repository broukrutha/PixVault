"""Smoke tests for the Gradio handlers (no browser, no real model)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("gradio")

import app  # noqa: E402
from tests.conftest import make_extractor  # noqa: E402


@pytest.fixture
def gradio_app(monkeypatch, tmp_path):
    ext = make_extractor()
    monkeypatch.setattr(app, "get_extractor", lambda: ext)
    monkeypatch.setattr(app, "OUTPUT_DIR", tmp_path)
    return app


def test_protect_and_verify(gradio_app, face_image):
    method = next(k for k, v in app.PROTECTORS.items() if v == "fawkes")
    strength = next(k for k, v in app.STRENGTH_PRESETS.items() if v == "low")
    path, download, report, seal_text = app.protect_image(np.asarray(face_image), method, strength, True)
    assert path == download and path.endswith(".png") and Path(path).parent == app.OUTPUT_DIR
    assert "surrogate" in report and "SHA-256 SEAL" in seal_text
    assert "UNCHANGED" in app.verify_hash(path, path + ".sha256")
    assert "UNCHANGED" in app.verify_hash(path, None)  # sidecar found automatically


def test_protect_errors_are_reported(gradio_app):
    method, strength = next(iter(app.PROTECTORS)), next(iter(app.STRENGTH_PRESETS))
    assert "ERROR" in app.protect_image(None, method, strength, False)[2]
    assert "ERROR" in app.verify_hash(None, None)


def test_analysis_handlers(gradio_app, face_image):
    a = np.asarray(face_image)
    b = a.copy()
    b[40:50, 60:70] = np.clip(b[40:50, 60:70].astype(int) + 9, 0, 255)
    diff, text = app.compare_images(a, b)
    assert diff.shape == a.shape and "PIXEL DIFFERENCE" in text
    _, _, dots, stats = app.run_threshold_analysis(a, b, 5)
    assert dots.shape == a.shape and "Changed pixels" in stats
    preview, path = app.generate_receipt(a, b, 5, "test")
    assert preview.shape[2] == 3 and Path(path).exists()
    assert "ERROR" in app.compare_images(None, b)[1]


def test_labels_cover_every_method_and_strength():
    from pixvault.protectors import PROTECTORS
    from pixvault.service import STRENGTHS

    assert set(app.PROTECTORS.values()) == set(PROTECTORS)
    assert set(app.STRENGTH_PRESETS.values()) == set(STRENGTHS)
    assert set(app.METHOD_DESCRIPTIONS) == set(app.PROTECTORS)
