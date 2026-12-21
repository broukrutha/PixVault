import json

import pytest

pytest.importorskip("torch")

import pixvault.face  # noqa: E402
import pixvault.service  # noqa: E402
from pixvault.cli import main  # noqa: E402
from tests.conftest import make_extractor  # noqa: E402


@pytest.fixture
def stub_model(monkeypatch):
    ext = make_extractor()
    monkeypatch.setattr(pixvault.service, "get_default_extractor", lambda *a, **k: ext)
    monkeypatch.setattr(pixvault.face, "get_default_extractor", lambda *a, **k: ext)
    return ext


def test_protect_verify_hash_roundtrip(tmp_path, face_image, stub_model, capsys):
    src = tmp_path / "in.png"
    face_image.save(src)
    out = tmp_path / "out.jpg"
    report = tmp_path / "report.json"
    code = main(
        [
            "protect",
            str(src),
            "-o",
            str(out),
            "--method",
            "ulixes",
            "--strength",
            "low",
            "--seal",
            "--seed",
            "1",
            "--json",
            str(report),
        ]
    )
    assert code == 0
    png = tmp_path / "out.png"
    assert png.exists() and (tmp_path / "out.png.sha256").exists()
    assert json.loads(report.read_text())["image_quality"]["linf"] <= 3
    assert main(["verify", str(png)]) == 0
    capsys.readouterr()
    assert main(["hash", str(png)]) == 0
    digest = capsys.readouterr().out.strip()
    assert len(digest) == 64
    assert main(["verify", str(src), "--hash", digest]) == 1
    assert main(["verify", str(src)]) == 2


def test_evaluate_command(tmp_path, face_image, stub_model, capsys):
    a = tmp_path / "a.png"
    face_image.save(a)
    out_json = tmp_path / "eval.json"
    assert main(["evaluate", "--original", str(a), "--protected", str(a), "--held-out", "--json", str(out_json)]) == 0
    assert "PIXVAULT EVALUATION" in capsys.readouterr().out
    data = json.loads(out_json.read_text())
    assert data["quality"]["psnr_db"] is None  # inf is written as null, not invalid JSON


def test_benchmark_command(tmp_path, face_image, stub_model):
    a = tmp_path / "a.png"
    face_image.save(a)
    out_json = tmp_path / "bench.json"
    code = main(
        ["benchmark", str(a), "--methods", "fawkes", "--strength", "low", "--held-out", "--json", str(out_json)]
    )
    assert code == 0
    summary = json.loads(out_json.read_text())["summary"]["fawkes"]
    assert summary["images"] == 1 and summary["linf_max"] <= 3


def test_missing_file_is_reported(tmp_path, capsys):
    assert main(["hash", str(tmp_path / "missing.png")]) == 2
    assert "error" in capsys.readouterr().err
