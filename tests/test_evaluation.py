import numpy as np
import pytest

pytest.importorskip("torch")

from pixvault.evaluation import DEFAULT_TRANSFORMS, evaluate_pair, format_evaluation  # noqa: E402
from tests.conftest import make_extractor  # noqa: E402


def test_evaluation_structure_and_controls(face_image):
    ext, other = make_extractor(seed=0), make_extractor(seed=1)
    noisy = np.clip(np.asarray(face_image).astype(int) + 3, 0, 255).astype(np.uint8)
    from PIL import Image

    result = evaluate_pair(face_image, Image.fromarray(noisy), [ext, other], white_box=[ext.name])
    assert result["quality"]["linf"] == 3
    assert set(result["models"]) == {"stub-0", "stub-1"}
    assert result["models"]["stub-0"]["role"].startswith("white-box")
    assert result["models"]["stub-1"]["role"] == "held-out"
    rows = result["models"]["stub-0"]["rows"]
    assert [r["transform"] for r in rows] == [t.name for t in DEFAULT_TRANSFORMS]
    assert rows[0]["control_cosine"] == pytest.approx(1.0, abs=1e-4)
    text = format_evaluation(result)
    assert "held-out" in text and "jpeg_q50" in text


def test_evaluation_without_face(face_image):
    result = evaluate_pair(face_image, face_image, [make_extractor(faces=[])])
    assert "error" in next(iter(result["models"].values()))


def test_evaluation_rejects_size_mismatch(face_image):
    with pytest.raises(ValueError):
        evaluate_pair(face_image, face_image.resize((10, 10)), [make_extractor()])
