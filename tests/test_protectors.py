import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pixvault.metrics import cosine_similarity  # noqa: E402
from pixvault.protectors import PROTECTORS, CombinedProtector  # noqa: E402
from pixvault.protectors.amt_gan import makeup_region_mask  # noqa: E402
from pixvault.service import STRENGTHS, normalize_method, normalize_strength, protect_image  # noqa: E402
from tests.conftest import face_at, make_extractor  # noqa: E402

EPS = 6 / 255
FAST = {"steps": 6, "n_eot": 2, "seed": 0}


def _protect(key, image, extractor, **kw):
    params = {**FAST, **kw}
    protector = PROTECTORS[key]("cpu", params.pop("epsilon", EPS), params.pop("steps"), extractor=extractor, **params)
    return protector, *protector.protect(image)


@pytest.mark.parametrize("key", sorted(PROTECTORS))
def test_invariants(key, face_image, stub_extractor):
    protector, out, report = _protect(key, face_image, stub_extractor)
    orig = np.asarray(face_image)
    prot = np.asarray(out)
    assert out.size == face_image.size and out.mode == "RGB" and prot.dtype == np.uint8
    linf = int(np.abs(orig.astype(int) - prot.astype(int)).max())
    assert 0 < linf <= protector.epsilon_255 == 6
    assert report["image_quality"]["linf"] == linf
    # Pixels outside the face crop are untouched.
    x1, y1, x2, y2 = stub_extractor.region(stub_extractor.detect_faces(face_image)[0], *face_image.size)
    outside = np.ones(orig.shape[:2], bool)
    outside[y1:y2, x1:x2] = False
    assert np.array_equal(orig[outside], prot[outside])
    assert report["faces_protected"] == 1 and report["epsilon_255"] == 6
    assert "face_region_quality" in report


@pytest.mark.parametrize("key", ["fawkes", "lowkey", "ulixes", "combined"])
def test_embedding_moves_away(key, face_image):
    ext = make_extractor()
    _, out, _ = _protect(key, face_image, ext, steps=25, epsilon=12 / 255)
    before = ext.get_embedding(face_image)
    after = ext.get_embedding(out)
    assert cosine_similarity(before, after) < 0.995


def test_deterministic_with_seed(face_image, stub_extractor):
    _, a, _ = _protect("fawkes", face_image, stub_extractor, seed=3)
    _, b, _ = _protect("fawkes", face_image, stub_extractor, seed=3)
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_no_face_returns_unchanged_copy(face_image):
    ext = make_extractor(faces=[])
    _, out, report = _protect("lowkey", face_image, ext)
    assert np.array_equal(np.asarray(out), np.asarray(face_image))
    assert out is not face_image
    assert "NO FACE" in report["protection"]["protection_accuracy"]
    assert report["faces_protected"] == 0


def test_every_face_is_protected(face_image):
    faces = [face_at(5, 5, 60, 70), face_at(95, 40, 155, 120)]
    ext = make_extractor(faces)
    _, out, report = _protect("fawkes", face_image, ext)
    diff = np.abs(np.asarray(out).astype(int) - np.asarray(face_image).astype(int)).max(axis=2)
    for face in faces:
        x1, y1, x2, y2 = ext.region(face, *face_image.size)
        assert diff[y1:y2, x1:x2].max() > 0
    assert report["faces_protected"] == 2 and len(report["faces"]) == 2


def test_combined_shares_one_budget(face_image, stub_extractor):
    protector = CombinedProtector("cpu", 4 / 255, 8, extractor=stub_extractor, n_eot=2, seed=0)
    out, overall, stages = protector.protect_with_stage_metrics(face_image)
    linf = np.abs(np.asarray(out).astype(int) - np.asarray(face_image).astype(int)).max()
    assert linf <= 4  # four stages, still one budget
    assert [s["method"] for s in stages] == ["Fawkes", "LowKey", "AMT-GAN", "Ulixes"]
    assert all(s["image_quality"]["linf"] <= 4 for s in stages)


def test_amt_gan_only_changes_makeup_regions(face_image, stub_extractor):
    _, out, _ = _protect("amt_gan", face_image, stub_extractor)
    face = stub_extractor.detect_faces(face_image)[0]
    x1, y1, x2, y2 = stub_extractor.region(face, *face_image.size)
    lm = face.landmarks - np.array([x1, y1], np.float32)
    mask = makeup_region_mask(y2 - y1, x2 - x1, lm)
    diff = np.abs(np.asarray(out).astype(int) - np.asarray(face_image).astype(int)).max(axis=2)[y1:y2, x1:x2]
    assert diff[mask < 1e-3].max() == 0
    assert diff[mask > 0.5].max() > 0


def test_makeup_mask_fallback_without_landmarks():
    mask = makeup_region_mask(100, 80, None)
    assert mask.shape == (100, 80) and 0 < mask.mean() < 0.5


def test_parameter_validation(stub_extractor):
    with pytest.raises(ValueError):
        PROTECTORS["fawkes"]("cpu", 0.0, 5, extractor=stub_extractor)
    with pytest.raises(ValueError):
        PROTECTORS["fawkes"]("cpu", 0.01, 0, extractor=stub_extractor)


def test_service_names_and_presets(face_image, stub_extractor):
    assert normalize_method("AMT-GAN") == "amt_gan"
    assert normalize_method("Low Key") == "lowkey"
    assert normalize_strength(" HIGH ") == "high"
    with pytest.raises(ValueError):
        normalize_method("magic")
    with pytest.raises(ValueError):
        normalize_strength("ultra")
    assert [s.epsilon_255 for s in STRENGTHS.values()] == sorted(s.epsilon_255 for s in STRENGTHS.values())
    result = protect_image(face_image, "ulixes", "low", extractor=stub_extractor, seed=0, n_eot=1)
    assert result.method == "ulixes" and result.report["strength"] == "low"
    assert result.report["image_quality"]["linf"] <= 3
    assert "surrogate" in result.report_text
    combined = protect_image(face_image, "combined", "low", extractor=stub_extractor, seed=0, n_eot=1)
    assert len(combined.stage_reports) == 4 and "per-stage" in combined.report_text
