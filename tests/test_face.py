import hashlib
import pickle

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from pixvault.face import (  # noqa: E402
    TRUSTED_WEIGHT_SHA256,
    DetectedFace,
    box_iou,
    face_region,
    hash_pinned_torch_load,
    match_face,
)
from tests.conftest import face_at, make_extractor, make_face_image  # noqa: E402


@pytest.mark.parametrize(
    "box",
    [(45.3, 20.7, 115.2, 108.9), (0.0, 0.0, 50.0, 60.0), (130.0, 90.0, 159.0, 127.0), (-5.0, -3.0, 40.0, 40.0)],
)
def test_face_region_matches_facenet_extract_face(box):
    detect_face = pytest.importorskip("facenet_pytorch.models.utils.detect_face")
    img = make_face_image()
    ours = np.asarray(img.crop(face_region(box, img.width, img.height, 160, 20)).resize((160, 160), Image.BILINEAR))
    theirs = detect_face.extract_face(img, np.array(box), image_size=160, margin=20)
    assert np.array_equal(ours.astype(np.float32), theirs.permute(1, 2, 0).numpy())


def test_face_region_is_never_empty():
    for box in [(200, 200, 210, 210), (5, 5, 5, 5), (-10, -10, -1, -1)]:
        x1, y1, x2, y2 = face_region(box, 100, 80)
        assert 0 <= x1 < x2 <= 100 and 0 <= y1 < y2 <= 80


def test_iou_and_matching():
    a = DetectedFace((0, 0, 10, 10), 0.99)
    b = DetectedFace((5, 0, 15, 10), 0.99)
    assert box_iou(a.box, a.box) == 1.0
    assert abs(box_iou(a.box, b.box) - 1 / 3) < 1e-9
    assert box_iou(a.box, (20, 20, 30, 30)) == 0.0
    cands = [(b, np.ones(2)), (DetectedFace((1, 1, 10, 10), 0.9), np.zeros(2))]
    assert match_face(a, cands)[0].box == (1, 1, 10, 10)
    assert match_face(a, [(DetectedFace((50, 50, 60, 60), 0.9), np.ones(2))]) is None


def test_extractor_filters_low_confidence_and_embeds(face_image):
    ext = make_extractor([face_at(45, 20, 115, 108, 0.99), face_at(0, 0, 30, 30, 0.5)])
    faces = ext.detect_faces(face_image)
    assert len(faces) == 1
    emb = ext.get_embedding(face_image)
    assert emb.shape == (32,) and abs(np.linalg.norm(emb) - 1) < 1e-5
    assert len(ext.embed_image(face_image)) == 1


def test_differentiable_embedding(stub_extractor):
    crop = torch.rand(1, 3, 90, 70, requires_grad=True)
    emb = stub_extractor.embed_crop_tensor(crop)
    emb.sum().backward()
    assert emb.shape == (1, 32) and crop.grad.abs().sum() > 0


class _Payload:
    """Stands in for arbitrary pickled objects (the code-execution risk)."""

    def __init__(self) -> None:
        self.x = 1


def test_untrusted_pickle_is_refused(tmp_path, monkeypatch):
    original_load = torch.load
    path = tmp_path / "weights.pt"
    torch.save({"w": torch.ones(2), "obj": _Payload()}, path, _use_new_zipfile_serialization=False)
    with hash_pinned_torch_load(), pytest.raises(pickle.UnpicklingError):
        torch.load(path)  # unpinned file -> weights_only=True -> arbitrary objects refused
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(TRUSTED_WEIGHT_SHA256, digest, "test file")
    with hash_pinned_torch_load():
        loaded = torch.load(path)  # pinned hash -> full unpickling allowed
    assert torch.equal(loaded["w"], torch.ones(2)) and loaded["obj"].x == 1
    assert torch.load is original_load  # the patch is removed afterwards
