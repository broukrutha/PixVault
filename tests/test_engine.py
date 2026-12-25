"""These run the real recognisers, so the first run downloads about 400 MB."""

import numpy as np
import pytest

from pixvault import audit, engine, faces

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def cloaked(portrait):
    return engine.cloak(portrait, "combined", "medium")


def test_finds_the_face(portrait):
    found = faces.detect(portrait)
    assert len(found) == 1
    x1, y1, x2, y2 = found[0].box
    assert x1 < 225 < x2 and y1 < 125 < y2


def test_fools_a_recogniser_it_never_trained_on(portrait, cloaked):
    result = audit.audit(portrait, *cloaked)
    unseen = [c for c in result["faces"][0]["checks"] if c["independent"]]
    assert unseen and all(c["outcome"] == "hidden" for c in unseen)
    assert result["verdict"] in ("good", "strong")


def test_an_untouched_photo_is_never_called_protected(portrait):
    result = audit.audit(portrait, portrait, faces.detect(portrait))
    assert result["verdict"] == "weak"


def test_only_the_face_changes(portrait, cloaked):
    out, found = cloaked
    diff = np.abs(np.asarray(out).astype(int) - np.asarray(portrait).astype(int)).max(-1)
    x1, y1, x2, y2 = (int(v) for v in found[0].box)
    pad = int((x2 - x1) * 0.35)
    outside = diff.copy()
    outside[max(0, y1 - pad): y2 + pad, max(0, x1 - pad): x2 + pad] = 0
    assert outside.max() == 0
    assert diff.max() > 0
    assert diff.mean() < 3


def test_no_face_is_an_error_not_a_success(scene):
    with pytest.raises(engine.NoFaceError):
        engine.cloak(scene)


def test_can_be_cancelled(portrait):
    import threading

    stop = threading.Event()
    stop.set()
    with pytest.raises(engine.Cancelled):
        engine.cloak(portrait, stop=stop)
