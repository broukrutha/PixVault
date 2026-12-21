"""Checks against the real facenet-pytorch models.

Skipped unless PIXVAULT_TEST_WEIGHTS=1, because they download ~110 MB of
weights from GitHub the first time. They use the sample photos in images/.
"""

import os
from pathlib import Path

import pytest

if os.environ.get("PIXVAULT_TEST_WEIGHTS") != "1":
    pytest.skip("set PIXVAULT_TEST_WEIGHTS=1 to run real-model tests", allow_module_level=True)

import numpy as np  # noqa: E402

from pixvault.face import get_default_extractor  # noqa: E402
from pixvault.imaging import load_image_file  # noqa: E402
from pixvault.metrics import cosine_similarity  # noqa: E402
from pixvault.service import protect_image  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "images" / "t1.jpeg"


@pytest.fixture(scope="module")
def real():
    if not SAMPLE.exists():
        pytest.skip("sample image not present")
    return get_default_extractor(), load_image_file(SAMPLE)


def test_weights_load_and_embed(real):
    ext, img = real
    emb = ext.get_embedding(img)
    assert emb is not None and emb.shape == (512,)
    assert abs(np.linalg.norm(emb) - 1.0) < 1e-4


def test_protection_lowers_white_box_cosine(real):
    ext, img = real
    result = protect_image(img, "lowkey", "medium", extractor=ext, seed=0)
    assert result.report["image_quality"]["linf"] <= 5
    cos = cosine_similarity(ext.get_embedding(img), ext.get_embedding(result.image))
    assert cos < 0.4
