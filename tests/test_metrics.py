import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from pixvault.metrics import (
    DEFAULT_MATCH_THRESHOLD,
    compute_embedding_shift,
    compute_linf,
    compute_mean_abs_change,
    compute_psnr,
    compute_ssim,
    cosine_similarity,
    format_report,
    full_report,
    protection_success,
)

images = arrays(np.uint8, st.tuples(st.integers(8, 24), st.integers(8, 24), st.just(3)))


def test_identical_images():
    a = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    assert compute_psnr(a, a) == math.inf
    assert compute_ssim(a, a) == 1.0
    assert compute_linf(a, a) == 0
    assert compute_mean_abs_change(a, a) == 0.0


def test_known_psnr():
    a = np.zeros((16, 16, 3), np.uint8)
    b = a.copy()
    b[...] = 1  # MSE = 1  ->  PSNR = 20 log10(255) = 48.13 dB
    assert abs(compute_psnr(a, b) - 48.13) < 0.01
    assert compute_linf(a, b) == 1


@given(images, st.integers(1, 40))
@settings(max_examples=30, deadline=None)
def test_metric_properties(img, shift):
    noisy = np.clip(img.astype(int) + shift, 0, 255).astype(np.uint8)
    assert 0 <= compute_linf(img, noisy) <= shift
    assert compute_mean_abs_change(img, noisy) <= shift
    assert -1.0 <= compute_ssim(img, noisy) <= 1.0
    psnr = compute_psnr(img, noisy)
    assert psnr == math.inf or psnr >= 20 * math.log10(255 / shift) - 0.01  # rounded to 2 dp


def test_cosine_and_shift():
    a = np.array([1.0, 0.0])
    assert cosine_similarity(a, a) == 1.0
    assert cosine_similarity(a, np.array([0.0, 1.0])) == 0.0
    assert cosine_similarity(a, None) is None
    assert cosine_similarity(a, np.zeros(2)) is None
    shift = compute_embedding_shift(a, np.array([0.0, 1.0]))
    assert shift["cosine_similarity"] == 0.0 and abs(shift["euclidean_distance"] - math.sqrt(2)) < 1e-3
    assert compute_embedding_shift(None, a)["cosine_similarity"] is None


def test_json_safe():
    from pixvault.metrics import json_safe

    assert json_safe({"a": [math.inf, 1.5, np.float32(2.0)], "b": math.nan}) == {"a": [None, 1.5, 2.0], "b": None}


def test_protection_success_uses_threshold():
    assert protection_success(0.1)
    assert not protection_success(DEFAULT_MATCH_THRESHOLD)
    assert not protection_success(None)


def test_full_report_verdicts_and_format():
    a = np.zeros((20, 20, 3), np.uint8)
    b = a.copy()
    b[5:10, 5:10] = 3
    emb = np.array([1.0, 0.0, 0.0])
    low = full_report(a, b, emb, np.array([0.1, 1.0, 0.0]), method="m", face_box=(0, 0, 10, 10))
    assert low["protection"]["below_match_threshold"] is True
    assert "BELOW" in low["protection"]["protection_accuracy"]
    assert low["face_region_quality"]["linf"] == 3
    high = full_report(a, b, emb, emb, method="m")
    assert high["protection"]["below_match_threshold"] is False
    assert "STILL MATCHES" in high["protection"]["protection_accuracy"]
    none = full_report(a, a, None, None)
    assert "NO FACE" in none["protection"]["protection_accuracy"]
    text = format_report(none)
    assert "inf (identical)" in text and "surrogate" in text
