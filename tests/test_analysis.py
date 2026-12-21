import numpy as np

from pixvault.analysis import (
    GREEN,
    RED,
    amplified_diff,
    annotate_dot_map,
    diff_stats,
    dot_map,
    format_diff_report,
    render_receipt,
)


def _pair():
    a = np.full((40, 50, 3), 100, np.uint8)
    b = a.copy()
    b[0:10, 0:10] += 9  # brighter
    b[20:25, 20:30] -= 7  # darker
    b[30:32, 40:42] += 2  # below threshold
    return a, b


def test_diff_stats_counts():
    a, b = _pair()
    s = diff_stats(a, b, threshold=5)
    assert s["changed"] == 100 + 50
    assert s["brighter"] == 100 and s["darker"] == 50
    assert s["max_diff"] == 9
    assert s["unchanged"] == 40 * 50 - 150
    assert not s["identical"] and not s["resized_for_comparison"]
    assert diff_stats(a, a)["identical"] and diff_stats(a, a)["psnr"] is None


def test_resized_pair_is_flagged():
    a, _ = _pair()
    s = diff_stats(a, np.zeros((20, 25, 3), np.uint8))
    assert s["resized_for_comparison"]
    assert "approximate" in format_diff_report(s)


def test_dot_map_colours_and_region():
    a, b = _pair()
    dots = dot_map(a, b, threshold=5, dilate=0)
    assert tuple(dots[5, 5]) == RED
    assert tuple(dots[22, 25]) == GREEN
    assert tuple(dots[31, 41]) == tuple(a[31, 41])  # change of 2 is below the threshold
    only_top = dot_map(a, b, threshold=5, region=(0, 0, 15, 15), dilate=0)
    assert tuple(only_top[22, 25]) == tuple(a[22, 25])
    annotated = annotate_dot_map(dots, diff_stats(a, b, 5))
    assert annotated.shape == dots.shape


def test_amplified_diff():
    a, b = _pair()
    d = amplified_diff(a, b, gain=10)
    assert d[5, 5, 0] == 90 and d.dtype == np.uint8


def test_receipt_renders_without_protection_claims():
    a, b = _pair()
    img = render_receipt(a, b, threshold=5, method_label="test")
    assert img.size == (900, 780)
    with_measure = render_receipt(a, b, 5, "t", protection={"cosine": 0.2, "threshold": 0.4})
    assert with_measure.size == img.size
