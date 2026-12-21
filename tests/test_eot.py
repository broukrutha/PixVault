import io

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from pixvault.eot import _LUMA_Q, EOT, diff_jpeg, gaussian_blur, quality_table, round_ste  # noqa: E402
from tests.conftest import make_face_image  # noqa: E402


def _tensor(img):
    return torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1).unsqueeze(0)


def _psnr(a, b):
    return 10 * np.log10(255.0**2 / np.mean((a.astype(float) - b.astype(float)) ** 2))


@pytest.mark.parametrize("quality", [50, 75, 90])
def test_diff_jpeg_matches_pillow(quality):
    img = make_face_image(64, 48, seed=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    pil = np.asarray(Image.open(buf))
    ours = (diff_jpeg(_tensor(img), quality)[0].permute(1, 2, 0).numpy() * 255).round()
    # Same distortion level as real JPEG, and close to Pillow's output.
    assert abs(_psnr(ours, np.asarray(img)) - _psnr(pil, np.asarray(img))) < 1.5
    assert _psnr(ours, pil) > 32


def test_diff_jpeg_gradient_and_odd_sizes():
    x = torch.rand(2, 3, 37, 29, requires_grad=True)
    y = diff_jpeg(x, 60)
    assert y.shape == x.shape and float(y.detach().min()) >= 0 and float(y.detach().max()) <= 1
    y.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_round_ste_and_quality_table():
    x = torch.tensor([0.4, 1.6], requires_grad=True)
    y = round_ste(x)
    assert y.tolist() == [0.0, 2.0]
    y.sum().backward()
    assert x.grad.tolist() == [1.0, 1.0]
    assert torch.equal(quality_table(_LUMA_Q, 50), _LUMA_Q)
    assert quality_table(_LUMA_Q, 100).max() == 1
    assert quality_table(_LUMA_Q, 1).min() >= 1


def test_blur_preserves_constant_and_shape():
    x = torch.full((1, 3, 20, 20), 0.5)
    assert torch.allclose(gaussian_blur(x, 1.0), x, atol=1e-6)


def test_eot_shape_range_identity_and_determinism():
    x = _tensor(make_face_image(48, 48))
    a = EOT(6, seed=1).sample(x)
    b = EOT(6, seed=1).sample(x)
    c = EOT(6, seed=2).sample(x)
    assert a.shape == (6, 3, 48, 48)
    assert float(a.min()) >= 0 and float(a.max()) <= 1
    assert torch.equal(a, b) and not torch.equal(a, c)
    assert torch.allclose(a[0], x[0], atol=1e-5), "sample 0 is the untransformed image"


def test_eot_is_differentiable():
    x = _tensor(make_face_image(48, 48)).requires_grad_(True)
    EOT(4, seed=0, jpeg_prob=1.0, blur_prob=1.0, resize_prob=1.0).sample(x).mean().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
