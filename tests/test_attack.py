import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from pixvault.protectors.attack import feather_mask, pgd_attack, project, synthetic_target  # noqa: E402

shapes = st.tuples(st.integers(1, 2), st.just(3), st.integers(2, 12), st.integers(2, 12))


@given(shapes, st.floats(0.001, 0.3), st.integers(0, 2**31 - 1))
@settings(max_examples=60, deadline=None)
def test_project_invariants(shape, eps, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(shape, generator=gen)
    delta = (torch.rand(shape, generator=gen) - 0.5) * 2
    eps_map = torch.rand((1, 1, *shape[2:]), generator=gen) * eps
    out = project(delta, x, eps_map)
    assert torch.all(out.abs() <= eps_map + 1e-7)
    assert torch.all(x + out >= -1e-7) and torch.all(x + out <= 1 + 1e-7)


@given(st.floats(0.002, 0.1), st.integers(1, 6), st.integers(0, 1000))
@settings(max_examples=20, deadline=None)
def test_pgd_respects_budget_shape_dtype(eps, steps, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(1, 3, 9, 7, generator=gen)
    target = torch.rand(1, 3, 9, 7, generator=gen)
    out = pgd_attack(x, lambda z: ((z - target) ** 2).sum(), eps, steps, random_start=True, generator=gen)
    assert out.shape == x.shape and out.dtype == x.dtype and not out.requires_grad
    assert float((out - x).abs().max()) <= eps + 1e-6
    assert float(out.min()) >= 0 and float(out.max()) <= 1


def test_pgd_decreases_a_simple_loss():
    x = torch.full((1, 3, 8, 8), 0.5)
    out = pgd_attack(x, lambda z: z.mean(), 0.05, steps=10)
    assert torch.allclose(out, x - 0.05, atol=1e-6)  # moves straight to the bound


def test_pgd_shared_budget_with_init():
    x = torch.full((1, 3, 4, 4), 0.5)
    first = pgd_attack(x, lambda z: z.mean(), 0.03, steps=5)
    second = pgd_attack(x, lambda z: -z.mean(), 0.03, steps=20, x_init=first)
    assert float((second - x).abs().max()) <= 0.03 + 1e-6


def test_pgd_zero_budget_and_bad_steps():
    x = torch.rand(1, 3, 4, 4)
    assert torch.equal(pgd_attack(x, lambda z: z.sum(), 0.0, 3), x)
    with pytest.raises(ValueError):
        pgd_attack(x, lambda z: z.sum(), 0.1, 0)


def test_feather_mask():
    m = feather_mask(20, 30, fraction=0.1)
    assert m.shape == (1, 1, 20, 30)
    assert float(m.max()) == 1.0 and float(m[0, 0, 10, 15]) == 1.0
    assert float(m[0, 0, 0, 0]) < 0.05
    assert torch.all((m >= 0) & (m <= 1))


@pytest.mark.parametrize("cosine", [-0.5, -0.2, 0.0, 0.3])
def test_synthetic_target_has_exact_cosine(cosine):
    anchor = torch.nn.functional.normalize(torch.randn(1, 64), dim=1)
    t = synthetic_target(anchor, cosine, torch.Generator().manual_seed(0))
    assert math.isclose(float(t.norm()), 1.0, rel_tol=1e-5)
    assert math.isclose(float((t * anchor).sum()), cosine, abs_tol=1e-5)
    with pytest.raises(ValueError):
        synthetic_target(anchor, 1.5, torch.Generator())
