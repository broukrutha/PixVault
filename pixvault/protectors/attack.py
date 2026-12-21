"""
attack.py
---------
The optimiser shared by every protector: projected gradient descent with
momentum (MI-FGSM, Dong et al., CVPR 2018) under a per-pixel L-infinity
budget (Madry et al., ICLR 2018).

The image ``x`` and the perturbation live in [0, 1] pixel space, at the
resolution of the face crop that will be written back to the photo. That
means the budget is enforced on exactly the pixels the user sees, rather
than on a 160x160 tensor that is later blurred, resized and blended.

Invariants (tested in ``tests/test_attack.py``):

* ``|x_adv - x_orig| <= eps_map`` element-wise, so never more than ``epsilon``,
* ``0 <= x_adv <= 1``,
* shape, dtype and device are preserved.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import torch
import torch.nn.functional as F

logger = logging.getLogger("pixvault.attack")


def project(delta: torch.Tensor, x_orig: torch.Tensor, eps_map: torch.Tensor) -> torch.Tensor:
    """Clip ``delta`` into the budget, then into the valid pixel range."""
    delta = torch.maximum(torch.minimum(delta, eps_map), -eps_map)
    return (x_orig + delta).clamp(0.0, 1.0) - x_orig


def pgd_attack(
    x_orig: torch.Tensor,
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    eps_map: torch.Tensor | float,
    steps: int,
    step_size: float | None = None,
    momentum: float = 0.9,
    x_init: torch.Tensor | None = None,
    random_start: bool = False,
    generator: torch.Generator | None = None,
    log_every: int = 0,
    label: str = "pgd",
) -> torch.Tensor:
    """Minimise ``loss_fn(x_adv)`` subject to ``|x_adv - x_orig| <= eps_map``.

    ``x_init`` lets several stages share one budget: each stage starts where
    the previous one stopped, but is always projected around ``x_orig``.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    x_orig = x_orig.detach()
    eps_map = torch.as_tensor(eps_map, dtype=x_orig.dtype, device=x_orig.device)
    eps_max = float(eps_map.max())
    if eps_max <= 0:
        return x_orig.clone() if x_init is None else project(x_init - x_orig, x_orig, eps_map) + x_orig
    alpha = step_size if step_size is not None else 2.5 * eps_max / steps

    delta = torch.zeros_like(x_orig) if x_init is None else (x_init.detach() - x_orig)
    if random_start:
        noise = torch.rand(x_orig.shape, generator=generator).to(x_orig) * 2 - 1
        delta = delta + noise * eps_map
    delta = project(delta, x_orig, eps_map)
    accumulated = torch.zeros_like(x_orig)

    for step in range(steps):
        delta.requires_grad_(True)
        loss = loss_fn(x_orig + delta)
        (grad,) = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            grad = grad / (grad.abs().mean() + 1e-12)
            accumulated = momentum * accumulated + grad
            delta = project(delta - alpha * accumulated.sign(), x_orig, eps_map)
        if log_every and (step + 1) % log_every == 0:
            logger.info("[%s] step %d/%d loss=%.4f", label, step + 1, steps, float(loss))
    return (x_orig + delta).detach()


def feather_mask(height: int, width: int, fraction: float = 0.08, min_px: int = 3) -> torch.Tensor:
    """(1,1,H,W) mask: 1 in the middle, raised-cosine ramp to 0 at the borders.

    Tapering the budget at the crop edge avoids a visible seam where the
    protected crop meets the untouched background.
    """

    def ramp(n: int) -> torch.Tensor:
        width_px = max(min_px, int(round(n * fraction)))
        idx = torch.arange(n, dtype=torch.float32)
        dist = torch.minimum(idx + 0.5, n - idx - 0.5)
        t = (dist / width_px).clamp(0.0, 1.0)
        return 0.5 - 0.5 * torch.cos(math.pi * t)

    return (ramp(height).view(-1, 1) * ramp(width).view(1, -1)).view(1, 1, height, width)


def synthetic_target(anchor: torch.Tensor, cosine: float, generator: torch.Generator) -> torch.Tensor:
    """A unit vector whose cosine with ``anchor`` is exactly ``cosine``.

    Used as a stand-in "other identity" when no real target face is given:
    the direction orthogonal to the anchor is random, so it is not
    predictable from the image alone.
    """
    if not -1.0 <= cosine <= 1.0:
        raise ValueError("cosine must be in [-1, 1]")
    a = F.normalize(anchor.reshape(1, -1).float(), dim=1)
    r = torch.randn(a.shape, generator=generator).to(a)
    r = r - (r * a).sum() * a
    u = F.normalize(r, dim=1)
    target = cosine * a + math.sqrt(max(0.0, 1.0 - cosine**2)) * u
    return F.normalize(target, dim=1).to(anchor.dtype)
