"""
lowkey.py
---------
LowKey-style untargeted attack (Cherepanova et al., "LowKey: Leveraging
Adversarial Attacks to Protect Social Media Users from Facial Recognition",
ICLR 2021).

LowKey pushes the embedding of the protected image away from the embedding
of the original, and makes the attack survive blurring by putting a
Gaussian-smoothed copy of the image *inside* the objective:

    max  sum_models  ||f(A(x')) - f(A(x))|| + ||f(A(G(x'))) - f(A(x))||

where A is input augmentation and G a Gaussian blur. The paper attacks an
ensemble of ArcFace/CosFace models and adds an LPIPS penalty.

What is implemented here: the same two-branch (sharp + smoothed) untargeted
loss under EOT, with random restarts; pass ``ensemble=[...]`` to attack more
than one recogniser at once. The earlier version blurred the perturbation
*after* optimising it, which changed it in a way the optimiser never saw
and mostly weakened it.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from pixvault.eot import gaussian_blur
from pixvault.face import FaceExtractor
from pixvault.protectors.attack import pgd_attack
from pixvault.protectors.base import AttackContext, BaseProtector


class LowKeyProtector(BaseProtector):
    key = "lowkey"
    name = "LowKey-style untargeted attack (smoothed, EOT)"

    def __init__(
        self,
        *args: object,
        restarts: int = 1,
        smooth_sigma: float = 1.5,
        ensemble: Sequence[FaceExtractor] = (),
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.restarts = max(1, int(restarts))
        self.smooth_sigma = smooth_sigma
        self.models: list[FaceExtractor] = [self.extractor, *ensemble]

    def prepare(self, x_orig: torch.Tensor, ctx: AttackContext) -> None:
        with torch.no_grad():
            ctx.cache["anchors"] = [self.embed(x_orig, eot=False, extractor=m) for m in self.models]

    def loss(self, x_adv: torch.Tensor, ctx: AttackContext) -> torch.Tensor:
        smoothed = gaussian_blur(self.aligned(x_adv), self.smooth_sigma)
        total = x_adv.new_zeros(())
        for model, anchor in zip(self.models, ctx.cache["anchors"]):
            total = total + self.cos_to(self.embed(x_adv, extractor=model), anchor).mean()
            total = total + self.cos_to(self.embed(smoothed, extractor=model), anchor).mean()
        return total / (2 * len(self.models))

    def perturb_crop(
        self, x_orig: torch.Tensor, x_init: torch.Tensor | None, ctx: AttackContext
    ) -> torch.Tensor:
        if self.restarts == 1:
            return super().perturb_crop(x_orig, x_init, ctx)
        self.prepare(x_orig, ctx)
        h, w = x_orig.shape[-2:]
        eps_map = self.epsilon * self.budget_map(h, w, ctx).to(x_orig)
        best, best_cos = None, float("inf")
        for restart in range(self.restarts):
            candidate = pgd_attack(
                x_orig,
                lambda x: self.loss(x, ctx),
                eps_map,
                steps=self.steps,
                step_size=self.step_size,
                momentum=self.momentum,
                x_init=x_init,
                random_start=restart > 0,
                generator=ctx.generator,
                log_every=self.log_every,
                label=f"{self.key}#{restart}",
            )
            with torch.no_grad():
                cos = float(self.cos_to(self.embed(candidate, eot=False), ctx.cache["anchors"][0]).mean())
            if cos < best_cos:
                best, best_cos = candidate, cos
        assert best is not None
        return best
