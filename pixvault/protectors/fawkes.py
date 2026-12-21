"""
fawkes.py
---------
Fawkes-style cloaking (Shan et al., "Fawkes: Protecting Privacy against
Unauthorized Deep Learning Models", USENIX Security 2020).

Fawkes perturbs a photo so its *feature* representation moves toward a
different identity ("target"). A model trained on cloaked photos learns the
wrong features for the user, so clean photos of them are later
misrecognised. This is a data-poisoning defence.

What is implemented here:

* loss = expected cosine distance to the target embedding, under EOT,
  minimised with momentum PGD inside an L-infinity budget
  (the original uses a DSSIM budget and Adam in tanh space);
* target = embedding of a real ``target_face`` image if you supply one (as in
  the paper), otherwise a synthetic unit vector with a fixed, low cosine to
  the user's embedding and a random direction (no public face dataset ships
  with this project).

Limits: only one feature extractor is attacked, and Radiya-Dixit et al.
(ICLR 2022) showed that poisoning-style cloaks can be defeated by
recognisers trained later or trained robustly.
"""

from __future__ import annotations

import torch
from PIL import Image

from pixvault.protectors.attack import synthetic_target
from pixvault.protectors.base import AttackContext, BaseProtector


class FawkesProtector(BaseProtector):
    key = "fawkes"
    name = "Fawkes-style cloak (targeted feature-space)"

    def __init__(
        self,
        *args: object,
        target_cosine: float = -0.2,
        target_face: Image.Image | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.target_cosine = target_cosine
        self._target_embedding: torch.Tensor | None = None
        if target_face is not None:
            emb = self.extractor.get_embedding(target_face)
            if emb is None:
                raise ValueError("No face found in target_face.")
            self._target_embedding = torch.from_numpy(emb).reshape(1, -1)

    def prepare(self, x_orig: torch.Tensor, ctx: AttackContext) -> None:
        super().prepare(x_orig, ctx)
        anchor = ctx.cache["anchor"]
        if self._target_embedding is not None:
            ctx.cache["target"] = self._target_embedding.to(anchor)
        else:
            ctx.cache["target"] = synthetic_target(anchor, self.target_cosine, ctx.generator)

    def loss(self, x_adv: torch.Tensor, ctx: AttackContext) -> torch.Tensor:
        # For unit vectors, ||e - t||^2 = 2 - 2 cos(e, t): pulling toward the
        # target is the same as maximising the cosine to it.
        return -self.cos_to(self.embed(x_adv), ctx.cache["target"]).mean()
