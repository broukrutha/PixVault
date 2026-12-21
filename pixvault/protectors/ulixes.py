"""
ulixes.py
---------
Ulixes-style identity-cluster evasion (Cilloni et al., "Ulixes: Facial
Recognition Privacy with Adversarial Machine Learning", PoPETs 2022).

Ulixes targets the *inference* stage: it moves a face's embedding out of
the cluster formed by the user's other photos, so clustering and
classification no longer group it with them, using a triplet-style loss.

What is implemented here:

* the identity cluster centre is the mean embedding of augmented copies of
  the clean face (plus any ``reference_faces`` of the same person you pass);
* loss = triplet hinge  max(0, cos(e, centre) - cos(e, impostor) + margin)
  plus an untargeted term cos(e, centre), averaged over EOT samples;
* the impostor is a synthetic embedding with low cosine to the centre.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from pixvault.protectors.attack import synthetic_target
from pixvault.protectors.base import AttackContext, BaseProtector


class UlixesProtector(BaseProtector):
    key = "ulixes"
    name = "Ulixes-style cluster evasion (triplet loss)"

    def __init__(
        self,
        *args: object,
        margin: float = 0.5,
        impostor_cosine: float = -0.2,
        reference_faces: Sequence[Image.Image] = (),
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.margin = margin
        self.impostor_cosine = impostor_cosine
        refs = [self.extractor.get_embedding(img) for img in reference_faces]
        self._references = [torch.from_numpy(r).reshape(1, -1) for r in refs if r is not None]

    def prepare(self, x_orig: torch.Tensor, ctx: AttackContext) -> None:
        with torch.no_grad():
            members = [self.embed(x_orig, eot=self.eot is not None)]
            members += [r.to(members[0]) for r in self._references]
            centre = F.normalize(torch.cat(members).mean(dim=0, keepdim=True), dim=1)
        ctx.cache["centre"] = centre
        ctx.cache["impostor"] = synthetic_target(centre, self.impostor_cosine, ctx.generator)

    def loss(self, x_adv: torch.Tensor, ctx: AttackContext) -> torch.Tensor:
        emb = self.embed(x_adv)
        to_centre = self.cos_to(emb, ctx.cache["centre"])
        to_impostor = self.cos_to(emb, ctx.cache["impostor"])
        triplet = torch.clamp(to_centre - to_impostor + self.margin, min=0.0)
        return (triplet + to_centre).mean()
