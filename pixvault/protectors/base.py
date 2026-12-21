"""
base.py
-------
Shared protection pipeline. For every detected face:

1. take the face crop with the same geometry the recogniser aligns with,
2. let the subclass define a loss on that crop (``loss``),
3. minimise it with momentum PGD under an L-infinity budget whose edges are
   feathered (``attack.pgd_attack``),
4. write the crop back. Pixels outside the face crops are never changed.

The final image is rounded to 8-bit and clipped so that no channel of any
pixel moves by more than ``round(epsilon * 255)`` levels, which is checked
by the tests. The report is then computed by re-detecting faces in the
protected image (what a third party would do), not by reusing the tensors
the optimiser saw.
"""

from __future__ import annotations

import logging
import math
import secrets
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from PIL import Image

from pixvault.eot import EOT
from pixvault.face import DetectedFace, FaceExtractor, get_default_extractor, match_face
from pixvault.imaging import numpy_to_pil, pil_to_numpy, to_rgb
from pixvault.metrics import DEFAULT_MATCH_THRESHOLD, cosine_similarity, full_report
from pixvault.protectors.attack import feather_mask, pgd_attack

logger = logging.getLogger("pixvault.protect")

DEFAULT_EPSILON = 5 / 255


@dataclass
class AttackContext:
    """Everything a loss needs to know about the face being protected."""

    face: DetectedFace
    region: tuple[int, int, int, int]
    landmarks: np.ndarray | None
    """Landmarks in crop coordinates, or None if the detector gives none."""
    generator: torch.Generator
    index: int = 0
    cache: dict[str, Any] = field(default_factory=dict)


class BaseProtector(ABC):
    """Base class: subclasses implement :meth:`loss` (and optionally :meth:`prepare`)."""

    key = "base"
    name = "BaseProtector"

    def __init__(
        self,
        device: str = "cpu",
        epsilon: float = DEFAULT_EPSILON,
        steps: int = 50,
        *,
        step_size: float | None = None,
        momentum: float = 0.9,
        n_eot: int = 8,
        seed: int | None = None,
        extractor: FaceExtractor | None = None,
        eot: EOT | None = None,
        max_faces: int = 8,
        feather: float = 0.08,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
        log_every: int = 0,
    ) -> None:
        if not 0.0 < float(epsilon) <= 0.5:
            raise ValueError("epsilon is a fraction of the 0-255 range and must be in (0, 0.5]")
        if int(steps) < 1:
            raise ValueError("steps must be >= 1")
        self.device = device
        self.epsilon = float(epsilon)
        self.steps = int(steps)
        self.step_size = step_size
        self.momentum = momentum
        self.seed = secrets.randbits(62) if seed is None else int(seed)
        self.extractor = extractor if extractor is not None else get_default_extractor(device)
        if eot is not None:
            self.eot: EOT | None = eot
        elif n_eot > 0:
            self.eot = EOT(n_transforms=n_eot, seed=self.seed)
        else:
            self.eot = None
        self.max_faces = int(max_faces)
        self.feather = feather
        self.threshold = threshold
        self.log_every = log_every

    # ── the parts a subclass customises ──────────────────────────────────────
    @property
    def epsilon_255(self) -> int:
        """Budget in 0-255 levels; the guaranteed per-channel bound on the output."""
        return int(math.floor(self.epsilon * 255 + 1e-6))

    def prepare(self, x_orig: torch.Tensor, ctx: AttackContext) -> None:
        """Compute what the loss needs from the clean crop (default: its embedding)."""
        with torch.no_grad():
            ctx.cache["anchor"] = self.embed(x_orig, eot=False)

    @abstractmethod
    def loss(self, x_adv: torch.Tensor, ctx: AttackContext) -> torch.Tensor:
        """Scalar to minimise for the crop ``x_adv`` (1,3,h,w) in [0,1]."""

    def budget_map(self, height: int, width: int, ctx: AttackContext) -> torch.Tensor:
        """Per-pixel budget in [0,1] (multiplied by ``epsilon``)."""
        return feather_mask(height, width, self.feather)

    # ── helpers for subclasses ───────────────────────────────────────────────
    def aligned(self, x: torch.Tensor, extractor: FaceExtractor | None = None) -> torch.Tensor:
        """Differentiably resize a crop to the recogniser's input size."""
        import torch.nn.functional as F

        side = (extractor or self.extractor).image_size
        size = (side, side)
        if tuple(x.shape[-2:]) == size:
            return x
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)

    def embed(self, x: torch.Tensor, eot: bool = True, extractor: FaceExtractor | None = None) -> torch.Tensor:
        """(1,3,h,w) crop -> (N,D) unit embeddings of N EOT samples (N=1 if eot=False)."""
        ext = extractor or self.extractor
        batch = self.aligned(x, ext)
        if eot and self.eot is not None:
            batch = self.eot.sample(batch)
        return ext.embed_aligned(batch)

    @staticmethod
    def cos_to(emb: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Per-row cosine between (N,D) unit embeddings and a (1,D) reference."""
        ref = ref.reshape(1, -1)
        return (emb * ref).sum(dim=1) / (ref.norm(dim=1) + 1e-12)

    # ── the attack on one crop ───────────────────────────────────────────────
    def perturb_crop(
        self, x_orig: torch.Tensor, x_init: torch.Tensor | None, ctx: AttackContext
    ) -> torch.Tensor:
        """Return the protected crop; ``|result - x_orig| <= epsilon``."""
        self.prepare(x_orig, ctx)
        h, w = x_orig.shape[-2:]
        eps_map = self.epsilon * self.budget_map(h, w, ctx).to(x_orig)
        return pgd_attack(
            x_orig,
            lambda x: self.loss(x, ctx),
            eps_map,
            steps=self.steps,
            step_size=self.step_size,
            momentum=self.momentum,
            x_init=x_init,
            generator=ctx.generator,
            log_every=self.log_every,
            label=self.key,
        )

    # ── the whole image ──────────────────────────────────────────────────────
    def _contexts(self, image: Image.Image) -> list[AttackContext]:
        faces = self.extractor.detect_faces(image)[: self.max_faces]
        contexts = []
        for i, face in enumerate(faces):
            region = self.extractor.region(face, image.width, image.height)
            lm = None
            if face.landmarks is not None:
                lm = np.asarray(face.landmarks, np.float32) - np.array(region[:2], np.float32)
            gen = torch.Generator().manual_seed((self.seed + 7919 * i) % (2**63))
            contexts.append(AttackContext(face=face, region=region, landmarks=lm, generator=gen, index=i))
        return contexts

    def _finalize(self, original: np.ndarray, work: np.ndarray) -> np.ndarray:
        """Round to uint8 and clip to the guaranteed L-infinity bound."""
        e = self.epsilon_255
        out = np.rint(work * 255.0)
        out = np.clip(out, original.astype(np.int16) - e, original.astype(np.int16) + e)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _run(self, pil: Image.Image, stage_hook: Any = None) -> tuple[np.ndarray, np.ndarray, list[AttackContext]]:
        original = pil_to_numpy(pil)
        work = original.astype(np.float32) / 255.0
        contexts = self._contexts(pil)
        dev = self.extractor.device
        for ctx in contexts:
            left, top, right, bottom = ctx.region
            x_orig = torch.from_numpy(original[top:bottom, left:right].astype(np.float32) / 255.0)
            x_init = torch.from_numpy(work[top:bottom, left:right].copy())
            x_orig = x_orig.permute(2, 0, 1).unsqueeze(0).to(dev)
            x_init = x_init.permute(2, 0, 1).unsqueeze(0).to(dev)
            logger.info("[%s] face %d region=%s", self.key, ctx.index, ctx.region)
            x_adv = self.perturb_crop(x_orig, x_init, ctx)
            work[top:bottom, left:right] = x_adv.squeeze(0).permute(1, 2, 0).cpu().numpy()
        return original, self._finalize(original, work), contexts

    def protect(self, pil_image: Image.Image) -> tuple[Image.Image, dict[str, Any]]:
        """Protect every face in ``pil_image``. Returns ``(protected_image, report)``."""
        start = time.perf_counter()
        pil = to_rgb(pil_image)
        original, protected, contexts = self._run(pil)
        protected_pil = numpy_to_pil(protected)
        report = self.build_report(pil, protected_pil, contexts)
        report["elapsed_seconds"] = round(time.perf_counter() - start, 1)
        return protected_pil, report

    def build_report(
        self, original: Image.Image, protected: Image.Image, contexts: list[AttackContext], method: str | None = None
    ) -> dict[str, Any]:
        """Measure the result the way a third party would: detect again, then embed."""
        orig_arr, prot_arr = pil_to_numpy(original), pil_to_numpy(protected)
        before = self.extractor.embed_image(original)
        after = self.extractor.embed_image(protected)
        faces = []
        for face, emb in before[: self.max_faces]:
            match = match_face(face, after)
            cos = None if match is None else cosine_similarity(emb, match[1])
            faces.append(
                {
                    "box": [round(v, 1) for v in face.box],
                    "detected_after_protection": match is not None,
                    "cosine": None if cos is None else round(cos, 4),
                    "below_match_threshold": cos is not None and cos < self.threshold,
                }
            )
        primary_before = before[0] if before else None
        primary_after = match_face(primary_before[0], after) if primary_before else None
        region = contexts[0].region if contexts else None
        report = full_report(
            orig_arr,
            prot_arr,
            primary_before[1] if primary_before else None,
            primary_after[1] if primary_after else None,
            method=method or self.name,
            threshold=self.threshold,
            face_box=region,
        )
        if not contexts:
            report["protection"]["protection_accuracy"] = "NO FACE DETECTED: image returned unchanged"
        elif primary_before is not None and primary_after is None:
            report["protection"]["protection_accuracy"] = (
                "FACE NO LONGER DETECTED by the surrogate detector after protection"
            )
        report.update(
            {
                "faces": faces,
                "faces_protected": len(contexts),
                "epsilon_255": self.epsilon_255,
                "steps": self.steps,
                "eot_samples": 0 if self.eot is None else self.eot.n_transforms,
                "model": self.extractor.name,
            }
        )
        return report
