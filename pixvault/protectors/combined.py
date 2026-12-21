"""
combined.py
-----------
Runs the four methods one after another on each face, **sharing one
L-infinity budget**: every stage starts from the previous stage's result
but is projected back around the original pixels. The total change is
therefore bounded by the chosen strength, not by four times it, which the
earlier version allowed.

Order: Fawkes (targeted) -> LowKey (untargeted, smoothed) -> AMT-GAN-style
(regions) -> Ulixes (cluster). Later stages can partly undo earlier ones;
the per-stage report shows what each stage did.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from PIL import Image

from pixvault.imaging import numpy_to_pil, to_rgb
from pixvault.protectors.amt_gan import AMTGANProtector
from pixvault.protectors.base import DEFAULT_EPSILON, AttackContext, BaseProtector
from pixvault.protectors.fawkes import FawkesProtector
from pixvault.protectors.lowkey import LowKeyProtector
from pixvault.protectors.ulixes import UlixesProtector

STAGES: tuple[tuple[str, type[BaseProtector]], ...] = (
    ("Fawkes", FawkesProtector),
    ("LowKey", LowKeyProtector),
    ("AMT-GAN", AMTGANProtector),
    ("Ulixes", UlixesProtector),
)


class CombinedProtector(BaseProtector):
    key = "combined"
    name = "Combined (Fawkes + LowKey + AMT-GAN + Ulixes, one shared budget)"

    def __init__(
        self,
        device: str = "cpu",
        epsilon: float = DEFAULT_EPSILON,
        steps: int = 50,
        *,
        stage_steps: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(device, epsilon, steps, **kwargs)
        per_stage = stage_steps if stage_steps is not None else max(10, self.steps // 2)
        shared = {
            k: v
            for k, v in kwargs.items()
            if k in {"step_size", "momentum", "max_faces", "feather", "threshold", "log_every"}
        }
        self.pipeline: list[tuple[str, BaseProtector]] = [
            (
                label,
                cls(
                    device,
                    self.epsilon,
                    per_stage,
                    seed=self.seed + i,
                    extractor=self.extractor,
                    eot=self.eot,
                    n_eot=0 if self.eot is None else self.eot.n_transforms,
                    **shared,
                ),
            )
            for i, (label, cls) in enumerate(STAGES)
        ]
        self._snapshots: list[tuple[int, str, torch.Tensor]] = []

    def loss(self, x_adv: torch.Tensor, ctx: AttackContext) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError("CombinedProtector delegates to its stages")

    def perturb_crop(
        self, x_orig: torch.Tensor, x_init: torch.Tensor | None, ctx: AttackContext
    ) -> torch.Tensor:
        current = x_init
        for label, stage in self.pipeline:
            stage_ctx = AttackContext(
                face=ctx.face,
                region=ctx.region,
                landmarks=ctx.landmarks,
                generator=ctx.generator,
                index=ctx.index,
            )
            current = stage.perturb_crop(x_orig, current, stage_ctx)
            self._snapshots.append((ctx.index, label, current.detach().clone()))
        assert current is not None
        return current

    def protect_with_stage_metrics(
        self, pil_image: Image.Image
    ) -> tuple[Image.Image, dict[str, Any], list[dict[str, Any]]]:
        """Like :meth:`protect`, plus one report per stage for the first face."""
        start = time.perf_counter()
        pil = to_rgb(pil_image)
        self._snapshots = []
        original, protected, contexts = self._run(pil)
        protected_pil = numpy_to_pil(protected)
        overall = self.build_report(pil, protected_pil, contexts)
        overall["elapsed_seconds"] = round(time.perf_counter() - start, 1)

        stage_reports: list[dict[str, Any]] = []
        if contexts:
            left, top, right, bottom = contexts[0].region
            for index, label, crop in self._snapshots:
                if index != 0:
                    continue
                work = original.astype(np.float32) / 255.0
                work[top:bottom, left:right] = crop.squeeze(0).permute(1, 2, 0).cpu().numpy()
                stage_img = numpy_to_pil(self._finalize(original, work))
                stage_reports.append(self.build_report(pil, stage_img, contexts[:1], method=label))
        return protected_pil, overall, stage_reports


def format_combined_report(overall_report: dict[str, Any], stage_reports: list[dict[str, Any]]) -> str:
    from pixvault.metrics import format_report

    lines = [
        "=" * 52,
        "  COMBINED PROTECTION: per-stage cosine (lower = stronger)",
        "=" * 52,
    ]
    previous = 1.0
    for i, report in enumerate(stage_reports, 1):
        cos = report["protection"]["original_vs_protected_cosine"]
        if cos is None:
            lines.append(f"  Stage {i} ({report['method']:<8}): face not measured")
            continue
        bar = "#" * max(1, int((1 - cos) * 20))
        lines.append(f"  Stage {i} ({report['method']:<8}): {cos:.4f}  {bar}  (change {cos - previous:+.4f})")
        previous = cos
    lines.append("")
    return "\n".join(lines) + "\n" + format_report(overall_report)
