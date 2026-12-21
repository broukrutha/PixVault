"""
service.py
----------
The one entry point both web apps and the CLI use to protect an image, so
method names, strength presets and report formatting live in one place.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from pixvault.face import FaceExtractor, get_default_extractor
from pixvault.metrics import format_report
from pixvault.protectors import PROTECTORS, CombinedProtector
from pixvault.protectors.combined import format_combined_report


@dataclass(frozen=True)
class Strength:
    epsilon_255: int
    """Largest change to any colour channel of any pixel, in 0-255 levels."""
    steps: int

    @property
    def epsilon(self) -> float:
        return self.epsilon_255 / 255.0


STRENGTHS: dict[str, Strength] = {
    "low": Strength(epsilon_255=3, steps=30),
    "medium": Strength(epsilon_255=5, steps=50),
    "high": Strength(epsilon_255=8, steps=70),
    "maximum": Strength(epsilon_255=12, steps=100),
}

METHOD_ALIASES = {
    "fawkes": "fawkes",
    "lowkey": "lowkey",
    "low_key": "lowkey",
    "amt_gan": "amt_gan",
    "amtgan": "amt_gan",
    "amt": "amt_gan",
    "ulixes": "ulixes",
    "combined": "combined",
    "all": "combined",
}


def normalize_method(name: str) -> str:
    """Map user-facing spellings ("AMT-GAN", "Low Key", ...) to a registry key."""
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in METHOD_ALIASES:
        raise ValueError(f"Unknown method {name!r}. Choose one of: {', '.join(PROTECTORS)}.")
    return METHOD_ALIASES[key]


def normalize_strength(name: str) -> str:
    key = str(name).strip().lower()
    if key not in STRENGTHS:
        raise ValueError(f"Unknown strength {name!r}. Choose one of: {', '.join(STRENGTHS)}.")
    return key


@dataclass
class ProtectionResult:
    image: Image.Image
    report: dict[str, Any]
    report_text: str
    method: str
    strength: str
    stage_reports: list[dict[str, Any]] = field(default_factory=list)


def build_protector(
    method: str,
    strength: str = "medium",
    *,
    device: str = "cpu",
    extractor: FaceExtractor | None = None,
    seed: int | None = None,
    **overrides: Any,
) -> Any:
    key = normalize_method(method)
    preset = STRENGTHS[normalize_strength(strength)]
    extractor = extractor if extractor is not None else get_default_extractor(device)
    return PROTECTORS[key](
        device, preset.epsilon, preset.steps, extractor=extractor, seed=seed, **overrides
    )


def protect_image(
    image: Image.Image,
    method: str = "fawkes",
    strength: str = "medium",
    *,
    device: str = "cpu",
    extractor: FaceExtractor | None = None,
    seed: int | None = None,
    **overrides: Any,
) -> ProtectionResult:
    """Protect every face in ``image`` and return the image plus its report."""
    key = normalize_method(method)
    strength_key = normalize_strength(strength)
    protector = build_protector(
        key, strength_key, device=device, extractor=extractor, seed=seed, **overrides
    )
    if isinstance(protector, CombinedProtector):
        protected, report, stages = protector.protect_with_stage_metrics(image)
        text = format_combined_report(report, stages)
    else:
        protected, report = protector.protect(image)
        stages = []
        text = format_report(report)
    report["strength"] = strength_key
    return ProtectionResult(protected, report, text, key, strength_key, stages)
