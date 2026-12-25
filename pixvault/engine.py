"""The cloaking optimiser.

For each face it searches for a small, low-frequency change to the photo's own pixels
that pushes several recognisers away from the person's identity. Gradients pass through
each recogniser's real alignment step, and every iteration looks at the face through
random crops, resizes and JPEG compression, so the change is not tied to one exact file.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config, faces, models
from .faces import Face

WORK_SIDE = 288  # longest side of the region the optimiser works on
REGION_PAD = 0.30  # context kept around the detected face box

# Recognisers the cloak is optimised against. "facenet-casia" is deliberately absent:
# it is kept unseen so audit.py can use it as an independent check.
SURROGATES = ("facenet-vggface2", "arcface-ir50")


BATCH = 2  # random views per step

# Skin shows colour blotches long before it shows small changes in brightness, so
# colour gets only this fraction of the budget that brightness gets.
CHROMA = 0.05
SMOOTH_SKIN = 0.5  # share of the budget allowed where there is no texture to hide it


class NoFaceError(ValueError):
    pass


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Method:
    key: str
    name: str
    after: str
    summary: str
    push: float = 1.0  # move away from the real identity
    decoy: float = 0.0  # move toward a made-up identity
    triplet: float = 0.0  # end up closer to the made-up identity than the real one
    smooth: int = 2  # delta is optimised on a grid this many times coarser
    makeup: bool = False  # restrict changes to eyes, brows, lips and cheeks
    budget: float = 1.0


METHODS = {
    m.key: m
    for m in (
        Method("combined", "Combined", "", "Every objective at once. The strongest option.",
               push=1.0, decoy=0.35, triplet=0.35),
        Method("fawkes", "Decoy identity", "Fawkes", "Pulls the face toward a made-up identity.",
               push=0.6, decoy=0.8),
        Method("lowkey", "Smooth", "LowKey", "Broad, soft changes that survive resizing best.",
               push=1.0, smooth=4),
        Method("ulixes", "Impostor margin", "Ulixes", "Stops once a made-up identity is the closer match.",
               push=0.3, triplet=1.0),
        Method("amt_gan", "Makeup zones", "AMT-GAN", "Only touches eyes, brows, lips and cheeks.",
               push=1.0, decoy=0.2, makeup=True, budget=1.5),
    )
}


@dataclass(frozen=True)
class Strength:
    key: str
    name: str
    note: str
    epsilon: float  # typical largest change to brightness, out of 255
    steps: int


STRENGTHS = {
    s.key: s
    for s in (
        Strength("low", "Subtle", "Close to invisible. Newer recognisers still match.", 6, 24),
        Strength("medium", "Balanced", "Looks natural at normal size. Faint marks up close.", 9, 32),
        Strength("high", "Strong", "Light shading on skin that some people will notice.", 12, 40),
        Strength("maximum", "Maximum", "Visible marks. For when privacy matters more than looks.", 16, 48),
    )
}


# ── differentiable photo handling ────────────────────────────────────────────


def _dct_matrix() -> torch.Tensor:
    k = torch.arange(8).float()
    m = torch.cos((2 * k[None] + 1) * k[:, None] * math.pi / 16) * 0.5
    m[0] *= 1 / math.sqrt(2)
    return m


_DCT = _dct_matrix()
_LUMA_Q = torch.tensor(
    [[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55], [14, 13, 16, 24, 40, 57, 69, 56],
     [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
     [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]]
).float()
_CHROMA_Q = torch.full((8, 8), 99.0)
_CHROMA_Q[:4, :4] = torch.tensor([[17, 18, 24, 47], [18, 21, 26, 66], [24, 26, 56, 99], [47, 66, 99, 99]]).float()
_TO_YCC = torch.tensor([[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]])
_TO_RGB = torch.linalg.inv(_TO_YCC)


def _round(x: torch.Tensor) -> torch.Tensor:
    """Round, but let gradients through unchanged."""
    return x + (x.round() - x).detach()


def _quantise(plane: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    n, h, w = plane.shape
    blocks = plane.reshape(n, h // 8, 8, w // 8, 8).transpose(2, 3)
    coeffs = _round(_DCT @ blocks @ _DCT.T / table) * table
    return (_DCT.T @ coeffs @ _DCT).transpose(2, 3).reshape(n, h, w)


def soft_jpeg(x: torch.Tensor, quality: float) -> torch.Tensor:
    """JPEG with 4:2:0 chroma on a (N, 3, H, W) batch in 0..1, usable inside backprop."""
    h, w = x.shape[-2:]
    x = F.pad(x, (0, -w % 16, 0, -h % 16), mode="replicate")
    scale = (5000 / quality if quality < 50 else 200 - 2 * quality) / 100
    ycc = torch.einsum("ij,njhw->nihw", _TO_YCC, x * 255)
    luma = _quantise(ycc[:, 0] - 128, (_LUMA_Q * scale).clamp(1, 255)) + 128
    chroma = F.avg_pool2d(ycc[:, 1:], 2)
    n, c, ch, cw = chroma.shape
    chroma = _quantise(chroma.reshape(n * c, ch, cw), (_CHROMA_Q * scale).clamp(1, 255)).reshape(n, c, ch, cw)
    chroma = F.interpolate(chroma, scale_factor=2, mode="bilinear", align_corners=False)
    rgb = torch.einsum("ij,njhw->nihw", _TO_RGB, torch.cat([luma[:, None], chroma], 1)) / 255
    return rgb[..., :h, :w].clamp(0, 1)


def _reshare(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """One random trip through the internet: shrink, recompress, adjust exposure."""
    h, w = x.shape[-2:]
    if rng.random() < 0.5:
        f = rng.uniform(0.45, 0.95)
        x = F.interpolate(x, size=(max(16, int(h * f)), max(16, int(w * f))), mode="area")
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    if rng.random() < 0.6:
        x = soft_jpeg(x, rng.uniform(45, 92))
    if rng.random() < 0.4:
        x = ((x - 0.5) * rng.uniform(0.88, 1.12) + 0.5 + rng.uniform(-0.05, 0.05)).clamp(0, 1)
    return x


# ── recogniser views ─────────────────────────────────────────────────────────


@dataclass
class _Region:
    """The part of the photo around one face, resampled to working size."""

    rect: tuple[int, int, int, int]
    pixels: torch.Tensor  # (1, 3, h, w) in 0..1

    @property
    def scale(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.rect
        return self.pixels.shape[-1] / (x2 - x1), self.pixels.shape[-2] / (y2 - y1)


def _region(arr: np.ndarray, face: Face) -> _Region:
    h, w = arr.shape[:2]
    px, py = face.width * REGION_PAD, face.height * REGION_PAD
    x1, y1 = max(0, int(face.box[0] - px)), max(0, int(face.box[1] - py))
    x2, y2 = min(w, math.ceil(face.box[2] + px)), min(h, math.ceil(face.box[3] + py))
    full = torch.from_numpy(arr[y1:y2, x1:x2].copy()).permute(2, 0, 1)[None].float() / 255
    f = min(1.0, WORK_SIDE / max(x2 - x1, y2 - y1))
    size = (max(16, round((y2 - y1) * f)), max(16, round((x2 - x1) * f)))
    return _Region((x1, y1, x2, y2), F.interpolate(full, size=size, mode="area") if f < 1 else full)


def _matrix(name: str, face: Face) -> tuple[np.ndarray, int]:
    return (faces.arcface_matrix(face), 112) if name.startswith("arcface") else (faces.facenet_matrix(face), 160)


def _jitter(size: int, rng: np.random.Generator) -> np.ndarray:
    """A small random rotation, zoom, shift and flip, as a 3x3 matrix on the output crop."""
    a, s = math.radians(rng.normal(0, 4)), rng.uniform(0.93, 1.08)
    flip = -1.0 if rng.random() < 0.5 else 1.0
    c, d = size / 2, rng.normal(0, 0.02 * size, 2)
    rot = np.array([[s * math.cos(a) * flip, -s * math.sin(a), 0], [s * math.sin(a) * flip, s * math.cos(a), 0], [0, 0, 1]])
    return np.array([[1, 0, c + d[0]], [0, 1, c + d[1]], [0, 0, 1]]) @ rot @ np.array([[1, 0, -c], [0, 1, -c], [0, 0, 1]])


def _view(x: torch.Tensor, region: _Region, face: Face, name: str, rng: np.random.Generator | None) -> torch.Tensor:
    """What recogniser `name` would see of this face, normalised the way it expects."""
    m, size = _matrix(name, face)
    m = np.vstack([m, [0, 0, 1]])
    sx, sy = region.scale
    h, w = x.shape[-2:]
    to_grid = np.array([[2 * sx / w, 0, -2 * sx * region.rect[0] / w - 1],
                        [0, 2 * sy / h, -2 * sy * region.rect[1] / h - 1], [0, 0, 1]])
    crop_to_px = np.array([[size / 2, 0, size / 2], [0, size / 2, size / 2], [0, 0, 1]])
    thetas = [(to_grid @ m @ (_jitter(size, rng) if rng else np.eye(3)) @ crop_to_px)[:2] for _ in range(x.shape[0])]
    grid = F.affine_grid(torch.tensor(np.array(thetas)).float(), (x.shape[0], 3, size, size), align_corners=False)
    crop = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return crop * 2 - 1 if name.startswith("arcface") else (crop * 255 - 127.5) / 128


def _embed(x: torch.Tensor, region: _Region, face: Face, name: str, rng: np.random.Generator | None = None) -> torch.Tensor:
    return F.normalize(models.recogniser(name)(_view(x, region, face, name, rng)), dim=1)


def similarity(before: Image.Image, after: Image.Image, face: Face, name: str) -> float:
    """How alike recogniser `name` finds one face in two versions of a photo. 1.0 is identical."""
    a, b = np.asarray(before.convert("RGB")), after.convert("RGB")
    if b.size != before.size:
        b = b.resize(before.size, Image.Resampling.BICUBIC)
    ra, rb = _region(a, face), _region(np.asarray(b), face)
    with torch.inference_mode():
        return float((_embed(ra.pixels, ra, face, name) * _embed(rb.pixels, rb, face, name)).sum())


# ── where changes are allowed, and how visible they are ──────────────────────


def _face_mask(region: _Region, face: Face) -> torch.Tensor:
    """Soft oval over the face, fading to zero before the edge of the region."""
    h, w = region.pixels.shape[-2:]
    sx, sy = region.scale
    cx, cy = ((face.box[0] + face.box[2]) / 2 - region.rect[0]) * sx, ((face.box[1] + face.box[3]) / 2 - region.rect[1]) * sy
    rx, ry = face.width * sx * 0.60, face.height * sy * 0.62
    yy, xx = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    d = torch.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return ((1.0 - d) / 0.18).clamp(0, 1)[None, None].float()


def _makeup_mask(region: _Region, face: Face) -> torch.Tensor:
    """Eyes, brows, lips and cheeks, placed from this face's own landmarks."""
    h, w = region.pixels.shape[-2:]
    pts = (face.landmarks - np.array(region.rect[:2])) * np.array(region.scale)
    le, re, _, lm, rm = pts
    d = float(np.linalg.norm(re - le))
    down = np.array([-(re - le)[1], (re - le)[0]]) / max(d, 1e-6)
    spots = [(le, 0.36, 0.20), (re, 0.36, 0.20), (le - down * d * 0.30, 0.42, 0.13), (re - down * d * 0.30, 0.42, 0.13),
             ((lm + rm) / 2, 0.48, 0.24), ((le + lm) / 2 - (re - le) * 0.14, 0.28, 0.24), ((re + rm) / 2 + (re - le) * 0.14, 0.28, 0.24)]
    yy, xx = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    mask = torch.zeros(h, w)
    for (cx, cy), rx, ry in spots:
        r = torch.sqrt(((xx - cx) / (rx * d)) ** 2 + ((yy - cy) / (ry * d)) ** 2)
        mask = torch.maximum(mask, ((1.25 - r) / 0.5).clamp(0, 1))
    return mask[None, None].float()


def _visibility(region: _Region) -> torch.Tensor:
    """Allow more change where texture hides it (hair, brows, lashes), less on smooth skin."""
    luma = (region.pixels * torch.tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    pad = lambda t: F.avg_pool2d(F.pad(t, (4,) * 4, mode="replicate"), 9, 1)
    texture = (pad(luma**2) - pad(luma) ** 2).clamp_min(0).sqrt()
    return (SMOOTH_SKIN + texture * 9).clamp(SMOOTH_SKIN, 1.5)


# ── optimisation ─────────────────────────────────────────────────────────────


def _loss(emb: torch.Tensor, me: torch.Tensor, other: torch.Tensor, method: Method) -> torch.Tensor:
    real, fake = emb @ me, emb @ other
    loss = method.push * real - method.decoy * fake
    if method.triplet:
        loss = loss + method.triplet * F.relu(real - fake + 0.4)
    return loss.mean()


def _optimise(region: _Region, face: Face, method: Method, strength: Strength, tick: Callable[[float], None],
              stop: threading.Event | None, seed: int = 0) -> torch.Tensor:
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    x = region.pixels
    h, w = x.shape[-2:]
    limit = _face_mask(region, face) * _visibility(region) * strength.epsilon * method.budget / 255
    if method.makeup:
        limit = limit * _makeup_mask(region, face)

    me, other = {}, {}
    with torch.no_grad():
        for name in SURROGATES:
            views = torch.cat([_embed(x, region, face, name), _embed(x.expand(4, -1, -1, -1), region, face, name, rng)])
            me[name] = F.normalize(views.mean(0), dim=0)
            rand = F.normalize(torch.randn(512, generator=gen), dim=0)
            other[name] = F.normalize(rand - (rand @ me[name] + 0.3) * me[name], dim=0)

    grid = (max(8, h // method.smooth), max(8, w // method.smooth))
    raw = torch.zeros(1, 3, *grid)
    velocity = torch.zeros_like(raw)

    def shaped(r: torch.Tensor) -> torch.Tensor:
        ycc = F.interpolate(r, size=(h, w), mode="bicubic", align_corners=False).clamp(-1, 1)
        ycc = ycc * torch.tensor([1.0, CHROMA, CHROMA])[None, :, None, None]
        return torch.einsum("ij,njhw->nihw", _TO_RGB, ycc) * limit

    for step in range(strength.steps):
        if stop is not None and stop.is_set():
            raise Cancelled
        raw.requires_grad_(True)
        moved = (x + shaped(raw)).clamp(0, 1)
        batch = torch.cat([_reshare(moved, rng) for _ in range(BATCH)])
        loss = sum(_loss(_embed(batch, region, face, n, rng), me[n], other[n], method) for n in SURROGATES)
        (grad,) = torch.autograd.grad(loss, raw)
        velocity = 0.9 * velocity + grad / grad.abs().mean().clamp_min(1e-12)
        size = 0.25 * (0.5 * (1 + math.cos(math.pi * step / strength.steps)) + 0.08)
        raw = (raw.detach() - size * velocity.sign()).clamp(-1, 1)
        tick((step + 1) / strength.steps)
    return shaped(raw).detach()


def _apply(arr: np.ndarray, region: _Region, delta: torch.Tensor) -> None:
    x1, y1, x2, y2 = region.rect
    full = F.interpolate(delta, size=(y2 - y1, x2 - x1), mode="bicubic", align_corners=False)
    patch = arr[y1:y2, x1:x2].astype(np.float32) + full[0].permute(1, 2, 0).numpy() * 255
    arr[y1:y2, x1:x2] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)


def cloak(
    img: Image.Image,
    method: str = "combined",
    strength: str = "medium",
    only: list[int] | None = None,
    progress: Callable[[float, str], None] = lambda *_: None,
    stop: threading.Event | None = None,
) -> tuple[Image.Image, list[Face]]:
    """Protect the faces in a photo. Returns the new image and the faces that were changed.

    `only` picks faces by index, largest first. Raises NoFaceError when there is nothing
    to protect, so a caller can never mistake an untouched photo for a protected one.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if strength not in STRENGTHS:
        raise ValueError(f"Unknown strength: {strength}")
    progress(0.0, "Finding faces")
    found = faces.detect(img)
    if only is not None:
        found = [f for i, f in enumerate(found) if i in only]
    found = found[: config.MAX_FACES]
    if not found:
        raise NoFaceError("No clear face was found, so there is nothing to protect.")

    out = np.asarray(img.convert("RGB")).copy()
    for i, face in enumerate(found):
        label = "Cloaking the face" if len(found) == 1 else f"Cloaking face {i + 1} of {len(found)}"
        region = _region(out, face)
        delta = _optimise(region, face, METHODS[method], STRENGTHS[strength],
                          lambda p, i=i, label=label: progress((i + p) / len(found), label), stop, seed=i)
        _apply(out, region, delta)
    return Image.fromarray(out), found
