"""
eot.py
------
Expectation over Transformation (EOT), batched and differentiable.

EOT (Athalye et al., "Synthesizing Robust Adversarial Examples", ICML 2018)
optimises the *expected* loss over a distribution of input transformations
instead of the loss on one fixed input:

    min_delta  E_{t ~ T} [ L( f( t(x + delta) ) ) ]

so the perturbation keeps working after the image is re-encoded, resized or
slightly shifted, which is what social-media platforms do to uploads.

What this module samples (all differentiable, all in one batch):

* random rotation, scale, translation and horizontal flip (one affine warp),
* brightness and contrast jitter,
* Gaussian blur,
* down-then-up resizing,
* JPEG compression via a differentiable JPEG (8x8 DCT, standard IJG
  quantisation tables, 4:2:0 chroma subsampling) with a straight-through
  estimator for rounding (the "BPDA" trick, Athalye et al., ICML 2018;
  JPEG-resistant attacks: Shin & Song, 2017),
* small Gaussian noise.

The previous version averaged *embeddings* across transforms and called
Gaussian noise "JPEG". Averaging embeddings is not EOT; the expectation of
the loss is. :func:`expected_cosine` returns one cosine per sample, and the
caller averages losses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# Standard IJG / JPEG Annex K quantisation tables.
_LUMA_Q = torch.tensor(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=torch.float32,
)
_CHROMA_Q = torch.tensor(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=torch.float32,
)


def _dct_matrix(n: int = 8) -> torch.Tensor:
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    mat = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    mat[0] /= math.sqrt(2.0)
    return mat.float()


_DCT = _dct_matrix(8)


def quality_table(base: torch.Tensor, quality: int) -> torch.Tensor:
    """Scale a base quantisation table the way libjpeg does for ``quality`` 1-100."""
    quality = int(min(max(quality, 1), 100))
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return torch.clamp(torch.floor((base * scale + 50) / 100), 1, 255)


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round in the forward pass, identity gradient in the backward pass."""
    return x + (torch.round(x) - x).detach()


def _rgb_to_ycbcr(x255: torch.Tensor) -> torch.Tensor:
    r, g, b = x255[:, 0], x255[:, 1], x255[:, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0
    return torch.stack([y, cb, cr], dim=1)


def _ycbcr_to_rgb(ycc: torch.Tensor) -> torch.Tensor:
    y, cb, cr = ycc[:, 0], ycc[:, 1] - 128.0, ycc[:, 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.stack([r, g, b], dim=1)


def _blockwise_quantize(channel: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """channel: (N,1,H,W) with H,W multiples of 8, values centred on 0."""
    n, _, h, w = channel.shape
    dct = _DCT.to(channel)
    blocks = channel.reshape(n, h // 8, 8, w // 8, 8).permute(0, 1, 3, 2, 4)
    coeffs = dct @ blocks @ dct.T
    table = table.to(channel)
    coeffs = round_ste(coeffs / table) * table
    blocks = dct.T @ coeffs @ dct
    return blocks.permute(0, 1, 3, 2, 4).reshape(n, 1, h, w)


def diff_jpeg(x01: torch.Tensor, quality: int = 75, subsample: bool = True) -> torch.Tensor:
    """Differentiable approximation of JPEG compression for (N,3,H,W) in [0,1]."""
    n, c, h, w = x01.shape
    if c != 3:
        raise ValueError("diff_jpeg expects RGB input")
    pad_h, pad_w = (-h) % 16, (-w) % 16
    x = F.pad(x01, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else x01
    ycc = _rgb_to_ycbcr(x * 255.0)
    y = _blockwise_quantize(ycc[:, :1] - 128.0, quality_table(_LUMA_Q, quality)) + 128.0
    chroma = ycc[:, 1:]
    if subsample:
        chroma = F.avg_pool2d(chroma, 2)
    c_table = quality_table(_CHROMA_Q, quality)
    # Padding to a multiple of 16 keeps the subsampled chroma a multiple of 8.
    cb = _blockwise_quantize(chroma[:, :1] - 128.0, c_table) + 128.0
    cr = _blockwise_quantize(chroma[:, 1:] - 128.0, c_table) + 128.0
    chroma = torch.cat([cb, cr], dim=1)
    if subsample:
        chroma = F.interpolate(chroma, scale_factor=2, mode="bilinear", align_corners=False)
    rgb = _ycbcr_to_rgb(torch.cat([y, chroma], dim=1)) / 255.0
    return rgb[:, :, :h, :w].clamp(0.0, 1.0)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Depthwise Gaussian blur with reflect padding."""
    radius = max(1, int(math.ceil(3 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    c = x.shape[1]
    kx = kernel.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    ky = kernel.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kx, groups=c)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(x, ky, groups=c)


@dataclass
class EOTConfig:
    n_transforms: int = 8
    rotation_deg: float = 8.0
    scale_range: tuple[float, float] = (0.92, 1.08)
    translate_frac: float = 0.04
    flip_prob: float = 0.5
    brightness: float = 0.10
    contrast: float = 0.10
    blur_prob: float = 0.3
    blur_sigma: tuple[float, float] = (0.4, 1.2)
    resize_prob: float = 0.3
    resize_range: tuple[float, float] = (0.5, 0.9)
    jpeg_prob: float = 0.5
    jpeg_quality: tuple[int, int] = (50, 90)
    noise_std: float = 0.01
    include_identity: bool = True
    """Keep one untransformed copy so the clean-image loss is always present."""


class EOT:
    """Samples a batch of random, differentiable transforms of an image."""

    def __init__(self, n_transforms: int = 8, seed: int | None = 0, **overrides: object) -> None:
        self.config = EOTConfig(n_transforms=n_transforms, **overrides)  # type: ignore[arg-type]
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(int(seed))
        else:
            self.generator.seed()

    @property
    def n_transforms(self) -> int:
        return self.config.n_transforms

    def _uniform(self, n: int, low: float, high: float) -> torch.Tensor:
        return torch.rand(n, generator=self.generator) * (high - low) + low

    def _bernoulli(self, n: int, p: float) -> torch.Tensor:
        return torch.rand(n, generator=self.generator) < p

    def sample(self, x01: torch.Tensor) -> torch.Tensor:
        """(1,3,H,W) or (3,H,W) in [0,1] -> (n_transforms,3,H,W) in [0,1]."""
        cfg = self.config
        if x01.dim() == 3:
            x01 = x01.unsqueeze(0)
        n = max(1, cfg.n_transforms)
        x = x01.expand(n, -1, -1, -1)
        dev, dtype = x.device, x.dtype

        # Geometric: one batched affine warp (rotation, scale, shift, flip).
        angle = self._uniform(n, -cfg.rotation_deg, cfg.rotation_deg) * math.pi / 180.0
        scale = self._uniform(n, *cfg.scale_range)
        flip = torch.where(self._bernoulli(n, cfg.flip_prob), -1.0, 1.0)
        tx = self._uniform(n, -cfg.translate_frac, cfg.translate_frac) * 2
        ty = self._uniform(n, -cfg.translate_frac, cfg.translate_frac) * 2
        cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
        theta = torch.stack(
            [torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1
        ).to(dev, dtype)
        if cfg.include_identity:
            theta[0] = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=dtype, device=dev)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

        # Photometric jitter.
        b = self._uniform(n, 1 - cfg.brightness, 1 + cfg.brightness).to(dev, dtype).view(n, 1, 1, 1)
        c = self._uniform(n, 1 - cfg.contrast, 1 + cfg.contrast).to(dev, dtype).view(n, 1, 1, 1)
        if cfg.include_identity:
            b[0] = 1.0
            c[0] = 1.0
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x * b - mean) * c + mean).clamp(0.0, 1.0)

        def apply(mask: torch.Tensor, transformed: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
            if cfg.include_identity:
                mask[0] = False
            m = mask.to(dev).view(n, 1, 1, 1)
            return torch.where(m, transformed, current)

        h, w = x.shape[-2:]
        mask = self._bernoulli(n, cfg.blur_prob)
        if mask.any():
            sigma = float(self._uniform(1, *cfg.blur_sigma))
            x = apply(mask, gaussian_blur(x, sigma), x)

        mask = self._bernoulli(n, cfg.resize_prob)
        if mask.any():
            factor = float(self._uniform(1, *cfg.resize_range))
            small = (max(8, int(h * factor)), max(8, int(w * factor)))
            down = F.interpolate(x, size=small, mode="bilinear", align_corners=False, antialias=True)
            up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
            x = apply(mask, up, x)

        mask = self._bernoulli(n, cfg.jpeg_prob)
        if mask.any():
            q = int(self._uniform(1, cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1).floor())
            x = apply(mask, diff_jpeg(x, quality=q), x)

        if cfg.noise_std > 0:
            noise = torch.randn(x.shape, generator=self.generator).to(dev, dtype) * cfg.noise_std
            if cfg.include_identity:
                noise[0] = 0.0
            x = x + noise
        return x.clamp(0.0, 1.0)


def expected_cosine(
    embed: object, x01: torch.Tensor, reference: torch.Tensor, eot: EOT | None
) -> torch.Tensor:
    """Per-sample cosine similarity between embeddings of EOT samples and ``reference``.

    ``embed`` maps (N,3,S,S) in [0,1] to (N,D) unit embeddings. Returns shape (N,).
    """
    batch = eot.sample(x01) if eot is not None else x01
    emb = embed(batch)  # type: ignore[operator]
    ref = F.normalize(reference.reshape(1, -1), dim=1)
    return (emb * ref).sum(dim=1)
