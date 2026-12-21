"""
config.py
---------
Runtime settings, read once from environment variables.

Every setting has a safe default, so nothing needs to be configured to run
PixVault locally. See ``.env.example`` for the full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return default if raw is None or raw.strip() == "" else raw.strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """All tunable runtime limits in one place."""

    max_upload_bytes: int = 25 * 1024 * 1024
    """Largest accepted upload, in bytes (default 25 MiB)."""

    max_image_pixels: int = 50_000_000
    """Largest accepted image, in pixels (default 50 MP). Guards against
    decompression bombs: a tiny file that decodes to a huge bitmap."""

    output_dir: Path = Path("output")
    """Where the apps write protected images, seals and receipts."""

    host: str = "127.0.0.1"
    """Interface the web apps bind to. Use 0.0.0.0 only on a trusted network."""

    device: str = "cpu"
    """Torch device for the face models ("cpu" or "cuda")."""

    cors_origins: tuple[str, ...] = ()
    """Extra origins allowed to call the HTTP API from a browser."""

    save_outputs: bool = False
    """Whether server.py keeps a copy of each protected image on disk."""

    max_concurrent_jobs: int = 1
    """How many protection jobs the HTTP server runs at the same time."""


def load_settings() -> Settings:
    origins = tuple(o.strip() for o in _env_str("PIXVAULT_CORS_ORIGINS", "").split(",") if o.strip())
    return Settings(
        max_upload_bytes=_env_int("PIXVAULT_MAX_UPLOAD_MB", 25) * 1024 * 1024,
        max_image_pixels=_env_int("PIXVAULT_MAX_PIXELS", 50_000_000),
        output_dir=Path(_env_str("PIXVAULT_OUTPUT_DIR", "output")),
        host=_env_str("PIXVAULT_HOST", "127.0.0.1"),
        device=_env_str("PIXVAULT_DEVICE", "cpu"),
        cors_origins=origins,
        save_outputs=_env_bool("PIXVAULT_SAVE_OUTPUTS", False),
        max_concurrent_jobs=_env_int("PIXVAULT_MAX_CONCURRENT_JOBS", 1),
    )


def seal_key_from_env(var_name: str = "PIXVAULT_SEAL_KEY") -> bytes | None:
    """Secret used to sign seals (HMAC-SHA256). ``None`` means seals are unsigned."""
    raw = os.environ.get(var_name)
    if raw is None or raw == "":
        return None
    return raw.encode("utf-8")
