"""Settings. Everything can be overridden with a PIXVAULT_* environment variable."""

from __future__ import annotations

import os
from pathlib import Path


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


# Model weights and the signing key live here, never inside the repository.
HOME = Path(os.environ.get("PIXVAULT_HOME", Path.home() / ".pixvault"))

# Bound to this computer only. Set PIXVAULT_HOST=0.0.0.0 to share on a network.
HOST = os.environ.get("PIXVAULT_HOST", "127.0.0.1")
PORT = _int("PIXVAULT_PORT", 5000)

MAX_UPLOAD_BYTES = _int("PIXVAULT_MAX_UPLOAD_MB", 25) * 1024 * 1024
MAX_PIXELS = _int("PIXVAULT_MAX_MEGAPIXELS", 50) * 1_000_000
MAX_FACES = _int("PIXVAULT_MAX_FACES", 6)

# Finished results are held in memory for this long, then dropped.
JOB_TTL_SECONDS = _int("PIXVAULT_JOB_TTL", 30 * 60)
MAX_JOBS = _int("PIXVAULT_MAX_JOBS", 8)
