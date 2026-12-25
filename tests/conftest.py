import os
import tempfile
from pathlib import Path

# Keys made by the tests never touch the real key in ~/.pixvault. Model weights are still shared.
os.environ.setdefault("PIXVAULT_HOME", tempfile.mkdtemp(prefix="pixvault-test-"))

import numpy as np
import pytest
from PIL import Image

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def portrait() -> Image.Image:
    """NASA portrait of an astronaut, public domain."""
    return Image.open(DATA / "astronaut.jpg").convert("RGB")


@pytest.fixture(scope="session")
def portrait_bytes() -> bytes:
    return (DATA / "astronaut.jpg").read_bytes()


@pytest.fixture(scope="session")
def scene() -> Image.Image:
    """A photo-like picture with no face in it."""
    rng = np.random.default_rng(1)
    small = Image.fromarray(rng.integers(0, 255, (12, 16, 3), dtype=np.uint8))
    return small.resize((640, 480), Image.Resampling.BICUBIC)
