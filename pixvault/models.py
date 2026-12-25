"""Face models: verified download, safe loading, and shared instances.

Weights are third-party files in PyTorch's old pickle format, which recent PyTorch
versions refuse to open. Rather than turning that protection off, every file is
checked against a pinned SHA-256 and unpickled with an allowlist of tensor types.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import shutil
import tempfile
import threading
import types
import urllib.request
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import config


class ModelError(RuntimeError):
    """A model could not be fetched or verified."""


@dataclass(frozen=True)
class Weights:
    filename: str
    url: str
    sha256: str
    megabytes: int


WEIGHTS = {
    "facenet-vggface2": Weights(
        "20180402-114759-vggface2.pt",
        "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
        "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b",
        107,
    ),
    "facenet-casia": Weights(
        "20180408-102900-casia-webface.pt",
        "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180408-102900-casia-webface.pt",
        "7a67afdbbc995fce5e10128675e318799a70698c2f433ba75dd7eb9a2f096e7d",
        111,
    ),
    "arcface-ir50": Weights(
        "arcface_ir_se50.pth",
        "https://github.com/xinntao/facexlib/releases/download/v0.1.0/recognition_arcface_ir_se50.pth",
        "a035c768259b98ab1ce0e646312f48b9e1e218197a0f80ac6765e88f8b6ddf28",
        167,
    ),
}


# ── verified download ────────────────────────────────────────────────────────


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_path(name: str) -> Path:
    return config.HOME / "models" / WEIGHTS[name].filename


def missing_weights() -> list[str]:
    return [n for n in WEIGHTS if not weights_path(n).exists()]


def fetch(name: str, progress: Callable[[str], None] = lambda _: None) -> Path:
    spec, path = WEIGHTS[name], weights_path(name)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)

    cached = Path(torch.hub.get_dir()) / "checkpoints" / spec.filename
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        if cached.exists():
            shutil.copyfile(cached, tmp)
        else:
            progress(f"Downloading {name} ({spec.megabytes} MB, first run only)")
            try:
                with urllib.request.urlopen(spec.url, timeout=60) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            except OSError as exc:
                raise ModelError(f"Could not download the {name} model. Check your connection.") from exc
        if _sha256(tmp) != spec.sha256:
            raise ModelError(f"The {name} model file failed its checksum and was discarded.")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


# ── allowlisted unpickling ───────────────────────────────────────────────────


class _TensorOnlyUnpickler(pickle.Unpickler):
    _ALLOWED = {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch._utils", "_rebuild_parameter"),
        ("torch.nn.parameter", "Parameter"),
        ("torch", "FloatStorage"),
        ("torch", "LongStorage"),
        ("torch", "Size"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"Refusing to load {module}.{name} from a weights file")
        return super().find_class(module, name)


_tensor_pickle = types.SimpleNamespace(
    __name__="pixvault_tensor_pickle",
    Unpickler=_TensorOnlyUnpickler,
    load=lambda f, **kw: _TensorOnlyUnpickler(f, **kw).load(),
)


def load_state(path: Path | str) -> OrderedDict:
    return torch.load(path, map_location="cpu", weights_only=False, pickle_module=_tensor_pickle)


# ── architectures ────────────────────────────────────────────────────────────


class _SqueezeExcite(nn.Module):
    def __init__(self, ch: int, reduction: int = 16):
        super().__init__()
        self.fc1 = nn.Conv2d(ch, ch // reduction, 1, bias=False)
        self.fc2 = nn.Conv2d(ch // reduction, ch, 1, bias=False)

    def forward(self, x):
        w = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(w))))


class _IRBlock(nn.Module):
    def __init__(self, inp: int, out: int, stride: int):
        super().__init__()
        self.shortcut_layer = (
            nn.MaxPool2d(1, stride)
            if inp == out
            else nn.Sequential(nn.Conv2d(inp, out, 1, stride, bias=False), nn.BatchNorm2d(out))
        )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(inp),
            nn.Conv2d(inp, out, 3, 1, 1, bias=False),
            nn.PReLU(out),
            nn.Conv2d(out, out, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out),
            _SqueezeExcite(out),
        )

    def forward(self, x):
        return self.shortcut_layer(x) + self.res_layer(x)


class ArcFaceIR50(nn.Module):
    """IR-SE50 trained with the ArcFace loss: the encoder family most face-swap tools rely on."""

    def __init__(self):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64))
        blocks, inp = [], 64
        for out, count in ((64, 3), (128, 4), (256, 14), (512, 3)):
            for i in range(count):
                blocks.append(_IRBlock(inp, out, 2 if i == 0 else 1))
                inp = out
        self.body = nn.Sequential(*blocks)
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512), nn.Dropout(0.6), nn.Flatten(), nn.Linear(512 * 7 * 7, 512), nn.BatchNorm1d(512)
        )

    def forward(self, x):
        return F.normalize(self.output_layer(self.body(self.input_layer(x))), dim=1)


# ── shared instances ─────────────────────────────────────────────────────────

_lock = threading.RLock()


def _freeze(model: nn.Module) -> nn.Module:
    return model.eval().requires_grad_(False)


@cache
def _recogniser(name: str) -> nn.Module:
    if name == "arcface-ir50":
        net: nn.Module = ArcFaceIR50()
        net.load_state_dict(load_state(fetch(name)))
    else:
        from facenet_pytorch import InceptionResnetV1

        net = InceptionResnetV1(pretrained=None, classify=False)
        state = {k: v for k, v in load_state(fetch(name)).items() if not k.startswith("logits.")}
        net.load_state_dict(state)
    return _freeze(net)


def recogniser(name: str) -> nn.Module:
    with _lock:
        return _recogniser(name)


@lru_cache(maxsize=1)
def _detector():
    from facenet_pytorch import MTCNN
    from facenet_pytorch.models import mtcnn as mod

    # MTCNN loads its three small bundled networks with a bare torch.load().
    real = mod.torch
    mod.torch = types.SimpleNamespace(**{**vars(real), "load": lambda p, *a, **k: load_state(p)})
    try:
        net = MTCNN(keep_all=True, min_face_size=32, thresholds=[0.6, 0.7, 0.8], post_process=False)
    finally:
        mod.torch = real
    return _freeze(net)


def detector():
    with _lock:
        return _detector()
