"""
hashing.py
----------
SHA-256 integrity seals for protected images.

How it works
~~~~~~~~~~~~
1. The protected image is encoded as **PNG** (lossless), so the pixels that
   are written are exactly the pixels that were hashed.
2. The *pixel hash* is SHA-256 over a domain tag, the image size and the raw
   RGB bytes. Binding the size means a 64x32 and a 32x64 image with the same
   bytes do not collide.
3. A *seal* (JSON) records the pixel hash, the SHA-256 of the PNG file, the
   protection method and a UTC timestamp. It is written next to the image as
   ``<image>.sha256`` and also embedded in a PNG text chunk.
4. If a secret seal key is configured (``PIXVAULT_SEAL_KEY``), the seal is
   signed with HMAC-SHA256 and verification checks the signature with a
   constant-time comparison.

What it proves, and what it does not
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A matching hash shows the pixels are bit-for-bit the ones that were sealed.
A mismatch shows the image was changed: *any* edit, re-compression, resize
or screenshot changes the hash. It does not tell you how or by whom, so a
mismatch alone is not proof of a deepfake.

The hash embedded inside the image is self-declared: whoever edits the image
can rewrite it. Only the separate seal file you keep, or a signed seal, gives
tamper evidence against someone else.

Earlier versions hashed the image *before* saving it as JPEG, so every sealed
image failed verification. Version-1 seals (no ``version`` field) are still
read and checked with the original hash definition.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pixvault.imaging import encode_png, load_image, to_rgb

HASH_VERSION = 2
SEAL_TEXT_KEY = "pixvault:seal"
_DOMAIN_TAG = b"pixvault-pixel-sha256-v2\x00"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


# ── hashing primitives ──────────────────────────────────────────────────────
def compute_image_hash(pil_image: Image.Image, version: int = HASH_VERSION) -> str:
    """SHA-256 of the decoded RGB pixels.

    ``version=2`` (default) binds the width and height into the hash.
    ``version=1`` reproduces the original definition (raw bytes only) so old
    seals can still be verified.
    """
    rgb = np.ascontiguousarray(np.asarray(pil_image.convert("RGB"), dtype=np.uint8))
    if version == 1:
        return hashlib.sha256(rgb.tobytes()).hexdigest()
    if version != 2:
        raise ValueError(f"Unknown hash version: {version}")
    height, width = rgb.shape[:2]
    digest = hashlib.sha256()
    digest.update(_DOMAIN_TAG)
    digest.update(f"{width}x{height}:RGB\x00".encode("ascii"))
    digest.update(rgb.tobytes())
    return digest.hexdigest()


def compute_bytes_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_file_hash(filepath: str | Path) -> str:
    """SHA-256 of a file's bytes (file-level integrity)."""
    digest = hashlib.sha256()
    with open(filepath, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_hash(value: str | None) -> str | None:
    """Return a lower-case 64-hex-digit hash, or ``None`` if ``value`` is not one."""
    if value is None:
        return None
    candidate = str(value).strip().lower()
    return candidate if _HEX64.match(candidate) else None


def hashes_equal(a: str, b: str) -> bool:
    """Constant-time comparison of two hex digests."""
    return hmac.compare_digest(a.encode("ascii"), b.encode("ascii"))


# ── seals ────────────────────────────────────────────────────────────────────
@dataclass
class Seal:
    pixel_hash_sha256: str
    protection_method: str = "unknown"
    timestamp: str = ""
    version: int = HASH_VERSION
    image_path: str = ""
    file_sha256: str | None = None
    signature: str | None = None
    signature_algorithm: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def signing_payload(self) -> bytes:
        """Canonical bytes covered by the HMAC signature."""
        payload = {
            "version": self.version,
            "pixel_hash_sha256": self.pixel_hash_sha256,
            "protection_method": self.protection_method,
            "timestamp": self.timestamp,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def sign(self, key: bytes) -> None:
        self.signature = hmac.new(key, self.signing_payload(), hashlib.sha256).hexdigest()
        self.signature_algorithm = "hmac-sha256"

    def signature_valid(self, key: bytes) -> bool:
        if not self.signature:
            return False
        expected = hmac.new(key, self.signing_payload(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected.encode("ascii"), str(self.signature).encode("ascii"))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not data["extra"]:
            data.pop("extra")
        data["instructions"] = (
            "Keep this file. Verify with: python check_hash.py --image <image> --hash <this file>"
        )
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Seal:
        pixel = normalize_hash(data.get("pixel_hash_sha256"))
        if pixel is None:
            raise ValueError("Seal does not contain a valid pixel_hash_sha256.")
        # Seals written before versioning existed hashed the raw RGB bytes only.
        version = int(data.get("version", 1)) if str(data.get("version", "1")).isdigit() else 1
        return cls(
            pixel_hash_sha256=pixel,
            protection_method=str(data.get("protection_method", "unknown")),
            timestamp=str(data.get("timestamp", "")),
            version=version,
            image_path=str(data.get("image_path", "")),
            file_sha256=normalize_hash(data.get("file_sha256")),
            signature=data.get("signature"),
            signature_algorithm=data.get("signature_algorithm"),
        )

    @classmethod
    def from_json(cls, text: str | bytes) -> Seal:
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="strict")
        return cls.from_dict(json.loads(text))


def parse_seal_or_hash(data: bytes | str) -> Seal:
    """Accept either seal JSON or a bare 64-hex-digit hash (as a v2 seal)."""
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    stripped = text.strip()
    if stripped.startswith("{"):
        return Seal.from_json(stripped)
    pixel = normalize_hash(stripped)
    if pixel is None:
        raise ValueError("Expected seal JSON or a 64-character hex SHA-256 hash.")
    return Seal(pixel_hash_sha256=pixel)


def seal_image(
    pil_image: Image.Image,
    method: str = "unknown",
    key: bytes | None = None,
    image_name: str = "",
) -> tuple[bytes, Seal]:
    """Encode ``pil_image`` as PNG and return ``(png_bytes, seal)``."""
    rgb = to_rgb(pil_image)
    seal = Seal(
        pixel_hash_sha256=compute_image_hash(rgb),
        protection_method=str(method),
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        image_path=image_name,
    )
    if key:
        seal.sign(key)
    embedded = json.dumps(
        {k: v for k, v in seal.to_dict().items() if k != "instructions"}, ensure_ascii=False
    )
    png = encode_png(rgb, text={SEAL_TEXT_KEY: embedded})
    seal.file_sha256 = compute_bytes_hash(png)
    return png, seal


def save_with_hash(
    pil_image: Image.Image,
    output_path: str | Path,
    method: str = "unknown",
    key: bytes | None = None,
) -> dict[str, Any]:
    """Write a sealed PNG plus ``<png>.sha256`` sidecar. Returns paths and the seal.

    The output is always PNG: a lossy format would change the pixels after
    they were hashed.
    """
    path = Path(output_path)
    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    png, seal = seal_image(pil_image, method=method, key=key, image_name=path.name)
    path.write_bytes(png)
    sidecar = Path(str(path) + ".sha256")
    sidecar.write_text(seal.to_json(), encoding="utf-8")
    return {
        "pixel_hash": seal.pixel_hash_sha256,
        "hash_file": str(sidecar),
        "saved_to": str(path),
        "seal": seal.to_dict(),
    }


# ── verification ─────────────────────────────────────────────────────────────
def _embedded_seal(data: bytes) -> Seal | None:
    """Read the seal from a PNG text chunk, if there is one."""
    with Image.open(io.BytesIO(data)) as img:
        if img.format != "PNG":
            return None
        chunks = getattr(img, "text", None) or {}
    value = chunks.get(SEAL_TEXT_KEY) if isinstance(chunks, dict) else None
    if not value:
        return None
    try:
        return Seal.from_json(value)
    except (ValueError, json.JSONDecodeError):
        return None


def verify_image(
    image: bytes | str | Path,
    expected: Seal | str | None = None,
    key: bytes | None = None,
    sidecar_path: str | Path | None = None,
) -> dict[str, Any]:
    """Check an image against a seal or hash.

    The reference is taken from, in order: ``expected``, ``sidecar_path`` and
    finally the seal embedded in the image itself (which is flagged as
    self-declared).
    """
    result: dict[str, Any] = {
        "image_path": str(image) if isinstance(image, (str, Path)) else "upload",
        "verified": False,
        "match": None,
        "original_hash": None,
        "current_hash": None,
        "reference_source": None,
        "signature_valid": None,
        "warnings": [],
        "verdict": "",
    }

    if isinstance(image, (str, Path)):
        raw = Path(image).read_bytes()
    else:
        raw = bytes(image)
    try:
        pil_img = load_image(raw)  # size and format checks happen here, before anything else
        embedded = _embedded_seal(raw)
    except Exception as exc:
        result["verdict"] = f"ERROR: cannot open image ({exc})."
        return result

    seal: Seal | None = None
    try:
        if isinstance(expected, Seal):
            seal, result["reference_source"] = expected, "seal"
        elif expected is not None and str(expected).strip():
            seal, result["reference_source"] = parse_seal_or_hash(str(expected)), "argument"
        elif sidecar_path is not None and Path(sidecar_path).exists():
            seal = parse_seal_or_hash(Path(sidecar_path).read_text(encoding="utf-8"))
            result["reference_source"] = "sidecar"
    except (ValueError, json.JSONDecodeError) as exc:
        result["verdict"] = f"ERROR: the reference hash or seal is not valid ({exc})."
        return result

    if seal is None and embedded is not None:
        seal, result["reference_source"] = embedded, "embedded"
        result["warnings"].append(
            "The reference hash came from the image's own metadata. Anyone who edits "
            "the image can rewrite it, so this only detects accidental changes. Use the "
            "separate .sha256 seal file (or a signed seal) for tamper evidence."
        )

    current = compute_image_hash(pil_img, version=seal.version if seal else HASH_VERSION)
    result["current_hash"] = current

    if seal is None:
        result["verdict"] = (
            "UNKNOWN: no reference hash found. Provide the .sha256 seal saved when "
            "the image was protected."
        )
        return result

    result["original_hash"] = seal.pixel_hash_sha256
    result["match"] = hashes_equal(current, seal.pixel_hash_sha256)

    if seal.signature:
        if key is None:
            result["warnings"].append("The seal is signed, but no seal key was given to check it.")
        else:
            result["signature_valid"] = seal.signature_valid(key)
            if not result["signature_valid"]:
                result["warnings"].append(
                    "The seal's signature is INVALID: the seal was not made with this key "
                    "or was edited."
                )
    elif key is not None:
        result["warnings"].append("A seal key was given, but this seal is not signed.")

    result["verified"] = bool(result["match"]) and result["signature_valid"] is not False
    if result["match"] and result["signature_valid"] is False:
        result["verdict"] = "UNTRUSTED: the pixels match the seal, but the seal's signature is invalid."
    elif result["match"]:
        result["verdict"] = "UNCHANGED: the pixels match the sealed SHA-256 hash."
    else:
        result["verdict"] = (
            "MODIFIED: the pixels differ from the sealed hash. Any edit, re-compression, "
            "resize or screenshot changes the hash, so this shows the image was altered, "
            "not how or by whom."
        )
    return result


def verify_image_hash(
    image_path: str | Path, expected_hash: str | None = None, key: bytes | None = None
) -> dict[str, Any]:
    """Backward-compatible wrapper: looks for ``<image>.sha256`` next to the image."""
    return verify_image(
        image_path, expected=expected_hash, key=key, sidecar_path=Path(str(image_path) + ".sha256")
    )


def format_verification_result(result: dict[str, Any]) -> str:
    """Plain-text report for the UIs and the CLI."""
    original = result.get("original_hash")
    current = result.get("current_hash")
    source = result.get("reference_source") or "none"
    signature = {True: "valid", False: "INVALID", None: "not checked"}[result.get("signature_valid")]
    lines = [
        "=" * 44,
        "  IMAGE INTEGRITY CHECK",
        "=" * 44,
        f"  File      : {os.path.basename(str(result.get('image_path', 'N/A')))}",
        f"  Reference : {original[:32] + '...' if original else 'N/A'}  ({source})",
        f"  Current   : {current[:32] + '...' if current else 'N/A'}",
        f"  Signature : {signature}",
        "",
        f"  {result.get('verdict', 'N/A')}",
    ]
    for warning in result.get("warnings", []):
        lines.append(f"  Note: {warning}")
    lines.append("=" * 44)
    return "\n".join(lines)
