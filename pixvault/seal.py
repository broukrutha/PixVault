"""Photo seals: signed records that let you check a copy later.

A plain hash only answers "are these the same bytes?", and every chat app and social
network re-saves uploads, so an honest copy would always fail. A seal stores both an
exact pixel hash and a tiny low-resolution fingerprint, which separates four cases:
an exact copy, the same photo re-saved, an edited photo (and where), or another photo.

Seals are signed with a key that stays on this computer. That proves a seal was not
altered after it was made. It does not prove who a person is or when a photo was taken.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import cv2
import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from PIL import Image

from . import config
from .faces import Face

FORMAT = "pixvault-seal/2"
GRID = 64  # cells along the longer side of the fingerprint
SAME_PHOTO = 0.90  # correlation above which two photos share their content
BLOCKS_AGREE = 0.60  # or: share of blocks that must match on their own, for photos with a bold local edit
CELL_LIMIT = 9.0  # brightness or colour change, out of 255, that marks a cell as edited
MIN_CELLS = 4  # smaller clusters are treated as compression noise
FACE_LIMIT = 0.17  # close-up difference that marks a face as altered
FACE_LIMIT_SMALL = 0.22  # the same, for faces under SMALL_FACE pixels in the copy
SMALL_FACE = 90
FILTERED = 4.0  # average overall colour change that counts as a filter
DETAIL = 64  # each face also gets its own close-up fingerprint, this many pixels square
MIN_FACE = 0.02  # faces narrower than this share of the photo get no close-up


class SealError(ValueError):
    """The seal file cannot be used. The message is written for the person who sent it."""


def pixel_hash(img: Image.Image) -> str:
    """SHA-256 of the decoded pixels and size, so the same picture always hashes the same."""
    head = f"{img.width}x{img.height}:".encode()
    return hashlib.sha256(head + img.convert("RGB").tobytes()).hexdigest()


# ── signing key ──────────────────────────────────────────────────────────────


def _key() -> Ed25519PrivateKey:
    path = config.HOME / "signing-key.pem"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pem = Ed25519PrivateKey.generate().private_bytes(
            ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()
        )
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:  # another process created it first; use that one
            pass
        else:
            with os.fdopen(fd, "wb") as fh:
                fh.write(pem)
    key = ser.load_pem_private_key(path.read_bytes(), password=None)
    assert isinstance(key, Ed25519PrivateKey)
    return key


def _public_bytes(key: Ed25519PublicKey) -> bytes:
    return key.public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)


def _canonical(body: dict) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


# ── fingerprint ──────────────────────────────────────────────────────────────


def _thumb(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    ycc = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2YCrCb)
    return cv2.resize(ycc, size, interpolation=cv2.INTER_AREA)


def fingerprint(img: Image.Image) -> dict:
    f = GRID / max(img.size)
    size = (max(8, round(img.width * f)), max(8, round(img.height * f)))
    data = _thumb(img, size)
    return {"width": size[0], "height": size[1], "ycc": base64.b64encode(data.tobytes()).decode()}


def _close_up(img: Image.Image, box: list[float], size: int = DETAIL) -> np.ndarray:
    """Brightness of one face, given its box as fractions of the photo."""
    px = (box[0] * img.width, box[1] * img.height, box[2] * img.width, box[3] * img.height)
    px = (max(0.0, px[0]), max(0.0, px[1]), min(float(img.width), px[2]), min(float(img.height), px[3]))
    return np.asarray(img.convert("L").resize((size, size), Image.Resampling.BOX, box=px))


def _face_records(img: Image.Image, boxes: list[list[float]]) -> list[dict]:
    """Boxes as fractions, so they still line up on a resized copy."""
    records = []
    for b in boxes:
        rel = [round(v, 5) for v in (b[0] / img.width, b[1] / img.height, b[2] / img.width, b[3] / img.height)]
        if rel[2] - rel[0] >= MIN_FACE and rel[3] - rel[1] >= MIN_FACE:
            detail = base64.b64encode(_close_up(img, rel).tobytes()).decode()
            records.append({"box": rel, "detail": detail})
    return records


def _unpack(fp: dict) -> np.ndarray:
    try:
        w, h = int(fp["width"]), int(fp["height"])
        raw = base64.b64decode(fp["ycc"], validate=True)
        if not (8 <= w <= 256 and 8 <= h <= 256 and len(raw) == w * h * 3):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise SealError("The fingerprint inside this seal is damaged.") from exc
    return np.frombuffer(raw, np.uint8).reshape(h, w, 3)


# ── create and read ──────────────────────────────────────────────────────────


def create(img: Image.Image, protection: dict | None = None, face_boxes: list[list[float]] | None = None) -> dict:
    key = _key()
    body = {
        "format": FORMAT,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "image": {"width": img.width, "height": img.height, "pixels_sha256": pixel_hash(img)},
        "fingerprint": fingerprint(img),
        "faces": _face_records(img, face_boxes or []),
        "protection": protection,
        "public_key": base64.b64encode(_public_bytes(key.public_key())).decode(),
    }
    return {**body, "signature": base64.b64encode(key.sign(_canonical(body))).decode()}


def read(data: bytes) -> dict:
    """Parse a seal file. Also accepts a bare SHA-256 or a version 1 .sha256 file."""
    if len(data) > 1_000_000:
        raise SealError("That file is too large to be a seal.")
    try:
        text = data.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise SealError("That is not a PixVault seal file.") from exc
    if len(text) == 64 and all(c in "0123456789abcdefABCDEF" for c in text):
        return {"format": "sha256", "pixels_sha256": text.lower()}
    try:
        seal = json.loads(text)
    except ValueError as exc:
        raise SealError("That is not a PixVault seal file.") from exc
    if not isinstance(seal, dict):
        raise SealError("That is not a PixVault seal file.")
    if seal.get("format") == FORMAT:
        return seal
    if isinstance(seal.get("pixel_hash_sha256"), str):
        return {"format": "sha256", "pixels_sha256": seal["pixel_hash_sha256"].lower(), "legacy": True}
    raise SealError("That is not a PixVault seal file.")


def signature_status(seal: dict) -> str:
    """'yours', 'other' (valid, made elsewhere), 'broken', or 'none'."""
    if seal.get("format") != FORMAT:
        return "none"
    body = {k: v for k, v in seal.items() if k != "signature"}
    try:
        public = base64.b64decode(seal["public_key"], validate=True)
        Ed25519PublicKey.from_public_bytes(public).verify(
            base64.b64decode(seal["signature"], validate=True), _canonical(body)
        )
    except (InvalidSignature, KeyError, ValueError, TypeError):
        return "broken"
    return "yours" if public == _public_bytes(_key().public_key()) else "other"


# ── check a copy ─────────────────────────────────────────────────────────────


@dataclass
class Check:
    verdict: str  # exact | resaved | edited | different | mismatch | broken_seal
    signature: str = "none"
    created: str | None = None
    match: float | None = None
    cropped: bool = False
    recoloured: bool = False
    edited_percent: float = 0.0
    face_edited: bool = False
    face_change: float | None = None
    regions: list[list[float]] = field(default_factory=list)  # x1, y1, x2, y2 as fractions

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def check(img: Image.Image, seal: dict) -> Check:
    """Compare a copy of a photo with a seal."""
    if seal["format"] == "sha256":
        # Version 1 hashed raw pixels without the size in front.
        now = {pixel_hash(img), hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()}
        return Check("exact" if seal["pixels_sha256"] in now else "mismatch")
    status = signature_status(seal)
    if status == "broken":
        return Check("broken_seal", signature=status)
    if seal["image"]["pixels_sha256"] == pixel_hash(img):
        return Check("exact", signature=status, created=seal["created"], match=1.0)
    result = _compare(img, _unpack(seal["fingerprint"]), seal.get("faces") or [])
    result.signature, result.created = status, seal["created"]
    return result


def check_against_photo(img: Image.Image, original: Image.Image, found: list[Face]) -> Check:
    """Compare a copy with the original photo itself, when there is no seal."""
    if pixel_hash(img) == pixel_hash(original):
        return Check("exact", match=1.0)
    return _compare(img, _unpack(fingerprint(original)), _face_records(original, [list(f.box) for f in found]))


@dataclass
class _Placement:
    """Where the copy sits on the reference grid, in cells."""

    x: float
    y: float
    w: float
    h: float
    score: float
    cropped: bool

    def sample(self, img: Image.Image, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """The copy resampled onto the reference grid, and which cells it fully covers."""
        fine = 4
        tw, th = max(8, round(self.w * fine)), max(8, round(self.h * fine))
        soft = cv2.blur(_rgb_thumb(img, (tw, th)).astype(np.float32), (fine, fine), borderType=cv2.BORDER_REPLICATE)
        return self._warp(soft, shape)

    def _warp(self, soft: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        gh, gw = shape
        sx, sy = soft.shape[1] / self.w, soft.shape[0] / self.h
        # An even box blur sits half a pixel low, hence +0.0 rather than -0.5 here.
        m = np.array([[sx, 0, (0.5 - self.x) * sx], [0, sy, (0.5 - self.y) * sy]], np.float32)
        grid = cv2.warpAffine(soft, m, (gw, gh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        xs, ys = np.arange(gw), np.arange(gh)
        inside = np.outer((ys >= self.y - 0.05) & (ys + 1 <= self.y + self.h + 0.05), (xs >= self.x - 0.05) & (xs + 1 <= self.x + self.w + 0.05))
        return grid, inside

    def to_copy(self, box: list[float], shape: tuple[int, int]) -> list[float]:
        """Fractions of the original to fractions of the copy."""
        gh, gw = shape
        return [(box[0] * gw - self.x) / self.w, (box[1] * gh - self.y) / self.h,
                (box[2] * gw - self.x) / self.w, (box[3] * gh - self.y) / self.h]


def _rgb_thumb(img: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(np.asarray(img.convert("RGB")), size, interpolation=cv2.INTER_AREA)


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / max(1e-6, float(np.sqrt((a * a).sum() * (b * b).sum()))))


def _locate(img: Image.Image, luma: np.ndarray) -> _Placement:
    """Find the copy inside the reference, allowing for a crop."""
    h, w = luma.shape
    aspect_kept = abs(img.width / img.height - w / h) / (w / h) < 0.04
    if aspect_kept:
        whole = _Placement(0, 0, w, h, _correlation(luma, _thumb(img, (w, h))[..., 0].astype(np.float32)), False)
        if whole.score >= 0.97:
            return whole
    else:
        whole = _Placement(0, 0, w, h, -1.0, False)

    best, fit = whole, min(w / img.width, h / img.height)
    for zoom in np.arange(1.0, 0.38, -0.02):
        cw, ch = round(img.width * fit * zoom), round(img.height * fit * zoom)
        if min(cw, ch) < 14:
            break
        small = _thumb(img, (cw, ch))[..., 0].astype(np.float32)
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(luma, small, cv2.TM_CCOEFF_NORMED))
        if score > best.score + 0.01:
            best = _Placement(x, y, cw, ch, float(score), True)
    return _refine(img, luma, best) if best.cropped and best.score > 0.75 else best


def _refine(img: Image.Image, luma: np.ndarray, at: _Placement) -> _Placement:
    """Nudge position and zoom by fractions of a cell until the match stops improving."""
    aspect = img.height / img.width
    tw, th = max(8, round(at.w * 4)), max(8, round(at.h * 4))
    soft = cv2.blur(_thumb(img, (tw, th))[..., 0].astype(np.float32), (4, 4), borderType=cv2.BORDER_REPLICATE)

    def score(x: float, y: float, w: float) -> float:
        grid, inside = _Placement(x, y, w, w * aspect, 0, True)._warp(soft, luma.shape)
        return _correlation(luma[inside], grid[inside]) if inside.sum() > 100 else -1.0

    x, y, w = at.x, at.y, at.w
    best, step = score(x, y, w), 0.5
    while step > 0.02:
        moves = [(x + dx * step - dw * step / 2, y + dy * step - dw * step * aspect / 2, w + dw * step)
                 for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dw in (-1, 0, 1)]
        top, move = max((score(*m), m) for m in moves)
        if top > best + 1e-6:
            best, (x, y, w) = top, move
        else:
            step /= 2
    return _Placement(x, y, w, w * aspect, best, True)


def _match_colours(ref: np.ndarray, copy: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Apply to `ref` whatever overall filter the copy went through.

    Brightness, contrast, tint and saturation are all one colour matrix. It is fitted
    while ignoring the cells that disagree most, so a local edit cannot hide inside it.
    """
    flat, target = ref.reshape(-1, 3), copy.reshape(-1, 3)
    x = np.c_[flat, np.full(len(flat), 255.0)]
    clear = use.reshape(-1) & (target.max(1) < 248) & (target.min(1) > 6)
    if clear.sum() < 60:
        return ref
    keep, fit = clear, np.eye(4, 3)
    for _ in range(6):
        ridge = 40.0 * np.sqrt(keep.sum())  # prefer "no filter" unless the photo says otherwise
        a = np.r_[x[keep], np.eye(4) * ridge]
        b = np.r_[target[keep], np.eye(4, 3) * ridge]
        fit = np.linalg.lstsq(a, b, rcond=None)[0]
        err = np.abs(np.clip(x @ fit, 0, 255) - target).max(1)
        keep = clear & (err <= max(2.5, float(np.quantile(err[clear], 0.75))))
    return np.clip(x @ fit, 0, 255).reshape(ref.shape)


def _face_change(img: Image.Image, record: dict, at: _Placement, shape: tuple[int, int]) -> float | None:
    """How altered one face is close up, where 1 is the limit. None when it cannot be judged."""
    try:
        ref = np.frombuffer(base64.b64decode(record["detail"], validate=True), np.uint8).reshape(DETAIL, DETAIL)
    except (KeyError, ValueError, TypeError) as exc:
        raise SealError("The face data inside this seal is damaged.") from exc
    x1, y1, x2, y2 = at.to_copy(record["box"], shape)
    if x1 < -0.02 or y1 < -0.02 or x2 > 1.02 or y2 > 1.02:
        return None  # cropped out
    pixels = min((x2 - x1) * img.width, (y2 - y1) * img.height)
    if pixels < 20:
        return None  # too small in this copy to say anything
    a = ref.astype(np.float32)
    b = _close_up(img, [x1, y1, x2, y2]).astype(np.float32)
    # Bring both to the detail the copy still has, then remove overall brightness and contrast.
    blur = max(1.0, 1.2 * DETAIL / pixels)
    a, b = (cv2.GaussianBlur(v, (0, 0), blur) for v in (a, b))
    a, b = ((v - v.mean()) / max(4.0, float(v.std())) for v in (a, b))
    limit = FACE_LIMIT if pixels >= SMALL_FACE else FACE_LIMIT_SMALL
    return float(np.quantile(np.abs(a - b), 0.95)) / limit


def _blocks_agree(ref: np.ndarray, copy: np.ndarray, inside: np.ndarray, side: int = 8) -> float:
    """Share of textured blocks whose own pattern matches. One bold edit only spoils the blocks it covers."""
    good = total = 0
    for y in range(0, ref.shape[0] - side + 1, side):
        for x in range(0, ref.shape[1] - side + 1, side):
            cell = np.s_[y : y + side, x : x + side]
            if inside[cell].all() and ref[cell].std() > 4:
                total += 1
                good += _correlation(ref[cell], copy[cell]) > 0.9
    return good / total if total >= 8 else 0.0


def _compare(img: Image.Image, ref: np.ndarray, records: list[dict]) -> Check:
    shape = ref.shape[:2]
    gh, gw = shape
    ref_luma = ref[..., 0].astype(np.float32)
    at = _locate(img, ref_luma)
    same = at.score >= SAME_PHOTO
    if not same and at.score > 0.3:
        grid, covered = at.sample(img, shape)
        same = _blocks_agree(ref_luma, cv2.cvtColor(grid / 255, cv2.COLOR_RGB2YCrCb)[..., 0] * 255, covered) >= BLOCKS_AGREE
    if not same:
        return Check("different", match=round(at.score, 3))

    ref_rgb = cv2.cvtColor(ref, cv2.COLOR_YCrCb2RGB).astype(np.float32)
    copy, inside = at.sample(img, shape) if at.cropped else (_rgb_thumb(img, (gw, gh)).astype(np.float32), np.ones(shape, bool))
    expected = _match_colours(ref_rgb, copy, inside).astype(np.float32)
    shift = float(np.abs(expected - ref_rgb)[inside].mean())

    to_ycc = lambda v: cv2.cvtColor(v / 255, cv2.COLOR_RGB2YCrCb) * 255
    diff = np.abs(to_ycc(expected) - to_ycc(copy))
    # A tiny misalignment moves edges, so tolerate more change where the photo has them.
    luma = ref[..., 0].astype(np.float32)
    slope = cv2.dilate(luma, np.ones((3, 3))) - cv2.erode(luma, np.ones((3, 3)))
    slack = 1.0 + slope * (0.03 if at.cropped else 0.02) + (0.6 if shift > FILTERED else 0.0)
    change = np.maximum(diff[..., 0], 1.4 * np.maximum(diff[..., 1], diff[..., 2])) / slack * inside

    count, labels, stats, _ = cv2.connectedComponentsWithStats((change > CELL_LIMIT).astype(np.uint8), connectivity=8)
    edited = np.zeros(shape, bool)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_CELLS:
            edited |= labels == i

    face_hit, worst = False, None
    for record in records:
        x1, y1, x2, y2 = record["box"]
        cells = np.s_[int(y1 * gh) : int(np.ceil(y2 * gh)), int(x1 * gw) : int(np.ceil(x2 * gw))]
        amount = _face_change(img, record, at, shape)
        worst = amount if worst is None else max(worst, amount or 0.0)
        if amount is not None and amount > 1:
            edited[cells] = True
            face_hit = True
        elif edited[cells].sum() >= MIN_CELLS:
            face_hit = True

    count, _, stats, _ = cv2.connectedComponentsWithStats(edited.astype(np.uint8), connectivity=8)
    regions = []
    for cx, cy, cw, ch in stats[1:, :4]:
        box = at.to_copy([cx / gw, cy / gh, (cx + cw) / gw, (cy + ch) / gh], shape)
        regions.append([round(float(np.clip(v, 0, 1)), 4) for v in box])
    return Check(
        "edited" if edited.any() else "resaved",
        match=round(at.score, 3),
        cropped=at.cropped,
        recoloured=shift > FILTERED,
        edited_percent=round(float(edited.sum() / max(1, inside.sum())) * 100, 1),
        face_edited=face_hit,
        face_change=None if worst is None else round(worst, 3),
        regions=sorted(regions, key=lambda r: (r[0] - r[2]) * (r[3] - r[1]))[:12],
    )


def edit_overlay(img: Image.Image, result: Check, max_side: int = 1200) -> Image.Image:
    """The copy with changed areas outlined and everything else dimmed."""
    view = img.convert("RGB").copy()
    view.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    if not result.regions:
        return view
    out = np.asarray(view).copy()
    dim = (out * 0.4).astype(np.uint8)
    line = max(2, round(max(view.size) / 300))
    boxes = [(int(x1 * view.width), int(y1 * view.height), int(x2 * view.width), int(y2 * view.height)) for x1, y1, x2, y2 in result.regions]
    for x1, y1, x2, y2 in boxes:
        dim[y1:y2, x1:x2] = out[y1:y2, x1:x2]
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(dim, (x1, y1), (x2, y2), (255, 92, 60), line, cv2.LINE_AA)
    return Image.fromarray(dim)
