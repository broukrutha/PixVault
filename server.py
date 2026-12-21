"""
server.py: PixVault web UI + HTTP API (FastAPI).

    python server.py            ->  http://127.0.0.1:5000
    API docs                    ->  http://127.0.0.1:5000/api/docs

All image logic lives in the ``pixvault`` package; this file only handles
HTTP: upload limits, error mapping and JSON responses. The page itself is
``web/index.html``.

Defaults are chosen for a single user on their own machine: bind to
127.0.0.1, no cross-origin access, nothing written to disk, one protection
job at a time. See ``.env.example`` to change them.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import re
import threading
import uuid
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from pixvault import __version__
from pixvault.analysis import amplified_diff, diff_stats, render_receipt
from pixvault.config import load_settings, seal_key_from_env
from pixvault.hashing import format_verification_result, parse_seal_or_hash, seal_image, verify_image
from pixvault.imaging import ImageLoadError, encode_png, load_image, pil_to_numpy
from pixvault.service import normalize_method, normalize_strength, protect_image

logger = logging.getLogger("pixvault.server")
SETTINGS = load_settings()
WEB_DIR = Path(__file__).resolve().parent / "web"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_JOBS = threading.BoundedSemaphore(SETTINGS.max_concurrent_jobs)

app = FastAPI(title="PixVault API", version=__version__, docs_url="/api/docs", redoc_url=None)
if SETTINGS.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(SETTINGS.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )


def _json_safe(value: Any) -> Any:
    """Replace NaN/inf (not valid JSON) with None, recursively."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


async def _read_upload(upload: UploadFile | None, field: str) -> bytes:
    if upload is None:
        raise HTTPException(422, f"Missing file field '{field}'.")
    data = await upload.read(SETTINGS.max_upload_bytes + 1)
    if len(data) > SETTINGS.max_upload_bytes:
        raise HTTPException(413, f"File is larger than {SETTINGS.max_upload_bytes // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(422, f"File field '{field}' is empty.")
    return data


async def _read_image(upload: UploadFile | None, field: str):
    data = await _read_upload(upload, field)
    try:
        return load_image(data, settings=SETTINGS)
    except ImageLoadError as exc:
        raise HTTPException(400, str(exc)) from exc


def _b64_png(img) -> str:
    return base64.b64encode(encode_png(img)).decode("ascii")


# ── pages ─────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def serve_ui() -> str:
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "PixVault", "version": __version__}


# ── protect ───────────────────────────────────────────────────────────────────
@app.post("/protect/{method}")
async def protect(
    method: str,
    file: UploadFile | None = File(None),
    image: UploadFile | None = File(None),
    strength: str = Form("medium"),
    add_hash: bool = Form(False),
) -> dict[str, Any]:
    try:
        method_key = normalize_method(method)
        strength_key = normalize_strength(strength)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    pil = await _read_image(file or image, "file")

    def job():
        with _JOBS:
            return protect_image(pil, method_key, strength_key, device=SETTINGS.device)

    try:
        result = await run_in_threadpool(job)
    except Exception as exc:  # keep internals out of the response
        logger.exception("protection failed")
        raise HTTPException(500, "Protection failed. See the server log for details.") from exc

    report = result.report
    seal: dict[str, Any] | None = None
    if add_hash:
        png, seal_obj = seal_image(
            result.image, method=method_key, key=seal_key_from_env(), image_name=f"protected_{method_key}.png"
        )
        seal = seal_obj.to_dict()
    else:
        png = encode_png(result.image)

    download_url = None
    if SETTINGS.save_outputs:
        name = f"protected_{method_key}_{uuid.uuid4().hex[:12]}.png"
        SETTINGS.output_dir.mkdir(parents=True, exist_ok=True)
        (SETTINGS.output_dir / name).write_bytes(png)
        if seal is not None:
            (SETTINGS.output_dir / f"{name}.sha256").write_text(json.dumps(seal, indent=2), encoding="utf-8")
        download_url = f"/download/{name}"

    iq, pr = report["image_quality"], report["protection"]
    metrics = {
        "ssim": iq["ssim"],
        "psnr": iq["psnr_db"],
        "linf": iq.get("linf"),
        "cosine_sim": pr["original_vs_protected_cosine"],
        "threshold": pr["match_threshold"],
        "result": pr["protection_accuracy"],
        "faces_protected": report.get("faces_protected", 0),
    }
    return _json_safe(
        {
            "status": "success",
            "method": method_key,
            "strength": strength_key,
            "image": base64.b64encode(png).decode("ascii"),
            "metrics": metrics,
            "hash": {"hash": seal["pixel_hash_sha256"]} if seal else {},
            "seal": seal,
            "report": result.report_text,
            "details": report,
            "download_url": download_url,
        }
    )


# ── verify ────────────────────────────────────────────────────────────────────
@app.post("/verify")
async def verify(
    file: UploadFile = File(...),
    hash_file: UploadFile | None = File(None),
    raw_hash: str | None = Form(None),
) -> dict[str, Any]:
    data = await _read_upload(file, "file")
    expected = None
    try:
        if raw_hash and raw_hash.strip():
            expected = parse_seal_or_hash(raw_hash)
        elif hash_file is not None:
            expected = parse_seal_or_hash(await _read_upload(hash_file, "hash_file"))
    except ValueError as exc:
        raise HTTPException(400, f"Invalid hash or seal file: {exc}") from exc

    result = await run_in_threadpool(verify_image, data, expected, seal_key_from_env())
    result["image_path"] = Path(file.filename or "upload").name
    return _json_safe({"match": result["match"], "verdict": format_verification_result(result), "details": result})


# ── analysis ──────────────────────────────────────────────────────────────────
@app.post("/analysis/compare")
async def compare(original: UploadFile = File(...), protected: UploadFile = File(...)) -> dict[str, Any]:
    orig = pil_to_numpy(await _read_image(original, "original"))
    prot = pil_to_numpy(await _read_image(protected, "protected"))
    stats = await run_in_threadpool(diff_stats, orig, prot, 0)
    from PIL import Image

    diff = Image.fromarray(amplified_diff(orig, prot))
    return _json_safe(
        {
            "ssim": stats["ssim"],
            "psnr": stats["psnr"],
            "mean_pixel_change": round((stats["r_mean"] + stats["g_mean"] + stats["b_mean"]) / 3, 4),
            "max_diff": stats["max_diff"],
            "resized_for_comparison": stats["resized_for_comparison"],
            "diff_image": _b64_png(diff),
        }
    )


@app.post("/analysis/threshold")
async def threshold(
    original: UploadFile = File(...), protected: UploadFile = File(...), threshold: int = Form(5)
) -> dict[str, Any]:
    if not 0 <= threshold <= 255:
        raise HTTPException(400, "threshold must be between 0 and 255")
    orig = pil_to_numpy(await _read_image(original, "original"))
    prot = pil_to_numpy(await _read_image(protected, "protected"))
    return _json_safe(await run_in_threadpool(diff_stats, orig, prot, threshold))


@app.post("/analysis/receipt")
async def receipt(
    original: UploadFile = File(...),
    protected: UploadFile = File(...),
    threshold: int = Form(5),
    method_label: str = Form("PixVault"),
) -> dict[str, Any]:
    if not 0 <= threshold <= 255:
        raise HTTPException(400, "threshold must be between 0 and 255")
    orig = pil_to_numpy(await _read_image(original, "original"))
    prot = pil_to_numpy(await _read_image(protected, "protected"))
    img = await run_in_threadpool(render_receipt, orig, prot, threshold, method_label[:60])
    return {"receipt": _b64_png(img)}


# ── download (only when PIXVAULT_SAVE_OUTPUTS=1) ──────────────────────────────
@app.get("/download/{filename}")
def download(filename: str) -> FileResponse:
    if not _SAFE_NAME.match(filename):
        raise HTTPException(404, "File not found")
    root = SETTINGS.output_dir.resolve()
    path = (root / filename).resolve()
    if path.parent != root or not path.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(str(path))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    url = f"http://{SETTINGS.host}:5000"
    print(f"PixVault  ->  {url}\nAPI docs  ->  {url}/api/docs")
    uvicorn.run(app, host=SETTINGS.host, port=5000, reload=False)
