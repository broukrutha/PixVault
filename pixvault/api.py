"""HTTP API and static site."""

from __future__ import annotations

import base64
import json
from datetime import date
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.formparsers import MultiPartParser

from . import __version__, config, engine, faces, imaging, metrics, models, report, seal, takedown
from .jobs import Busy, Job, Jobs

WEB = Path(__file__).parent / "web"
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' blob: data:; "
    "connect-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'; manifest-src 'self'"
)
# The report carries its own inline stylesheet and no scripts.
REPORT_CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'"
LOOPBACK = {"localhost", "127.0.0.1", "::1"}

Upload = Annotated[UploadFile, File()]
OptionalUpload = Annotated[UploadFile | None, File()]


def _local_only() -> bool:
    return config.HOST in LOOPBACK


def _upload_limit() -> int:
    """Enough for two photos and the other form fields."""
    return 2 * config.MAX_UPLOAD_BYTES + 1_000_000


def create_app() -> FastAPI:
    # By default uploads over 1 MB are written to a temporary file. Photos should never touch the disk.
    MultiPartParser.spool_max_size = _upload_limit()
    app = FastAPI(title="PixVault", version=__version__, docs_url=None, redoc_url=None, openapi_url="/api/openapi.json")
    jobs = Jobs()
    app.state.jobs = jobs

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.url.hostname or ""
        # Stops another website from reaching a local server through DNS rebinding.
        if _local_only() and host not in LOOPBACK | {"testserver"}:
            return JSONResponse({"detail": "This PixVault only answers on this computer."}, 403)
        # Stops another website from posting to it from the person's own browser.
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Requests from other sites are not allowed."}, 403)
        length = request.headers.get("content-length", "")
        if "transfer-encoding" in request.headers and not length:
            return JSONResponse({"detail": "Uploads must say how large they are."}, 411)
        if length.isdigit() and int(length) > _upload_limit():
            return JSONResponse({"detail": "That upload is too large."}, 413)
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        else:
            response.headers["Cache-Control"] = "no-cache"
        return response

    async def read_image(upload: UploadFile) -> tuple[Image.Image, imaging.Metadata, bytes]:
        data = await upload.read(config.MAX_UPLOAD_BYTES + 1)
        try:
            img, meta = await run_in_threadpool(imaging.decode, data)
        except imaging.ImageError as exc:
            raise HTTPException(422, str(exc)) from exc
        return img, meta, data

    def find(job_id: str, done: bool = False) -> Job:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "That result has expired. Protect the photo again.")
        if done and job.result is None:
            raise HTTPException(409, "That photo is not finished yet.")
        return job

    def png(img: Image.Image) -> Response:
        return Response(imaging.encode(img), media_type="image/png")

    @app.get("/api/status")
    def status():
        missing = models.missing_weights()
        return {
            "version": __version__,
            "local": _local_only(),
            "models_ready": not missing,
            "download_mb": sum(models.WEIGHTS[n].megabytes for n in missing),
            "max_upload_mb": config.MAX_UPLOAD_BYTES // 1024 // 1024,
            "max_faces": config.MAX_FACES,
            "methods": [{"key": m.key, "name": m.name, "after": m.after, "summary": m.summary} for m in engine.METHODS.values()],
            "strengths": [{"key": s.key, "name": s.name, "note": s.note} for s in engine.STRENGTHS.values()],
            "routes": [{"key": r.key, "name": r.name, "use_when": r.use_when, "deadline": r.deadline} for r in takedown.ROUTES.values()],
        }

    @app.post("/api/inspect")
    async def inspect(file: Upload):
        """Faces and hidden metadata, shown before anything is changed."""
        img, meta, _ = await read_image(file)
        found = await run_in_threadpool(faces.detect, img)
        return {
            "width": img.width, "height": img.height, "metadata": meta.found, "location": meta.location,
            "faces": [[f.box[0] / img.width, f.box[1] / img.height, f.box[2] / img.width, f.box[3] / img.height] for f in found],
        }

    @app.post("/api/protect", status_code=202)
    async def protect(file: Upload, method: Annotated[str, Form()] = "combined", strength: Annotated[str, Form()] = "medium",
                      faces: Annotated[str, Form()] = ""):
        if method not in engine.METHODS or strength not in engine.STRENGTHS:
            raise HTTPException(422, "Choose one of the listed methods and strengths.")
        try:
            only = [int(v) for v in faces.split(",")] if faces else None
        except ValueError as exc:
            raise HTTPException(422, "Faces must be a comma-separated list of numbers.") from exc
        img, _, _ = await read_image(file)
        try:
            return jobs.start(img, method, strength, only).as_dict()
        except Busy as exc:
            raise HTTPException(429, str(exc)) from exc

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        return find(job_id).as_dict()

    @app.delete("/api/jobs/{job_id}", status_code=204)
    def job_delete(job_id: str):
        jobs.remove(job_id)

    @app.get("/api/jobs/{job_id}/photo.{ext}")
    def job_photo(job_id: str, ext: str):
        job = find(job_id, done=True)
        if ext == "png":
            return png(job.result)
        if ext == "jpg":
            return Response(imaging.encode(job.result, "JPEG", 95), media_type="image/jpeg")
        raise HTTPException(404, "Photos can be downloaded as png or jpg.")

    @app.get("/api/jobs/{job_id}/change.png")
    def job_change(job_id: str):
        job = find(job_id, done=True)
        return png(metrics.amplified_difference(job.original, job.result))

    @app.get("/api/jobs/{job_id}/seal")
    def job_seal(job_id: str):
        return Response(json.dumps(find(job_id, done=True).seal, indent=1), media_type="application/json")

    async def run_check(photo: UploadFile, original: UploadFile | None, seal_file: UploadFile | None, digest: str):
        img, _, data = await read_image(photo)
        original_img = original_data = None
        if original is not None and original.filename:
            original_img, _, original_data = await read_image(original)
            found = await run_in_threadpool(faces.detect, original_img)
            result = await run_in_threadpool(seal.check_against_photo, img, original_img, found)
        else:
            if seal_file is not None and seal_file.filename:
                raw = await seal_file.read(1_000_001)
            elif digest.strip():
                raw = digest.strip().encode()
            else:
                raise HTTPException(422, "Add the original photo or its seal file to compare with.")
            try:
                result = await run_in_threadpool(seal.check, img, seal.read(raw))
            except seal.SealError as exc:
                raise HTTPException(422, str(exc)) from exc
        return img, data, original_img, original_data, result

    def comparable(result: seal.Check) -> bool:
        return result.verdict in ("exact", "resaved", "edited") and not result.cropped

    @app.post("/api/check")
    async def check(photo: Upload, original: OptionalUpload = None, seal_file: OptionalUpload = None,
                    digest: Annotated[str, Form()] = "", threshold: Annotated[int, Form(ge=0, le=100)] = 5):
        img, _, original_img, _, result = await run_check(photo, original, seal_file, digest)
        out = {**result.as_dict(), "summary": report.findings(result.as_dict()), "title": report.VERDICTS[result.verdict][0]}
        if original_img is not None and comparable(result):
            out["pixels"] = await run_in_threadpool(metrics.compare, original_img, img, threshold)
            view = metrics.change_map(original_img, img, threshold)
            view.thumbnail((1400, 1400))
            out["change_map"] = "data:image/png;base64," + base64.b64encode(imaging.encode(view)).decode()
        return out

    @app.post("/api/report", response_class=HTMLResponse)
    async def evidence(photo: Upload, original: OptionalUpload = None, seal_file: OptionalUpload = None,
                       digest: Annotated[str, Form()] = "", threshold: Annotated[int, Form(ge=0, le=100)] = 5,
                       label: Annotated[str, Form(max_length=300)] = ""):
        img, data, original_img, original_data, result = await run_check(photo, original, seal_file, digest)
        measured = metrics.compare(original_img, img, threshold) if original_img is not None and comparable(result) else None
        page = await run_in_threadpool(report.render, img, data, result.as_dict(), seal.edit_overlay(img, result),
                                       original_img, original_data, measured, label)
        return HTMLResponse(page, headers={"Content-Security-Policy": REPORT_CSP})

    @app.post("/api/takedown")
    async def removal(request: Request):
        try:
            body = await request.json()
            text = {k: str(body.get(k) or "")[: takedown.LIMITS.get(k, 200)] for k in ("route", "name", "email", "platform", "details", "original", "representing")}
            links = [u.strip() for u in str(body.get("links") or "")[: takedown.LIMITS["links"]].splitlines() if u.strip()]
            notes = [str(f)[:300] for f in body.get("findings") or []][:8]
            notice = takedown.Notice(**text, links=links, findings=notes, confirmed=body.get("confirmed") is True)
        except (ValueError, AttributeError, TypeError) as exc:
            raise HTTPException(422, "That request could not be read.") from exc
        try:
            return takedown.write(notice, date.today().strftime("%d %B %Y"))
        except takedown.NoticeError as exc:
            return JSONResponse({"detail": str(exc), "fields": exc.fields}, 422)

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB / "index.html")

    app.mount("/", StaticFiles(directory=WEB), name="web")
    return app
