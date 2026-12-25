"""Background protection jobs: one at a time, held in memory, dropped after a while."""

from __future__ import annotations

import logging
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from PIL import Image

from . import audit, config, engine, imaging, metrics, models, seal

log = logging.getLogger("pixvault")


class Busy(RuntimeError):
    pass


@dataclass
class Job:
    id: str
    original: Image.Image
    method: str
    strength: str
    faces: list[int] | None
    state: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    stage: str = "Waiting"
    error: str | None = None
    result: Image.Image | None = None
    seal: dict | None = None
    summary: dict = field(default_factory=dict)
    touched: float = field(default_factory=time.monotonic)
    stop: threading.Event = field(default_factory=threading.Event)

    def as_dict(self) -> dict:
        return {"id": self.id, "state": self.state, "progress": round(self.progress, 3), "stage": self.stage,
                "error": self.error, "result": self.summary or None}


class Jobs:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="pixvault")

    def _sweep(self) -> None:
        now = time.monotonic()
        for key in [k for k, j in self._jobs.items() if j.state not in ("queued", "running") and now - j.touched > config.JOB_TTL_SECONDS]:
            del self._jobs[key]
        finished = sorted((j for j in self._jobs.values() if j.state not in ("queued", "running")), key=lambda j: j.touched)
        while len(self._jobs) >= config.MAX_JOBS and finished:
            del self._jobs[finished.pop(0).id]

    def start(self, original: Image.Image, method: str, strength: str, faces: list[int] | None) -> Job:
        with self._lock:
            self._sweep()
            if len(self._jobs) >= config.MAX_JOBS:
                raise Busy("Too many photos are waiting. Try again when one has finished.")
            job = Job(secrets.token_urlsafe(16), original, method, strength, faces)
            self._jobs[job.id] = job
        self._pool.submit(self._run, job)
        return job

    def get(self, key: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(key)
            if job:
                job.touched = time.monotonic()
            return job

    def remove(self, key: str) -> bool:
        with self._lock:
            job = self._jobs.pop(key, None)
        if job:
            job.stop.set()
        return job is not None

    def _run(self, job: Job) -> None:
        if job.stop.is_set():
            return
        job.state = "running"

        def step(p: float, stage: str) -> None:
            job.progress, job.stage = 0.92 * p, stage

        try:
            for name in models.missing_weights():
                models.fetch(name, lambda msg: step(0.0, msg))
            out, found = engine.cloak(job.original, job.method, job.strength, job.faces, step, job.stop)
            job.progress, job.stage = 0.93, "Testing it against recognisers"
            checks = audit.audit(job.original, out, found)
            job.progress, job.stage = 0.98, "Sealing"
            job.seal = seal.create(out, {"method": job.method, "strength": job.strength}, [list(f.box) for f in found])
            job.summary = {**checks, "method": job.method, "strength": job.strength, "quality": metrics.compare(job.original, out)}
            job.result = imaging.strip(out)
            job.progress, job.stage, job.state = 1.0, "Done", "done"
        except engine.Cancelled:
            job.state = "cancelled"
        except (engine.NoFaceError, models.ModelError) as exc:
            job.state, job.error = "failed", str(exc)
        except Exception:
            log.exception("Protection failed")
            job.state, job.error = "failed", "Something went wrong while protecting this photo. The server log has the details."
