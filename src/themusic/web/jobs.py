"""Background jobs with progress, so slow catalog work never blocks a request."""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0
    message: str = "Waiting to start"
    result: Any = None
    error: str | None = None
    meta: dict = field(default_factory=dict)  # partial results (e.g. parsed intent)
    created: float = field(default_factory=time.time)

    def update(self, progress: float | None = None, message: str | None = None) -> None:
        if progress is not None:
            self.progress = max(self.progress, min(progress, 0.99))
        if message is not None:
            self.message = message

    def to_json(self) -> dict:
        return {"id": self.id, "kind": self.kind, "status": self.status,
                "progress": round(self.progress, 3), "message": self.message,
                "result": self.result, "error": self.error, "meta": self.meta}


class JobManager:
    """Runs jobs one at a time: the catalog client, cache and rate limiter aren't thread-safe."""

    def __init__(self, keep: int = 50):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="themusic-job")
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._keep = keep

    def submit(self, kind: str, fn: Callable[[Job], Any]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], kind=kind)
        with self._lock:
            self._jobs[job.id] = job
            for old in sorted(self._jobs.values(), key=lambda j: j.created)[: -self._keep]:
                self._jobs.pop(old.id, None)
        self._pool.submit(self._run, job, fn)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def _run(self, job: Job, fn: Callable[[Job], Any]) -> None:
        job.status, job.message = "running", "Starting"
        try:
            job.result = fn(job)
            job.progress, job.status, job.message = 1.0, "done", "Done"
        except Exception as e:  # surface any failure to the UI
            traceback.print_exc()
            job.status, job.error = "error", str(e) or e.__class__.__name__

    def wait(self, job_id: str, timeout: float = 10.0) -> Job:
        """Block until a job finishes (used by tests)."""
        deadline = time.time() + timeout
        job = self._jobs[job_id]
        while job.status in ("queued", "running") and time.time() < deadline:
            time.sleep(0.01)
        return job
