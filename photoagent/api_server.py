"""Single-worker PhotoAgent HTTP API. Start with photoagent-server or uvicorn.

POST /v1/edit accepts file, prompt, gear, quality, style and max_steps.
GET /v1/jobs/{job_id}/image downloads a retained result.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartException

from photoagent.errors import InvalidRequest, ServerBusy, UploadTooLarge, http_error
from photoagent.service import PhotoAgentService
from photoagent.types import EditRequest
from photoagent.validation import stage_image, validate_options

_MAX_UPLOAD = max(1, int(os.getenv("PHOTOAGENT_API_MAX_UPLOAD_MB", "25"))) * 1024**2
_MAX_JOBS = max(1, int(os.getenv("PHOTOAGENT_API_MAX_JOBS", "64")))
_JOB_TTL = max(1, int(os.getenv("PHOTOAGENT_API_JOB_TTL_SECONDS", "3600")))
_pending = threading.BoundedSemaphore(max(1, int(os.getenv("PHOTOAGENT_API_MAX_PENDING", "4"))))
_service = None
_lock = threading.Lock()
_jobs_lock = threading.Lock()


@dataclass
class _Job:
    work: tempfile.TemporaryDirectory
    path: Path
    created: float
    readers: int = 0


_jobs: dict[str, _Job] = {}


def _prune_jobs(*, shutdown=False):
    """Caller holds _jobs_lock. Active downloads finish even after eviction."""
    cutoff = time.monotonic() - _JOB_TTL
    while _jobs:
        key = next(iter(_jobs))
        job = _jobs[key]
        if not shutdown and len(_jobs) <= _MAX_JOBS and job.created > cutoff:
            break
        del _jobs[key]
        if not job.readers:
            job.work.cleanup()


def _cleanup(*, shutdown=False):
    with _jobs_lock:
        _prune_jobs(shutdown=shutdown)


@asynccontextmanager
async def _lifespan(app):
    async def sweep():
        while True:
            await asyncio.sleep(min(60, _JOB_TTL))
            await run_in_threadpool(_cleanup)

    task = asyncio.create_task(sweep())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        await run_in_threadpool(_cleanup, shutdown=True)


app = FastAPI(title="PhotoAgent API", version="0.2.0", lifespan=_lifespan)


class _EditRoute(APIRoute):
    """Admit requests before FastAPI spools multipart files, even without Content-Length."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def bounded(request: Request):
            if not _pending.acquire(blocking=False):
                raise HTTPException(*http_error(ServerBusy()))
            # Allow a small envelope for the multipart headers and text fields.
            remaining = _MAX_UPLOAD + 64 * 1024

            async def receive():
                nonlocal remaining
                message = await request.receive()
                remaining -= len(message.get("body", b""))
                if remaining < 0:
                    # Starlette closes partially spooled files on MultiPartException.
                    raise MultiPartException("Upload too large.")
                return message

            try:
                length = request.headers.get("content-length", "")
                if length and (not length.isdecimal() or len(length) > 20):
                    raise HTTPException(400, "Invalid content length.")
                if length and int(length) > remaining:
                    raise HTTPException(*http_error(UploadTooLarge()))
                limited = Request(request.scope, receive)
                async with limited.form(max_files=1, max_fields=5) as form:
                    # Reject fractional spellings before Pydantic can coerce "1.0" to 1.
                    steps = form.get("max_steps")
                    if steps and (not isinstance(steps, str) or not steps.isdecimal()):
                        raise HTTPException(400, "Invalid max_steps.")
                    return await handle(limited)
            except StarletteHTTPException as exc:
                if remaining < 0:
                    raise HTTPException(*http_error(UploadTooLarge())) from None
                if exc.status_code == 400:
                    raise HTTPException(400, "Invalid image or form data.") from None
                raise
            except RequestValidationError:
                raise HTTPException(400, "Invalid edit parameters.") from None
            finally:
                _pending.release()

        return bounded


_edits = APIRouter(route_class=_EditRoute)


def _get_service():
    global _service
    if _service is None:
        from photoagent.env_loader import load_project_env

        load_project_env()
        _service = PhotoAgentService(config_path=os.environ.get("PHOTOAGENT_CONFIG") or None)
    return _service


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _run_edit(file, prompt, gear, max_steps, quality, style):
    validate_options(max_steps, quality, style)
    if len(prompt) > 8192 or max(len(gear), len(quality), len(style)) > 128:
        raise InvalidRequest("Edit options too long.")
    if file.size is not None and file.size > _MAX_UPLOAD:
        raise UploadTooLarge
    job_id = uuid.uuid4().hex
    work = tempfile.TemporaryDirectory(prefix="photoagent_")
    src = Path(work.name) / "input"
    out = Path(work.name) / "out.png"
    try:
        stage_image(file.file, src, _MAX_UPLOAD)
        request = EditRequest(
            input_path=str(src), output_path=str(out), prompt=prompt.strip(),
            gear=gear.strip() or None, max_steps=max_steps, quality=quality, style=style or None,
        )
        if not _lock.acquire(timeout=300):
            raise ServerBusy
        try:
            result = _get_service().edit(request)
        finally:
            _lock.release()
        src.unlink()
        if not result.success or not out.is_file() or not out.stat().st_size:
            raise RuntimeError("Edit failed.")
        public = result.to_dict(include_raw=False)
        for key in ("output_path", "sidecar_path", "error", "clarifying_question"):
            public.pop(key, None)
        response = JSONResponse({
            "job_id": job_id, "image_url": f"/v1/jobs/{job_id}/image", "result": public,
        })
        with _jobs_lock:
            _jobs[job_id] = _Job(work, out, time.monotonic())
            _prune_jobs()
        return response
    except BaseException:
        work.cleanup()
        raise


@_edits.post("/v1/edit")
async def edit_image(
    file: UploadFile = File(...),
    prompt: str = Form(""),
    gear: str = Form(""),
    max_steps: Optional[int] = Form(None),
    quality: str = Form("balanced"),
    style: str = Form(""),
) -> JSONResponse:
    try:
        return await run_in_threadpool(_run_edit, file, prompt, gear, max_steps, quality, style)
    except Exception as exc:
        raise HTTPException(*http_error(exc)) from None


app.include_router(_edits)


class _Download(FileResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with _jobs_lock:
                self.job.readers -= 1
                if not self.job.readers and self.key not in _jobs:
                    self.job.work.cleanup()


@app.get("/v1/jobs/{job_id}/image")
def job_image(job_id: str) -> FileResponse:
    with _jobs_lock:
        _prune_jobs()
        job = _jobs.get(job_id)
        if not job or not job.path.is_file():
            raise HTTPException(status_code=404, detail="unknown job")
        response = _Download(job.path, media_type="image/png")
        response.job, response.key = job, job_id
        job.readers += 1
        return response


def main() -> None:
    import uvicorn

    host = os.environ.get("PHOTOAGENT_API_HOST", "127.0.0.1")
    port = int(os.environ.get("PHOTOAGENT_API_PORT", "8000"))
    uvicorn.run("photoagent.api_server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
