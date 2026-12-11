"""Generation jobs: start a generation, then poll it for progress and the result.

One worker thread runs the jobs in order (the models are shared, so one at a time). This module
owns the step list (ids, labels, order, which ones a mode skips); the frontend shows the steps
each job snapshot sends. Each job keeps the steps it has finished, small pictures of the
work (depth map, Canny edges, a rough diffusion preview), the prompt, a time estimate and,
when done, the same result as POST /api/generate. Jobs live in this process only and are
forgotten after JOB_TTL_S, or when more than MAX_JOBS are kept: a deployment must send the
polls of a job to the process that runs it (modal_app.py runs one container).
"""

from __future__ import annotations

import base64
import io
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from PIL import Image

from weather_gen import progress
from weather_gen.preservation import biggest_change

JOB_TTL_S = 3600
MAX_JOBS = 100
THUMB_WIDTH = 384  # px; the processing view shows the pictures small

# Steps a job shows, in order. A step is done when the work reports it (weather_gen.progress):
# the generator reports depth to details, app.generation reports "source" (the photo's look)
# and "check" (the label check), or reports them with skipped=True when they do not run.
STEPS = (
    ("source", "Your photo"),
    ("depth", "Distance"),
    ("scene", "Scene"),
    ("controls", "Outlines"),
    ("prompt", "Prompt"),
    ("diffusion", "Diffusion"),
    ("physics", "Weather on top"),
    ("details", "Details restored"),
    ("check", "Label check"),
)
# Steps a mode never runs.
SKIPPED_BY_MODE = {"diffusion": frozenset(), "preview": frozenset({"diffusion"})}
# Seconds per job until this process has timed a few of its own.
TYPICAL_SECONDS = {"diffusion": 15.0, "preview": 3.0}

Mode = Literal["diffusion", "preview"]
Status = Literal["queued", "running", "done", "failed"]


def thumbnail(img: Image.Image, width: int = THUMB_WIDTH) -> str:
    """Base64 JPEG of img scaled to width (aspect kept)."""
    img = img.convert("RGB")
    if img.width > width:
        height = max(1, round(img.height * width / img.width))
        img = img.resize((width, height), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def details_zoom(before: Image.Image, after: Image.Image) -> Optional[dict]:
    """The spot the details step changed most, up close, before and after it: at thumbnail size
    the whole picture does not show the change. `at`: its left, top and width (0..1)."""
    window = biggest_change(before, after)
    if window is None:
        return None
    x1, y1, x2, _ = window
    return {
        "before": thumbnail(before.crop(window)),
        "after": thumbnail(after.crop(window)),
        "at": [x1 / after.width, y1 / after.height, (x2 - x1) / after.width],
    }


@dataclass
class Job:
    id: str
    mode: Mode
    work: Callable[[], dict]  # runs the generation (and the check); returns the API result
    status: Status = "queued"
    started: Optional[float] = None
    finished: Optional[float] = None
    done_at: dict[str, float] = field(default_factory=dict)  # step -> time it finished
    skipped: set[str] = field(default_factory=set)
    diffusion: Optional[tuple[int, int]] = None  # (step, steps)
    diffusion_started: Optional[float] = None
    artifacts: dict[str, Any] = field(default_factory=dict)
    result: Optional[dict] = None
    error: Optional[str] = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def on_report(self, step: str, data: dict) -> None:
        """weather_gen.progress listener: record the step and keep small pictures of it."""
        now = time.monotonic()
        with self.lock:
            if data.get("skipped"):
                self.skipped.add(step)
                return
            if step == "source":
                self.artifacts["source"] = {
                    k: data.get(k) for k in ("timeofday", "weather", "method")
                }
            elif step == "depth":
                self.artifacts["depth"] = thumbnail(data["image"])
            elif step == "controls":
                self.artifacts["canny"] = thumbnail(data["canny"])
            elif step == "prompt":
                self.artifacts["prompt"] = {
                    "text": data["prompt"],
                    "negative": data["negative"],
                    "dropped": list(data.get("dropped") or []),
                    "strength": data.get("strength"),
                    "scales": data.get("scales"),
                    "work_size": data.get("work_size"),
                }
            elif step == "diffusion":
                if self.diffusion_started is None:
                    self.diffusion_started = now
                self.diffusion = (int(data["step"]), int(data["steps"]))
                if "preview" in data:
                    self.artifacts["preview"] = thumbnail(data["preview"])
                if data["step"] < data["steps"]:
                    return  # still running
            elif step == "scene":
                self.artifacts["scene"] = data.get("scene")
                if data.get("image") is not None:
                    self.artifacts["segmentation"] = thumbnail(data["image"])
                if data.get("error"):
                    self.artifacts["segmentation_error"] = data["error"]
            elif step in ("physics", "details"):
                if data.get("image") is not None:
                    self.artifacts[step] = thumbnail(data["image"])
                if data.get("before") is not None:
                    zoom = details_zoom(data["before"], data["image"])
                    if zoom:
                        self.artifacts["details_zoom"] = zoom
            self.done_at.setdefault(step, now)


class JobQueue:
    """Runs jobs one at a time on a worker thread and keeps them for polling."""

    def __init__(self, lock: Optional[threading.Lock] = None):
        # lock: held while a job runs, shared with POST /api/generate (same models)
        self._run_lock = lock or threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._order: deque[str] = deque()
        self._queue: queue.Queue[Job] = queue.Queue()
        self._jobs_lock = threading.Lock()
        self._durations: dict[str, deque[float]] = {m: deque(maxlen=5) for m in TYPICAL_SECONDS}
        self._worker: Optional[threading.Thread] = None

    def submit(self, work: Callable[[], dict], *, mode: Mode) -> Job:
        job = Job(id=uuid.uuid4().hex, mode=mode, work=work, skipped=set(SKIPPED_BY_MODE[mode]))
        with self._jobs_lock:
            self._forget_old()
            self._jobs[job.id] = job
            self._order.append(job.id)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run_forever, name="jobs", daemon=True)
                self._worker.start()
        self._queue.put(job)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def _forget_old(self) -> None:
        now = time.monotonic()
        while self._order:
            oldest = self._jobs[self._order[0]]
            expired = oldest.finished is not None and now - oldest.finished > JOB_TTL_S
            if not expired and len(self._order) <= MAX_JOBS:
                break
            if oldest.finished is None:
                break  # never drop a job that has not run yet
            del self._jobs[self._order.popleft()]

    def _run_forever(self) -> None:
        while True:
            job = self._queue.get()
            self._run(job)

    def _run(self, job: Job) -> None:
        with self._run_lock:
            job.started = time.monotonic()
            job.status = "running"
            try:
                with progress.reporting(job.on_report):
                    result = job.work()
                with job.lock:
                    job.result = result
                    job.status = "done"
            except Exception as e:  # the job reports it; the worker keeps going
                with job.lock:
                    job.error = f"{type(e).__name__}: {e}"
                    job.status = "failed"
            finally:
                job.finished = time.monotonic()
        if job.status == "done":
            self._durations[job.mode].append(job.finished - job.started)

    def typical_seconds(self, mode: Mode) -> float:
        times = self._durations[mode]
        return sum(times) / len(times) if times else TYPICAL_SECONDS[mode]

    def snapshot(self, job: Job) -> dict:
        """The job as GET /api/jobs/{id} returns it."""
        now = time.monotonic()
        with job.lock:
            steps = []
            running_set = False
            previous_end = job.started
            for step_id, label in STEPS:
                if step_id in job.skipped:
                    state, seconds = "skipped", None
                elif step_id in job.done_at:
                    state = "done"
                    start = previous_end if previous_end is not None else job.done_at[step_id]
                    seconds = round(max(0.0, job.done_at[step_id] - start), 1)
                    previous_end = job.done_at[step_id]
                elif job.status == "running" and not running_set:
                    state, seconds = "running", None
                    running_set = True
                else:
                    state, seconds = "waiting", None
                steps.append({"id": step_id, "label": label, "state": state, "seconds": seconds})
            diffusion = None
            if job.diffusion is not None:
                diffusion = {"step": job.diffusion[0], "steps": job.diffusion[1]}
            return {
                "id": job.id,
                "status": job.status,
                "mode": job.mode,
                "queue_position": self._queue_position(job),
                "elapsed_s": self._elapsed(job, now),
                "eta_s": self._eta(job, now),
                "steps": steps,
                "diffusion": diffusion,
                "artifacts": dict(job.artifacts),
                "result": job.result,
                "error": job.error,
            }

    @staticmethod
    def _elapsed(job: "Job", now: float) -> float:
        """Seconds the job has been working; stops growing once it has finished."""
        if job.started is None:
            return 0.0
        return round((job.finished or now) - job.started, 1)

    def _queue_position(self, job: Job) -> Optional[int]:
        """1 = next to run; None once the job has started."""
        if job.status != "queued":
            return None
        with self._jobs_lock:
            waiting = [self._jobs[i] for i in self._order if self._jobs[i].status == "queued"]
        return next((n for n, j in enumerate(waiting, 1) if j.id == job.id), None)

    def _eta(self, job: Job, now: float) -> Optional[float]:
        """Seconds until the job is done (rough); None once it has finished."""
        if job.status in ("done", "failed"):
            return None
        own = self.typical_seconds(job.mode)
        if job.status == "queued":
            with self._jobs_lock:  # submit order (timestamps can tie on Windows)
                order = list(self._order)
                earlier = [self._jobs[i] for i in order[: order.index(job.id)]]
            ahead = [j for j in earlier if j.status in ("queued", "running")]
            wait = sum(self._remaining(j, now, self.typical_seconds(j.mode)) for j in ahead)
            return round(wait + own, 1)
        return round(self._remaining(job, now, own), 1)

    @staticmethod
    def _remaining(job: Job, now: float, typical: float) -> float:
        if job.started is None:
            return typical
        if job.diffusion is not None and job.diffusion_started is not None and job.diffusion[0] > 0:
            step, steps = job.diffusion
            per_step = (now - job.diffusion_started) / step
            after = 1.5  # physics, detail restore and the label check
            return max(0.5, per_step * (steps - step) + after)
        return max(0.5, typical - (now - job.started))
