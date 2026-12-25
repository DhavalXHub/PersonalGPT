"""One GPU job at a time, held by a lock file, with polite pause requests.

The holder polls `pause_requested()`. A job that needs the GPU calls `acquire(..., ask_pause=True)`:
it leaves a request file, the holder checkpoints and releases, the requester takes the lock and
removes the request, and the paused job waits until the lock is free again.
"""

import json
import os
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import psutil

from forge.paths import RUNS


class GpuBusyError(TimeoutError):
    """The GPU lock stayed taken for longer than the caller was willing to wait."""


class GpuLock:
    def __init__(self, directory: Path = RUNS) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.lock_path = directory / "gpu.lock"
        self.request_path = directory / "gpu.request"

    def holder(self) -> dict[str, object] | None:
        """Who holds the lock, or None. A lock left by a dead process is removed."""
        info = _read(self.lock_path)
        if info is None:
            return None
        if not _alive(info):
            if _read(self.lock_path) != info:
                return self.holder()  # another job replaced the dead lock meanwhile: never remove theirs
            self.lock_path.unlink(missing_ok=True)
            return None
        return info

    def try_acquire(self, job: str) -> bool:
        self.holder()
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as handle:
            json.dump({"pid": os.getpid(), "job": job, "since": time.time()}, handle)
        return True

    def release(self) -> None:
        info = _read(self.lock_path)
        if info is not None and info.get("pid") == os.getpid():
            self.lock_path.unlink(missing_ok=True)

    def request_pause(self, job: str) -> None:
        self.request_path.write_text(json.dumps({"pid": os.getpid(), "job": job, "since": time.time()}))

    def pause_requested(self) -> bool:
        info = _read(self.request_path)
        if info is None:
            return False
        if not _alive(info) or info.get("pid") == os.getpid():
            if info.get("pid") != os.getpid():
                self.request_path.unlink(missing_ok=True)
            return False
        return True

    def withdraw_request(self) -> None:
        info = _read(self.request_path)
        if info is not None and info.get("pid") == os.getpid():
            self.request_path.unlink(missing_ok=True)

    def wait_to_resume(self, job: str, poll: float = 2.0) -> None:
        """Block until no one is asking for the GPU and the lock can be taken again."""
        while self.pause_requested() or not self.try_acquire(job):
            time.sleep(poll)

    @contextmanager
    def held(self, job: str, timeout: float = 24 * 3600.0) -> Generator[None]:
        """Hold the GPU for an evaluation, asking a training run to pause first. Re-entrant: inside a
        process that already holds the lock it does nothing, and leaves the release to the outer holder."""
        info = self.holder()
        if info is not None and info.get("pid") == os.getpid():
            yield
            return
        with self.acquire(job, timeout=timeout, ask_pause=True):
            yield

    @contextmanager
    def acquire(
        self, job: str, timeout: float = 3600.0, ask_pause: bool = False, poll: float = 1.0
    ) -> Generator[None]:
        deadline = time.monotonic() + timeout
        if ask_pause:
            self.request_pause(job)
        try:
            while not self.try_acquire(job):
                if time.monotonic() > deadline:
                    raise GpuBusyError(f"GPU is busy with {self.holder()}")
                time.sleep(poll)
        finally:
            if ask_pause:
                self.withdraw_request()
        try:
            yield
        finally:
            self.release()


def _read(path: Path) -> dict[str, object] | None:
    try:
        data = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _alive(info: dict[str, object]) -> bool:
    """True if the recorded process still runs (and is not a later process reusing its PID)."""
    pid, since = info.get("pid"), info.get("since")
    if not isinstance(pid, int):
        return False
    try:
        process = psutil.Process(pid)
        started = process.create_time()
        running = process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False
    return running and not (isinstance(since, int | float) and started > since + 1)
