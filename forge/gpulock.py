"""One GPU job at a time, held by a lock file, with polite pause requests.

The holder polls `pause_requested()`. A job that needs the GPU calls `acquire(..., ask_pause=True)`:
it leaves a request file, the holder checkpoints and releases, the requester takes the lock and
removes the request, and the paused job waits until the lock is free again.
"""

import json
import os
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import psutil

from forge.paths import RUNS


class GpuBusyError(TimeoutError):
    """The GPU lock stayed taken for longer than the caller was willing to wait."""


ASSISTANT_JOB = "assistant"  # the app's job name; training asks it to give the GPU up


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
        if not process_alive(info):
            if _read(self.lock_path) != info:
                return self.holder()  # another job replaced the dead lock meanwhile: never remove theirs
            _unlink(self.lock_path)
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

    def release(self, job: str | None = None) -> None:
        """Let the lock go if this process holds it, and, when `job` is given, only under that name: a
        model manager inside an evaluation must never drop the evaluation's lock (round 6, row 6.4)."""
        info = _read(self.lock_path)
        if info is not None and info.get("pid") == os.getpid() and job in (None, info.get("job")):
            _unlink(self.lock_path)

    def request_pause(self, job: str) -> None:
        self.request_path.write_text(json.dumps({"pid": os.getpid(), "job": job, "since": time.time()}))

    def pause_requested(self) -> bool:
        info = _read(self.request_path)
        if info is None:
            return False
        if not process_alive(info) or info.get("pid") == os.getpid():
            if info.get("pid") != os.getpid():
                _unlink(self.request_path)
            return False
        return True

    def requester(self) -> str | None:
        """The job another process is asking the GPU for, if any."""
        info = _read(self.request_path) if self.pause_requested() else None
        return None if info is None else str(info.get("job", "another job"))

    def withdraw_request(self) -> None:
        info = _read(self.request_path)
        if info is not None and info.get("pid") == os.getpid():
            _unlink(self.request_path)

    def wait_to_resume(
        self, job: str, poll: float = 2.0, waiting: Callable[[str], bool] | None = None
    ) -> bool:
        """Block until no one else is asking for the GPU and the lock can be taken. The assistant, which
        keeps the GPU for as long as a model is loaded, is asked to give it up; another job is waited for.
        `waiting(holder)` runs at each wait; if it returns False, the wait ends and the result is False."""
        asked = False
        try:
            while self.pause_requested() or not self.try_acquire(job):
                holder = str((self.holder() or {}).get("job", "another job"))
                # Ask the assistant to give the GPU up, but never over another job's waiting request: that
                # job (an evaluation) would lose the GPU to this one midway (round 6, row 6.4).
                if holder == ASSISTANT_JOB and not asked and not self.pause_requested():
                    self.request_pause(job)
                    asked = True
                if waiting is not None and not waiting(holder):
                    return False
                time.sleep(poll)
            return True
        finally:
            if asked:
                self.withdraw_request()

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
        asked = False
        try:
            while True:
                # Ask for the GPU only when no other job is asking: an evaluation keeps its request for its
                # whole run, and overwriting it sent its models to the CPU (round 7, row 7.11; as 6.4).
                if ask_pause and not asked and not self.pause_requested():
                    self.request_pause(job)
                    asked = True
                if self.try_acquire(job):
                    break
                if time.monotonic() > deadline:
                    raise GpuBusyError(f"GPU is busy with {self.holder()}")
                time.sleep(poll)
        finally:
            if asked:
                self.withdraw_request()
        try:
            yield
        finally:
            self.release()


def _read(path: Path) -> dict[str, object] | None:
    """The file's record, or None if it is missing, half written, or open in another process (Windows
    refuses a read while another process deletes the file)."""
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _unlink(path: Path, tries: int = 40) -> None:
    """Delete a lock or request file. On Windows another process reading it makes the delete fail for a
    moment, so try again for up to two seconds before giving up."""
    for attempt in range(tries):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(0.05)


def process_alive(info: dict[str, object]) -> bool:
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
