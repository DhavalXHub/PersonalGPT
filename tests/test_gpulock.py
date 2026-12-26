import json
import subprocess
import sys
from pathlib import Path

import pytest

import forge.gpulock as gpulock
from forge.gpulock import GpuBusyError, GpuLock


def test_only_one_holder(tmp_path: Path) -> None:
    lock = GpuLock(tmp_path)
    assert lock.try_acquire("train")
    assert not lock.try_acquire("other")
    holder = lock.holder()
    assert holder is not None and holder["job"] == "train"
    lock.release()
    assert lock.holder() is None


def test_lock_left_by_a_dead_process_is_cleared(tmp_path: Path) -> None:
    dead = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True, check=True
    )
    lock = GpuLock(tmp_path)
    lock.lock_path.write_text(json.dumps({"pid": int(dead.stdout), "job": "ghost", "since": 0}))
    assert lock.try_acquire("train")


def test_clearing_a_dead_lock_never_removes_a_fresh_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = GpuLock(tmp_path)
    lock.lock_path.write_text(json.dumps({"pid": 1, "job": "ghost", "since": 0}))
    fresh = {"pid": 2, "job": "other", "since": 1}

    def alive(info: dict[str, object]) -> bool:
        if info["job"] == "ghost":
            lock.lock_path.write_text(json.dumps(fresh))  # another job clears the ghost and locks first
            return False
        return True

    monkeypatch.setattr(gpulock, "process_alive", alive)
    assert lock.holder() == fresh
    assert json.loads(lock.lock_path.read_text()) == fresh


def test_acquire_times_out_when_busy(tmp_path: Path) -> None:
    holder = GpuLock(tmp_path)
    assert holder.try_acquire("train")
    with pytest.raises(GpuBusyError), GpuLock(tmp_path).acquire("bench", timeout=0.05, poll=0.01):
        pass


def test_pause_request_is_seen_by_other_processes(tmp_path: Path) -> None:
    lock = GpuLock(tmp_path)
    code = (
        "import sys, time; from pathlib import Path; from forge.gpulock import GpuLock;"
        "l = GpuLock(Path(sys.argv[1])); l.request_pause('bench');"
        "print('asked', flush=True); time.sleep(30)"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path)],
        stdout=subprocess.PIPE,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    ) as child:
        try:
            assert child.stdout is not None and child.stdout.readline().strip() == "asked"
            assert lock.pause_requested()
        finally:
            child.kill()
    del child  # closes the process handle, as a crashed requester would leave none open
    assert not lock.pause_requested()  # the requester died, so its request is dropped


def test_held_is_reentrant_and_leaves_the_release_to_the_outer_holder(tmp_path: Path) -> None:
    lock = GpuLock(tmp_path)
    with lock.held("outer"):
        with lock.held("inner"):
            holder = lock.holder()
            assert holder is not None and holder["job"] == "outer"
        assert lock.holder() is not None  # the inner hold did not release it
    assert lock.holder() is None
    assert not lock.request_path.exists()  # the pause request was withdrawn


def test_a_lock_file_open_elsewhere_is_read_as_absent_and_deleted_on_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows a read or delete fails while another process has the file open. `_read` let that
    error out, and the GPU watcher died with it, so training waited for ever (round 4, finding 12)."""
    lock = GpuLock(tmp_path)
    assert lock.try_acquire("assistant")
    real_read, real_unlink = Path.read_text, Path.unlink
    busy = {"reads": 1, "deletes": 2}

    def read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == "gpu.lock" and busy["reads"]:
            busy["reads"] -= 1
            raise PermissionError(13, "The process cannot access the file")
        return real_read(self, *args, **kwargs)  # type: ignore[arg-type]

    def unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name == "gpu.lock" and busy["deletes"]:
            busy["deletes"] -= 1
            raise PermissionError(13, "The process cannot access the file")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(Path, "unlink", unlink)
    assert lock.holder() is None  # unreadable for a moment: no crash
    lock.release()  # the delete fails twice, then succeeds
    assert busy == {"reads": 0, "deletes": 0} and not lock.lock_path.exists()


def test_a_waiting_job_never_overwrites_another_jobs_request(tmp_path: Path) -> None:
    """Round 6, row 6.4: a paused training run, seeing the assistant's name on the lock, asked it to give
    the GPU up by overwriting the request an evaluation keeps for its whole run. The evaluation's models
    then went to the CPU and training took the GPU back midway."""
    import os
    import time

    lock = GpuLock(tmp_path)
    now = time.time()  # a record older than its process reads as a reused pid, so as dead
    evaluation = {"pid": os.getppid(), "job": "files-retrieval", "since": now}  # another live process
    lock.lock_path.write_text(json.dumps({"pid": os.getppid(), "job": "assistant", "since": now}))
    lock.request_path.write_text(json.dumps(evaluation))
    assert not lock.wait_to_resume("train f5", poll=0.01, waiting=lambda _holder: False)
    assert json.loads(lock.request_path.read_text()) == evaluation


def test_a_job_asking_for_the_gpu_never_overwrites_another_jobs_request(tmp_path: Path) -> None:
    """Round 7, row 7.11: style tuning or a shortlist run, started during an evaluation, asked for the GPU
    by overwriting the request the evaluation keeps for its whole run, and its later models went to the
    CPU. It now waits without asking, and asks once that request is gone."""
    import os
    import time

    lock = GpuLock(tmp_path)
    now = time.time()
    evaluation = {"pid": os.getppid(), "job": "files-retrieval", "since": now}  # another live process
    lock.lock_path.write_text(json.dumps(evaluation))
    lock.request_path.write_text(json.dumps(evaluation))
    with pytest.raises(GpuBusyError), lock.acquire("style tuning", timeout=0.05, ask_pause=True, poll=0.01):
        pass
    assert json.loads(lock.request_path.read_text()) == evaluation
    lock.request_path.unlink()
    # Nobody else is asking now: it asks, and withdraws the request when it gives up.
    with pytest.raises(GpuBusyError), lock.acquire("style tuning", timeout=0.05, ask_pause=True, poll=0.01):
        pass
    assert not lock.request_path.exists()


def test_release_with_a_job_name_leaves_another_jobs_lock_alone(tmp_path: Path) -> None:
    lock = GpuLock(tmp_path)
    assert lock.try_acquire("vram")
    lock.release("assistant")  # a model manager inside the evaluation letting its models go
    holder = lock.holder()
    assert holder is not None and holder["job"] == "vram"
    lock.release("vram")
    assert lock.holder() is None
