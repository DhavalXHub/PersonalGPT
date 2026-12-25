import dataclasses
import json
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from forge import train as train_module
from forge.export import load_run_model
from forge.gpulock import GpuLock
from forge.guard import Reading, TrainingGuard
from forge.model import ModelConfig
from forge.sample import write_samples
from forge.train import Run, TrainConfig, lr_at, train


def tiny_train_config(files: tuple[Path, Path, Path], model: ModelConfig, **overrides: object) -> TrainConfig:
    train_path, val_path, tok_path = files
    cfg = TrainConfig(
        run_id="tiny",
        stage="test",
        train_tokens=str(train_path),
        val_tokens=str(val_path),
        tokenizer=str(tok_path),
        model=dataclasses.asdict(model) | {"dropout": 0.1},
        batch_size=4,
        max_steps=20,
        lr=3e-3,
        min_lr=3e-4,
        warmup_steps=3,
        eval_interval=10,
        eval_batches=2,
        log_interval=5,
        device="cpu",
        dtype="float32",
        seed=7,
    )
    return dataclasses.replace(cfg, **overrides)


def losses_of(cfg: TrainConfig, run_dir: Path, max_steps: int | None = None) -> list[float]:
    seen: list[float] = []
    train(cfg, run_dir, max_steps=max_steps, on_step=lambda _step, loss: seen.append(loss))
    return seen


def test_save_and_resume_give_identical_losses(
    tmp_path: Path, token_files: tuple[Path, Path, Path], tiny_config: ModelConfig
) -> None:
    cfg = tiny_train_config(token_files, tiny_config)
    straight = losses_of(cfg, tmp_path / "straight")
    first = losses_of(cfg, tmp_path / "resumed", max_steps=9)
    second = losses_of(cfg, tmp_path / "resumed")
    assert len(straight) == 20 and len(first) == 9 and len(second) == 11
    assert first + second == straight  # bit-for-bit, dropout included


def test_run_writes_logs_metrics_and_summary(
    tmp_path: Path, token_files: tuple[Path, Path, Path], tiny_config: ModelConfig
) -> None:
    cfg = tiny_train_config(token_files, tiny_config, sample_interval=10, sample_tokens=8)
    summary = train(cfg, tmp_path / "run")
    run = tmp_path / "run"
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [m["step"] for m in metrics] == [10, 20]
    assert all(m["val_bpb"] > 0 for m in metrics)
    assert len((run / "train.jsonl").read_text().splitlines()) == 4
    assert len((run / "samples.jsonl").read_text().splitlines()) == 2
    assert summary["outcome"] == "done" and summary["tokens"] == 20 * 4 * tiny_config.block_size
    assert json.loads((run / "status.json").read_text())["state"] == "done"
    assert len(list((run / "ckpt").glob("step_*.pt"))) == 1
    best = torch.load(run / "ckpt" / "best.pt", weights_only=True)
    assert best["val_loss"] == min(m["val_loss"] for m in metrics)
    assert best["step"] == min(metrics, key=lambda m: m["val_loss"])["step"]
    model, _ = load_run_model(run, best=True)
    assert model.cfg == tiny_config.__class__(**cfg.model)

    out = write_samples(run, 3, "cpu", prompts=("Mira",), best=True)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["seed"] for r in rows] == [1000, 1001, 1002]
    assert all(r["text"].startswith("Mira") for r in rows)
    assert write_samples(run, 3, "cpu", prompts=("Mira",), best=True).read_text(encoding="utf-8") == (
        out.read_text(encoding="utf-8")
    )


def test_stop_from_the_app_checkpoints_and_exits(
    tmp_path: Path, token_files: tuple[Path, Path, Path], tiny_config: ModelConfig
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "control.json").write_text(json.dumps({"action": "stop"}))
    summary = train(tiny_train_config(token_files, tiny_config), run)
    assert summary["outcome"] == "stopped" and summary["steps"] == 0
    assert not (run / "summary.json").exists()
    status = json.loads((run / "status.json").read_text())
    assert status["state"] == "stopped" and status["reason"] == "stop requested from the app"


class LowOnC:
    """Sensors for a guard stop: C: is below its 12 GB floor from the first look."""

    def read(self) -> Reading:
        return Reading(True, 50.0, None, None, 80.0, 11.0, 13.2, gpu_used_mib=300.0)


def test_a_guard_stop_saves_and_exits_without_moving_state_to_ram(
    tmp_path: Path,
    token_files: tuple[Path, Path, Path],
    tiny_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop for disk or page file went through the pause path, which first moved model and optimizer
    state into RAM (about 750 MB for F5), adding to the commit charge the guard was reacting to (round 5,
    row 5.8). Stop from the app takes the same direct path."""
    moved: list[str] = []
    monkeypatch.setattr(Run, "offload", lambda self: moved.append("offload"))
    run = tmp_path / "run"
    guard = TrainingGuard(LowOnC(), own_gpu_mib=lambda: 0.0)
    summary = train(tiny_train_config(token_files, tiny_config), run, guard=guard)
    assert summary["outcome"] == "stopped" and moved == []
    status = json.loads((run / "status.json").read_text())
    assert status["state"] == "stopped" and status["reason"].startswith("C: has 11.0 GB free")
    assert list((run / "ckpt").glob("step_*.pt"))  # saved before it ended

    run2 = tmp_path / "run2"
    run2.mkdir()
    (run2 / "control.json").write_text(json.dumps({"action": "stop"}))
    assert train(tiny_train_config(token_files, tiny_config), run2)["outcome"] == "stopped"
    assert moved == []


@pytest.mark.parametrize(("step", "expected"), [(0, 1e-3), (9, 1e-2), (10, 1e-2), (100, 1e-3), (500, 1e-3)])
def test_learning_rate_schedule(step: int, expected: float) -> None:
    cfg = TrainConfig(
        run_id="x",
        stage="x",
        train_tokens="",
        val_tokens="",
        tokenizer="",
        model={},
        lr=1e-2,
        min_lr=1e-3,
        warmup_steps=10,
        max_steps=100,
    )
    assert lr_at(step, cfg) == pytest.approx(expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_offload_to_ram_and_back_keeps_training_identical(
    tmp_path: Path, token_files: tuple[Path, Path, Path], tiny_config: ModelConfig
) -> None:
    cfg = tiny_train_config(token_files, tiny_config, device="cuda", max_steps=12)
    straight = losses_of(cfg, tmp_path / "straight")

    def offload_midway(step: int, loss: float) -> None:
        seen.append(loss)
        if step == 6:
            run_ref[0].offload()
            assert all(p.device.type == "cpu" for p in run_ref[0].model.parameters())
            run_ref[0].return_to_device()

    seen: list[float] = []
    run_ref: list[Run] = []
    original_init = Run.__init__

    def capture(self: Run, *args: object, **kwargs: object) -> None:
        original_init(self, *args, **kwargs)  # type: ignore[arg-type]
        run_ref.append(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Run, "__init__", capture)
        train(cfg, tmp_path / "moved", on_step=offload_midway)
    assert seen == straight


# Holds the GPU lock as `job` until asked to pause (or 15 s pass), then saves what the run's status said.
HOLDER = """
import json, sys, time
from pathlib import Path
from forge.gpulock import GpuLock
locks, job, status, report = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
lock = GpuLock(locks)
assert lock.try_acquire(job)
report.write_text(json.dumps({"holding": True}))
start = time.monotonic()
while not lock.pause_requested() and time.monotonic() - start < 15:
    time.sleep(0.05)
seen = json.loads(status.read_text()) if status.exists() else None
report.write_text(json.dumps({"asked": lock.pause_requested(), "status": seen}))
time.sleep(0.3)
lock.release()
"""


def hold_gpu(tmp_path: Path, job: str, run: Path) -> tuple[subprocess.Popen[bytes], Path]:
    report = tmp_path / f"{job}.json"
    args = [str(tmp_path / "locks"), job, str(run / "status.json"), str(report)]
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, *args])
    deadline = time.monotonic() + 30
    while not report.exists():
        assert time.monotonic() < deadline and holder.poll() is None
        time.sleep(0.05)
    return holder, report


def test_a_run_asks_the_assistant_for_the_gpu_and_says_it_is_waiting(
    tmp_path: Path, token_files: tuple[Path, Path, Path], tiny_config: ModelConfig
) -> None:
    """The assistant keeps the GPU while a model is loaded, and a run started from the app only waited,
    so it never started (round 3 review H2)."""
    run = tmp_path / "run"
    holder, report = hold_gpu(tmp_path, "assistant", run)
    summary = train(
        tiny_train_config(token_files, tiny_config, max_steps=2), run, lock=GpuLock(tmp_path / "locks")
    )
    assert holder.wait(timeout=30) == 0
    seen = json.loads(report.read_text())
    assert seen["asked"] is True
    assert seen["status"]["state"] == "waiting" and "held by assistant" in seen["status"]["reason"]
    assert summary["outcome"] == "done"


def test_a_run_waits_for_another_training_job_and_stop_works_meanwhile(
    tmp_path: Path, token_files: tuple[Path, Path, Path], tiny_config: ModelConfig
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "control.json").write_text(json.dumps({"action": "stop"}))
    holder, report = hold_gpu(tmp_path, "f5-other", run)
    summary = train(tiny_train_config(token_files, tiny_config), run, lock=GpuLock(tmp_path / "locks"))
    assert summary["outcome"] == "stopped"
    status = json.loads((run / "status.json").read_text())
    assert status["state"] == "stopped" and "waiting for the GPU" in status["reason"]
    holder.terminate()
    holder.wait(timeout=30)
    assert "asked" not in json.loads(report.read_text())  # another training job is never asked to pause


class PausedRun:
    """The parts of a Run that `_wait` uses; `answers` are what control.json says, one per look."""

    def __init__(self, run_dir: Path, answers: list[str]) -> None:
        self.dir, self.answers = run_dir, answers
        self.cfg = SimpleNamespace(run_id="f5-test", stage="F5", max_steps=10)
        self.on_device = True

    def offload(self) -> None:
        self.on_device = False

    def return_to_device(self) -> None:
        self.on_device = True

    def control(self) -> str:
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    def status(self, state: str, **extra: Any) -> None:
        pass


class AssistantOnTheGpu:
    """Sensors and lock for one story: the assistant holds the GPU with 3.3 GB of models, and lets go
    only when the lock asks it to."""

    def __init__(self, on_ac: bool = True) -> None:
        self.assistant_mib, self.asked, self.on_ac = 3300.0, False, on_ac

    def read(self) -> Reading:
        return Reading(
            self.on_ac, 50.0, None, None, 80.0, 40.0, 13.2, gpu_used_mib=300.0 + self.assistant_mib
        )

    def release(self) -> None:
        pass

    def wait_to_resume(
        self, job: str, poll: float = 2.0, waiting: Callable[[str], bool] | None = None
    ) -> bool:
        self.asked, self.assistant_mib = True, 0.0  # it unloads its models and hands the lock over
        return True


def finished_within(seconds: float, work: Callable[[], str]) -> str | None:
    """`work()`'s result, or None if it was still blocked after `seconds` (left running as a daemon)."""
    out: list[str] = []
    thread = threading.Thread(target=lambda: out.append(work()), daemon=True)
    thread.start()
    thread.join(seconds)
    return out[0] if out else None


def test_a_paused_run_takes_the_gpu_back_from_the_assistant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a chat used the GPU, the guard counted the assistant's models as another program's and
    paused before the run asked the assistant to let go, so the run never resumed (round 4, finding 2)."""
    monkeypatch.setattr(train_module, "PAUSE_POLL_S", 0.05)
    run, world = PausedRun(tmp_path, ["run"]), AssistantOnTheGpu()
    guard = TrainingGuard(world, own_gpu_mib=lambda: 0.0)
    wait = cast(Callable[[Any, Any, Any], str], train_module._wait)
    assert finished_within(5.0, lambda: wait(run, guard, world)) == ""
    assert world.asked and run.on_device


def test_stop_ends_a_pause_for_battery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard's hold never read control.json, so Stop did nothing during a heat or battery pause."""
    monkeypatch.setattr(train_module, "PAUSE_POLL_S", 0.05)
    run, world = PausedRun(tmp_path, ["run", "stop"]), AssistantOnTheGpu(on_ac=False)
    guard = TrainingGuard(world, own_gpu_mib=lambda: 0.0)
    wait = cast(Callable[[Any, Any, Any], str], train_module._wait)
    assert finished_within(5.0, lambda: wait(run, guard, world)) == "stop requested from the app"
    assert not run.on_device and not world.asked


class SecondProgramOnTheGpu(AssistantOnTheGpu):
    """The assistant lets go when asked, but another program keeps 2 GB on the GPU throughout."""

    def __init__(self) -> None:
        super().__init__()
        self.asks = 0

    def read(self) -> Reading:
        return Reading(
            True, 50.0, None, None, 80.0, 40.0, 13.2, gpu_used_mib=300.0 + 2000.0 + self.assistant_mib
        )

    def wait_to_resume(
        self, job: str, poll: float = 2.0, waiting: Callable[[str], bool] | None = None
    ) -> bool:
        self.asks += 1
        return super().wait_to_resume(job, poll, waiting)


def test_a_run_kept_out_by_another_program_asks_the_assistant_less_and_less_often(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ask for the GPU makes an idle assistant unload its model. With another program on the GPU
    a paused run asked every 15 s for as long as that program stayed (decision 43)."""
    monkeypatch.setattr(train_module, "PAUSE_POLL_S", 0.01)
    monkeypatch.setattr(train_module, "PAUSE_MAX_S", 0.16)
    run, world = PausedRun(tmp_path, ["run"]), SecondProgramOnTheGpu()
    guard = TrainingGuard(world, own_gpu_mib=lambda: 0.0)
    wait = cast(Callable[[Any, Any, Any], str], train_module._wait)
    assert finished_within(1.0, lambda: wait(run, guard, world)) is None  # still paused
    run.answers = ["stop"]
    time.sleep(0.3)
    # Waits of 0.01, 0.02, 0.04, 0.08, then 0.16 each: about 9 asks in a second, not 100.
    assert 3 <= world.asks <= 14 and not run.on_device
