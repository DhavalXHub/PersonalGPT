from dataclasses import dataclass, field

import pytest

from forge.guard import Action, Reading, TrainingGuard


@dataclass
class FakeWorld:
    """Simulated laptop: a clock, a battery and a GPU thermometer."""

    now: float = 0.0
    on_ac: bool = True
    temp: float = 60.0
    free_gb: float = 80.0
    log: list[str] = field(default_factory=list)

    def read(self) -> Reading:
        return Reading(self.on_ac, self.temp, 90.0, 2100.0, self.free_gb)

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.log.append(f"sleep {seconds}")


def run_dummy_job(guard: TrainingGuard, world: FakeWorld, steps: int, events: dict[int, object]) -> list[str]:
    """A stand-in training loop: one step per simulated 5 s, checkpoint before every pause."""
    trace: list[str] = []
    for step in range(steps):
        event = events.get(step)
        if callable(event):
            event()
        decision = guard.check()
        if decision.action is not Action.RUN:
            trace.append(f"checkpoint@{step}:{decision.reason}")
            if decision.action is Action.STOP:
                trace.append("stopped")
                return trace
            decision = guard.hold(sleep=world.sleep, poll_s=15)
            trace.append(f"resumed@{step}" if decision.action is Action.RUN else "stopped")
            if decision.action is Action.STOP:
                return trace
        world.now += 5
        trace.append(f"step{step}")
    return trace


def test_guard_pauses_on_battery_and_resumes_on_ac() -> None:
    world = FakeWorld()
    guard = TrainingGuard(world, clock=world.clock)

    def unplug() -> None:
        world.on_ac = False

    def replug_later() -> None:
        world.on_ac = True

    original_sleep = world.sleep
    calls = {"n": 0}

    def sleep_then_replug(seconds: float) -> None:
        original_sleep(seconds)
        calls["n"] += 1
        if calls["n"] == 3:
            replug_later()

    world.sleep = sleep_then_replug  # type: ignore[method-assign]
    trace = run_dummy_job(guard, world, 6, {2: unplug})
    assert "checkpoint@2:on battery: training waits for AC power" in trace
    assert "resumed@2" in trace
    assert trace[-1] == "step5"
    assert calls["n"] == 3


def test_guard_pauses_after_a_minute_at_87c_and_resumes_below_80c() -> None:
    world = FakeWorld()
    guard = TrainingGuard(world, clock=world.clock)

    def heat() -> None:
        world.temp = 88.0

    cooled = {"n": 0}

    def cooling_sleep(seconds: float) -> None:
        world.now += seconds
        cooled["n"] += 1
        world.temp = {1: 86.0, 2: 82.0, 3: 79.0}.get(cooled["n"], 79.0)

    world.sleep = cooling_sleep  # type: ignore[method-assign]
    trace = run_dummy_job(guard, world, 30, {3: heat})
    pause = next(t for t in trace if t.startswith("checkpoint@"))
    pause_step = int(pause.split("@")[1].split(":")[0])
    # Hot from step 3; one reading every 5 s; must stay hot for 60 s before pausing.
    assert pause_step == 3 + 12
    assert "below 80.0" in pause
    assert cooled["n"] == 3  # still paused at 86 and 82, resumed once it read 79
    assert f"resumed@{pause_step}" in trace


def test_short_heat_spike_does_not_pause() -> None:
    world = FakeWorld()
    guard = TrainingGuard(world, clock=world.clock)

    def spike() -> None:
        world.temp = 90.0

    def calm() -> None:
        world.temp = 70.0

    trace = run_dummy_job(guard, world, 20, {2: spike, 8: calm})
    assert not any(t.startswith("checkpoint@") for t in trace)


def test_low_disk_stops_the_job() -> None:
    world = FakeWorld()
    guard = TrainingGuard(world, clock=world.clock)

    def fill_disk() -> None:
        world.free_gb = 24.0

    trace = run_dummy_job(guard, world, 10, {4: fill_disk})
    assert trace[-2].startswith("checkpoint@4:D: has 24.0 GB free")
    assert trace[-1] == "stopped"


def test_unknown_power_state_pauses() -> None:
    world = FakeWorld()

    class Unknown:
        def read(self) -> Reading:
            return Reading(None, 50.0, None, None, 80.0)

    guard = TrainingGuard(Unknown(), clock=world.clock)
    assert guard.check().action is Action.PAUSE


class SystemDrive:
    def __init__(self, free: float, page_file: float | None = None) -> None:
        self.free, self.page_file = free, page_file

    def read(self) -> Reading:
        return Reading(True, 50.0, None, None, 80.0, self.free, self.page_file)


def test_guard_stops_when_system_drive_is_low_or_shrinking() -> None:
    world = SystemDrive(25.0)
    guard = TrainingGuard(world, min_system_free_gb=12.0, max_system_drop_gb=3.0)
    assert guard.check(force=True).action is Action.RUN
    world.free = 22.5  # 2.5 GB lost: still within the allowed drop
    assert guard.check(force=True).action is Action.RUN
    world.free = 11.9
    decision = guard.check(force=True)
    assert decision.action is Action.STOP and "C:" in decision.reason

    roomy = SystemDrive(60.0)
    guard = TrainingGuard(roomy, min_system_free_gb=12.0, max_system_drop_gb=3.0)
    assert guard.check(force=True).action is Action.RUN
    roomy.free = 56.5
    decision = guard.check(force=True)
    assert decision.action is Action.STOP and "lost 3.5 GB" in decision.reason


def test_only_the_page_file_growing_counts_as_this_job_filling_c() -> None:
    """Another program filling C: stopped every F5 candidate as if training had grown the page file
    (FORGE.md failure 9). The floor still holds whatever fills the drive."""
    world = SystemDrive(22.0, page_file=13.2)
    guard = TrainingGuard(world, min_system_free_gb=12.0, max_system_drop_gb=3.0)
    assert guard.check(force=True).action is Action.RUN
    world.free = 16.0  # 6 GB written by something else; the page file is unchanged
    assert guard.check(force=True).action is Action.RUN
    world.page_file, world.free = 16.8, 12.4  # this job's memory grew the page file by 3.6 GB
    decision = guard.check(force=True)
    assert decision.action is Action.STOP and "page file grew by 3.6 GB" in decision.reason

    floor = SystemDrive(13.0, page_file=13.2)
    guard = TrainingGuard(floor, min_system_free_gb=12.0, max_system_drop_gb=3.0)
    guard.check(force=True)
    floor.free = 11.5
    assert guard.check(force=True).action is Action.STOP


def test_this_job_never_takes_c_below_20_gb() -> None:
    """Section 7: C: never below 20 GB free because of this project. Another program had left C: at
    19.3 GB, so F5 waited for hours; it may start, but its page file may not grow at all."""
    low = SystemDrive(19.3, page_file=17.4)
    guard = TrainingGuard(low, min_system_free_gb=12.0, max_system_drop_gb=3.0)
    assert guard.check(force=True).action is Action.RUN
    low.free = 18.0  # written by something else: the page file is unchanged
    assert guard.check(force=True).action is Action.RUN
    low.page_file = 17.9
    decision = guard.check(force=True)
    assert decision.action is Action.STOP and "may not go below 20 GB" in decision.reason

    near = SystemDrive(21.5, page_file=13.2)  # 1.5 GB above the line: that much growth is allowed
    guard = TrainingGuard(near, min_system_free_gb=12.0, max_system_drop_gb=3.0)
    guard.check(force=True)
    near.page_file = 14.6
    assert guard.check(force=True).action is Action.RUN
    near.page_file = 14.8
    assert guard.check(force=True).action is Action.STOP


class SharedGpu:
    def __init__(self, used_mib: float) -> None:
        self.used_mib = used_mib

    def read(self) -> Reading:
        return Reading(True, 50.0, None, None, 80.0, 40.0, 13.2, gpu_used_mib=self.used_mib)


def test_training_pauses_while_another_program_holds_the_gpu() -> None:
    """Another program loaded a 4.3 GB model beside an F5 candidate; together they overflowed the 6 GB card,
    which pushed GPU memory into the page file on C: (FORGE.md, failure 9)."""
    world, own = SharedGpu(3_600.0), 3_300.0  # this job: 3.3 GB; the desktop and browser: 0.3 GB
    guard = TrainingGuard(world, own_gpu_mib=lambda: own)
    assert guard.check(force=True).action is Action.RUN
    world.used_mib = 3_600.0 + 4_300.0  # another program loads a model
    decision = guard.check(force=True)
    assert decision.action is Action.PAUSE and "another program is using 4.5 GB of the GPU" in decision.reason
    own, world.used_mib = 500.0, 500.0 + 4_600.0  # paused: this job keeps only its CUDA context
    assert guard.check(force=True).action is Action.PAUSE
    world.used_mib = 500.0 + 300.0  # the other program let go
    assert guard.check(force=True).action is Action.RUN


def test_the_guard_counts_this_processs_own_gpu_memory_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Style tuning built its guard without saying how much of the GPU was its own, so its own 2.35 GB
    counted as another program's and it paused itself after about every step (round 4, finding 5)."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_: int(2.35 * 2**30))
    world = SharedGpu(2.35 * 1024 + 500 + 300)  # tuning, its CUDA context, the desktop
    assert TrainingGuard(world).check(force=True).action is Action.RUN
