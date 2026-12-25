"""Machine-safety guard for every training job (master prompt, section 7).

Pause on battery or after a minute at or above 87 degrees C (resume below 80); stop when D: falls
below the free-space floor, or when the system drive C: falls below its own floor, or when the page
file there grows while the job runs by more than the space C: had above 20 GB when the job started
(at most 3 GB): memory pressure from training is the one way this project takes space on C:, and
section 7 says this project never takes C: below 20 GB (decisions 21, 41 and 42). Where the page file
cannot be read, any loss of that size on C: counts. Pause while another program holds more than
1.5 GB of the GPU: the GPU lock covers this project's jobs only, and two programs overflowing the
6 GB card push GPU memory into the page file. That rule means something only while the job holds the
GPU lock; a job waiting for the lock checks the others alone (`other_gpu=False`), because the
assistant's models fill the GPU until the lock asks it to let go.
Never touches power limits, fans or clocks: it only reads sensors.
"""

import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import psutil

from forge.gpustat import query_gpu
from forge.paths import ROOT


@dataclass(frozen=True)
class Reading:
    on_ac: bool | None
    gpu_temp_c: float | None
    gpu_power_w: float | None
    gpu_clock_mhz: float | None
    disk_free_gb: float
    system_free_gb: float | None = None  # the Windows system drive (C:)
    page_file_gb: float | None = None  # its size: the commit limit beyond physical memory
    gpu_used_mib: float | None = None  # by every program, this job included


def _system_drive_free_gb() -> float | None:
    drive = os.environ.get("SYSTEMDRIVE")
    if not drive:
        return None
    try:
        return shutil.disk_usage(drive + "\\").free / 1e9
    except OSError:
        return None


class Sensors(Protocol):
    def read(self) -> Reading: ...


class SystemSensors:
    def read(self) -> Reading:
        battery = psutil.sensors_battery()
        on_ac = True if battery is None else battery.power_plugged
        gpu = query_gpu()
        return Reading(
            on_ac=on_ac,
            gpu_temp_c=gpu.temp_c if gpu else None,
            gpu_power_w=gpu.power_w if gpu else None,
            gpu_clock_mhz=gpu.sm_clock_mhz if gpu else None,
            disk_free_gb=shutil.disk_usage(ROOT).free / 1e9,
            system_free_gb=_system_drive_free_gb(),
            page_file_gb=psutil.swap_memory().total / 1e9,
            gpu_used_mib=gpu.mem_used_mib if gpu else None,
        )


class Action(Enum):
    RUN = "run"
    PAUSE = "pause"
    STOP = "stop"


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str
    reading: Reading


class TrainingGuard:
    def __init__(
        self,
        sensors: Sensors | None = None,
        *,
        hot_c: float = 87.0,
        cool_c: float = 80.0,
        hot_for_s: float = 60.0,
        min_free_gb: float = 25.0,
        min_system_free_gb: float = 12.0,
        max_system_drop_gb: float = 3.0,
        project_floor_gb: float = 20.0,
        interval_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        own_gpu_mib: Callable[[], float] | None = None,
        max_other_gpu_mib: float = 1536.0,
    ) -> None:
        self.sensors = sensors or SystemSensors()
        self.hot_c, self.cool_c, self.hot_for_s = hot_c, cool_c, hot_for_s
        self.min_free_gb, self.interval_s, self.clock = min_free_gb, interval_s, clock
        self.min_system_free_gb, self.max_system_drop_gb = min_system_free_gb, max_system_drop_gb
        self.project_floor_gb = project_floor_gb
        self.own_gpu_mib, self.max_other_gpu_mib = own_gpu_mib or torch_gpu_mib, max_other_gpu_mib
        self._system_start: float | None = None
        self._page_file_start: float | None = None
        self._hot_since: float | None = None
        self._cooling = False
        self._last: Decision | None = None
        self._last_at = float("-inf")

    @property
    def last_reading(self) -> Reading | None:
        return self._last.reading if self._last else None

    def check(self, force: bool = False, other_gpu: bool = True) -> Decision:
        now = self.clock()
        if self._last is not None and not force and now - self._last_at < self.interval_s:
            return self._last
        self._last = self._decide(self.sensors.read(), now, other_gpu)
        self._last_at = now
        return self._last

    def _decide(self, r: Reading, now: float, other_gpu: bool = True) -> Decision:
        if r.disk_free_gb < self.min_free_gb:
            return Decision(
                Action.STOP, f"D: has {r.disk_free_gb:.1f} GB free, below {self.min_free_gb} GB", r
            )
        if r.system_free_gb is not None:
            if self._system_start is None:
                self._system_start = r.system_free_gb
            room = self._system_start - self.project_floor_gb  # what this job may take before the line
            allowed = max(0.0, min(self.max_system_drop_gb, room))
            if r.system_free_gb < self.min_system_free_gb:
                floor = self.min_system_free_gb
                return Decision(Action.STOP, f"C: has {r.system_free_gb:.1f} GB free, below {floor} GB", r)
            if r.page_file_gb is not None:
                if self._page_file_start is None:
                    self._page_file_start = r.page_file_gb
                grew = r.page_file_gb - self._page_file_start
                if grew > allowed:
                    reason = f"the page file grew by {grew:.1f} GB on C: while this job ran"
                    if allowed < self.max_system_drop_gb:
                        reason += f", which may not go below {self.project_floor_gb:.0f} GB because of it"
                    return Decision(Action.STOP, reason, r)
            else:
                drop = self._system_start - r.system_free_gb
                if drop > allowed:
                    return Decision(Action.STOP, f"C: lost {drop:.1f} GB while this job ran", r)
        temp = r.gpu_temp_c
        if temp is not None and temp >= self.hot_c:
            self._hot_since = now if self._hot_since is None else self._hot_since
            if now - self._hot_since >= self.hot_for_s:
                self._cooling = True
        else:
            self._hot_since = None
        if self._cooling and temp is not None and temp < self.cool_c:
            self._cooling = False
        if r.on_ac is not True:
            reason = "on battery" if r.on_ac is False else "power state unknown"
            return Decision(Action.PAUSE, f"{reason}: training waits for AC power", r)
        if self._cooling:
            return Decision(Action.PAUSE, f"GPU at {temp} °C: waiting until it is below {self.cool_c} °C", r)
        if other_gpu and r.gpu_used_mib is not None:
            other = r.gpu_used_mib - self.own_gpu_mib()
            if other > self.max_other_gpu_mib:
                return Decision(Action.PAUSE, f"another program is using {other / 1024:.1f} GB of the GPU", r)
        return Decision(Action.RUN, "ok", r)

    def hold(
        self,
        sleep: Callable[[float], None] = time.sleep,
        poll_s: float = 15.0,
        stop: Callable[[], bool] = lambda: False,
        other_gpu: bool = True,
    ) -> Decision:
        """Block while the guard says pause; return the first run or stop decision. `stop()` is asked at
        each wait, so Stop in the app ends a pause for heat or battery too."""
        decision = self.check(force=True, other_gpu=other_gpu)
        while decision.action is Action.PAUSE:
            if stop():
                return Decision(Action.STOP, STOP_REQUESTED, decision.reading)
            sleep(poll_s)
            decision = self.check(force=True, other_gpu=other_gpu)
        return decision


CUDA_CONTEXT_MIB = 500  # what nvidia-smi shows for a process beyond torch's own reserved memory
STOP_REQUESTED = "stop requested from the app"


def torch_gpu_mib() -> float:
    """This process's share of the GPU, so the guard can tell another program's use from its own."""
    import torch  # only processes that train import torch; reading the guard needs no GPU

    return torch.cuda.memory_reserved() / 2**20 + CUDA_CONTEXT_MIB if torch.cuda.is_initialized() else 0.0
