"""Read GPU temperature, power, clocks and memory from nvidia-smi (read-only)."""

import shutil
import subprocess
from dataclasses import dataclass

_FIELDS = "temperature.gpu,power.draw,clocks.sm,memory.used,memory.total,utilization.gpu"


@dataclass(frozen=True)
class GpuStat:
    temp_c: float
    power_w: float | None
    sm_clock_mhz: float | None
    mem_used_mib: float
    mem_total_mib: float
    util_pct: float | None


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def query_gpu(timeout: float = 5.0) -> GpuStat | None:
    """One reading of GPU 0, or None when nvidia-smi is missing or fails."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={_FIELDS}", "--format=csv,noheader,nounits", "--id=0"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    parts = [p.strip() for p in out.strip().split(",")]
    if len(parts) != 6:
        return None
    temp, power, clock, used, total, util = (_number(p) for p in parts)
    if temp is None or used is None or total is None:
        return None
    return GpuStat(temp, power, clock, used, total, util)
