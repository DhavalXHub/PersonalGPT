"""Run an evaluation while this process holds the GPU, so a training run pauses for it and the evaluation's
model manager finds the GPU its own (it would otherwise fall back to the small model on the CPU).

    python -m evals.gpu_job files-retrieval -- evals.files_eval retrieval --embed qwen3-embedding-0.6b

The pause request stays in place until the evaluation ends, so training does not take the GPU back
when the manager releases the lock between models. The GPU time goes into runs/gpu_ledger.jsonl.
"""

import json
import runpy
import sys
import time

from assistant import netguard
from forge.gpulock import GpuLock
from forge.paths import ROOT


def main() -> None:
    args = sys.argv[1:]
    if len(args) < 3 or args[1] != "--":
        raise SystemExit("usage: python -m evals.gpu_job <job name> -- <module> [arguments]")
    job, module, rest = args[0], args[2], args[3:]
    netguard.install()  # evaluations need no network: refuse it outright
    lock = GpuLock()
    started = time.perf_counter()
    outcome = "failed"
    try:
        with lock.held(job):
            lock.request_pause(job)  # acquire() withdrew its own request; keep one for the whole job
            sys.argv = [module, *rest]
            runpy.run_module(module, run_name="__main__", alter_sys=True)
            outcome = "done"
    finally:
        lock.withdraw_request()
        record = {
            "run_id": job,
            "stage": "eval",
            "outcome": outcome,
            "gpu_seconds_total": time.perf_counter() - started,
            "device": "cuda",
            "time": time.time(),
        }
        with (ROOT / "runs" / "gpu_ledger.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
