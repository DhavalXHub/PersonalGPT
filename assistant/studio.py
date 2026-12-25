"""Forge studio: watch, start, pause, resume and compare training runs, and look inside a model.

A run is a folder under `runs/` written by `forge.train`: `status.json` (state, step, loss, tokens/s,
time left, GPU temperature), `train.jsonl` (one line per logged step), `metrics.jsonl` (validation),
`samples.jsonl` and checkpoints. The studio only reads those files, writes `control.json` (which the
trainer checks before every step) and starts `python -m forge.train` for a config under
`forge/configs/`. Inspection runs on the CPU, so it never competes with training for the GPU.
"""

import contextlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from assistant.files.paths import inside
from forge.gpulock import GpuLock, process_alive

RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
MAX_POINTS = 400  # curve points sent per series; longer logs are thinned evenly
ACTIONS = {"pause": "pause", "resume": "run", "stop": "stop"}
LIVE_STATES = frozenset({"running", "paused", "waiting"})  # states a trainer process is in


class StudioError(ValueError):
    pass


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _read_lines(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with contextlib.suppress(FileNotFoundError), path.open(encoding="utf-8") as fh:
        for line in fh:
            with contextlib.suppress(json.JSONDecodeError):
                record = json.loads(line)
                if isinstance(record, dict):
                    out.append(record)
    return out


def thin(points: list[dict[str, Any]], limit: int = MAX_POINTS) -> list[dict[str, Any]]:
    """At most `limit` points, evenly spread, always keeping the first and the last."""
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    return [points[round(i * step)] for i in range(limit)]


def _pick(record: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {k: record[k] for k in keys if k in record}


class Studio:
    def __init__(self, root: Path, runs: Path, lock: GpuLock) -> None:
        self.root, self.runs, self.lock = root, runs, lock
        self.configs = root / "forge" / "configs"
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._model: tuple[str, float, Any, Any] | None = None

    # -- runs -----------------------------------------------------------------------------------------
    def run_dir(self, run_id: str) -> Path:
        if not RUN_ID.match(run_id):
            raise KeyError(run_id)
        path = self.runs / run_id
        if not (path / "status.json").exists() and not (path / "config.json").exists():
            raise KeyError(run_id)
        return path

    def alive(self, run_id: str) -> bool:
        """Is a training process working on this run (holding or waiting for the GPU, or paused)? One
        started elsewhere (the command line, or before the app restarted) records itself in status.json."""
        proc = self._procs.get(run_id)
        if proc is not None and proc.poll() is None:
            return True
        holder = self.lock.holder()
        if holder is not None and holder.get("job") == run_id:
            return True
        status = _read_json(self.runs / run_id / "status.json") or {}
        return status.get("state") in LIVE_STATES and process_alive(status)

    def all_runs(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted(self.runs.iterdir()) if self.runs.exists() else []:
            status = _read_json(path / "status.json")
            if status is None or not RUN_ID.match(path.name):
                continue
            summary = status.get("summary") or _read_json(path / "summary.json") or {}
            metrics = _read_lines(path / "metrics.jsonl")
            best = min((m["val_bpb"] for m in metrics if "val_bpb" in m), default=None)
            out.append(
                {
                    "id": path.name,
                    **_pick(
                        status,
                        "stage",
                        "state",
                        "step",
                        "max_steps",
                        "loss",
                        "tokens_per_s",
                        "eta_s",
                        "gpu_temp_c",
                        "updated",
                        "reason",
                    ),
                    "best_val_bpb": best,
                    "alive": self.alive(path.name),
                    "has_weights": (path / "ckpt" / "best.pt").exists()
                    or any((path / "ckpt").glob("step_*.pt")),
                    "gpu_hours": summary.get("gpu_hours"),
                }
            )
        return out

    def detail(self, run_id: str) -> dict[str, Any]:
        path = self.run_dir(run_id)
        config = _read_json(path / "config.json") or {}
        status = _read_json(path / "status.json") or {}
        train = [
            _pick(r, "step", "loss", "lr", "tokens_per_s", "gpu_temp_c", "grad_norm")
            for r in _read_lines(path / "train.jsonl")
        ]
        metrics = [
            _pick(r, "step", "tokens", "val_loss", "val_bpb") for r in _read_lines(path / "metrics.jsonl")
        ]
        samples = _read_lines(path / "samples.jsonl")[-8:]
        return {
            "id": run_id,
            "status": status,
            "alive": self.alive(run_id),
            "config": {
                **_pick(config, "stage", "notes", "max_steps", "batch_size", "grad_accum", "lr", "seed"),
                "model": config.get("model", {}),
            },
            "summary": status.get("summary") or _read_json(path / "summary.json"),
            "train": thin(train),
            "metrics": thin(metrics),
            "samples": [_pick(s, "step", "prompt", "text") for s in samples],
        }

    # -- control --------------------------------------------------------------------------------------
    def control(self, run_id: str, action: str) -> dict[str, Any]:
        path = self.run_dir(run_id)
        if action not in ACTIONS:
            raise StudioError(f"Unknown action: {action}")
        tmp = path / "control.tmp"
        tmp.write_text(json.dumps({"action": ACTIONS[action]}), encoding="utf-8")
        tmp.replace(path / "control.json")
        started = False
        if action == "resume" and not self.alive(run_id):
            status = _read_json(path / "status.json") or {}
            if status.get("state") == "done":
                raise StudioError("This run has finished.")
            self.spawn(run_id, path / "config.json")  # picks up from its last checkpoint
            started = True
        return {"action": ACTIONS[action], "started_process": started}

    def config_files(self) -> list[dict[str, Any]]:
        out = []
        for path in sorted(self.configs.rglob("*.json")):
            data = _read_json(path)
            if data is None or "run_id" not in data or "model" not in data:
                continue  # layout.json and other notes are not runnable configs
            run = self.runs / str(data["run_id"])
            status = _read_json(run / "status.json") or {}
            out.append(
                {
                    "path": path.relative_to(self.root).as_posix(),
                    "run_id": data["run_id"],
                    "stage": data.get("stage"),
                    "notes": data.get("notes", ""),
                    "max_steps": data.get("max_steps"),
                    "state": status.get("state"),
                }
            )
        return out

    def start(self, config_path: str) -> dict[str, Any]:
        path = inside(self.configs.resolve(), self.root.resolve() / config_path)
        if path is None or path.suffix != ".json":
            raise StudioError("Choose a config from forge/configs.")
        data = _read_json(path)
        if data is None or "run_id" not in data or not RUN_ID.match(str(data["run_id"])):
            raise StudioError("That file is not a training config.")
        run_id = str(data["run_id"])
        status = _read_json(self.runs / run_id / "status.json") or {}
        if status.get("state") == "done":
            raise StudioError("This run has finished. Copy its config with a new run_id to train again.")
        if self.alive(run_id):
            raise StudioError("This run is already training.")
        self.spawn(run_id, path)
        return {"run_id": run_id}

    def spawn(self, run_id: str, config: Path) -> None:
        """Start the trainer as its own process (it keeps going if the app closes, and waits for the GPU
        lock like every other job)."""
        run = self.runs / run_id
        run.mkdir(parents=True, exist_ok=True)
        (run / "control.json").write_text(json.dumps({"action": "run"}), encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        with (run / "process.log").open("ab") as log:
            self._procs[run_id] = subprocess.Popen(
                [sys.executable, "-m", "forge.train", "--config", str(config), "--run-id", run_id],
                cwd=self.root,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )

    # -- inside a model -------------------------------------------------------------------------------
    def inspect(self, run_id: str, text: str) -> dict[str, Any]:
        from forge.export import load_run_model
        from forge.inspect_model import inspect_text
        from forge.tokenizer import load_tokenizer
        from forge.train import resolve

        path = self.run_dir(run_id)
        best = path / "ckpt" / "best.pt"
        newest = sorted((path / "ckpt").glob("step_*.pt"))
        ckpt = best if best.exists() else (newest[-1] if newest else None)
        if ckpt is None:
            raise StudioError("This run has no saved weights yet.")
        stamp = ckpt.stat().st_mtime
        if self._model is None or self._model[:2] != (run_id, stamp):
            model, config = load_run_model(path, best=best.exists())
            self._model = (run_id, stamp, model, load_tokenizer(resolve(str(config["tokenizer"]))))
        _, _, model, tok = self._model
        return {"run_id": run_id, "checkpoint": ckpt.name, **inspect_text(model, tok, text)}
