"""Shared helpers for experiment scripts: config files and results read back from saved runs."""

import json
import statistics
from pathlib import Path
from typing import Any

from forge.model import ModelConfig
from forge.paths import ROOT

TINYSTORIES = {
    "train_tokens": "datasets/tokens/tinystories/train.bin",
    "val_tokens": "datasets/tokens/tinystories/val.bin",
    "tokenizer": "datasets/tokens/tinystories/tokenizer.json",
}
LAYOUT_FILE = ROOT / "forge" / "configs" / "layout.json"


def chosen_layout() -> dict[str, Any]:
    """The model layout F3 chose (written by hand after reading the ablation table)."""
    return dict(json.loads(LAYOUT_FILE.read_text())["layout"])


def train_config(
    run_id: str, stage: str, notes: str, model: ModelConfig, steps: int, seed: int, **overrides: Any
) -> dict[str, Any]:
    config: dict[str, Any] = {
        "run_id": run_id,
        "stage": stage,
        "notes": notes,
        **TINYSTORIES,
        "model": model.to_dict(),
        "batch_size": 32,
        "grad_accum": 1,
        "max_steps": steps,
        "lr": 1e-3,
        "min_lr": 1e-4,
        "warmup_steps": 200,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "eval_interval": 600,
        "eval_batches": 50,
        "log_interval": 50,
        "checkpoint_minutes": 15,
        "seed": seed,
        "dtype": "bfloat16",
        "device": "cuda",
    }
    config.update(overrides)
    return config


def write_config(path: Path, config: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    return path


def final_metrics(run_dir: Path) -> dict[str, float] | None:
    """Final validation numbers and median speed of a finished run, or None if it has not finished."""
    summary = run_dir / "summary.json"
    if not summary.exists():
        return None
    data = json.loads(summary.read_text())
    train = [json.loads(line) for line in (run_dir / "train.jsonl").read_text().splitlines()]
    speeds = [r["tokens_per_s"] for r in train[1:]] or [r["tokens_per_s"] for r in train]
    final = data["final"]
    return {
        "val_bpb": final["val_bpb"],
        "val_loss": final["val_loss"],
        "tokens_per_s": statistics.median(speeds),
        "gpu_hours": data["gpu_hours"],
        "params_non_embedding": data["params_non_embedding"],
        "tokens": data["tokens"],
        "train_flops": data["train_flops"],
    }
