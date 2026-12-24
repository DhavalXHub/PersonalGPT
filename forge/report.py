"""Rebuild Forge numbers from saved runs.

    python -m forge.report runs                     # table of every finished run (runs/report.json)
    python -m forge.report bpb --run runs/<id> [--best] [--device cpu|cuda]

`bpb` reloads the checkpoint and evaluates it on the whole validation file (every non-overlapping
window, not the 50-batch sample used during training), writing runs/<id>/bpb_full.json.
"""

import argparse
import contextlib
import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

from forge.data import open_tokens
from forge.export import load_run_model
from forge.paths import RUNS
from forge.tokenizer import load_tokenizer
from forge.train import TrainConfig, evaluate, resolve, token_byte_lengths


def run_table() -> list[dict[str, Any]]:
    rows = []
    for summary in sorted(RUNS.glob("*/summary.json")):
        data = json.loads(summary.read_text())
        config = json.loads((summary.parent / "config.json").read_text())
        model = config["model"]
        rows.append(
            {
                "run_id": data["run_id"],
                "stage": data["stage"],
                "layers": model["n_layer"],
                "width": model["d_model"],
                "params_non_embedding": data["params_non_embedding"],
                "tokens": data["tokens"],
                "gpu_hours": data["gpu_hours"],
                "train_flops": data["train_flops"],
                "final_val_loss": data["final"]["val_loss"],
                "final_val_bpb": data["final"]["val_bpb"],
                "best_val_loss": data["best_val_loss"],
            }
        )
    (RUNS / "report.json").write_text(json.dumps(rows, indent=1))
    return rows


def markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Run | Stage | Layers x width | Non-embedding params | Tokens | GPU hours | FLOPs "
        "| Final val bits per byte | Best val loss |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['run_id']} | {r['stage']} | {r['layers']} x {r['width']} | {r['params_non_embedding']:,} "
            f"| {r['tokens']:,} | {r['gpu_hours']:.3f} | {r['train_flops']:.2e} | {r['final_val_bpb']:.4f} "
            f"| {r['best_val_loss']:.4f} |"
        )
    return "\n".join(lines)


def full_bpb(run_dir: Path, best: bool, device_name: str) -> dict[str, Any]:
    model, config = load_run_model(run_dir, best=best)
    cfg = TrainConfig(**config)  # type: ignore[arg-type]
    val = open_tokens(resolve(cfg.val_tokens)).array()
    windows = (len(val) - 1) // model.cfg.block_size
    cfg = dataclasses.replace(cfg, eval_batches=windows // cfg.batch_size + 1)
    tok = load_tokenizer(resolve(cfg.tokenizer))
    device = torch.device(device_name)
    model.to(device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    metrics = evaluate(model, val, cfg, token_byte_lengths(tok, model.cfg.vocab_size), device, amp)
    result = {
        **metrics,
        "windows": windows,
        "tokens": windows * model.cfg.block_size,
        "weights": "best" if best else "latest",
    }
    (run_dir / "bpb_full.json").write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("runs")
    bpb = sub.add_parser("bpb")
    bpb.add_argument("--run", type=Path, required=True)
    bpb.add_argument("--best", action="store_true")
    bpb.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "runs":
        print(markdown(run_table()))  # noqa: T201
        return
    lock = contextlib.nullcontext()
    if args.device == "cuda":
        from forge.gpulock import GpuLock

        lock = GpuLock().acquire(f"bpb {args.run.name}")
    with lock:
        print(json.dumps(full_bpb(args.run, args.best, args.device), indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
