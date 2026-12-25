"""Rebuild Forge numbers from saved runs.

    python -m forge.report runs                     # table of every finished run (runs/report.json)
    python -m forge.report ledger                   # GPU hours per job and stage (runs/gpu_hours.json)
    python -m forge.report curves --run runs/<id>   # docs/figures/<id>-curves.svg: validation bpb vs tokens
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
from forge.paths import ROOT, RUNS
from forge.svgplot import Plot, Series, render
from forge.tokenizer import load_tokenizer
from forge.train import TrainConfig, evaluate, resolve, token_byte_lengths


def run_table(runs: Path = RUNS) -> list[dict[str, Any]]:
    """Every finished training run. Skipped: folders that are not training runs (the Lighthouse scores
    keep a summary.json too), throughput tests, and runs stopped before their first evaluation."""
    rows = []
    for summary in sorted(runs.glob("*/summary.json")):
        if not (summary.parent / "config.json").exists() or summary.parent.name.endswith("throughput-test"):
            continue
        data = json.loads(summary.read_text())
        if data.get("final") is None:
            continue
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
    (runs / "report.json").write_text(json.dumps(rows, indent=1))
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


def gpu_hours(ledger: Path = RUNS / "gpu_ledger.jsonl") -> dict[str, Any]:
    """GPU hours per job and per stage. A paused job logs a line each time it stops, carrying its
    running total, so each job counts once at its largest total."""
    jobs: dict[str, dict[str, Any]] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        job = jobs.setdefault(entry["run_id"], {"stage": entry["stage"], "gpu_seconds": 0.0})
        job["gpu_seconds"] = max(job["gpu_seconds"], entry["gpu_seconds_total"])
        job["outcome"] = entry["outcome"]
    stages: dict[str, float] = {}
    for job in jobs.values():
        job["gpu_hours"] = round(job.pop("gpu_seconds") / 3600, 3)
        stages[job["stage"]] = round(stages.get(job["stage"], 0.0) + job["gpu_hours"], 3)
    pretraining = round(sum(h for stage, h in stages.items() if stage.startswith("F")), 3)
    return {
        "jobs": jobs,
        "stages": stages,
        "pretraining": pretraining,
        "other": round(sum(stages.values()) - pretraining, 3),
    }


def curves(run_dir: Path) -> Plot:
    """Validation bits per byte against training tokens, from the evaluations logged during training."""
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    data = Path(config["val_tokens"]).parent.name
    tokens, bpb = [r["tokens"] for r in rows], [r["val_bpb"] for r in rows]
    return Plot(
        title=f"{run_dir.name}: validation bits per byte during training",
        x_label="training tokens",
        y_label="validation bits per byte",
        series=[Series("validation", tokens, bpb, line=True, color="#257de0")],
        notes=[
            f"{config['eval_batches']} batches per point; data: {data}; "
            f"source: runs/{run_dir.name}/metrics.jsonl"
        ],
    )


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
    sub.add_parser("ledger")
    sub.add_parser("curves").add_argument("--run", type=Path, required=True)
    bpb = sub.add_parser("bpb")
    bpb.add_argument("--run", type=Path, required=True)
    bpb.add_argument("--best", action="store_true")
    bpb.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "runs":
        print(markdown(run_table()))  # noqa: T201
        return
    if args.action == "curves":
        figure = ROOT / "docs" / "figures" / f"{args.run.name}-curves.svg"
        figure.parent.mkdir(parents=True, exist_ok=True)
        figure.write_text(render(curves(args.run)), encoding="utf-8")
        print(figure.relative_to(ROOT))  # noqa: T201
        return
    if args.action == "ledger":
        totals = gpu_hours()
        (RUNS / "gpu_hours.json").write_text(json.dumps(totals, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in totals.items() if k != "jobs"}, indent=1))  # noqa: T201
        return
    lock = contextlib.nullcontext()
    if args.device == "cuda":
        from forge.gpulock import GpuLock

        lock = GpuLock().held(f"bpb {args.run.name}")  # asks the assistant to let go of the GPU first
    with lock:
        print(json.dumps(full_bpb(args.run, args.best, args.device), indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
