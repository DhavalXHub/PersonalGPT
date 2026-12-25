"""F5: a general base model on FineWeb-Edu, sized from throughput measured with the chosen layout.

    python -m forge.f5 measure   # 60 steps of each candidate: tokens per second and peak VRAM (GPU)
    python -m forge.f5 plan      # forge/configs/f5.json: the largest candidate that fits the budget
    python -m forge.f5 run       # train it (GPU; resumes from its last checkpoint)

A candidate fits when 20 tokens per non-embedding parameter, at its measured speed, take at most
BUDGET_HOURS, its peak VRAM stays inside the plan, and the tokens exist in the training file.
"""

import argparse
import dataclasses
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from forge.gpustat import query_gpu
from forge.model import GPT, ModelConfig
from forge.paths import ROOT, RUNS
from forge.runs import chosen_layout, train_config, write_config
from forge.scaling import model_for

CONFIG = ROOT / "forge" / "configs" / "f5.json"
MEASURED = RUNS / "f5-throughput.json"
DATA = {
    "train_tokens": "datasets/tokens/fineweb-edu/train.bin",
    "val_tokens": "datasets/tokens/fineweb-edu/val.bin",
    "tokenizer": "datasets/tokens/fineweb-edu/tokenizer.json",
}
# Micro-batches of 4: at 8, the 32,768-way output layer alone took the smallest candidate to 5.7 GB of
# VRAM, past the plan (FORGE.md, failure 8). Accumulating 16 keeps 65,536 tokens a step.
VOCAB, BLOCK, BATCH, ACCUM = 32768, 1024, 4, 16
TOKENS_PER_PARAM = 20
BUDGET_HOURS = 15.0  # of the 16 planned for F5 (docs/BUDGET.md), leaving room for evaluation
# torch's own peak. On Windows GPU memory also counts against the commit limit, where other programs
# leave about 9.5 GB; a trainer takes about 2.3 GB plus its VRAM, and 3 GB stay free for the rest of
# the laptop (decision 41).
VRAM_LIMIT_GB = 4.2
MEASURE_STEPS = 60
SEED = 1337
PROMPTS = ["The water cycle is", "In mathematics, a prime number", "The French Revolution began"]

# (name, layers, width, query heads); head size 64.
CANDIDATES = (
    ("m1", 8, 512, 8),
    ("m2", 10, 640, 10),
    ("m2b", 12, 640, 10),
    ("m3", 12, 768, 12),
)


def model(layers: int, width: int, heads: int) -> ModelConfig:
    return dataclasses.replace(
        model_for(layers, width, heads, chosen_layout()), vocab_size=VOCAB, block_size=BLOCK
    )


def non_embedding(cfg: ModelConfig) -> int:
    return GPT(dataclasses.replace(cfg, vocab_size=8, block_size=8)).num_params(non_embedding=True)


def config(name: str, cfg: ModelConfig, steps: int, notes: str) -> dict[str, Any]:
    return train_config(
        name, "F5", notes, cfg, steps, SEED, **DATA,
        batch_size=BATCH, grad_accum=ACCUM, lr=6e-4, min_lr=6e-5,
        warmup_steps=max(100, steps // 100), eval_interval=max(50, steps // 20),
        sample_interval=max(500, steps // 8), sample_prompts=PROMPTS,
    )  # fmt: skip


def _wait_for_free_gpu(limit_mib: int = 1024, timeout_s: float = 120.0) -> None:
    """The last candidate's memory takes a moment to be released after its process ends: a candidate
    started at once ran with both on the books (FORGE.md, failure 9)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        gpu = query_gpu()
        if gpu is None or gpu.mem_used_mib < limit_mib:
            return
        time.sleep(5)


def measure(only: Sequence[str] = ()) -> dict[str, Any]:
    """Each candidate trains in its own process, so one that runs out of GPU memory ends only itself.
    `only` re-measures those candidates and keeps the other results."""
    results: dict[str, Any] = json.loads(MEASURED.read_text()) if only and MEASURED.exists() else {}
    for name, layers, width, heads in CANDIDATES:
        if only and name not in only:
            continue
        _wait_for_free_gpu()
        cfg = model(layers, width, heads)
        run_id = f"f5-{name}-throughput-test"
        # Logged often, with no evaluation pass or samples inside the measured steps.
        quiet = {"log_interval": 10, "eval_interval": 10**6, "sample_interval": 0}
        settings = config(run_id, cfg, MEASURE_STEPS, "throughput") | quiet
        shutil.rmtree(RUNS / run_id, ignore_errors=True)  # measured fresh, never resumed from an old try
        path = write_config(RUNS / run_id / "candidate.json", settings)
        done = subprocess.run([sys.executable, "-m", "forge.train", "--config", str(path)], check=False)
        log_path = RUNS / run_id / "train.jsonl"
        status = _status(RUNS / run_id)
        if done.returncode != 0 or status.get("state") != "done" or not log_path.exists():
            why = status.get("reason") or f"exit code {done.returncode}"
            results[name] = {
                "params_non_embedding": non_embedding(cfg),
                "failed": f"{status.get('state')}: {why}",
            }
            continue
        log = [json.loads(line) for line in log_path.read_text().splitlines()]
        results[name] = {
            "params_non_embedding": non_embedding(cfg),
            "tokens_per_s": statistics.median(r["tokens_per_s"] for r in log[1:]),
            "vram_gb": max(r.get("vram_gb", 0.0) for r in log),
        }
    MEASURED.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return results


def _status(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "status.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def choose(measured: Mapping[str, Mapping[str, Any]], train_tokens: int) -> tuple[str, dict[str, Any]]:
    """The largest candidate whose 20 tokens per parameter fit the hours, the VRAM and the data."""
    fits: list[tuple[float, str, dict[str, Any]]] = []
    for name, m in measured.items():
        if "failed" in m:
            continue
        tokens = TOKENS_PER_PARAM * m["params_non_embedding"]
        hours = tokens / m["tokens_per_s"] / 3600
        if hours <= BUDGET_HOURS and m["vram_gb"] <= VRAM_LIMIT_GB and tokens <= train_tokens:
            fits.append((m["params_non_embedding"], name, {**m, "tokens": tokens, "hours": hours}))
    if not fits:
        raise SystemExit("No candidate fits the budget: add a smaller one to CANDIDATES.")
    _, name, chosen = max(fits)
    return name, chosen


def plan() -> dict[str, Any]:
    measured = json.loads(MEASURED.read_text())
    train_tokens = json.loads((ROOT / DATA["train_tokens"]).with_suffix(".json").read_text())["tokens"]
    name, chosen = choose(measured, train_tokens)
    shape = next(c for c in CANDIDATES if c[0] == name)
    cfg = model(*shape[1:])
    steps = math.ceil(chosen["tokens"] / (BATCH * ACCUM * BLOCK))
    notes = (
        f"F5 base on FineWeb-Edu: candidate {name}, {chosen['params_non_embedding']:,} non-embedding "
        f"parameters, {TOKENS_PER_PARAM} tokens per parameter, {chosen['tokens_per_s']:,.0f} tokens/s "
        f"measured, about {chosen['hours']:.1f} GPU hours planned."
    )
    write_config(CONFIG, config("f5-fineweb-edu", cfg, steps, notes))
    return {"candidate": name, "steps": steps, **chosen}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("measure", "plan", "run"))
    parser.add_argument("--only", nargs="*", default=[], help="candidates to measure again")
    args = parser.parse_args()
    command = args.command
    if command == "measure":
        print(json.dumps(measure(args.only), indent=1))  # noqa: T201
    elif command == "plan":
        print(json.dumps(plan(), indent=1))  # noqa: T201
    else:
        from forge.train import TrainConfig, run_config

        run_config(TrainConfig.load(CONFIG))


if __name__ == "__main__":
    main()
