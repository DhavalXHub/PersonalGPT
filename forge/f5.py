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
import statistics
import subprocess
import sys
from collections.abc import Mapping
from typing import Any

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
VOCAB, BLOCK, BATCH, ACCUM = 32768, 1024, 8, 8
TOKENS_PER_PARAM = 20
BUDGET_HOURS = 15.0  # of the 16 planned for F5 (docs/BUDGET.md), leaving room for evaluation
VRAM_LIMIT_GB = 4.8  # torch's own peak; the 5.2 GB plan also covers the CUDA context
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


def measure() -> dict[str, Any]:
    """Each candidate trains in its own process, so one that runs out of GPU memory ends only itself."""
    results: dict[str, Any] = {}
    for name, layers, width, heads in CANDIDATES:
        cfg = model(layers, width, heads)
        run_id = f"f5-{name}-throughput-test"
        # Logged often, with no evaluation pass or samples inside the measured steps.
        quiet = {"log_interval": 10, "eval_interval": 10**6, "sample_interval": 0}
        settings = config(run_id, cfg, MEASURE_STEPS, "throughput") | quiet
        path = write_config(RUNS / run_id / "candidate.json", settings)
        done = subprocess.run([sys.executable, "-m", "forge.train", "--config", str(path)], check=False)
        log_path = RUNS / run_id / "train.jsonl"
        if done.returncode != 0 or not log_path.exists():
            results[name] = {
                "params_non_embedding": non_embedding(cfg),
                "failed": f"exit code {done.returncode}",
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
    command = parser.parse_args().command
    if command == "measure":
        print(json.dumps(measure(), indent=1))  # noqa: T201
    elif command == "plan":
        print(json.dumps(plan(), indent=1))  # noqa: T201
    else:
        from forge.train import TrainConfig, run_config

        run_config(TrainConfig.load(CONFIG))


if __name__ == "__main__":
    main()
