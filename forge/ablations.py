"""F3 ablations: start from the GPT-2 layout and add one modern part at a time.

    python -m forge.ablations configs   # write forge/configs/f3/*.json
    python -m forge.ablations run       # train every config that has no summary yet (GPU, hours)
    python -m forge.ablations table     # runs/f3-table.json and the Markdown table

Each step keeps the previous ones, so the last row is the layout F5 uses. Every variant has the same
non-embedding parameter count (within 1 %, by resizing the MLP) and sees the same tokens; each runs
with three seeds, which change the initial weights and the batch order.
"""

import argparse
import dataclasses
import json
import statistics
from pathlib import Path
from typing import Any

from forge.model import GPT, ModelConfig
from forge.paths import ROOT, RUNS

CONFIG_DIR = ROOT / "forge" / "configs" / "f3"
SEEDS = (1337, 1338, 1339)
STEPS = 3600
BATCH = 32
BLOCK = 512

BASE = ModelConfig(
    vocab_size=4096,
    block_size=BLOCK,
    n_layer=6,
    n_head=6,
    n_kv_head=6,
    d_model=384,
    ffn_hidden=1536,
    norm="layer",
    mlp="gelu",
    pos="learned",
)

# (name, label, change from the previous row)
LADDER: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("gpt2", "GPT-2 baseline", {}),
    ("rope", "+ RoPE", {"pos": "rope"}),
    ("rmsnorm", "+ RMSNorm", {"norm": "rms"}),
    ("swiglu", "+ SwiGLU", {"mlp": "swiglu"}),
    ("gqa", "+ GQA (2 k/v heads)", {"n_kv_head": 2}),
    ("qknorm", "+ QK-norm", {"qk_norm": True}),
)


def non_embedding(cfg: ModelConfig) -> int:
    return GPT(dataclasses.replace(cfg, vocab_size=8, block_size=8)).num_params(non_embedding=True)


def matched_ffn(cfg: ModelConfig, target: int) -> int:
    """The MLP width (a multiple of 8) whose model is closest to `target` non-embedding parameters."""
    per_unit = (3 if cfg.mlp == "swiglu" else 2) * cfg.d_model * cfg.n_layer
    rest = non_embedding(dataclasses.replace(cfg, ffn_hidden=8)) - per_unit * 8
    return max(8, round((target - rest) / per_unit / 8) * 8)


def variants() -> list[tuple[str, str, ModelConfig]]:
    target = non_embedding(BASE)
    cfg, out = BASE, []
    for name, label, change in LADDER:
        cfg = dataclasses.replace(cfg, **change)
        cfg = dataclasses.replace(cfg, ffn_hidden=matched_ffn(cfg, target))
        out.append((name, label, cfg))
    return out


def run_id(name: str, seed: int) -> str:
    return f"f3-{name}-s{seed}"


def write_configs() -> list[Path]:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, label, cfg in variants():
        for seed in SEEDS:
            config = {
                "run_id": run_id(name, seed),
                "stage": "F3",
                "notes": f"Ablation step '{label}', seed {seed}.",
                "train_tokens": "datasets/tokens/tinystories/train.bin",
                "val_tokens": "datasets/tokens/tinystories/val.bin",
                "tokenizer": "datasets/tokens/tinystories/tokenizer.json",
                "model": cfg.to_dict(),
                "batch_size": BATCH,
                "grad_accum": 1,
                "max_steps": STEPS,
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
            path = CONFIG_DIR / f"{run_id(name, seed)}.json"
            path.write_text(json.dumps(config, indent=1) + "\n")
            paths.append(path)
    return paths


def _final_metrics(run_dir: Path) -> dict[str, float] | None:
    summary = run_dir / "summary.json"
    if not summary.exists():
        return None
    data = json.loads(summary.read_text())
    train = [json.loads(line) for line in (run_dir / "train.jsonl").read_text().splitlines()]
    speeds = [r["tokens_per_s"] for r in train[1:]]  # the first window includes start-up
    final = data["final"]
    return {
        "val_bpb": final["val_bpb"],
        "val_loss": final["val_loss"],
        "tokens_per_s": statistics.median(speeds),
        "gpu_hours": data["gpu_hours"],
        "params_non_embedding": data["params_non_embedding"],
        "tokens": data["tokens"],
    }


def table() -> dict[str, Any]:
    rows = []
    for name, label, cfg in variants():
        found = {seed: _final_metrics(RUNS / run_id(name, seed)) for seed in SEEDS}
        done = {s: m for s, m in found.items() if m is not None}
        row: dict[str, Any] = {"name": name, "label": label, "seeds_done": sorted(done)}
        row["params_non_embedding"] = non_embedding(cfg)
        row["ffn_hidden"] = cfg.ffn_hidden
        if done:
            bpb = [m["val_bpb"] for m in done.values()]
            row["val_bpb"] = bpb
            row["val_bpb_mean"] = statistics.fmean(bpb)
            row["val_bpb_spread"] = max(bpb) - min(bpb)
            row["val_bpb_stdev"] = statistics.stdev(bpb) if len(bpb) > 1 else None
            row["tokens_per_s_mean"] = statistics.fmean(m["tokens_per_s"] for m in done.values())
            row["gpu_hours"] = sum(m["gpu_hours"] for m in done.values())
            row["tokens"] = next(iter(done.values()))["tokens"]
        rows.append(row)
    result = {"steps": STEPS, "tokens_per_run": STEPS * BATCH * BLOCK, "seeds": list(SEEDS), "rows": rows}
    (RUNS / "f3-table.json").write_text(json.dumps(result, indent=1))
    return result


def markdown(result: dict[str, Any]) -> str:
    lines = [
        "| Step | MLP width | Non-embedding params | Val bits per byte (mean of seeds) | Spread (max - min) "
        "| Tokens/s | Seeds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        if "val_bpb_mean" in r:
            cells = f"{r['val_bpb_mean']:.4f} | {r['val_bpb_spread']:.4f} | {r['tokens_per_s_mean']:,.0f}"
        else:
            cells = "not run | | "
        lines.append(
            f"| {r['label']} | {r['ffn_hidden']} | {r['params_non_embedding']:,} | {cells} "
            f"| {len(r['seeds_done'])} |"
        )
    return "\n".join(lines)


def run_all() -> None:
    from forge.train import TrainConfig, run_config

    for path in write_configs():
        cfg = TrainConfig.load(path)
        if not (RUNS / cfg.run_id / "summary.json").exists():
            run_config(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["configs", "run", "table"])
    args = parser.parse_args()
    if args.action == "configs":
        for path in write_configs():
            print(path.relative_to(ROOT))  # noqa: T201
    elif args.action == "run":
        run_all()
    else:
        print(markdown(table()))  # noqa: T201


if __name__ == "__main__":
    main()
