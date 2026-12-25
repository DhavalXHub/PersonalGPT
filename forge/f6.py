"""F6: a small chat model, tuned from F5's best weights on smol-smoltalk, with the loss on the assistant's
words only.

    python -m forge.prepare.chat --tokenizer datasets/tokens/fineweb-edu/tokenizer.json
    python -m forge.f6 plan   # forge/configs/f6.json: one pass over the data, or the budget if shorter
    python -m forge.f6 run    # train it (GPU; resumes from its last checkpoint)

F6 keeps F5's model, batch and tokenizer. Its speed is F5's median measured speed. The local judge's
comparison with F5 is `evals/f6_judge.py`.
"""

import argparse
import json
import math
import statistics
from typing import Any

from forge.model import ModelConfig
from forge.paths import ROOT, RUNS
from forge.runs import train_config, write_config

CONFIG = ROOT / "forge" / "configs" / "f6.json"
BASE_CONFIG = ROOT / "forge" / "configs" / "f5.json"
BASE_RUN = RUNS / "f5-fineweb-edu"
TOKENS = "datasets/tokens/f6"
BUDGET_HOURS = 2.0  # of the 3 planned for F6 (docs/BUDGET.md), leaving the rest for the judge
LR, MIN_LR = 3e-4, 3e-5  # half of F5's peak: the weights start trained
SEED = 1337


def steps_for(train_tokens: int, tokens_per_step: int, tokens_per_s: float, hours: float) -> int:
    """One pass over the data, or as many steps as the hours allow at that speed, whichever is fewer."""
    one_pass = math.ceil(train_tokens / tokens_per_step)
    in_budget = int(hours * 3600 * tokens_per_s / tokens_per_step)
    return max(1, min(one_pass, in_budget))


def config_for(base: dict[str, Any], steps: int, notes: str) -> dict[str, Any]:
    return train_config(
        "f6-chat", "F6", notes, ModelConfig(**base["model"]), steps, SEED,
        train_tokens=f"{TOKENS}/train.bin", val_tokens=f"{TOKENS}/val.bin", tokenizer=base["tokenizer"],
        train_mask=f"{TOKENS}/train.mask.bin", val_mask=f"{TOKENS}/val.mask.bin",
        init_from=f"runs/{BASE_RUN.name}/ckpt/best.pt",
        batch_size=base["batch_size"], grad_accum=base["grad_accum"], lr=LR, min_lr=MIN_LR,
        warmup_steps=max(20, steps // 50), eval_interval=max(50, steps // 10), sample_interval=0,
    )  # fmt: skip


def plan() -> dict[str, Any]:
    base = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    train_tokens = json.loads((ROOT / TOKENS / "train.json").read_text())["tokens"]
    log = [json.loads(line) for line in (BASE_RUN / "train.jsonl").read_text().splitlines() if line.strip()]
    speed = statistics.median(r["tokens_per_s"] for r in log)
    per_step = base["batch_size"] * base["grad_accum"] * base["model"]["block_size"]
    steps = steps_for(train_tokens, per_step, speed, BUDGET_HOURS)
    hours = steps * per_step / speed / 3600
    notes = (
        f"F6 chat tuning from F5's best weights on smol-smoltalk, loss on the assistant's words only: "
        f"{steps * per_step:,} of {train_tokens:,} training tokens, at F5's {speed:,.0f} tokens/s about "
        f"{hours:.1f} GPU hours planned."
    )
    write_config(CONFIG, config_for(base, steps, notes))
    return {"steps": steps, "train_tokens": train_tokens, "tokens_per_s": speed, "hours": hours}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("plan", "run"))
    if parser.parse_args().command == "plan":
        print(json.dumps(plan(), indent=1))  # noqa: T201
    else:
        from forge.train import TrainConfig, run_config

        run_config(TrainConfig.load(CONFIG))


if __name__ == "__main__":
    main()
