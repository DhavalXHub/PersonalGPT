"""HellaSwag (validation, all 10,042 items) for a Forge run, scored completion-style.

    python -m forge.hellaswag --run runs/f5-fineweb-edu [--best] [--device cuda] [--limit N]

Each item has a context and four endings. The model reads context + " " + ending; the score of an
ending is its loss over the ending's tokens only. `acc` picks the lowest summed loss and `acc_norm`
the lowest mean loss per token. This is the scoring of karpathy/build-nanogpt's `hellaswag.py`,
whose docstring reports GPT-2 (124M) at acc 0.2859 and acc_norm 0.2955, so the numbers compare
directly. Chance is 0.25. Writes runs/<run>/hellaswag.json.
"""

import argparse
import contextlib
import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from assistant import netguard
from forge.export import load_run_model
from forge.model import GPT
from forge.paths import DATASETS
from forge.tokenizer import CharTokenizer, Tokenizer, load_tokenizer

DATA = DATASETS / "raw" / "hellaswag" / "data" / "validation-00000-of-00001.parquet"
GPT2_SMALL = {"acc": 0.2859, "acc_norm": 0.2955, "source": "karpathy/build-nanogpt hellaswag.py docstring"}


@dataclass(frozen=True)
class Item:
    context: str
    endings: tuple[str, ...]
    label: int


def load_items(path: Path = DATA) -> list[Item]:
    rows = pq.read_table(path, columns=["ctx", "endings", "label"]).to_pylist()
    return [Item(r["ctx"], tuple(r["endings"]), int(r["label"])) for r in rows]


@torch.no_grad()
def ending_losses(
    model: GPT, tok: Tokenizer | CharTokenizer, item: Item, device: torch.device
) -> tuple[list[float], list[float]]:
    """Summed and mean loss over each ending's tokens, given the context."""
    ctx = tok.encode(item.context)
    rows, masks = [], []
    for ending in item.endings:
        end = tok.encode(" " + ending)
        ids = (ctx + end)[-(model.cfg.block_size + 1) :]  # keep the ending whole if the context is long
        rows.append(ids)
        masks.append([0] * (len(ids) - len(end)) + [1] * len(end))
    width = max(len(r) for r in rows)
    x = torch.zeros(len(rows), width, dtype=torch.long)
    m = torch.zeros(len(rows), width)
    for i, (ids, mask) in enumerate(zip(rows, masks, strict=True)):
        x[i, : len(ids)] = torch.tensor(ids)
        m[i, : len(mask)] = torch.tensor(mask, dtype=torch.float32)
    x, m = x.to(device), m.to(device)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()
    with amp:
        logits, _, _ = model(x[:, :-1])
    losses = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
    mask = m[:, 1:]
    summed = (losses * mask).sum(dim=1)
    mean = summed / mask.sum(dim=1)
    return summed.tolist(), mean.tolist()


def evaluate(
    model: GPT, tok: Tokenizer | CharTokenizer, items: Sequence[Item], device: torch.device
) -> Iterator[tuple[int, int]]:
    """Yield (prediction by summed loss, prediction by mean loss) for each item."""
    model.eval().to(device)
    for item in items:
        summed, mean = ending_losses(model, tok, item, device)
        yield min(range(len(summed)), key=summed.__getitem__), min(range(len(mean)), key=mean.__getitem__)


def run_eval(run_dir: Path, best: bool, device_name: str, limit: int | None) -> dict[str, object]:
    from forge.train import resolve

    model, config = load_run_model(run_dir, best=best)
    tok = load_tokenizer(resolve(str(config["tokenizer"])))
    items = load_items()[:limit] if limit else load_items()
    device = torch.device(device_name)
    started = time.perf_counter()
    preds = list(evaluate(model, tok, items, device))
    acc = sum(p == it.label for (p, _), it in zip(preds, items, strict=True)) / len(items)
    acc_norm = sum(p == it.label for (_, p), it in zip(preds, items, strict=True)) / len(items)
    result: dict[str, object] = {
        "items": len(items),
        "acc": acc,
        "acc_norm": acc_norm,
        "chance": 0.25,
        "gpt2_small": GPT2_SMALL,
        "weights": "best" if best else "latest",
        "seconds": time.perf_counter() - started,
        "predictions_norm": [p for _, p in preds],
    }
    (run_dir / "hellaswag.json").write_text(json.dumps(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--best", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    netguard.install()  # evaluation needs no network: refuse it outright
    lock = contextlib.nullcontext()
    if args.device == "cuda":
        from forge.gpulock import GpuLock

        lock = GpuLock().held(f"hellaswag {args.run.name}")  # asks the holder to let go (row 5.4)
    with lock:
        result = run_eval(args.run, args.best, args.device, args.limit)
    shown = {k: v for k, v in result.items() if k != "predictions_norm"}
    print(json.dumps(shown, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
