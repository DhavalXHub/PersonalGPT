"""Maths word problems: a seeded sample of 200 GSM8K test problems, scored on the final number."""

import random
import re
from typing import Any

from assistant.engines.base import Message
from assistant.engines.llamacpp import LlamaCppEngine
from evals.session import ROOT, ask

DATA = ROOT / "datasets" / "raw" / "gsm8k" / "main" / "test-00000-of-00001.parquet"
SAMPLE = 200
SEED = 12
INSTRUCTION = (
    "Solve this problem. Work it out briefly, then end with a final line of the form 'Answer: <number>'.\n\n"
)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def load(n: int = SAMPLE) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq  # here, so the app's Evaluation page does not load pyarrow

    rows = pq.read_table(DATA).to_pylist()
    random.Random(SEED).shuffle(rows)  # noqa: S311  (a fixed sample, not a secret)
    return rows[:n]


def gold(answer: str) -> float:
    return float(answer.split("####")[-1].strip().replace(",", ""))


def predicted(text: str) -> float | None:
    """The number after the last 'Answer:', or else the last number in the reply."""
    tail = text.rsplit("Answer:", 1)[-1] if "Answer:" in text else text
    numbers = NUMBER.findall(tail) or NUMBER.findall(text)
    if not numbers:
        return None
    try:
        return float(numbers[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


async def run(
    engine: LlamaCppEngine, limit: int | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = load()[:limit]
    details: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        reply = await ask(engine, [Message("user", INSTRUCTION + row["question"])], max_tokens=700)
        guess, target = predicted(reply.text), gold(row["answer"])
        correct = guess is not None and abs(guess - target) < 1e-6
        details.append(
            {"index": i, "target": target, "predicted": guess, "correct": correct, "response": reply.text}
        )
    n = len(details)
    return {"problems": n, "accuracy": sum(d["correct"] for d in details) / n if n else None}, details
