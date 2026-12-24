"""Instruction following on a seeded sample of IFEval prompts whose rules our checks cover."""

import json
import random
from pathlib import Path
from typing import Any

from assistant.engines.base import Message
from assistant.engines.llamacpp import LlamaCppEngine
from evals.ifeval_checks import follows, supported
from evals.session import ROOT, ask

DATA = ROOT / "datasets" / "raw" / "ifeval" / "ifeval_input_data.jsonl"
SAMPLE = 160
SEED = 11


def load(path: Path = DATA, n: int = SAMPLE) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    usable = [r for r in rows if supported(r["instruction_id_list"])]
    random.Random(SEED).shuffle(usable)  # noqa: S311  (a fixed sample, not a secret)
    return usable[:n]


async def run(
    engine: LlamaCppEngine, limit: int | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = load()[:limit]
    details: list[dict[str, Any]] = []
    for row in rows:
        reply = await ask(engine, [Message("user", row["prompt"])], max_tokens=1200)
        verdicts = follows(reply.text, row["instruction_id_list"], row["kwargs"], row["prompt"])
        details.append(
            {
                "key": row["key"],
                "instructions": row["instruction_id_list"],
                "verdicts": verdicts,
                "response": reply.text,
                "finish": reply.finish,
            }
        )
    prompts = len(details)
    instructions = sum(len(d["verdicts"]) for d in details)
    summary = {
        "prompts": prompts,
        "prompt_level_strict": sum(all(d["verdicts"]) for d in details) / prompts if prompts else None,
        "instruction_level_strict": sum(sum(d["verdicts"]) for d in details) / instructions
        if instructions
        else None,
    }
    return summary, details
