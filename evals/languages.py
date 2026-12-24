"""Hindi, Gujarati and Hinglish questions: is the answer right, and is it in the question's script?"""

import json
import re
from pathlib import Path
from typing import Any

from assistant.engines.base import Message
from assistant.engines.llamacpp import LlamaCppEngine
from evals.session import ask

DATA = Path(__file__).parent / "data" / "languages.jsonl"
SYSTEM = "Answer in the same language and script as the question, in one short sentence."
DIGITS = str.maketrans("०१२३४५६७८९૦૧૨૩૪૫૬૭૮૯", "01234567890123456789")
SCRIPTS = {"Deva": (0x0900, 0x097F), "Gujr": (0x0A80, 0x0AFF)}
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def load() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


def script_share(text: str, script: str) -> float:
    """The share of letters written in the expected script (Latin for Hinglish)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    if script == "Latn":
        return sum(c.isascii() for c in letters) / len(letters)
    low, high = SCRIPTS[script]
    return sum(low <= ord(c) <= high for c in letters) / len(letters)


def correct(text: str, answers: list[str]) -> bool:
    normal = text.translate(DIGITS).casefold()
    if all(a.isdigit() for a in answers):
        numbers = NUMBER.findall(normal.replace(",", ""))
        return bool(numbers) and numbers[-1] in answers
    return any(a.casefold() in normal for a in answers)


async def run(
    engine: LlamaCppEngine, limit: int | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    items = load()[:limit]
    details: list[dict[str, Any]] = []
    for item in items:
        reply = await ask(
            engine, [Message("system", SYSTEM), Message("user", item["question"])], max_tokens=160
        )
        share = script_share(reply.text, item["script"])
        details.append(
            {
                "id": item["id"],
                "lang": item["lang"],
                "correct": correct(reply.text, item["answers"]),
                "script_share": share,
                "response": reply.text,
            }
        )
    summary: dict[str, Any] = {"questions": len(details)}
    for lang in ("hi", "gu", "hinglish"):
        group = [d for d in details if d["lang"] == lang]
        if group:
            summary[lang] = {
                "accuracy": sum(d["correct"] for d in group) / len(group),
                "in_script": sum(d["script_share"] >= 0.6 for d in group) / len(group),
            }
    return summary, details
