"""Memory matching with the real embedder: which memory "Forget …" offers, and when a new fact may
replace an older one.

    python -m evals.memory_match

It runs the app's own code (`MemoryStore.matching` and `MemoryStore.replaced_by` in
`assistant/memory.py`) on the CPU embedder the app uses for memories: no chat model and no GPU. The
thresholds there were chosen on the tuning cases; the test cases, written beside them and not used to
choose, check them. Invented facts only; labels are `ai_drafted`.

FORGET_SIMILARITY lies halfway between the highest score of any memory for words that match none and
the lowest score of the right memory, on the tuning cases. A wrong memory beside the right one can score
higher than that threshold; below FORGET_SURE a memory is offered only when it shares a word with the
words typed, which keeps it out. The summary saves all three scores, and counts any memory offered
besides the right one (round 8, audit 8.15).
"""

import argparse
import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "evals" / "memory"

MEMORIES = [
    "my plot is number 7",
    "Pepper is allergic to chicken",
    "my train to work leaves at 7.40",
    "I take my tea with oat milk",
    "the shed key is in the blue pot",
    "my translation rate is 11 pence a word",
    "my sister's name is Ottilie",
    "I am vegetarian",
    "bins go out on Thursday night",
    "the vet is Dr Imani Brookes",
    "मेरा लॉकर नंबर 52 है",
    "મારી બહેનનું નામ ઓટિલી છે",
]

# "Forget <words>": the memory it should offer first (its index in MEMORIES), or None for no memory.
FORGET: list[tuple[str, int | None, str]] = [
    ("my plot number", 0, "tuning"),
    ("Pepper's allergy", 1, "tuning"),
    ("the train time", 2, "tuning"),
    ("the shed key", 4, "tuning"),
    ("my sister", 6, "tuning"),
    ("the bins", 8, "tuning"),
    ("मेरा लॉकर नंबर", 10, "tuning"),
    ("my favourite film", None, "tuning"),
    ("my car registration", None, "tuning"),
    ("the wifi password", None, "tuning"),
    ("how I take my tea", 3, "test"),
    ("what I charge for translation", 5, "test"),
    ("that I'm vegetarian", 7, "test"),
    ("the vet", 9, "test"),
    ("where the key is", 4, "test"),
    ("Pepper and chicken", 1, "test"),
    ("મારી બહેનનું નામ", 11, "test"),
    ("my birthday", None, "test"),
    ("my bank account", None, "test"),
    ("the name of my dentist", None, "test"),
]

# A new fact: the older memory it may replace (its index in MEMORIES), or None.
UPDATE: list[tuple[str, int | None, str]] = [
    ("my plot is number 9 now", 0, "tuning"),
    ("my train to work leaves at 8.10", 2, "tuning"),
    ("the shed key is in the red pot", 4, "tuning"),
    ("bins go out on Wednesday night", 8, "tuning"),
    ("मेरा लॉकर नंबर 61 है", 10, "tuning"),
    ("my bike frame is 54 cm", None, "tuning"),
    ("my brother's name is Felix", None, "tuning"),
    ("I'm learning Norwegian", None, "tuning"),
    ("my favourite bean is the runner bean", None, "tuning"),
    ("I take my tea with soy milk now", 3, "test"),
    ("my translation rate is 12 pence a word", 5, "test"),
    ("the vet is now Dr Sam Okafor", 9, "test"),
    ("my plot is number 12", 0, "test"),
    ("Pepper is 6 years old", None, "test"),
    ("I don't drink coffee after 2 pm", None, "test"),
    ("the garden committee meets on second Tuesdays", None, "test"),
    ("I am learning to cook", None, "test"),
    ("my sister lives in Bergen", None, "test"),
]


def expected(index: int | None) -> str | None:
    return None if index is None else MEMORIES[index]


async def run() -> dict[str, Any]:
    from assistant import memory as mem
    from assistant.config import Settings
    from assistant.db import Database
    from assistant.engines.base import embedder_id
    from assistant.memory import MemoryStore
    from assistant.models import ModelManager

    manager = ModelManager(Settings())
    work = OUT / "match-work"
    shutil.rmtree(work, ignore_errors=True)
    db = Database(work / "memory.db")
    rows: list[dict[str, Any]] = []
    try:
        store = MemoryStore(db, manager.query_embedder)
        for text in MEMORIES:
            store.add(text, "user")
        for words, index, split in FORGET:
            offered = [m["text"] for m in await store.matching(words)]
            scores = [round(score, 3) for _, score in await store.ranked(words, 3, -1.0)]
            want = expected(index)
            right = (not offered) if want is None else bool(offered) and offered[0] == want
            ranked = [(r["text"], round(score, 3)) for r, score in await store.ranked(words, 3, -1.0)]
            right_score = next((sc for text, sc in ranked if text == want), None)
            wrong_scores = [sc for text, sc in ranked if text != want]
            rows.append({"kind": "forget", "split": split, "words": words, "expected": want,
                         "offered": offered, "top_scores": scores, "right_score": right_score,
                         "best_wrong_score": max(wrong_scores, default=None), "right": right})  # fmt: skip
        for fact, index, split in UPDATE:
            new = store.add(fact, "user")
            older = await store.replaced_by(new)
            best = await store.ranked(fact, 1, -1.0, without=new["id"])
            store.delete(new["id"])
            want = expected(index)
            got = None if older is None else older["text"]
            top, score = (best[0][0]["text"], round(best[0][1], 3)) if best else (None, None)
            rows.append({"kind": "update", "split": split, "fact": fact, "expected": want, "offered": got,
                         "best": top, "best_score": score, "right": got == want})  # fmt: skip
        embedder = embedder_id(await manager.query_embedder())
    finally:
        db.close()
        await manager.close()
        shutil.rmtree(work, ignore_errors=True)

    def share(kind: str, split: str) -> dict[str, Any]:
        mine = [r for r in rows if r["kind"] == kind and r["split"] == split]
        none = [r for r in mine if r["expected"] is None]
        part: dict[str, Any] = {
            "cases": len(mine),
            "right": sum(r["right"] for r in mine),
            "wrong_offers_when_none_matches": sum(bool(r["offered"]) for r in none),
            "missed": sum(not r["offered"] for r in mine if r["expected"] is not None),
        }
        if kind == "forget":
            some = [r for r in mine if r["expected"] is not None]
            part["other_memories_offered"] = sum(
                len([t for t in r["offered"] if t != r["expected"]]) for r in some
            )
            part["highest_score_when_none_matches"] = max(r["top_scores"][0] for r in none)
            part["lowest_right_score"] = min(r["right_score"] or 0.0 for r in some)
            part["highest_wrong_score_beside_the_right_one"] = max(r["best_wrong_score"] or 0.0 for r in some)
        return part

    summary = {
        "embedder": embedder,
        "label": "ai_drafted",
        "thresholds": {
            "forget_similarity": mem.FORGET_SIMILARITY,
            "forget_sure": mem.FORGET_SURE,
            "older_similarity": mem.OLDER_SIMILARITY,
        },
        "forget": {split: share("forget", split) for split in ("tuning", "test")},
        "update": {split: share("update", split) for split in ("tuning", "test")},
        "command": "python -m evals.memory_match",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "match.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "match.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return summary


def main() -> None:
    from assistant import netguard

    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    netguard.install()  # no network: it runs outside evals.gpu_job, as it needs no GPU
    print(json.dumps(asyncio.run(run()), indent=1, ensure_ascii=False))  # noqa: T201


if __name__ == "__main__":
    main()
