"""Time to first token and tokens per second, warm and cold, at short and ~4,000-token prompts."""

import random
import statistics
from typing import Any

from assistant.engines.base import Message
from evals.session import Session, ask

SHORT_PROMPTS = [
    "Name three vegetables that grow well in pots.",
    "What is a good way to remember a new word?",
    "Give one tip for writing a clear email.",
    "Why do leaves change colour in autumn?",
    "Suggest a name for a small vegetable garden.",
    "What makes bread rise?",
    "How do bees find flowers?",
    "Describe a kettle in one sentence.",
]
WORDS = [
    "garden",
    "kettle",
    "river",
    "morning",
    "lantern",
    "copper",
    "window",
    "market",
    "bicycle",
    "letter",
    "orchard",
    "ladder",
    "harbour",
    "pencil",
    "meadow",
    "station",
    "blanket",
    "compass",
    "journal",
    "valley",
    "thunder",
    "candle",
    "basket",
    "bridge",
    "library",
]


def filler(n_words: int, seed: int) -> str:
    rng = random.Random(seed)  # noqa: S311  (reproducible filler text)
    sentences = []
    while sum(len(s.split()) for s in sentences) < n_words:
        sentences.append(" ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 16))).capitalize() + ".")
    return " ".join(sentences)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(q * (len(ordered) - 1))))
    return ordered[k]


def _summary(ttfts: list[float], speeds: list[float]) -> dict[str, Any]:
    return {
        "runs": len(ttfts),
        "ttft_p50_s": percentile(ttfts, 0.5),
        "ttft_p95_s": percentile(ttfts, 0.95),
        "tokens_per_s_p50": statistics.median(speeds) if speeds else None,
        "tokens_per_s_p95_low": percentile(speeds, 0.05),
    }


async def measure(session: Session, long_runs: int = 4) -> dict[str, Any]:
    engine = session.engine
    cold = await ask(engine, [Message("user", SHORT_PROMPTS[0])], max_tokens=96)
    ttfts: list[float] = []
    speeds: list[float] = []
    for prompt in SHORT_PROMPTS[1:]:
        r = await ask(engine, [Message("user", prompt)], max_tokens=128)
        if r.ttft_s is not None:
            ttfts.append(r.ttft_s)
        if r.tokens_per_s:
            speeds.append(r.tokens_per_s)
    long_ttfts: list[float] = []
    long_speeds: list[float] = []
    prompt_tokens = 0
    for i in range(long_runs):
        # A different first line each time, so llama-server cannot reuse the previous prompt's cache.
        text = (
            f"Document {i + 1}.\n"
            + filler(3300, seed=i)
            + "\n\nIn one sentence, which word appears most often above?"
        )
        r = await ask(engine, [Message("user", text)], max_tokens=64)
        prompt_tokens = r.prompt_tokens
        if r.ttft_s is not None:
            long_ttfts.append(r.ttft_s)
        if r.tokens_per_s:
            long_speeds.append(r.tokens_per_s)
    peak = session.vram_now_mib()
    return {
        "load_s": session.load_s,
        "vram_model_mib": None
        if session.vram_loaded_mib is None or session.vram_before_mib is None
        else session.vram_loaded_mib - session.vram_before_mib,
        "vram_after_long_prompts_mib": None
        if peak is None or session.vram_before_mib is None
        else peak - session.vram_before_mib,
        "cold_ttft_s": cold.ttft_s,
        "short": _summary(ttfts, speeds),
        "long": {**_summary(long_ttfts, long_speeds), "prompt_tokens": prompt_tokens},
    }
