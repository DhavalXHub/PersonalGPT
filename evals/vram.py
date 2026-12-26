"""GPU memory each assistant model takes, alone and together (section 7's plan; decision 24).

    python -m evals.gpu_job vram -- evals.vram

Each model is loaded through the app's own model manager, given work that makes llama.cpp allocate its
buffers (a long passage to embed, 30 passages to rerank, a 1,000-word prompt to answer), and GPU memory
is read with nvidia-smi before and after. Retrieval mode embeds questions on the CPU (decision 36), so
its row also records how long that takes. nvidia-smi counts every process on the GPU, so each figure is
the change from the reading just before that model loaded. Writes runs/evals/vram.json.
"""

import asyncio
import json
import time
from typing import Any

from assistant.config import Settings
from assistant.engines.base import GenerationParams, Message
from assistant.models import DEFAULT_MODEL, EMBED_MODEL, RERANK_MODEL, ModelManager
from forge.gpustat import query_gpu
from forge.paths import ROOT

OUT = ROOT / "runs" / "evals" / "vram.json"
SENTENCE = "the allotment committee agreed that the water troughs close in winter and open again in spring"
WORDS = SENTENCE.split()


def text(words: int) -> str:
    return " ".join(WORDS[i % len(WORDS)] for i in range(words))


def used() -> float:
    reading = query_gpu()
    if reading is None:
        raise SystemExit("nvidia-smi is not available")
    return reading.mem_used_mib


async def settle() -> float:
    await asyncio.sleep(2.0)  # let the driver finish freeing or allocating
    return used()


async def load(manager: ModelManager, which: str) -> dict[str, Any]:
    if which == "chat":
        choice = await manager.chat_engine(DEFAULT_MODEL)
        async for _ in choice.engine.chat([Message("user", text(1000) + "\nSummarise that in one line.")],
                                          GenerationParams(max_tokens=40)):  # fmt: skip
            pass
        return {"model": DEFAULT_MODEL, "device": choice.engine.info.device}
    if which == "query":  # how retrieval mode embeds a question (decision 36)
        embedder = await manager.query_embedder()
        times = []
        for i in range(20):
            started = time.perf_counter()
            await embedder.embed([f"when do the water troughs close for winter, question {i}"], "query")
            times.append(time.perf_counter() - started)
        times.sort()
        return {"model": EMBED_MODEL, "device": getattr(embedder, "device", "?"),
                "query_p50_s": round(times[10], 3), "query_p95_s": round(times[18], 3)}  # fmt: skip
    if which == "embed":
        embedder = await manager.embedder()
        await embedder.embed([text(1500)], "document")
        await embedder.embed(["when do the troughs close"], "query")
        started = time.perf_counter()  # how fast a scan embeds on this device
        await embedder.embed([text(200) for _ in range(32)], "document")
        rate = 32 / (time.perf_counter() - started)
        return {"model": EMBED_MODEL, "device": getattr(embedder, "device", "?"),
                "passages_per_s": round(rate, 1)}  # fmt: skip
    reranker = await manager.reranker()
    assert reranker is not None
    await reranker.rerank("when do the troughs close", [text(200) for _ in range(30)])
    return {"model": RERANK_MODEL, "device": getattr(reranker, "device", "?")}


async def measure(parts: list[str]) -> dict[str, Any]:
    manager = ModelManager(Settings())
    try:
        before = await settle()
        loaded = []
        for which in parts:
            loaded.append(await load(manager, which))
        after = await settle()
        return {"parts": parts, "loaded": loaded, "before_mib": before, "after_mib": after,
                "added_mib": round(after - before)}  # fmt: skip
    finally:
        await manager.close()
        await settle()


async def run() -> dict[str, Any]:
    total = query_gpu()
    rows = [
        await measure(p)
        for p in (
            ["chat"],
            ["embed"],
            ["rerank"],
            ["chat", "query", "rerank"],  # retrieval mode: questions embedded on the CPU
            ["chat", "embed", "rerank"],  # files indexed during a chat: all three on the GPU (decision 48)
        )
    ]
    result = {
        "gpu_total_mib": total.mem_total_mib if total else None,
        "plan_gb": 5.2,
        "rows": rows,
        "time": time.time(),
        "command": "python -m evals.gpu_job vram -- evals.vram",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main() -> None:
    for row in asyncio.run(run())["rows"]:
        extra = {k: v for r in row["loaded"] for k, v in r.items() if k.startswith("query_")}
        devices = [r["device"] for r in row["loaded"]]
        print(" + ".join(row["parts"]), f"{row['added_mib']} MiB", devices, extra)  # noqa: T201


if __name__ == "__main__":
    main()
