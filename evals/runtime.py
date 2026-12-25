"""Phase 4 exit measurements for the default chat model.

    python -m evals.runtime settings [--model qwen3.5-4b]   # flash attention and KV-cache type, on the GPU
    python -m evals.runtime app [--model qwen3.5-4b]        # time to first token and speed through the app

`settings` serves the model once per combination of flash attention (on, off) and KV-cache type
(f16, q8_0, q4_0), and measures speed and memory with the shortlist's prompts plus the first 50 GSM8K
problems and the first 40 IFEval prompts, so a cheaper cache that hurts answers shows up.
`app` sends questions through the app's own chat service with the network guard on, as a user would,
and times each from sending to the first word on the screen.

Writes runs/evals/runtime/settings.json, app.json and table.md.
"""

import argparse
import asyncio
import dataclasses
import json
import shutil
import time
from typing import Any

from assistant.catalog import entry
from assistant.config import Settings
from assistant.engines.llamacpp import LlamaCppEngine, LlamaServer
from assistant.models import DEFAULT_MODEL, ModelManager
from evals import gsm8k, ifeval, speed
from evals.session import RESULTS, ROOT, Session
from forge.gpulock import GpuLock
from forge.gpustat import query_gpu

OUT = RESULTS / "runtime"
COMBOS = [(fa, kv) for fa in (True, False) for kv in ("f16", "q8_0", "q4_0")]
QUESTIONS = [
    "What is the boiling point of water at sea level in Celsius?",
    "Give me three tips for keeping basil alive indoors.",
    "Explain in two sentences why the sky looks blue.",
    "Write a short polite reply declining a meeting on Friday.",
    "What is 17 times 23?",
    "Name the planets in order from the Sun.",
    "How do I boil an egg so the yolk stays soft?",
    "Translate 'good morning' into French and Spanish.",
    "Summarise what a compound interest rate means.",
    "Suggest a name for a small grey cat.",
]


def _save(name: str, data: Any) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1), encoding="utf-8")


def _ledger(job: str, seconds: float) -> None:
    record = {
        "run_id": job,
        "stage": "eval",
        "outcome": "done",
        "gpu_seconds_total": seconds,
        "device": "cuda",
        "time": time.time(),
    }
    with (ROOT / "runs" / "gpu_ledger.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


async def _one(model_id: str, flash: bool, kv: str) -> dict[str, Any]:
    e = entry(model_id)
    manager = ModelManager(Settings(root=ROOT))
    spec = dataclasses.replace(manager.server_spec(e, "gpu"), mmproj=None, flash_attention=flash, kv_type=kv)
    before = query_gpu()
    started = time.perf_counter()
    server = LlamaServer(spec)
    try:
        await server.start(timeout_s=600)
    except Exception as exc:  # noqa: BLE001  (a combination llama.cpp refuses is recorded, not fatal)
        await server.stop()
        return {"flash_attention": flash, "kv_type": kv, "error": str(exc)[:300]}
    after = query_gpu()
    engine = LlamaCppEngine(server, e.id, e.label, e.tools, e.thinking, False)
    session = Session(
        engine,
        time.perf_counter() - started,
        before.mem_used_mib if before else None,
        after.mem_used_mib if after else None,
    )
    try:
        measured = await speed.measure(session)
        g, _ = await gsm8k.run(engine, 50)
        i, _ = await ifeval.run(engine, 40)
    finally:
        await engine.close()
    return {
        "flash_attention": flash,
        "kv_type": kv,
        "speed": measured,
        "gsm8k_50": g["accuracy"],
        "ifeval_40": i["prompt_level_strict"],
    }


def settings(model_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for flash, kv in COMBOS:
        print(f"[runtime] flash attention {'on' if flash else 'off'}, KV cache {kv}", flush=True)  # noqa: T201
        rows.append(asyncio.run(_one(model_id, flash, kv)))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "speed"}), flush=True)  # noqa: T201
        _save("settings.json", {"model": model_id, "rows": rows})
    return rows


async def _app(model_id: str) -> dict[str, Any]:
    from assistant import netguard
    from assistant.chat import TurnOptions
    from assistant.services import build_services

    netguard.install()
    work = OUT / "app-work"
    shutil.rmtree(work, ignore_errors=True)
    manager = ModelManager(Settings(root=ROOT))
    services = build_services(Settings(root=ROOT, personal_dir=work), models=manager)
    rows: list[dict[str, Any]] = []
    try:
        for i, question in enumerate(QUESTIONS):
            conv = services.conversations.create(title="speed", model_id=model_id)
            sent = time.perf_counter()
            first: float | None = None
            stats: dict[str, Any] = {}
            device = None
            async for ev in services.chat.send(
                conv["id"], question, TurnOptions(model_id=model_id, max_tokens=200)
            ):
                if ev["type"] == "start":
                    device = ev["device"]
                elif ev["type"] == "text" and first is None:
                    first = time.perf_counter() - sent
                elif ev["type"] == "done":
                    stats = ev["meta"].get("stats") or {}
            rows.append(
                {
                    "question": i,
                    "cold": i == 0,
                    "device": device,
                    "first_word_s": first,
                    "engine_ttft_s": stats.get("ttft_s"),
                    "tokens_per_s": stats.get("tokens_per_s"),
                    "completion_tokens": stats.get("completion_tokens"),
                }
            )
            print(json.dumps(rows[-1]), flush=True)  # noqa: T201
    finally:
        await manager.close()
        services.db.close()
    warm = [r for r in rows if not r["cold"] and r["first_word_s"] is not None]
    firsts = [r["first_word_s"] for r in warm]
    speeds = [r["tokens_per_s"] for r in warm if r["tokens_per_s"]]
    return {
        "model": model_id,
        "network_guard": netguard.installed(),
        "cold_first_word_s": rows[0]["first_word_s"],
        "warm_first_word_p50_s": speed.percentile(firsts, 0.5),
        "warm_first_word_p95_s": speed.percentile(firsts, 0.95),
        "tokens_per_s_p50": speed.percentile(speeds, 0.5),
        "rows": rows,
    }


def table() -> str:
    lines = []
    s = OUT / "settings.json"
    if s.exists():
        data = json.loads(s.read_text(encoding="utf-8"))
        lines += [
            f"Runtime settings for {data['model']} on the GPU:",
            "",
            "| Flash attention | KV cache | VRAM after 4k prompts (MiB) | tok/s short p50 | TTFT 4k p50 (s) "
            "| GSM8K first 50 | IFEval first 40 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in data["rows"]:
            head = f"| {'on' if r['flash_attention'] else 'off'} | {r['kv_type']} "
            if "error" in r:
                lines.append(head + f"| refused: {r['error'][:60]} | | | | |")
                continue
            sp = r["speed"]
            lines.append(
                head + f"| {sp['vram_after_long_prompts_mib']:.0f} "
                f"| {sp['short']['tokens_per_s_p50']:.1f} | {sp['long']['ttft_p50_s']:.2f} "
                f"| {r['gsm8k_50']:.0%} | {r['ifeval_40']:.0%} |"
            )
    a = OUT / "app.json"
    if a.exists():
        d = json.loads(a.read_text(encoding="utf-8"))
        lines += [
            "",
            f"Through the app with the network guard on ({d['model']}, {len(d['rows'])} questions): "
            f"first word {d['cold_first_word_s']:.2f} s cold, {d['warm_first_word_p50_s']:.2f} s warm (p50), "
            f"{d['warm_first_word_p95_s']:.2f} s (p95); {d['tokens_per_s_p50']:.1f} tokens/s (p50).",
        ]
    text = "\n".join(lines) + "\n"
    (OUT / "table.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("task", choices=["settings", "app", "table"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.task == "table":
        print(table())  # noqa: T201
        return
    started = time.perf_counter()
    with GpuLock().acquire(f"runtime {args.task}", timeout=6 * 3600, ask_pause=True):
        try:
            if args.task == "settings":
                settings(args.model)
            else:
                # This process holds the GPU lock, which the app's model manager counts as its own.
                _save("app.json", asyncio.run(_app(args.model)))
        finally:
            _ledger(f"runtime-{args.task}", time.perf_counter() - started)
    print(table())  # noqa: T201


if __name__ == "__main__":
    main()
