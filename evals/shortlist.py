"""Measure every shortlisted chat model: the hard gates first (memory, speed), then the quality tests.

Run:  python -m evals.shortlist [--models a,b] [--limit N] [--device gpu|cpu] [--rerun tools]
Writes runs/evals/shortlist/<model>.json (summaries), <model>.<task>.jsonl (every response) and
table.md. A model's finished tasks are kept, so a stopped run picks up where it left off. --rerun runs a
task again and keeps the earlier result as "<task>_before" (decision 26: tools after the unit fix).
"""

import argparse
import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from assistant import netguard
from assistant.catalog import entry
from assistant.engines.llamacpp import LlamaCppEngine
from assistant.models import Device
from evals import gsm8k, ifeval, languages, speed, tool_calls
from evals.session import RESULTS, serve
from forge.gpulock import GpuLock

SHORTLIST = ["qwen3.5-4b", "gemma-4-e4b", "granite-4.2-3b", "ministral-3-3b", "gpt-oss-20b"]
OUT = RESULTS / "shortlist"
MIN_TOKENS_PER_S = 20.0
VRAM_PLAN_MIB = (
    5.2e9 / 2**20
)  # section 7: at most 5.2 GB of VRAM planned (read as 10^9 bytes, the stricter reading)

Task = Callable[[LlamaCppEngine, int | None], Awaitable[tuple[dict[str, Any], list[dict[str, Any]]]]]
TASKS: dict[str, Task] = {
    "tools": tool_calls.run,
    "languages": languages.run,
    "ifeval": ifeval.run,
    "gsm8k": gsm8k.run,
}


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def gates(measured: dict[str, Any]) -> dict[str, Any]:
    vram = measured.get("vram_after_long_prompts_mib") or measured.get("vram_model_mib")
    tok_s = measured["short"]["tokens_per_s_p50"]
    return {
        "vram_mib": vram,
        "fits_vram": vram is not None and vram <= VRAM_PLAN_MIB,
        "tokens_per_s": tok_s,
        "fast_enough": tok_s is not None and tok_s >= MIN_TOKENS_PER_S,
        "context_8k": measured["long"]["prompt_tokens"] >= 3500,
    }


def keep_before(result: dict[str, Any], model_id: str, task: str) -> None:
    """Move a finished task's result aside once, so running it again keeps both."""
    tasks: dict[str, Any] = result.setdefault("tasks", {})
    if task in tasks and f"{task}_before" not in tasks:
        tasks[f"{task}_before"] = tasks.pop(task)
        old = OUT / f"{model_id}.{task}.jsonl"
        if old.exists():
            old.replace(OUT / f"{model_id}.{task}_before.jsonl")
    else:
        tasks.pop(task, None)


async def evaluate(
    model_id: str, device: Device, limit: int | None, rerun: frozenset[str] = frozenset()
) -> dict[str, Any]:
    e = entry(model_id)
    path = OUT / f"{model_id}.json"
    result: dict[str, Any] = {
        **_load(path),
        "model": model_id,
        "label": e.label,
        "device": device,
        "limit": limit,
    }
    for task in rerun:
        keep_before(result, model_id, task)
    tasks: dict[str, Any] = result.setdefault("tasks", {})
    seconds = float(result.get("seconds", 0.0))
    started = time.perf_counter()
    async with serve(model_id, device) as session:
        if "speed" not in result:
            result["speed"] = await speed.measure(session)
            result["gates"] = gates(result["speed"])
            _save(path, result)
        gate: dict[str, Any] = result["gates"]
        passed = bool(gate["fits_vram"] and gate["fast_enough"])
        if device == "gpu" and not passed:
            result["skipped_quality"] = "failed a hard gate (memory or speed), so it cannot be the default"
        else:
            for name, task in TASKS.items():
                if name in tasks:
                    continue
                summary, details = await task(session.engine, limit)
                with (OUT / f"{model_id}.{name}.jsonl").open("w", encoding="utf-8") as fh:
                    fh.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in details)
                tasks[name] = summary
                _save(path, result)
    result["seconds"] = seconds + time.perf_counter() - started
    _save(path, result)
    return result


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def _num(value: float | None, fmt: str = "{:.1f}") -> str:
    return "-" if value is None else fmt.format(value)


def table(results: list[dict[str, Any]]) -> str:
    head = (
        "| Model | VRAM (MiB) | tok/s short p50 | TTFT short p50 (s) | TTFT 4k p50 (s) | IFEval prompt | "
        "GSM8K | Right tool + args | (before the unit fix) | No-tool kept | Hindi | Gujarati | Hinglish |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    rows: list[str] = []
    for r in results:
        s, t, g = r.get("speed", {}), r.get("tasks", {}), r.get("gates", {})
        lang = t.get("languages", {})
        tools = t.get("tools", {})
        cells = [
            r["label"],
            _num(g.get("vram_mib"), "{:.0f}"),
            _num(g.get("tokens_per_s")),
            _num(s.get("short", {}).get("ttft_p50_s"), "{:.2f}"),
            _num(s.get("long", {}).get("ttft_p50_s"), "{:.2f}"),
            _pct(t.get("ifeval", {}).get("prompt_level_strict")),
            _pct(t.get("gsm8k", {}).get("accuracy")),
            _pct(tools.get("right_tool_and_arguments")),
            _pct(t.get("tools_before", {}).get("right_tool_and_arguments")),
            _pct(tools.get("no_tool_cases_without_a_call")),
            _pct(lang.get("hi", {}).get("accuracy")),
            _pct(lang.get("gu", {}).get("accuracy")),
            _pct(lang.get("hinglish", {}).get("accuracy")),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def _ledger(job: str, seconds: float) -> None:
    record = {
        "run_id": job,
        "stage": "eval",
        "outcome": "done",
        "gpu_seconds_total": seconds,
        "device": "cuda",
        "time": time.time(),
    }
    with (RESULTS.parent / "gpu_ledger.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


async def main_async(
    models: list[str], device: Device, limit: int | None, rerun: frozenset[str] = frozenset()
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for model_id in models:
        print(f"[shortlist] {model_id} on {device}", flush=True)  # noqa: T201
        results.append(await evaluate(model_id, device, limit, rerun))
        print(f"[shortlist] {model_id} done: {json.dumps(results[-1].get('gates'))}", flush=True)  # noqa: T201
    (OUT / "table.md").write_text(table([_load(OUT / f"{m}.json") for m in models]), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(SHORTLIST))
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N items of each test (smoke runs)"
    )
    parser.add_argument("--rerun", default="", help="tasks to run again, keeping the earlier result")
    args = parser.parse_args()
    netguard.install()  # evaluations need no network: refuse it outright
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    rerun = frozenset(t.strip() for t in args.rerun.split(",") if t.strip())
    if rerun - set(TASKS):
        parser.error(f"unknown task(s): {', '.join(sorted(rerun - set(TASKS)))}")
    if args.device == "cpu":
        asyncio.run(main_async(models, "cpu", args.limit, rerun))
        return
    started = time.perf_counter()
    with GpuLock().acquire("eval shortlist", timeout=6 * 3600, ask_pause=True):
        try:
            asyncio.run(main_async(models, "gpu", args.limit, rerun))
        finally:
            _ledger("eval-shortlist", time.perf_counter() - started)


if __name__ == "__main__":
    main()
