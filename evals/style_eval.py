"""Style tuning, section 10: does the adapter bring answers closer to the writer's style, and is the model
any worse at everything else?

The same chat model is served twice, without and with the adapter (llama-server --lora). Both answer
the held-out prompts: one per topic whose files were held back from training, plus 20 every-day
questions. Each answer's Burrows' Delta from the writer's held-back notes is measured
(`assistant.style.deltas`). Both also take the shortlist's other tests: tool calls, IFEval, GSM8K and
the Hindi, Gujarati and Hinglish questions.

    python -m evals.style_eval --run runs/style/invented [--limit N]   # again, for a finished tuning run

`assistant.style_train` calls `compare` itself after training, while it holds the GPU lock.
"""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from assistant import style
from assistant.engines.base import Message
from evals import shortlist
from evals.session import ask, serve

MAX_TOKENS = 320


def score(task: str, summary: dict[str, Any], details: list[dict[str, Any]]) -> float:
    """One number per test, higher is better."""
    if task == "tools":
        return float(summary["right_tool_and_arguments"])
    if task == "ifeval":
        return float(summary["prompt_level_strict"])
    if task == "gsm8k":
        return float(summary["accuracy"])
    if task == "languages":
        return sum(bool(d["correct"]) for d in details) / max(1, len(details))
    raise ValueError(task)


def sign_off(writer: list[str]) -> str | None:
    """The writer's closing line, if at least 80% of the held-back notes end with the same one."""
    lasts = [t.strip().splitlines()[-1].strip() for t in writer if t.strip()]
    if not lasts:
        return None
    top = max(set(lasts), key=lasts.count)
    return top if lasts.count(top) >= 0.8 * len(lasts) else None


async def _side(
    model_id: str, adapter: Path | None, prompts: list[dict[str, str]], limit: int | None
) -> dict[str, Any]:
    answers: list[str] = []
    tests: dict[str, Any] = {}
    async with serve(model_id, "gpu", lora=adapter) as session:
        for p in prompts:
            reply = await ask(session.engine, [Message("user", p["prompt"])], max_tokens=MAX_TOKENS)
            answers.append(reply.text.strip())
        for name, task in shortlist.TASKS.items():
            summary, details = await task(session.engine, limit)
            tests[name] = {"score": score(name, summary, details), "summary": summary, "details": details}
    return {
        "answers": answers,
        "tests": tests,
        "load_s": session.load_s,
        "vram_loaded_mib": session.vram_loaded_mib,
    }


def compare(
    model_id: str, adapter: Path, held_out: list[style.Passage], out: Path, limit: int | None
) -> dict[str, Any]:
    prompts = style.eval_prompts(held_out)
    base = asyncio.run(_side(model_id, None, prompts, limit))
    tuned = asyncio.run(_side(model_id, adapter, prompts, limit))
    writer = [p.text for p in held_out]
    base_d, tuned_d = style.deltas(writer, [base["answers"], tuned["answers"]])
    with (out / "answers.jsonl").open("w", encoding="utf-8") as fh:
        for i, p in enumerate(prompts):
            row = {**p, "base": base["answers"][i], "tuned": tuned["answers"][i],
                   "base_delta": round(base_d[i], 4), "tuned_delta": round(tuned_d[i], 4)}  # fmt: skip
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    for side, data in (("base", base), ("tuned", tuned)):
        for name, t in data["tests"].items():
            with (out / f"{side}.{name}.jsonl").open("w", encoding="utf-8") as fh:
                fh.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in t["details"])
    closing = sign_off(writer)
    result: dict[str, Any] = {
        "prompts": len(prompts),
        "writer_notes": len(writer),
        "style_delta_base": round(sum(base_d) / len(base_d), 4),
        "style_delta_tuned": round(sum(tuned_d) / len(tuned_d), 4),
        "style_diffs": [round(t - b, 4) for b, t in zip(base_d, tuned_d, strict=True)],
        "other": {
            name: (base["tests"][name]["score"], tuned["tests"][name]["score"]) for name in base["tests"]
        },
        "limit": limit,
        "vram_loaded_mib": {"base": base["vram_loaded_mib"], "tuned": tuned["vram_loaded_mib"]},
    }
    if closing is not None:  # a habit the writer's notes share, counted for information only
        result["sign_off"] = closing
        result["sign_off_share"] = {
            side: round(sum(a.strip().endswith(closing) for a in d["answers"]) / len(prompts), 3)
            for side, d in (("base", base), ("tuned", tuned))
        }
    return result


def table(result: dict[str, Any]) -> str:
    c = result["comparison"]
    lines = [
        f"Style tuning of {result['model']}: {result['train_passages']} passages learned, "
        f"{result['held_out_passages']} held back in {result['held_out_files']} files.",
        "",
        "| Measure | Without adapter | With adapter |",
        "|---|---|---|",
        f"| Style distance from the writer (Burrows' Delta, lower is closer; {c['prompts']} prompts) "
        f"| {c['style_delta_base']:.3f} | {c['style_delta_tuned']:.3f} |",
    ]
    if "sign_off_share" in c:
        s = c["sign_off_share"]
        lines.append(f"| Answers ending with the writer's sign-off | {s['base']:.0%} | {s['tuned']:.0%} |")
    for name, (b, t) in c["other"].items():
        lines.append(f"| {name} | {b:.1%} | {t:.1%} |")
    low, high = result["style_delta_interval"]
    lines += [
        "",
        f"Change in style distance: {result['style_delta_change']:+.3f} "
        f"(95% interval {low:+.3f} to {high:+.3f}).",
        f"Decision: {'turned on' if result['turn_on'] else 'left off'}, because {result['reason']}.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    from assistant import netguard
    from forge.gpulock import GpuLock

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", type=Path, required=True, help="a style-tuning output folder")
    parser.add_argument("--samples", type=Path, help="the samples folder (default: from the run)")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    netguard.install()
    result = json.loads((args.run / "result.json").read_text(encoding="utf-8"))
    held = set(json.loads((args.run / "split.json").read_text(encoding="utf-8"))["held_out_files"])
    samples = args.samples or Path(result["samples"])
    held_out = [p for name, ps in style.read_samples(samples).items() if name in held for p in ps]
    with GpuLock().acquire("style eval", timeout=24 * 3600, ask_pause=True):
        result["comparison"] = compare(
            result["model"], args.run / "adapter.gguf", held_out, args.run, args.limit
        )
    result.update(style.decide(result["comparison"]["style_diffs"], result["comparison"]["other"]))
    (args.run / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (args.run / "table.md").write_text(table(result), encoding="utf-8")
    print(table(result))  # noqa: T201


if __name__ == "__main__":
    main()
