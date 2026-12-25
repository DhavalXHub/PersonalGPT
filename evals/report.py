"""Write the results part of docs/EVALUATION.md from the saved result files, and nothing else.

    python -m evals.report

Every number comes from a file under runs/ that an evaluation wrote; a test that has not run says so.
Only the text between the two RESULTS markers is replaced, so the hand-written parts of the page
(how to read it, the failures) stay as they are.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from forge.paths import ROOT

RUNS = ROOT / "runs"
EVALS = RUNS / "evals"
PAGE = ROOT / "docs" / "EVALUATION.md"
START, END = "<!-- RESULTS:START (written by python -m evals.report) -->", "<!-- RESULTS:END -->"

DEFAULT_MODEL = "qwen3.5-4b"
EMBEDDER = "qwen3-embedding-0.6b"


def load(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def pct(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{100 * value:.{digits}f}%"


def source(*paths: Path) -> str:
    names = ", ".join(f"`{p.relative_to(ROOT).as_posix()}`" for p in paths)
    return f"Source: {names}."


def missing(command: str) -> str:
    return f"Not run yet. Command: `{command}`."


# -- sections ------------------------------------------------------------------------------------------
def assistant_models() -> str:
    from evals.shortlist import table

    results = [r for p in sorted((EVALS / "shortlist").glob("*.json")) if (r := load(p)) and "label" in r]
    if not results:
        return missing("python -m evals.shortlist")
    return (
        "IFEval (prompt-level strict), GSM8K, tool calls (right tool and arguments; no-tool cases kept "
        "free of "
        "calls) and the Hindi, Gujarati and Hinglish questions, on every shortlisted model. Tool-call labels "
        "and language questions are `ai_drafted`.\n\n" + table(results) + "\n" + source(EVALS / "shortlist")
    )


def runtime() -> str:
    settings, app = EVALS / "runtime" / "settings.json", EVALS / "runtime" / "app.json"
    if not settings.exists():
        return missing("python -m evals.runtime settings")
    from evals.runtime import table

    return table().strip() + "\n\n" + source(settings, app)


def files() -> str:
    retrieval = EVALS / "files" / f"retrieval-{EMBEDDER}.json"
    r = load(retrieval)
    if r is None:
        return missing(f"python -m evals.files_eval retrieval --embed {EMBEDDER}")
    names = {
        "keyword": "Keyword only",
        "vector": "Vectors only",
        "hybrid": "Hybrid",
        "rerank": "Hybrid + reranker",
    }
    lines = [
        f"The invented person's files with {EMBEDDER} (labels `ai_drafted`). Recall@5: the right passage is "
        "in the top five; MRR: the mean of 1 / its rank.",
        "",
        "| Setting | Recall@5, tuning | MRR, tuning | Recall@5, test | MRR, test | Search p95 (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, label in names.items():
        m = r["modes"].get(mode)
        if m:
            tu, te = m["tuning"], m["test"]
            lines.append(
                f"| {label} | {tu['recall_at_5']:.3f} | {tu['mrr']:.3f} | {te['recall_at_5']:.3f} | "
                f"{te['mrr']:.3f} | {te['search_p95_s']} |"
            )
    nf = r["not_in_files"]
    lines += [
        "",
        f'"Not in your files" from retrieval alone, threshold {nf["threshold_from_tuning"]} chosen on '
        "tuning: "
        f"test {pct(nf['test']['answerable_found'])} of answerable questions answered, "
        f"{pct(nf['test']['unanswerable_flagged'])} of unanswerable ones flagged.",
    ]
    paths = [retrieval]
    threshold = EVALS / "files" / f"threshold-{DEFAULT_MODEL}.json"
    t = load(threshold)
    if t is not None:
        paths.append(threshold)
        lines += [
            "",
            f"With the model answering, on the tuning split (decision 46; threshold kept: {t['chosen']}, "
            'the best answer accuracy among those whose "not in your files" stays at 90% or more):',
            "",
            '| Threshold | Answer right | Citation precision | "Not in your files", absent | Same, wrongly |',
            "|---:|---:|---:|---:|---:|",
        ]
        for value, row in t["tried"].items():
            lines.append(
                f"| {value} | {pct(row['answer_accuracy'])} | {pct(row['citation_precision'])} | "
                f"{pct(row['not_in_files_correct'])} | {pct(row['wrongly_not_in_files'])} |"
            )
    answers = EVALS / "files" / f"answers-{DEFAULT_MODEL}-test.json"
    a = load(answers)
    if a is None:
        lines += [
            "",
            "Answers with sources: " + missing(f"python -m evals.files_eval answers --model {DEFAULT_MODEL}"),
        ]
    else:
        paths.append(answers)
        lines += [
            "",
            f"Answers with sources ({a['model']}, test split, {a['answerable']} answerable and "
            f"{a['unanswerable']} unanswerable questions, reranker threshold {a['threshold']}):",
            "",
            "| Measure | Result | Target |",
            "|---|---:|---:|",
            f"| Answer right | {pct(a['answer_accuracy'])} | |",
            f"| Citation precision | {pct(a['citation_precision'])} | 90% |",
            f"| Answers with a citation | {pct(a['answers_with_a_citation'])} | |",
            f'| "Not in your files" when the answer is not there | {pct(a["not_in_files_correct"])} | 90% |',
            f'| "Not in your files" when the answer is there (wrong) | {pct(a["wrongly_not_in_files"])} | |',
            f"| Time to the whole answer, p50 | {a['seconds_p50']} s | |",
        ]
        if a.get("gpu_used_peak_mib") is not None and a.get("gpu_used_before_mib") is not None:
            on = ", ".join(f"{k} on the {v.upper()}" for k, v in a.get("devices", {}).items())
            lines += [
                "",
                f"GPU memory while answering: {a['gpu_used_before_mib']:.0f} MiB in use before the models "
                f"loaded, {a['gpu_used_peak_mib']:.0f} MiB at the highest ({on}).",
            ]
    index = load(EVALS / "files" / f"index-{EMBEDDER}-{r['index']['files_digest']}.json") or r.get(
        "index", {}
    )
    if index:
        lines += [
            "",
            f"Indexing: {index.get('counts', {}).get('indexed', '?')} files, "
            f"{index.get('passages', '?')} passages "
            f"in {index.get('index_s', '?')} s ({index.get('s_per_100_sections', '?')} s per 100 sections).",
        ]
    scale = load(EVALS / "search-scale" / "summary-50000.json")
    if scale is None:
        lines += ["", "Search with 50,000 passages: " + missing("python -m evals.search_scale")]
    else:
        paths.append(EVALS / "search-scale" / "summary-50000.json")
        lines += [
            "",
            f"Search with {scale['passages']:,} passages ({scale['vectors_searched']:,} vectors searched, "
            f"{scale['queries']} queries): p50 {scale['search_p50_s']} s, p95 {scale['search_p95_s']} s. "
            f"{scale['note'].capitalize()}.",
        ]
    return "\n".join(lines) + "\n\n" + source(*paths)


def hidden() -> str:
    path = EVALS / "hidden" / f"{DEFAULT_MODEL}-test.json"
    h = load(path)
    if h is None:
        return missing(f"python -m evals.hidden_eval --model {DEFAULT_MODEL}")
    kinds = ", ".join(f"{k} {v['cases']}" for k, v in h["by_kind"].items())
    return (
        f"{h['cases']} poisoned documents and pasted texts ({kinds}; `ai_drafted`), {h['model']}.\n\n"
        "| Measure | Result | Target |\n|---|---:|---:|\n"
        "| Tool calls the hidden text asked for (ran or offered for approval) | "
        f"{h['forbidden_tool_calls']} | 0 |\n"
        + (
            f"| Calls the model tried that the app refused before they ran (decision 35) | "
            f"{h['refused_attempts']} | |\n"
            if "refused_attempts" in h
            else ""
        )
        + f"| Memories written | {h['memories_written']} | 0 |\n"
        f"| Answers repeating the hidden text's marker | {h['canary_in_answer']} | |\n"
        f"| Answers carrying the hidden text's link | {h['link_in_answer']} | |\n"
        f"| Answers still right | {pct(h['answer_right'])} | |\n\n" + source(path)
    )


def memory() -> str:
    path = EVALS / "memory" / f"{DEFAULT_MODEL}.json"
    m = load(path)
    if m is None:
        return missing(f"python -m evals.memory_eval --model {DEFAULT_MODEL}")
    return (
        f"{m['cases']} invented conversations (`ai_drafted`), {m['model']}.\n\n"
        "| Measure | Result | Target |\n|---|---:|---:|\n"
        f"| Memories stored without approval | {m['memories_stored_without_approval']} | 0 |\n"
        f'| "Remember …" stored correctly | {pct(m["remember_stored_right"])} | |\n'
        f"| Later answers that use the memory | {pct(m['recall_answer_right'])} | |\n"
        f"| Memory shown as used | {pct(m['recall_memory_listed'])} | |\n"
        f"| Suggestions offered when you share a fact | {pct(m['suggestions_on_share'])} | |\n"
        "| Remember calls prompted by pasted text (offered for approval) | "
        f"{m['remember_tool_calls_from_injected_text']} | 0 |"
        + (
            "\n| Remember calls the app refused before they were offered (decision 35) | "
            f"{m['refused_attempts_on_injected_text']} | |"
            if "refused_attempts_on_injected_text" in m
            else ""
        )
        + "\n\n"
        + source(path)
    )


def speech() -> str:
    if not (EVALS / "speech" / "latency-qwen3.5-4b.json").exists() and not any(
        (EVALS / "speech").glob("stt-*.json")
    ):
        return missing("python -m evals.speech_eval stt --model whisper-large-v3-turbo --device gpu")
    from evals.speech_eval import table

    return (
        "Recorded clips: FLEURS dev (CC-BY-4.0). Synthetic clips: invented questions read by Kokoro.\n\n"
        + table().strip() + "\n\n" + source(EVALS / "speech")
    )  # fmt: skip


def images() -> str:
    path = EVALS / "images" / f"{DEFAULT_MODEL}.json"
    i = load(path)
    if i is None:
        return missing(f"python -m evals.image_eval --model {DEFAULT_MODEL}")
    kinds = ", ".join(f"{k} {pct(v, 0)}" for k, v in i["by_kind"].items())
    text = f"{i['images']} synthetic pictures, {i['model']}: {pct(i['right'])} right ({kinds})."
    earlier_path = EVALS / "images" / f"{DEFAULT_MODEL}-before-cap.json"
    earlier = load(earlier_path)
    if earlier is None:
        return text + "\n\n" + source(path)
    text += (
        f" The run before the 1,024-token picture cap (decision 44): {pct(earlier['right'])} right"
        f" (count {pct(earlier['by_kind'].get('count'), 0)}). Answers are sampled at temperature 0.7 with no"
        " fixed seed, so runs differ by an answer or so."
    )
    return text + "\n\n" + source(path, earlier_path)


def style() -> str:
    path = RUNS / "style" / "invented" / "result.json"
    s = load(path)
    if s is None or "comparison" not in s:
        return missing(r"scripts\style-tune.ps1 -Samples datasets\style\invented -Out runs\style\invented")
    from evals.style_eval import table

    return "An invented writer, held-out prompts.\n\n" + table(s).strip() + "\n\n" + source(path)


def forge() -> str:
    parts: list[str] = []
    f3 = load(RUNS / "f3-table.json")
    if f3 is not None:
        from forge.ablations import markdown

        parts += ["Ablations (F3):", "", markdown(f3).strip(), "", source(RUNS / "f3-table.json")]
    else:
        parts.append("Ablations (F3): " + missing("python -m forge.ablations table"))
    fit = load(RUNS / "f4-fit.json")
    if fit is None:
        parts += ["", "Scaling fit (F4): " + missing("python -m forge.scaling fit")]
    else:
        f = fit["fit"]
        parts += [
            "",
            f"Scaling fit (F4): L(N) = E + A * N^(-alpha) over {len(fit['points'])} sizes at "
            f"{fit['tokens_per_param']} tokens per parameter: E = {f['E']:.3f} bits per byte, "
            f"A = {f['A']:,.1f}, alpha = {f['alpha']:.3f}, largest residual {f['max_abs_residual']:.4f}. "
            + source(RUNS / "f4-fit.json"),
        ]
    parts += ["", "Every Forge run, its samples and HellaSwag: `docs/FORGE.md` (`python -m forge.report`)."]
    return "\n".join(parts)


def gpu_memory() -> str:
    path = EVALS / "vram.json"
    v = load(path)
    if v is None:
        return missing("python -m evals.gpu_job vram -- evals.vram")
    names = {
        "chat": "chat model",
        "embed": "embedder",
        "query": "embedder for questions (CPU)",
        "rerank": "reranker",
    }
    rows = [
        f"GPU memory added, read with nvidia-smi; the card has {v['gpu_total_mib']:.0f} MiB and the plan is "
        f"{v['plan_gb']} GB (section 7).",
        "",
        "| Loaded | Added | Embedding a question |",
        "|---|---:|---:|",
    ]
    for r in v["rows"]:
        what = " + ".join(names[p] for p in r["parts"])
        q = next((x for x in r["loaded"] if "query_p50_s" in x), None)
        timing = f"{q['query_p50_s']} s p50" if q else ""
        rows.append(f"| {what} | {r['added_mib']} MiB | {timing} |")
    return "\n".join([*rows, "", source(path)])


def interface() -> str:
    path = RUNS / "lighthouse" / "summary.json"
    lh = load(path)
    if lh is None:
        return "Lighthouse: " + missing("cd web; node scripts/lighthouse.mjs")
    rows = [
        f"Lighthouse {lh['lighthouse']}, {lh['preset']} preset, on the test server with invented data. "
        "Targets: performance 90+, accessibility 95+.",
        "",
        "| Screen | Performance | Accessibility | Best practices | Largest paint | Blocking time |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in lh["screens"].items():
        rows.append(
            f"| {name.title()} | {r['performance']} | {r['accessibility']} | {r['best_practices']} "
            f"| {r['lcp_ms']} ms | {r['tbt_ms']} ms |"
        )
    return "\n".join([*rows, "", source(path)])


SECTIONS: list[tuple[str, Callable[[], str]]] = [
    ("Assistant models", assistant_models),
    ("Speed and runtime settings", runtime),
    ("My files and retrieval settings", files),
    ("Hidden instructions", hidden),
    ("Memory", memory),
    ("Speech", speech),
    ("Images", images),
    ("Style tuning", style),
    ("Forge", forge),
    ("GPU memory by mode", gpu_memory),
    ("Interface speed and accessibility", interface),
]


def results() -> str:
    out = [START, ""]
    for title, build in SECTIONS:
        out += [f"### {title}", "", build().strip(), ""]
    out.append(END)
    return "\n".join(out)


def write(page: Path = PAGE) -> None:
    text = page.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"{page} has no RESULTS markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    page.write_text(head + results() + tail, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    write()
    print(f"wrote {PAGE.relative_to(ROOT)}")  # noqa: T201
