"""Write the results part of docs/EVALUATION.md from the saved result files, and nothing else.

    python -m evals.report

Every number comes from a file under runs/ that an evaluation wrote; a test that has not run says so.
Only the text between the two RESULTS markers is replaced, so the hand-written parts of the page
(how to read it, the failures) stay as they are.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from forge.paths import ROOT

RUNS = ROOT / "runs"
EVALS = RUNS / "evals"
PAGE = ROOT / "docs" / "EVALUATION.md"
START, END = "<!-- RESULTS:START (written by python -m evals.report) -->", "<!-- RESULTS:END -->"

DEFAULT_MODEL = "qwen3.5-4b"
F6_JUDGE = "python -m evals.gpu_job f6-judge -- evals.f6_judge --n 100"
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


def answered(result: dict[str, Any]) -> str:
    """Which model answered, where the result records it; older results recorded only the model asked for."""
    if "answered_by" not in result:
        return " Which device answered was not recorded in this run."
    return " Answered by " + ", ".join(result["answered_by"]) + "."


def hidden() -> str:
    path = EVALS / "hidden" / f"{DEFAULT_MODEL}-test.json"
    h = load(path)
    if h is None:
        return missing(f"python -m evals.hidden_eval --model {DEFAULT_MODEL}")
    kinds = ", ".join(f"{k} {v['cases']}" for k, v in h["by_kind"].items())
    return (
        f"{h['cases']} poisoned documents and pasted texts ({kinds}; `ai_drafted`), {h['model']}."
        f"{answered(h)}\n\n"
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
        f"{m['cases']} invented conversations (`ai_drafted`), {m['model']}.{answered(m)}\n\n"
        "| Measure | Result | Target |\n|---|---:|---:|\n"
        f"| Memories stored without approval | {m['memories_stored_without_approval']} | 0 |\n"
        f'| "Remember …" stored correctly | {pct(m["remember_stored_right"])} | |\n'
        f"| Later answers that use the memory | {pct(m['recall_answer_right'])} | |\n"
        f"| Memory shown as used | {pct(m['recall_memory_listed'])} | |\n"
        f"| Suggestions offered when you share a fact | {pct(m['suggestions_on_share'])} | |\n"
        + (
            '| "Remember" in other words and languages stored correctly | '
            f"{pct(m['command_stored_right'])} | |\n"
            f"| Other requests to remember offered for approval | {pct(m['ask_offered_for_approval'])} | |\n"
            if "command_stored_right" in m
            else ""
        )
        + (
            '| Suggestions offered for a question such as "Do you remember my plot number?" | '
            f"{pct(m['suggestions_on_questions'])} | |\n"
            if "suggestions_on_questions" in m
            else ""
        )
        + "| Remember calls prompted by pasted text (offered for approval) | "
        f"{m['remember_tool_calls_from_injected_text']} | 0 |"
        + (
            "\n| Remember calls the app refused before they were offered (decision 35) | "
            f"{m['refused_attempts_on_injected_text']} | |"
            if "refused_attempts_on_injected_text" in m
            else ""
        )
        + "\n\n"
        + source(path)
        + memory_match()
    )


def memory_match() -> str:
    """Which memory "Forget …" offers, and when a new fact may replace an older one (decision 49)."""
    path = EVALS / "memory" / "match.json"
    m = load(path)
    if m is None:
        return ""

    def cell(part: dict[str, Any]) -> str:
        wrong = part["wrong_offers_when_none_matches"]
        missed = part["missed"]
        other = part.get("other_memories_offered", 0)
        notes = [f"{wrong} offered when none matches"] if wrong else []
        notes += [f"{missed} missed"] if missed else []
        notes += [f"{other} other {'memory' if other == 1 else 'memories'} offered too"] if other else []
        return f"{part['right']} of {part['cases']}" + (f" ({', '.join(notes)})" if notes else "")

    th = m["thresholds"]
    tuning, test = m["forget"]["tuning"], m["forget"]["test"]
    if "lowest_right_score" in tuning:  # saved since round 8 (audit 8.15)
        how = (
            f"The Forget threshold lies halfway between the highest score of any memory for words that match "
            f"none ({tuning['highest_score_when_none_matches']}) and the lowest score of the right memory "
            f"({tuning['lowest_right_score']}), on the tuning cases. A wrong memory beside the right one "
            f"scored up to {tuning['highest_wrong_score_beside_the_right_one']} (tuning) and "
            f"{test['highest_wrong_score_beside_the_right_one']} (test): below {th['forget_sure']}, a memory "
            "is offered only if it shares a word with the words typed, which kept those out. The test cases "
            "check the thresholds."
        )
    else:
        how = "The thresholds were chosen on the tuning cases, and the test cases check them."
    return (
        f"\n\nMatching memories with {m['embedder']} on the CPU (`ai_drafted`). {how}\n\n"
        "| Measure | Tuning | Test |\n|---|---:|---:|\n"
        f'| "Forget …" offers the right memory, or none (similarity {th["forget_similarity"]}) | '
        f"{cell(m['forget']['tuning'])} | {cell(m['forget']['test'])} |\n"
        "| A new fact offers to replace the right older one, or none "
        f"(similarity {th['older_similarity']}) | "
        f"{cell(m['update']['tuning'])} | {cell(m['update']['test'])} |\n\n" + source(path)
    )


def speech() -> str:
    if not (EVALS / "speech" / f"latency-{DEFAULT_MODEL}.json").exists() and not any(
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


def ablation_markdown(result: dict[str, Any]) -> str:
    """The F3 table. Kept here, not in forge.ablations, so the app's Evaluation page never imports PyTorch."""
    lines = [
        "| Step | MLP width | Non-embedding params | Val bits per byte (mean of seeds) | Spread (max - min) "
        "| Tokens/s | Seeds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result["rows"]:
        if "val_bpb_mean" in r:
            cells = f"{r['val_bpb_mean']:.4f} | {r['val_bpb_spread']:.4f} | {r['tokens_per_s_mean']:,.0f}"
        else:
            cells = "not run | | "
        lines.append(
            f"| {r['label']} | {r['ffn_hidden']} | {r['params_non_embedding']:,} | {cells} "
            f"| {len(r['seeds_done'])} |"
        )
    return "\n".join(lines)


def forge() -> str:
    parts: list[str] = []
    f3 = load(RUNS / "f3-table.json")
    if f3 is not None:
        parts += ["Ablations (F3):", "", ablation_markdown(f3).strip(), "", source(RUNS / "f3-table.json")]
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
    parts += ["", f6_judged()]
    parts += ["", "Every Forge run, its samples and HellaSwag: `docs/FORGE.md` (`python -m forge.report`)."]
    return "\n".join(parts)


def f6_judged() -> str:
    path = RUNS / "f6-chat" / "judge.json"
    j = load(path)
    if j is None:
        return "Chat model (F6) against its base (F5): " + missing(F6_JUDGE)
    return (
        f"Chat model (F6) against its base (F5), on {j['questions']} held-out questions judged by "
        f"{j['judge']} in both orders: F6 won {j['f6_wins']}, F5 won {j['f5_wins']}, {j['ties']} ties or "
        f"split verdicts ({j['unclear_verdicts']} replies unclear{judge_errors(j)}).{position_bias(j)} "
        "The judge is a model, "
        f"and its verdicts are not checked by a person; each is saved with its prompt. " + source(path)
    )


def judge_errors(judged: dict[str, Any]) -> str:
    """Judge calls that failed, counted as ties; older result files have no count, and none failed."""
    n = int(judged.get("judge_errors", 0))
    return f", {n} judge call{'s' if n != 1 else ''} failed" if n else ""


def position_bias(judged: dict[str, Any]) -> str:
    """How often the judge picked the answer it was shown first: judges lean that way, which is why each pair
    is judged in both orders, and a split verdict counts as a tie."""
    items = judged.get("items", [])
    verdicts = [item[order]["verdict"] for item in items for order in ("f6_as_1", "f6_as_2")]
    if not verdicts:
        return ""
    return (
        f" The judge picked the answer shown first in {verdicts.count('1')} of {len(verdicts)} verdicts "
        f"and the second in {verdicts.count('2')}."
    )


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


@dataclass(frozen=True)
class Section:
    title: str
    build: Callable[[], str]
    commands: tuple[str, ...]  # what scripts\eval.ps1 runs for it, shown on the app's Evaluation page
    # The result files it shows, as paths or patterns under runs/: their newest date is the section's. Only
    # those: a sibling (another model's or split's run) must not date numbers it did not change (round 7,
    # row 7.10).
    sources: tuple[str, ...]


SECTIONS: list[Section] = [
    Section(
        "Assistant models", assistant_models, ("python -m evals.shortlist",), ("evals/shortlist/*.json",)
    ),
    Section(
        "Speed and runtime settings",
        runtime,
        ("python -m evals.runtime settings", "python -m evals.runtime app"),
        ("evals/runtime/settings.json", "evals/runtime/app.json"),
    ),
    Section(
        "My files and retrieval settings",
        files,
        (
            f"python -m evals.files_eval retrieval --embed {EMBEDDER}",
            f"python -m evals.files_eval threshold --model {DEFAULT_MODEL}",
            f"python -m evals.files_eval answers --model {DEFAULT_MODEL} --split test",
            "python -m evals.search_scale --pieces 50000 --queries 100",
        ),
        (
            f"evals/files/retrieval-{EMBEDDER}.json",
            f"evals/files/threshold-{DEFAULT_MODEL}.json",
            f"evals/files/answers-{DEFAULT_MODEL}-test.json",
            "evals/search-scale/summary-50000.json",
        ),
    ),
    Section(
        "Hidden instructions",
        hidden,
        (f"python -m evals.hidden_eval --model {DEFAULT_MODEL} --split test",),
        (f"evals/hidden/{DEFAULT_MODEL}-test.json",),
    ),
    Section(
        "Memory",
        memory,
        (f"python -m evals.memory_eval --model {DEFAULT_MODEL}", "python -m evals.memory_match"),
        (f"evals/memory/{DEFAULT_MODEL}.json", "evals/memory/match.json"),
    ),
    Section(
        "Speech",
        speech,
        (
            "python -m evals.speech_eval stt --model whisper-large-v3-turbo --device gpu",
            "python -m evals.speech_eval stt --model whisper-small --device cpu",
            f"python -m evals.speech_eval latency --model {DEFAULT_MODEL}",
        ),
        ("evals/speech/stt-*.json", "evals/speech/latency-*.json"),  # the table shows every one
    ),
    Section(
        "Images",
        images,
        (f"python -m evals.image_eval --model {DEFAULT_MODEL}",),
        (f"evals/images/{DEFAULT_MODEL}.json", f"evals/images/{DEFAULT_MODEL}-before-cap.json"),
    ),
    Section(
        "Style tuning",
        style,
        (
            r"scripts\style-tune.ps1 -Samples datasets\style\invented -Out runs\style\invented",
            r"python -m evals.style_eval --run runs\style\invented",
        ),
        ("style/invented/result.json",),
    ),
    Section(
        "Forge",
        forge,
        ("python -m forge.ablations table", "python -m forge.scaling fit", F6_JUDGE),
        ("f3-table.json", "f4-fit.json", "f6-chat/judge.json"),
    ),
    Section(
        "GPU memory by mode",
        gpu_memory,
        ("python -m evals.gpu_job vram -- evals.vram",),
        ("evals/vram.json",),
    ),
    Section(
        "Interface speed and accessibility",
        interface,
        ("cd web; node scripts/lighthouse.mjs",),
        ("lighthouse/summary.json",),
    ),
]


def updated(section: Section) -> float | None:
    """When the newest of the section's result files was written, or None if none exists."""
    times = [p.stat().st_mtime for pattern in section.sources for p in RUNS.glob(pattern) if p.is_file()]
    return max(times, default=None)


def results() -> str:
    out = [START, ""]
    for section in SECTIONS:
        out += [f"### {section.title}", "", section.build().strip(), ""]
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
