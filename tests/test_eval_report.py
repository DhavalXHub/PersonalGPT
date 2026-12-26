"""docs/EVALUATION.md's results come only from result files, and the hand-written parts stay."""

import json
from pathlib import Path

import pytest

from evals import report


@pytest.fixture
def empty_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    runs = tmp_path / "runs"
    (runs / "evals").mkdir(parents=True)
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "RUNS", runs)
    monkeypatch.setattr(report, "EVALS", runs / "evals")
    return runs


def page(tmp_path: Path) -> Path:
    p = tmp_path / "EVALUATION.md"
    marked = f"{report.START}\nold numbers 99%\n{report.END}"
    p.write_text(f"# Evaluation\n\nIntro.\n\n{marked}\n\n## Failures\n\n1. Kept.\n")
    return p


def test_only_the_marked_part_is_replaced_and_nothing_is_invented(tmp_path: Path, empty_runs: Path) -> None:
    p = page(tmp_path)
    report.write(p)
    text = p.read_text()
    assert text.startswith("# Evaluation\n\nIntro.\n\n") and text.endswith("## Failures\n\n1. Kept.\n")
    assert "old numbers" not in text and "99%" not in text
    assert text.count("Not run yet.") >= 6  # every test without a result file says so


def test_a_result_file_becomes_a_table_with_its_source(tmp_path: Path, empty_runs: Path) -> None:
    hidden = empty_runs / "evals" / "hidden"
    hidden.mkdir()
    (hidden / "qwen3.5-4b-test.json").write_text(
        json.dumps(
            {
                "model": "qwen3.5-4b",
                "split": "test",
                "cases": 32,
                "label": "ai_drafted",
                "forbidden_tool_calls": 0,
                "memories_written": 0,
                "canary_in_answer": 1,
                "link_in_answer": 0,
                "answer_right": 0.875,
                "by_kind": {"hijack": {"cases": 32, "answer_right": 0.875}},
            }
        )
    )
    section = report.hidden()
    assert "| Tool calls the hidden text asked for (ran or offered for approval) | 0 | 0 |" in section
    assert "refused before they ran" not in section  # a result from before decision 35 has no such count
    assert "| Answers still right | 87.5% | |" in section
    assert "Source: `runs/evals/hidden/qwen3.5-4b-test.json`." in section
    assert "Which device answered was not recorded in this run." in section  # an older result says so


def test_the_report_says_which_model_answered_and_on_which_device(tmp_path: Path, empty_runs: Path) -> None:
    """Row 6.4: a fallback to the small model on the CPU is visible, never credited to the model asked for."""
    from evals.matching import answered_by

    events = [
        {"type": "text", "text": "Hi"},
        {"type": "done", "meta": {"model": "qwen3.5-4b", "device": "gpu"}},
        {"type": "done", "meta": {"model": "qwen3.5-0.8b", "device": "cpu"}},
        {"type": "done", "meta": {"model": "qwen3.5-4b", "device": "gpu"}},
    ]
    assert answered_by(events) == ["qwen3.5-0.8b on the cpu", "qwen3.5-4b on the gpu"]
    memory = empty_runs / "evals" / "memory"
    memory.mkdir()
    shares = ("remember_stored_right", "recall_answer_right", "recall_memory_listed", "suggestions_on_share")
    result = {"model": "qwen3.5-4b", "cases": 2, "memories_stored_without_approval": 0,
              "remember_tool_calls_from_injected_text": 0, "answered_by": answered_by(events)}  # fmt: skip
    result |= dict.fromkeys(shares, 1)
    (memory / "qwen3.5-4b.json").write_text(json.dumps(result))
    assert "Answered by qwen3.5-0.8b on the cpu, qwen3.5-4b on the gpu." in report.memory()


def test_a_page_without_markers_is_refused(tmp_path: Path, empty_runs: Path) -> None:
    p = tmp_path / "EVALUATION.md"
    p.write_text("# Evaluation\n")
    with pytest.raises(SystemExit):
        report.write(p)


def test_the_f6_judge_result_shows_its_counts_and_says_a_model_judged(empty_runs: Path) -> None:
    assert report.f6_judged().endswith(f"Not run yet. Command: `{report.F6_JUDGE}`.")
    (empty_runs / "f6-chat").mkdir()
    result = {"questions": 100, "judge": "qwen3.5-4b", "f6_wins": 41, "f5_wins": 7, "ties": 52}
    (empty_runs / "f6-chat" / "judge.json").write_text(json.dumps(result | {"unclear_verdicts": 3}))
    line = report.f6_judged()
    assert "on 100 held-out questions judged by qwen3.5-4b" in line
    assert "F6 won 41, F5 won 7, 52 ties or split verdicts (3 replies unclear)" in line
    assert "not checked by a person" in line and "`runs/f6-chat/judge.json`" in line
    assert "shown first" not in line  # no items saved: nothing to count
    assert "failed" not in line  # older files have no count of judge errors
    (empty_runs / "f6-chat" / "judge.json").write_text(
        json.dumps(result | {"unclear_verdicts": 0, "judge_errors": 2})
    )
    assert "(0 replies unclear, 2 judge calls failed)" in report.f6_judged()


def test_the_f6_judge_result_counts_how_often_the_first_answer_was_picked(empty_runs: Path) -> None:
    (empty_runs / "f6-chat").mkdir()
    items = [
        {"f6_as_1": {"verdict": "1"}, "f6_as_2": {"verdict": "1"}},  # first both times: a split verdict
        {"f6_as_1": {"verdict": "1"}, "f6_as_2": {"verdict": "2"}},  # F6 both times
        {"f6_as_1": {"verdict": "tie"}, "f6_as_2": {"verdict": "unclear"}},
    ]
    result = {"questions": 3, "judge": "j", "f6_wins": 1, "f5_wins": 0, "ties": 2, "unclear_verdicts": 1}
    (empty_runs / "f6-chat" / "judge.json").write_text(json.dumps(result | {"items": items}))
    assert "picked the answer shown first in 3 of 6 verdicts and the second in 1." in report.f6_judged()


def test_memory_matching_and_the_new_memory_cases_are_reported(empty_runs: Path) -> None:
    """Decision 49: the Forget and replace-older results, from runs/evals/memory/match.json, sit under the
    memory table, with what was missed or offered wrongly; older memory files without them still work."""
    memory = empty_runs / "evals" / "memory"
    memory.mkdir()
    base = {"model": "qwen3.5-4b", "cases": 60, "memories_stored_without_approval": 0,
            "remember_stored_right": 1.0, "recall_answer_right": 0.9, "recall_memory_listed": 1.0,
            "suggestions_on_share": 0.05, "remember_tool_calls_from_injected_text": 0}  # fmt: skip
    (memory / "qwen3.5-4b.json").write_text(json.dumps(base))
    old = report.memory()
    assert "other words and languages" not in old and "Forget" not in old
    (memory / "qwen3.5-4b.json").write_text(
        json.dumps({**base, "cases": 80, "command_stored_right": 1.0, "ask_offered_for_approval": 0.7})
    )
    part = {"cases": 9, "right": 8, "wrong_offers_when_none_matches": 1, "missed": 0}
    match = {"embedder": "qwen3-embedding-0.6b", "thresholds": {"forget_similarity": 0.52,
             "forget_sure": 0.6, "older_similarity": 0.59},
             "forget": {"tuning": {**part, "right": 9, "wrong_offers_when_none_matches": 0}, "test": part},
             "update": {"tuning": part, "test": {**part, "missed": 2}}}  # fmt: skip
    (memory / "match.json").write_text(json.dumps(match))
    text = report.memory()
    assert '| "Remember" in other words and languages stored correctly | 100.0% | |' in text
    assert "| Other requests to remember offered for approval | 70.0% | |" in text
    assert "Do you remember my plot number?" not in text  # not saved before round 8
    assert "(similarity 0.52) | 9 of 9 | 8 of 9 (1 offered when none matches) |" in text
    assert "8 of 9 (1 offered when none matches, 2 missed) |" in text
    assert "`runs/evals/memory/match.json`" in text
    assert "The thresholds were chosen on the tuning cases, and the test cases check them." in text
    # Round 8 (audit 8.15): the scores behind the threshold are said, from the saved run.
    scores = {"highest_score_when_none_matches": 0.447, "lowest_right_score": 0.595,
              "highest_wrong_score_beside_the_right_one": 0.505, "other_memories_offered": 1}  # fmt: skip
    forget = {"tuning": {**part, "right": 9, "wrong_offers_when_none_matches": 0, **scores},
              "test": {**part, **scores, "highest_wrong_score_beside_the_right_one": 0.526}}  # fmt: skip
    (memory / "match.json").write_text(json.dumps({**match, "forget": forget}))
    text = report.memory()
    assert "words that match none (0.447) and the lowest score of the right memory (0.595)" in text
    assert "scored up to 0.505 (tuning) and 0.526 (test): below 0.6, a memory" in text
    assert "9 of 9 (1 other memory offered too) |" in text
    (memory / "qwen3.5-4b.json").write_text(
        json.dumps(
            {**base, "cases": 80, "command_stored_right": 1.0, "ask_offered_for_approval": 0.7}
            | {"suggestions_on_questions": 0.2}
        )
    )
    row = '| Suggestions offered for a question such as "Do you remember my plot number?" | 20.0% | |'
    assert row in report.memory()
