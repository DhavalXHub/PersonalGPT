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


def test_a_page_without_markers_is_refused(tmp_path: Path, empty_runs: Path) -> None:
    p = tmp_path / "EVALUATION.md"
    p.write_text("# Evaluation\n")
    with pytest.raises(SystemExit):
        report.write(p)
