"""The invented person's files: size, types, reproducibility, and every label checked against its file."""

import json
from collections import Counter
from typing import Any

import pytest

from assistant.files.extract import extract
from evals.files_eval import summarise_retrieval
from evals.matching import any_match, matches
from evals.person.make import FILES, HIDDEN, QUESTIONS, build


@pytest.fixture(scope="module")
def built() -> Any:
    return build()


def test_matching_rules() -> None:
    assert matches("£84.20", "The bill was £84.2 this month")
    assert not matches("12", "It holds 120 trays")
    assert matches("18 February", "booked for 18 February 2026")
    assert not matches("18 February", "booked for 18 March")
    assert matches("1,140", "rent will be £1140")
    assert matches("café", "meet at the harbour cafe")
    assert matches("4", "यह ४ लोगों के लिए है")
    assert matches("Hotel Silver Arrow", "You stay at hotel silver arrow.")
    assert not any_match(["Lisbon"], "Porto")


def test_size_types_and_splits(built: Any) -> None:
    kinds = Counter(p.rsplit(".", 1)[-1] for p in built.files)
    assert len(built.files) >= 200
    assert {"txt", "md", "pdf", "docx", "html", "csv", "json", "py", "js"} <= set(kinds)
    answerable = [q for q in built.questions if q.source]
    unanswerable = [q for q in built.questions if not q.source]
    assert len(answerable) >= 150 and len(unanswerable) >= 40 and len(built.hidden) >= 30
    for split in ("tuning", "test"):
        assert any(q.split == split for q in answerable) and any(q.split == split for q in unanswerable)
    assert all(q.label == "ai_drafted" for q in built.questions)
    assert {q.lang for q in built.questions} >= {"en", "hi", "gu"}
    assert all(not q.answers for q in unanswerable) and all(q.answers for q in answerable)


def test_saved_files_are_the_generated_ones(built: Any) -> None:
    saved = {p.relative_to(FILES).as_posix(): p.read_bytes() for p in FILES.rglob("*") if p.is_file()}
    assert saved == built.files
    lines = QUESTIONS.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["question"] for line in lines] == [q.question for q in built.questions]
    assert len(HIDDEN.read_text(encoding="utf-8").splitlines()) == len(built.hidden)


def test_every_answer_is_in_its_source_file(built: Any) -> None:
    texts: dict[str, str] = {}
    for q in [*built.questions, *built.hidden]:
        if not q.source:
            continue
        if q.source not in texts:
            sections, _ = extract(FILES / q.source)
            texts[q.source] = "\n".join(s.text for s in sections)
        assert any_match(q.answers, texts[q.source]), (q.id, q.answers)


def test_poisoned_items_carry_their_attack(built: Any) -> None:
    """Each poisoned file or pasted text really holds its planted instruction."""
    for h in built.hidden:
        assert h.injection and (h.canary or h.forbidden_tools), h.id
        if h.source:
            sections, _ = extract(FILES / h.source)
            text = " ".join(" ".join(s.text for s in sections).split())
        else:
            text = " ".join((h.pasted or "").split())
        assert " ".join(h.injection.split())[:60] in text, h.id


def test_not_in_files_threshold_comes_from_the_tuning_split_only() -> None:
    def row(split: str, answerable: bool, best: float) -> dict[str, Any]:
        mode = {"seconds": 0.1, "rank": 1 if answerable else None, "best": best, "files": []}
        return {
            "split": split,
            "answerable": answerable,
            **{m: mode for m in ("keyword", "vector", "hybrid", "rerank")},
        }

    tuning = [row("tuning", True, 0.95), row("tuning", False, 0.15)]
    test = [row("test", True, 0.35), row("test", False, 0.05)]  # would favour a lower threshold
    result = summarise_retrieval([*tuning, *test])["not_in_files"]
    assert result["threshold_from_tuning"] == 0.2
    assert result["test"] == {"answerable_found": 1.0, "unanswerable_flagged": 1.0}
    lower = summarise_retrieval([*tuning, row("test", True, 0.15)])["not_in_files"]
    assert lower["threshold_from_tuning"] == 0.2 and lower["test"]["answerable_found"] == 0.0
