"""F6's plan and its judge: how many steps, what the config holds, and how verdicts are read and counted."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from evals.f6_judge import held_out, judged, outcome, verdict
from evals.session import Reply
from forge.f6 import config_for, steps_for
from forge.prepare.chat import is_val

BASE = json.loads((Path(__file__).resolve().parents[1] / "forge" / "configs" / "f5.json").read_text())


def test_the_plan_makes_one_pass_unless_the_budget_ends_first() -> None:
    assert steps_for(train_tokens=1_000_000, tokens_per_step=1000, tokens_per_s=1e6, hours=1.0) == 1000
    assert steps_for(train_tokens=10**12, tokens_per_step=1000, tokens_per_s=100.0, hours=1.0) == 360
    assert steps_for(train_tokens=10, tokens_per_step=1000, tokens_per_s=100.0, hours=1.0) == 1


def test_f6_starts_from_f5_with_f5s_model_and_learns_only_the_assistants_words() -> None:
    cfg = config_for(BASE, 500, "notes")
    assert cfg["stage"] == "F6"
    assert cfg["model"] == BASE["model"] and cfg["tokenizer"] == BASE["tokenizer"]
    assert cfg["init_from"] == "runs/f5-fineweb-edu/ckpt/best.pt"
    assert cfg["train_mask"].endswith("train.mask.bin") and cfg["val_mask"].endswith("val.mask.bin")
    assert cfg["batch_size"] * cfg["grad_accum"] == BASE["batch_size"] * BASE["grad_accum"]
    assert cfg["lr"] < BASE["lr"] and cfg["max_steps"] == 500 and cfg["sample_interval"] == 0


def test_judge_replies_are_read_strictly() -> None:
    assert [verdict(t) for t in ("1", " 2.", "**Tie**", "tie, both are fine")] == ["1", "2", "tie", "tie"]
    assert [verdict(t) for t in ("", "Answer 1", "3", "Both")] == ["unclear"] * 4


def test_a_failed_judge_call_is_an_error_not_an_unclear_reply() -> None:
    """Round 7, 7.3: a failure the engine reported was read as an empty reply, so as 'unclear'."""
    assert judged(Reply(text="1")) == {"reply": "1", "verdict": "1"}
    failed = judged(Reply(finish="error", error="llama-server: out of memory"))
    assert failed == {"reply": "", "verdict": "error", "error": "llama-server: out of memory"}
    assert outcome("error", "2") == "tie"


def test_a_model_wins_only_when_it_wins_in_both_orders() -> None:
    assert outcome("1", "2") == "f6"
    assert outcome("2", "1") == "f5"
    for first, second in (("1", "1"), ("2", "2"), ("tie", "2"), ("1", "unclear"), ("tie", "tie")):
        assert outcome(first, second) == "tie"


def test_held_out_questions_come_only_from_the_validation_split(tmp_path: Path) -> None:
    rows = []
    for i in range(3000):
        rows.append(
            {
                "messages": [
                    {"role": "user", "content": f"Question {i}?"},
                    {"role": "assistant", "content": f"A{i}"},
                ]
            }
        )
    rows.append({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]})
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "train-00000-of-00001.parquet")
    expected = [r for r in rows[:3000] if is_val([(m["role"], m["content"]) for m in r["messages"]])]
    assert len(expected) >= 3  # about 1 in 200
    found = held_out(3, raw=tmp_path)
    assert [f["question"] for f in found] == [r["messages"][0]["content"] for r in expected[:3]]
    assert all(f["reference"].startswith("A") for f in found)
