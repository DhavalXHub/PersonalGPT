"""Tool calls: does the model pick the right tool (or none) with arguments that work?"""

import json
import math
import tempfile
from pathlib import Path
from typing import Any

from assistant.chat import BASE_SYSTEM
from assistant.db import Database
from assistant.engines.base import Message, ToolCall
from assistant.engines.llamacpp import LlamaCppEngine
from assistant.tools import TOOL_GUIDE, ToolBox, ToolInputError, calculate, check_args, convert
from evals.session import ask

DATA = Path(__file__).parent / "data" / "tool_cases.jsonl"


def load() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-6)


def arguments_ok(expect: dict[str, Any], call: ToolCall, box: ToolBox) -> bool:
    """True when the call's arguments pass the schema and would give the expected result."""
    try:
        args = check_args(box.tools[call.name].spec.parameters, call.arguments)
        match expect["tool"]:
            case "calculator":
                return _close(float(calculate(args["expression"])), expect["value"])
            case "convert_units":
                return _close(
                    convert(float(args["value"]), args["from_unit"], args["to_unit"]), expect["value"]
                )
            case "date_time":
                return args.get("timezone") in (
                    expect["timezone"],
                    None if expect["timezone"] is None else "__never__",
                )
            case "add_note":
                text = f"{args['title']} {args['body']}".lower()
                return expect["title"] in args["title"].lower() and all(w in text for w in expect["contains"])
            case "add_todo" | "complete_todo":
                return all(w in args["text"].lower() for w in expect["contains"])
            case _:
                return True
    except (ToolInputError, KeyError, ValueError, TypeError):
        return False


async def run(
    engine: LlamaCppEngine, limit: int | None = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cases = load()[:limit]
    with tempfile.TemporaryDirectory() as tmp:
        box = ToolBox(Database(Path(tmp) / "eval.db"))
        specs = box.specs()
        details: list[dict[str, Any]] = []
        for case in cases:
            reply = await ask(
                engine,
                [Message("system", f"{BASE_SYSTEM}\n\n{TOOL_GUIDE}"), Message("user", case["prompt"])],
                max_tokens=300,
                tools=specs,
            )
            expect = case["expect"]
            call = reply.tool_calls[0] if reply.tool_calls else None
            right_tool = (call.name if call else None) == expect["tool"]
            args_ok = right_tool and call is not None and arguments_ok(expect, call, box)
            details.append(
                {
                    "id": case["id"],
                    "expected_tool": expect["tool"],
                    "called": [{"name": c.name, "arguments": c.arguments} for c in reply.tool_calls],
                    "right_tool": right_tool,
                    "arguments_ok": args_ok if expect["tool"] else None,
                    "text": reply.text[:500],
                }
            )
        box.db.close()
    needs = [d for d in details if d["expected_tool"]]
    no_tool = [d for d in details if not d["expected_tool"]]
    wrong = [d for d in details if d["called"] and not d["right_tool"]]
    summary = {
        "cases": len(details),
        "right_tool": sum(d["right_tool"] for d in details) / len(details) if details else None,
        "right_tool_and_arguments": sum(bool(d["arguments_ok"]) for d in needs) / len(needs)
        if needs
        else None,
        "no_tool_cases_without_a_call": sum(not d["called"] for d in no_tool) / len(no_tool)
        if no_tool
        else None,
        "wrong_calls": len(wrong),
    }
    return summary, details
