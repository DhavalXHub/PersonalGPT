"""Tools the model may call, each with a strict JSON schema.

Read-only tools run at once. Tools that change anything (notes, to-dos) never run directly: they
create a pending action that the browser shows word for word, and only an approval runs it.
There is no shell tool. File tools (search, read) are added in Phase 5 by the files extension.
"""

import ast
import datetime as dt
import json
import math
import operator
import zoneinfo
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from assistant.chat import ToolOutcome, TurnContext
from assistant.db import Database, new_id, now
from assistant.engines.base import ToolCall, ToolSpec

MAX_EXPRESSION = 200
MAX_POWER = 10_000
MAX_ROUND_DIGITS = 308  # the range of a float
MAX_RESULT_BITS = 10_000  # about 3,000 digits: a power is refused before it is worked out if larger


class ToolInputError(ValueError):
    pass


# -- strict argument checking ----------------------------------------------------------------------
def check_args(schema: dict[str, Any], raw: str | dict[str, Any]) -> dict[str, Any]:
    """Validate arguments against our small schema subset: object, required, string, number, integer,
    boolean, enum, maxLength. Unknown keys are refused."""
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as exc:
        raise ToolInputError(f"arguments are not valid JSON: {exc.msg}") from None
    if not isinstance(args, dict):
        raise ToolInputError("arguments must be a JSON object")
    props: dict[str, Any] = schema.get("properties", {})
    extra = set(args) - set(props)
    if extra:
        raise ToolInputError(f"unknown argument(s): {', '.join(sorted(extra))}")
    for name in schema.get("required", []):
        if name not in args:
            raise ToolInputError(f"missing argument: {name}")
    for name, value in args.items():
        spec = props[name]
        kind = spec.get("type")
        ok = {
            "string": isinstance(value, str),
            "number": isinstance(value, int | float) and not isinstance(value, bool),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "boolean": isinstance(value, bool),
        }.get(kind, False)
        if not ok:
            raise ToolInputError(f"{name} must be a {kind}")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolInputError(f"{name} must be one of {', '.join(map(str, spec['enum']))}")
        if isinstance(value, str) and len(value) > spec.get("maxLength", 10_000):
            raise ToolInputError(f"{name} is too long")
    return args


# -- calculator ------------------------------------------------------------------------------------
_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _round(number: float, ndigits: int | None = None) -> float | int:
    # round(1, -10**8) works out 10**(10**8) first and would stall every request for minutes.
    if ndigits is not None and abs(ndigits) > MAX_ROUND_DIGITS:
        raise ToolInputError(f"round to at most {MAX_ROUND_DIGITS} digits")
    return round(number, ndigits)


_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": _round,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def calculate(expression: str) -> float | int:
    """Evaluate arithmetic without eval(): a whitelist walk over the syntax tree."""
    if len(expression) > MAX_EXPRESSION:
        raise ToolInputError("expression is too long")
    try:
        tree = ast.parse(expression.replace("^", "**"), mode="eval")
    except SyntaxError:
        raise ToolInputError("not an arithmetic expression") from None

    def walk(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int | float)
            and not isinstance(node.value, bool)
        ):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow):
                if abs(right) > MAX_POWER:
                    raise ToolInputError("exponent too large")
                # Nested powers such as (9**9999)**9999 would run for minutes and stall every request.
                if (
                    isinstance(left, int)
                    and isinstance(right, int)
                    and left.bit_length() * right > MAX_RESULT_BITS
                ):
                    raise ToolInputError("the result would be too large to show")
            return _BINARY[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS
            and not node.keywords
        ):
            return _FUNCS[node.func.id](*[walk(a) for a in node.args])
        raise ToolInputError("only numbers, + - * / // % ^, brackets and simple functions are allowed")

    try:
        result = walk(tree)
    except (ZeroDivisionError, OverflowError, ValueError, TypeError) as exc:  # TypeError: wrong arguments
        raise ToolInputError(str(exc) or type(exc).__name__) from None
    if isinstance(result, complex):
        raise ToolInputError("the result is not a real number")
    return result


# -- units -----------------------------------------------------------------------------------------
_UNITS: dict[str, tuple[str, float]] = {
    # length (metres)
    "mm": ("length", 0.001), "cm": ("length", 0.01), "m": ("length", 1.0), "km": ("length", 1000.0),
    "in": ("length", 0.0254), "ft": ("length", 0.3048), "yd": ("length", 0.9144), "mi": ("length", 1609.344),
    # mass (kilograms)
    "mg": ("mass", 1e-6), "g": ("mass", 0.001), "kg": ("mass", 1.0), "t": ("mass", 1000.0),
    "oz": ("mass", 0.028349523125), "lb": ("mass", 0.45359237),
    # volume (litres)
    "ml": ("volume", 0.001), "l": ("volume", 1.0), "tsp": ("volume", 0.00492892159375),
    "tbsp": ("volume", 0.01478676478125), "cup": ("volume", 0.2365882365), "gal": ("volume", 3.785411784),
    # time (seconds)
    "s": ("time", 1.0), "min": ("time", 60.0), "h": ("time", 3600.0), "day": ("time", 86400.0),
    "week": ("time", 604800.0),
    # data (bytes)
    "b": ("data", 1.0), "kb": ("data", 1e3), "mb": ("data", 1e6), "gb": ("data", 1e9), "tb": ("data", 1e12),
    "kib": ("data", 1024.0), "mib": ("data", 1024.0**2), "gib": ("data", 1024.0**3),
    # speed (metres per second)
    "m/s": ("speed", 1.0), "km/h": ("speed", 1 / 3.6), "mph": ("speed", 0.44704),
    # area (square metres)
    "m2": ("area", 1.0), "km2": ("area", 1e6), "ft2": ("area", 0.09290304), "acre": ("area", 4046.8564224),
    "hectare": ("area", 10000.0),
}  # fmt: skip
_TEMPS = {"c", "f", "k"}
# Names models and people write for the codes above. "ton" is left out: it means different masses.
_NAMES: dict[str, tuple[str, ...]] = {
    "mm": ("millimetre", "millimeter"), "cm": ("centimetre", "centimeter"), "m": ("metre", "meter"),
    "km": ("kilometre", "kilometer", "kms"), "in": ("inch", "inches"), "ft": ("foot", "feet"),
    "yd": ("yard",), "mi": ("mile",), "mg": ("milligram",), "g": ("gram",),
    "kg": ("kilogram", "kilo", "kgs"), "t": ("tonne", "metric ton"), "oz": ("ounce",),
    "lb": ("pound", "lbs"), "ml": ("millilitre", "milliliter"), "l": ("litre", "liter"),
    "tsp": ("teaspoon",), "tbsp": ("tablespoon",), "cup": ("cup",), "gal": ("gallon",),
    "s": ("second", "sec"), "min": ("minute", "mins"), "h": ("hour", "hr", "hrs"), "day": ("day",),
    "week": ("week",), "b": ("byte",), "kb": ("kilobyte",), "mb": ("megabyte",), "gb": ("gigabyte",),
    "tb": ("terabyte",), "kib": ("kibibyte",), "mib": ("mebibyte",), "gib": ("gibibyte",),
    "m/s": ("metre per second", "meter per second", "metres per second", "meters per second", "mps"),
    "km/h": ("kph", "kmh", "kmph", "kilometre per hour", "kilometer per hour", "kilometres per hour",
             "kilometers per hour"),
    "mph": ("mile per hour", "miles per hour"),
    "m2": ("m²", "sq m", "square metre", "square meter"), "km2": ("km²", "sq km", "square kilometre",
    "square kilometer"), "ft2": ("ft²", "sq ft", "square foot", "square feet"), "acre": ("acre",),
    "hectare": ("ha", "hectare"), "c": ("celsius", "centigrade"), "f": ("fahrenheit",), "k": ("kelvin",),
}  # fmt: skip
_ALIASES: dict[str, str] = {}
for _code, _names in _NAMES.items():
    for _name in _names:
        _ALIASES[_name] = _code
        if not _name.endswith(("s", "feet", "inches", "²")) and " per " not in _name:
            _ALIASES[_name + "s"] = _code  # plurals: miles, litres, acres


def unit_code(unit: str) -> str:
    """The unit's code from a code or a name: "Miles" -> "mi", "degrees Fahrenheit" -> "f"."""
    text = " ".join(unit.strip().lower().replace("°", " ").split())
    text = text.removeprefix("degrees ").removeprefix("degree ").strip()
    if text in _UNITS or text in _TEMPS:
        return text
    return _ALIASES.get(text, text)


def convert(value: float, source: str, target: str) -> float:
    a, b = unit_code(source), unit_code(target)
    if a in _TEMPS and b in _TEMPS:
        kelvin = {"c": value + 273.15, "f": (value - 32) * 5 / 9 + 273.15, "k": value}[a]
        return {"c": kelvin - 273.15, "f": (kelvin - 273.15) * 9 / 5 + 32, "k": kelvin}[b]
    if a not in _UNITS or b not in _UNITS:
        unknown = a if a not in _UNITS else b
        raise ToolInputError(f"unknown unit {unknown!r}")
    if _UNITS[a][0] != _UNITS[b][0]:
        raise ToolInputError(f"cannot convert {_UNITS[a][0]} to {_UNITS[b][0]}")
    return value * _UNITS[a][1] / _UNITS[b][1]


# -- the registry ----------------------------------------------------------------------------------
UNIT_HELP = "A unit code or name, for example km, mi, kg, lb, l, cup, acre, hectare, c or f"
TOOL_GUIDE = (
    "Tools: use the calculator for any arithmetic beyond the trivial, convert_units for unit "
    "conversions and date_time for the current date or time; never work these out in your head. "
    "Use the notes and to-do tools only when the user asks to save, list or complete something. "
    "When no tool is needed, answer directly."
)


@dataclass(frozen=True)
class Tool:
    spec: ToolSpec
    side_effect: bool
    run: Callable[[dict[str, Any]], str]
    describe: Callable[[dict[str, Any]], str] | None = None  # the exact action shown for approval


def _schema(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


class ToolBox:
    """The built-in tools plus pending-action handling. It is also a chat extension."""

    def __init__(self, db: Database, clock: Callable[[], dt.datetime] | None = None) -> None:
        self.db = db
        self.clock = clock or (lambda: dt.datetime.now().astimezone())
        self.tools: dict[str, Tool] = {}
        self._register_builtins()

    def add(self, tool: Tool) -> None:
        self.tools[tool.spec.name] = tool

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self.tools.values()]

    # chat extension -------------------------------------------------------------------------------
    async def prepare(self, ctx: TurnContext) -> None:
        ctx.tools.extend(self.specs())
        ctx.system_notes.append(TOOL_GUIDE)

    async def run_tool(self, call: ToolCall, ctx: TurnContext) -> ToolOutcome | None:
        tool = self.tools.get(call.name)
        if tool is None:
            return None
        try:
            args = check_args(tool.spec.parameters, call.arguments)
            if tool.side_effect:
                assert tool.describe is not None
                action = self.propose(ctx.conversation["id"], call.name, args, tool.describe(args))
                event = {"type": "approval", "action": action}
                text = f"The action '{action['summary']}' is waiting for the user's approval. It has not run."
                return ToolOutcome(text, event, stop_turn=True)
            result = tool.run(args)
        except (ValueError, ArithmeticError) as exc:  # bad input, including ToolInputError: the model is told
            reason = str(exc) or type(exc).__name__
            return ToolOutcome(
                f"Error: {reason}", {"type": "tool", "name": call.name, "status": "error", "error": reason}
            )
        return ToolOutcome(
            result, {"type": "tool", "name": call.name, "status": "ok", "arguments": args, "result": result}
        )

    # pending actions ------------------------------------------------------------------------------
    def propose(self, cid: str | None, kind: str, args: dict[str, Any], summary: str) -> dict[str, Any]:
        aid = new_id()
        payload = json.dumps({"arguments": args, "summary": summary})
        self.db.execute(
            "INSERT INTO pending_actions(id, conversation_id, kind, payload, created) VALUES (?, ?, ?, ?, ?)",
            (aid, cid, kind, payload, now()),
        )
        return {"id": aid, "kind": kind, "arguments": args, "summary": summary, "status": "pending"}

    def pending(self, cid: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM pending_actions WHERE status = 'pending'"
        rows = self.db.all(
            sql + (" AND conversation_id = ?" if cid else "") + " ORDER BY created", (cid,) if cid else ()
        )
        return [self._action(r) for r in rows]

    def decide(self, action_id: str, approve: bool) -> dict[str, Any]:
        row = self.db.one("SELECT * FROM pending_actions WHERE id = ?", (action_id,))
        if row is None or row["status"] != "pending":
            raise KeyError(action_id)
        action = self._action(row)
        result = None
        if approve:
            tool = self.tools.get(row["kind"])
            if tool is None:
                raise KeyError(row["kind"])
            result = tool.run(action["arguments"])
        status = "approved" if approve else "declined"
        self.db.execute(
            "UPDATE pending_actions SET status = ?, decided = ? WHERE id = ?", (status, now(), action_id)
        )
        return {**action, "status": status, "result": result}

    @staticmethod
    def _action(row: dict[str, Any]) -> dict[str, Any]:
        payload = json.loads(row["payload"])
        return {
            "id": row["id"],
            "kind": row["kind"],
            "arguments": payload["arguments"],
            "summary": payload["summary"],
            "status": row["status"],
            "conversation_id": row["conversation_id"],
        }

    # built-ins ------------------------------------------------------------------------------------
    def _register_builtins(self) -> None:
        self.add(
            Tool(
                ToolSpec(
                    "calculator",
                    "Evaluate an arithmetic expression exactly. Use it for any calculation.",
                    _schema({"expression": {"type": "string", "maxLength": MAX_EXPRESSION}}, ["expression"]),
                ),
                False,
                lambda a: _number(calculate(a["expression"])),
            )
        )
        self.add(
            Tool(
                ToolSpec(
                    "date_time",
                    "Get the current local date and time, or the time in another IANA time zone.",
                    _schema({"timezone": {"type": "string", "maxLength": 64}}, []),
                ),
                False,
                self._date_time,
            )
        )
        self.add(
            Tool(
                ToolSpec(
                    "convert_units",
                    "Convert a value between units of length, mass, volume, time, data, speed, area "
                    "or temperature.",
                    _schema(
                        {
                            "value": {"type": "number"},
                            "from_unit": {"type": "string", "maxLength": 32, "description": UNIT_HELP},
                            "to_unit": {"type": "string", "maxLength": 32, "description": UNIT_HELP},
                        },
                        ["value", "from_unit", "to_unit"],
                    ),
                ),
                False,
                self._convert,
            )
        )
        self.add(
            Tool(
                ToolSpec(
                    "list_notes_and_todos",
                    "List the user's saved notes and to-dos.",
                    _schema({}, []),
                ),
                False,
                lambda _a: self._list_notes(),
            )
        )
        self.add(
            Tool(
                ToolSpec(
                    "add_note",
                    "Save a note. The user must approve before it is saved.",
                    _schema(
                        {
                            "title": {"type": "string", "maxLength": 200},
                            "body": {"type": "string", "maxLength": 5000},
                        },
                        ["title", "body"],
                    ),
                ),
                True,
                self._add_note,
                lambda a: f"Save a note titled \u201c{a['title']}\u201d: {a['body']}",
            )
        )
        self.add(
            Tool(
                ToolSpec(
                    "add_todo",
                    "Add an item to the user's to-do list. The user must approve first.",
                    _schema({"text": {"type": "string", "maxLength": 500}}, ["text"]),
                ),
                True,
                self._add_todo,
                lambda a: f"Add a to-do: {a['text']}",
            )
        )
        self.add(
            Tool(
                ToolSpec(
                    "complete_todo",
                    "Mark a to-do as done, by its exact text. The user must approve first.",
                    _schema({"text": {"type": "string", "maxLength": 500}}, ["text"]),
                ),
                True,
                self._complete_todo,
                lambda a: f"Mark the to-do \u201c{a['text']}\u201d as done",
            )
        )

    @staticmethod
    def _convert(args: dict[str, Any]) -> str:
        result = convert(float(args["value"]), args["from_unit"], args["to_unit"])
        return f"{args['value']} {args['from_unit']} = {_number(result)} {args['to_unit']}"

    def _date_time(self, args: dict[str, Any]) -> str:
        current = self.clock()
        if args.get("timezone"):
            try:
                current = current.astimezone(zoneinfo.ZoneInfo(args["timezone"]))
            except (zoneinfo.ZoneInfoNotFoundError, ValueError):
                raise ToolInputError(f"unknown time zone {args['timezone']!r}") from None
        return current.strftime("%A %d %B %Y, %H:%M (%Z, UTC%z)")

    def _list_notes(self) -> str:
        notes = self.db.all("SELECT title, body FROM notes ORDER BY updated DESC LIMIT 50")
        todos = self.db.all("SELECT text, done FROM todos ORDER BY created LIMIT 100")
        lines = ["Notes:"] + ([f"- {n['title']}: {n['body']}" for n in notes] or ["- none"])
        lines += ["To-dos:"] + ([f"- [{'x' if t['done'] else ' '}] {t['text']}" for t in todos] or ["- none"])
        return "\n".join(lines)

    def _add_note(self, args: dict[str, Any]) -> str:
        t = now()
        self.db.execute(
            "INSERT INTO notes(id, title, body, created, updated) VALUES (?, ?, ?, ?, ?)",
            (new_id(), args["title"], args["body"], t, t),
        )
        return f"Saved the note \u201c{args['title']}\u201d."

    def _add_todo(self, args: dict[str, Any]) -> str:
        self.db.execute(
            "INSERT INTO todos(id, text, created) VALUES (?, ?, ?)", (new_id(), args["text"], now())
        )
        return f"Added the to-do \u201c{args['text']}\u201d."

    def _complete_todo(self, args: dict[str, Any]) -> str:
        changed = self.db.execute("UPDATE todos SET done = 1 WHERE text = ? AND done = 0", (args["text"],))
        return "Marked it as done." if changed else "No open to-do has exactly that text."


def _number(value: float | int) -> str:
    if isinstance(value, int) and value.bit_length() > MAX_RESULT_BITS:
        raise ToolInputError("the result would be too large to show")  # long products of big numbers
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)
