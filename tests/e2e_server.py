"""The real backend and interface with a scripted mock model and invented data, for browser tests.

Run from the repository root: python -m tests.e2e_server --port 8799
Everything is stored in a fresh temporary folder that is deleted on exit. Nothing here reads
personal/ or loads a model. The person, Mira, and her garden are invented.
"""

import argparse
import contextlib
import json
import logging
import re
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from assistant import netguard
from assistant.app import Services, build_services, create_app
from assistant.catalog import entry
from assistant.config import ROOT, Settings
from assistant.engines.base import Engine, Message, ToolCall, ToolSpec
from assistant.engines.mock import (
    HashEmbedder,
    MockEngine,
    MockReply,
    MockSpeaker,
    MockTranscriber,
    OverlapReranker,
)
from assistant.models import ModelManager
from forge.gpulock import GpuLock


class DemoSettings(Settings):
    """Models and runs in a temporary folder, the interface from this checkout."""

    @property
    def web_dist(self) -> Path:
        return ROOT / "web" / "dist"

    @property
    def demo_files(self) -> Path:
        return ROOT / "evals" / "person" / "files"


BEANS = (
    "Runner beans climb because their stems **twine**: the growing tip circles until it touches "
    "something, then wraps around it.\n\n"
    "A support helps in three ways:\n\n"
    "- it lifts the leaves into the light, away from slugs;\n"
    "- air moves between the plants, so leaves dry quickly after rain;\n"
    "- the pods hang straight and are easy to pick.\n\n"
    "Canes about 2.4 m tall, tied in a row or a wigwam, are enough for most gardens."
)
THINKING = "The question is about why runner beans need support. Twining stems, light, air, picking."


def title_for(text: str) -> str:
    words = re.findall(r"[A-Za-z]+", text)[:4]
    return " ".join(words).capitalize() or "New conversation"


def script(messages: Sequence[Message], tools: Sequence[ToolSpec]) -> MockReply:
    last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
    last = messages[-1] if messages else None
    if last_user.startswith("Write a title"):
        return MockReply(title_for(last_user.rsplit("\n", 1)[-1]))
    if last_user.startswith("Summarise"):
        return MockReply("Earlier, Mira asked about her beans.")
    if last is not None and last.role == "tool":
        result = re.sub(r"</?tool_result[^>]*>", "", last.content).strip()
        if "approval" in result:
            return MockReply("I have asked for your approval before adding it.")
        return MockReply(f"The answer is **{result}**.")
    names = {t.name for t in tools}
    if "%" in last_user and "calculator" in names:
        numbers = re.findall(r"\d[\d,]*(?:\.\d+)?", last_user)
        if len(numbers) >= 2:
            pct, base = numbers[0].replace(",", ""), numbers[1].replace(",", "")
            return MockReply(
                tool_calls=(
                    ToolCall("c1", "calculator", json.dumps({"expression": f"{pct} / 100 * {base}"})),
                )
            )
    if "to-do" in last_user.lower() and "add_todo" in names:
        item = last_user.split(":", 1)[-1].strip().rstrip(".") or last_user
        return MockReply(tool_calls=(ToolCall("t1", "add_todo", json.dumps({"text": item})),))
    passage = re.search(r'<document n="1"[^>]*>\s*(.+?)\s*</document>', last_user, re.DOTALL)
    if passage:
        first = re.split(r"(?<=[.!?])\s", " ".join(passage.group(1).split()), maxsplit=1)[0]
        return MockReply(f"Your files say: {first} [1]")
    if "bean" in last_user.lower():
        return MockReply(BEANS, thinking=THINKING)
    return MockReply(
        f"You asked: {last_user.strip()}\n\nThis is the test model, so it only repeats the question."
    )


class Demo:
    def __init__(self) -> None:
        self.engines: list[MockEngine] = []

    async def factory(self, _model_id: str, _device: str) -> Engine:
        engine = MockEngine(script, delay_s=0.01, chunk_words=2)
        self.engines.append(engine)
        return engine


def seed(services: Services) -> None:
    conv, personas = services.conversations, services.personas
    personas.create(
        "Garden helper", "You help Mira plan her vegetable garden. Prefer short, practical answers."
    )
    history = [
        (
            "Seed order for spring",
            "Which seeds should I order before March?",
            "Order runner beans, chard and two kinds of lettuce.",
        ),
        (
            "Shed shelf measurements",
            "The shelf is 1.2 m wide. How many 30 cm trays fit?",
            "Four trays fit side by side.",
        ),
        (
            "Compost too wet",
            "My compost smells sour. What should I add?",
            "Add dry brown material such as torn cardboard.",
        ),
    ]
    for title, question, answer in history:
        c = conv.create(title=title)
        conv.add_message(c["id"], "user", question)
        conv.add_message(
            c["id"],
            "assistant",
            answer,
            meta={"model": "mock", "model_label": "Mock (tests)", "device": "cpu"},
        )
    pinned = conv.create(title="Watering rota with Asha")
    conv.add_message(pinned["id"], "user", "Asha waters on Tuesdays. Who covers Fridays?")
    conv.add_message(
        pinned["id"],
        "assistant",
        "You agreed to cover Fridays yourself.",
        meta={"model_label": "Mock (tests)"},
    )
    conv.update(pinned["id"], pinned=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8799)
    args = parser.parse_args()
    netguard.install()
    tmp = Path(tempfile.mkdtemp(prefix="pgpt-e2e-"))
    try:
        for model_id in ("qwen3.5-4b", "qwen3.5-0.8b", "gemma-4-e4b"):
            path = entry(model_id).path(tmp / "models")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"GGUF")
        (tmp / "runs").mkdir()
        settings = DemoSettings(root=tmp, port=args.port, personal_dir=tmp / "personal")
        demo = Demo()
        manager = ModelManager(
            settings,
            factory=demo.factory,
            lock=GpuLock(settings.runs),
            embedder=HashEmbedder(),
            reranker=OverlapReranker(),
            transcriber=MockTranscriber("Why do runner beans need support?"),
            speaker=MockSpeaker(),
        )
        services = build_services(settings, models=manager)
        seed(services)
        app = create_app(services)
        logging.getLogger("uvicorn.access").disabled = True
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning")
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
