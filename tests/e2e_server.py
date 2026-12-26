"""The real backend and interface with a scripted mock model and invented data, for browser tests.

Run from the repository root: python -m tests.e2e_server --port 8799 [--fresh]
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
import time
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from assistant import netguard
from assistant.app import create_app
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
from assistant.services import Services, build_services
from evals import report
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
        cite = "" if "uncited" in last_user.lower() else " [1]"  # a model that forgets to cite
        return MockReply(f"Your files say: {first}{cite}")
    if "say nothing" in last_user.lower():  # a model that finishes without writing (round 7, 7.2)
        return MockReply("")
    if "long answer" in last_user.lower():  # streams for about six seconds, to stop or leave midway
        steps = " ".join(f"Step {i}: water the beans at the roots." for i in range(1, 31))
        return MockReply(steps, delay_s=0.05)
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


FORGE_TEXT = (
    "Mira kept a small garden behind the library. Every spring she planted beans, basil and sunflowers. "
    "The sunflowers grew taller than the fence, and the bees came from two streets away. "
) * 4


def seed_results(settings: Settings) -> None:
    """One invented result file (made-up numbers), so the Evaluation page has a table to draw."""
    summary = settings.runs / "lighthouse" / "summary.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    screen = {"performance": 90, "accessibility": 100, "best_practices": 100, "lcp_ms": 1000, "tbt_ms": 0}
    result = {"lighthouse": "invented", "preset": "desktop", "screens": {"ask": screen}}
    summary.write_text(json.dumps(result))


def seed_forge(settings: Settings) -> None:
    """Two invented training runs with made-up curves (labelled as such) and a tiny untrained model, so the
    studio has something to draw. No GPU, no real training."""
    import math

    import torch

    from forge.model import GPT, ModelConfig
    from forge.tokenizer import Tokenizer, count_chunks

    tok = Tokenizer.train(count_chunks([FORGE_TEXT]), vocab_size=300)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size, block_size=64, n_layer=2, n_head=4, n_kv_head=2, d_model=32, ffn_hidden=64
    )
    configs = settings.root / "forge" / "configs" / "demo"
    configs.mkdir(parents=True)
    for n, (run_id, scale, state) in enumerate((("demo-small", 1.0, "done"), ("demo-wide", 0.85, "paused"))):
        run = settings.runs / run_id
        (run / "ckpt").mkdir(parents=True)
        tok.save(run / "tokenizer.json")
        config = {
            "run_id": run_id,
            "stage": "DEMO",
            "tokenizer": str(run / "tokenizer.json"),
            "model": cfg.to_dict(),
            "max_steps": 1200,
            "batch_size": 8,
            "lr": 1e-3,
            "seed": n,
            "notes": "Invented curves for browser tests, not a real run.",
        }
        (run / "config.json").write_text(json.dumps(config))
        (configs / f"{run_id}.json").write_text(json.dumps(config))
        torch.manual_seed(n)
        torch.save({"model": GPT(cfg).state_dict(), "config": config}, run / "ckpt" / "best.pt")
        last = 1200 if state == "done" else 800
        loss = 0.0
        with (run / "train.jsonl").open("w") as fh:
            for step in range(10, last + 1, 10):
                loss = scale * (4.5 * math.exp(-step / 300) + 1.6) + 0.05 * math.sin(step / 7)
                fh.write(
                    json.dumps(
                        {
                            "step": step,
                            "loss": loss,
                            "tokens_per_s": 48000 + 900 * math.sin(step / 50),
                            "gpu_temp_c": 68 + int(4 * math.sin(step / 200)),
                        }
                    )
                    + "\n"
                )
        with (run / "metrics.jsonl").open("w") as fh:
            for step in range(100, last + 1, 100):
                fh.write(
                    json.dumps({"step": step, "val_bpb": scale * (2.2 * math.exp(-step / 350) + 0.9)}) + "\n"
                )
        (run / "samples.jsonl").write_text(
            json.dumps({"step": last, "prompt": "Mira", "text": "Mira planted beans"}) + "\n"
        )
        status = {
            "run_id": run_id,
            "stage": "DEMO",
            "state": state,
            "step": last,
            "max_steps": 1200,
            "loss": loss,
            "tokens_per_s": 48000.0,
            "eta_s": 0.0,
            "gpu_temp_c": 68,
            "updated": 0.0,
        }
        (run / "status.json").write_text(json.dumps(status))


# Each server's invented data lives here, on the project's drive. Playwright ends the server by killing it,
# which skips the cleanup below, so a start also removes folders that earlier servers left (row 4.28).
TEMP_ROOT = ROOT / ".cache" / "e2e"
LEFTOVER_AGE_S = 6 * 3600  # older than any server still running


def clean_leftovers(base: Path = TEMP_ROOT, now: float | None = None) -> None:
    now = time.time() if now is None else now
    for old in base.glob("pgpt-e2e-*"):
        if old.is_dir() and now - old.stat().st_mtime > LEFTOVER_AGE_S:
            shutil.rmtree(old, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--fresh", action="store_true", help="no conversations or runs: the first start")
    args = parser.parse_args()
    netguard.install()
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    clean_leftovers()
    tmp = Path(tempfile.mkdtemp(prefix="pgpt-e2e-", dir=TEMP_ROOT))
    try:
        for model_id in ("qwen3.5-4b", "qwen3.5-0.8b", "gemma-4-e4b"):
            path = entry(model_id).path(tmp / "models")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"GGUF")
        (tmp / "runs").mkdir()
        settings = DemoSettings(root=tmp, port=args.port, personal_dir=tmp / "personal")
        report.ROOT, report.RUNS, report.EVALS = tmp, settings.runs, settings.runs / "evals"  # the test runs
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
        if not args.fresh:
            seed(services)
            seed_forge(settings)
            seed_results(settings)
        app = create_app(services)
        logging.getLogger("uvicorn.access").disabled = True
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, log_level="warning")
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
