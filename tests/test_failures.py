"""Phase 9 failure tests: what the app does when a model is missing, damaged or crashes, when the GPU is
short, when the window closes mid-answer, when two tabs ask at once, and with huge files and folders.

Training on battery, overheating and a nearly full disk are in tests/test_guard.py; a crashing file
reader is in tests/test_files.py.
"""

import asyncio
import dataclasses
import json
import os
import time
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from assistant.chat import BUSY, MAX_TOOL_STEPS, NO_ANSWER, TurnOptions
from assistant.config import Settings
from assistant.engines.base import (
    Done,
    Engine,
    Event,
    GenerationParams,
    Message,
    TextDelta,
    ToolCall,
    ToolSpec,
)
from assistant.engines.mock import MockEngine, MockReply
from assistant.models import ModelManager
from assistant.services import Services, build_services
from forge.gpulock import GpuLock
from tests.test_app import World, app_settings
from tests.test_file_index import make_index


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return app_settings(tmp_path)


def services_with(settings: Settings, factory: Any) -> Services:
    return build_services(
        settings, models=ModelManager(settings, factory=factory, lock=GpuLock(settings.runs))
    )


async def collect(stream: AsyncIterator[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event async for event in stream]


def text_of(events: list[dict[str, Any]]) -> str:
    return "".join(e["text"] for e in events if e["type"] == "text")


@dataclass
class CrashingEngine(MockEngine):
    """Streams a few words, then the connection to its server breaks, as when llama-server dies."""

    crash_after: int = 2

    async def chat(
        self, messages: Sequence[Message], params: GenerationParams, tools: Sequence[ToolSpec] = ()
    ) -> AsyncIterator[Event]:
        for i, word in enumerate(["Runner", " beans", " twine", " around"]):
            if i == self.crash_after:
                raise httpx.RemoteProtocolError("server disconnected without sending a response")
            yield TextDelta(word)


class Factory:
    """Builds engines and counts them. `broken` devices fail to load (a damaged file, a full GPU)."""

    def __init__(self, broken: Sequence[str] = (), crash: bool = False) -> None:
        self.broken, self.crash, self.made = set(broken), crash, []  # type: ignore[var-annotated]

    async def __call__(self, model_id: str, device: str) -> Engine:
        if device in self.broken:
            raise RuntimeError(f"llama-server exited with code 1 while loading {model_id}")
        engine: MockEngine
        if self.crash and not self.made:
            engine = CrashingEngine()
        else:
            engine = MockEngine(lambda messages, tools: MockReply("Twining stems need something to climb."))
        self.made.append((model_id, device))
        return engine


def test_a_missing_model_says_how_to_get_it(settings: Settings) -> None:
    s = services_with(settings, Factory())
    cid = s.conversations.create(model_id="gemma-4-e4b")["id"]  # in the catalogue, never downloaded here
    events = asyncio.run(collect(s.chat.send(cid, "Hello", TurnOptions())))
    [error] = [e for e in events if e["type"] == "error"]
    assert "not downloaded" in error["message"] and "scripts\\setup.ps1" in error["message"]


def test_a_model_that_does_not_fit_on_the_gpu_runs_on_the_cpu_and_says_so(settings: Settings) -> None:
    factory = Factory(broken=["gpu"])  # out of memory, or any other load failure on the GPU
    s = services_with(settings, factory)
    cid = s.conversations.create()["id"]
    events = asyncio.run(collect(s.chat.send(cid, "Why do beans climb?", TurnOptions())))
    notices = [e["message"] for e in events if e["type"] == "notice"]
    assert any("did not fit on the GPU" in n for n in notices)
    assert text_of(events) == "Twining stems need something to climb."
    assert ("qwen3.5-4b", "cpu") in factory.made


def test_a_damaged_model_is_reported_not_raised(settings: Settings) -> None:
    s = services_with(settings, Factory(broken=["gpu", "cpu"]))  # llama-server refuses the file anywhere
    cid = s.conversations.create()["id"]
    events = asyncio.run(collect(s.chat.send(cid, "Hello", TurnOptions())))
    assert [e["type"] for e in events] == ["error"]
    assert "exited with code 1" in events[0]["message"]
    assert [m.role for m in s.conversations.messages(cid)] == ["user"]  # the question is kept


def test_a_crash_mid_answer_keeps_the_words_and_the_next_question_restarts_the_model(
    settings: Settings,
) -> None:
    factory = Factory(crash=True)
    s = services_with(settings, factory)
    cid = s.conversations.create()["id"]
    events = asyncio.run(collect(s.chat.send(cid, "Why do beans climb?", TurnOptions())))
    [error] = [e for e in events if e["type"] == "error"]
    assert "stopped while answering" in error["message"]
    assert events[-1]["type"] in ("done", "title")
    saved = s.conversations.messages(cid)
    assert saved[-1].role == "assistant" and saved[-1].content == "Runner beans"  # what arrived is kept

    again = asyncio.run(collect(s.chat.send(cid, "And peas?", TurnOptions())))
    assert text_of(again) == "Twining stems need something to climb."
    assert factory.made.count(("qwen3.5-4b", "gpu")) == 2  # a fresh engine, not the dead one


def test_closing_the_window_mid_answer_keeps_what_was_written(settings: Settings) -> None:
    s = services_with(settings, Factory())
    cid = s.conversations.create()["id"]

    async def leave_early() -> None:
        stream = cast(
            "AsyncGenerator[dict[str, Any]]", s.chat.send(cid, "Why do beans climb?", TurnOptions())
        )
        async for event in stream:
            if event["type"] == "text":
                break  # the browser went away after the first words
        await stream.aclose()

    asyncio.run(leave_early())
    saved = s.conversations.messages(cid)
    assert [m.role for m in saved] == ["user", "assistant"] and saved[-1].content == "Twining"
    # It is named after its question, not left as "New conversation" (round 4, row 4.20).
    assert s.conversations.get(cid)["title"] == "Why do beans climb"  # type: ignore[index]
    # The conversation is not left busy: the next question is answered, and keeps that name.
    events = asyncio.run(collect(s.chat.send(cid, "And peas?", TurnOptions())))
    assert text_of(events) == "Twining stems need something to climb."
    assert s.conversations.get(cid)["title"] == "Why do beans climb"  # type: ignore[index]


def test_two_tabs_cannot_write_two_answers_at_once(settings: Settings) -> None:
    async def slow(model_id: str, device: str) -> Engine:
        return MockEngine(lambda messages, tools: MockReply("one two three four five six"), delay_s=0.05)

    s = services_with(settings, slow)
    cid = s.conversations.create()["id"]

    async def both() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        first = asyncio.create_task(collect(s.chat.send(cid, "First tab", TurnOptions())))
        await asyncio.sleep(0.12)  # the first answer is streaming
        second = await collect(s.chat.send(cid, "Second tab", TurnOptions()))
        return await first, second

    first, second = asyncio.run(both())
    assert text_of(first) == "one two three four five six"
    assert second == [{"type": "error", "message": BUSY}]
    assert [m.content for m in s.conversations.messages(cid)] == ["First tab", "one two three four five six"]
    # Afterwards the conversation takes questions again, and Stop still reaches a running answer.
    assert (
        text_of(asyncio.run(collect(s.chat.send(cid, "Later", TurnOptions()))))
        == "one two three four five six"
    )


@dataclass
class FakeServer:
    running: bool = True
    stopped: bool = False

    async def stop(self) -> None:
        self.stopped, self.running = True, False


@dataclass
class FakeRetrieval:
    model_id: str
    server: FakeServer = field(default_factory=FakeServer)


def test_a_stopped_embedding_server_is_started_again(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crashed embedder stayed broken until the app was restarted (round 2 review M3)."""
    manager = ModelManager(settings, factory=Factory(), lock=GpuLock(settings.runs))
    started: list[FakeRetrieval] = []

    async def start(model_id: str, mode: str, device: str) -> FakeRetrieval:
        started.append(FakeRetrieval(model_id))
        return started[-1]

    monkeypatch.setattr(manager, "_start_retrieval", start)

    async def scenario() -> None:
        for get in (manager.query_embedder, manager.embedder):
            first = cast(FakeRetrieval, await get())
            first.server.running = False  # the process died
            again = cast(FakeRetrieval, await get())
            assert again is not first and again.server.running and first.server.stopped

    asyncio.run(scenario())
    manager.lock.release()


def test_a_500_mb_file_is_skipped_with_its_reason(tmp_path: Path) -> None:
    folder = tmp_path / "big"
    folder.mkdir()
    with (folder / "huge.txt").open("wb") as fh:  # sparse: no 500 MB written to the disk
        fh.truncate(500 * 1024 * 1024)
    (folder / "small.txt").write_text("The shed shelf is 84 cm wide.")
    index = make_index(tmp_path)
    fid = index.add_folder(str(folder))["id"]
    counts = asyncio.run(index.scan(fid))
    assert counts["indexed"] == 1 and counts["errors"] == 1
    [problem] = index.problems(fid)
    assert problem["reason"] == "larger than 50 MB"


def test_damaged_pdfs_are_listed_and_the_rest_of_the_folder_is_read(tmp_path: Path) -> None:
    """Real PDFs cut short, overwritten in the middle, or with their page tree removed."""
    from evals.docgen import make_pdf

    folder = tmp_path / "pdfs"
    folder.mkdir()
    good = make_pdf(["The allotment gate code changes in March.", "Page two: the water troughs."])
    (folder / "good.pdf").write_bytes(good)
    (folder / "cut-short.pdf").write_bytes(good[: len(good) // 2])
    middle = len(good) // 3
    (folder / "overwritten.pdf").write_bytes(good[:middle] + b"\x00\xff" * 200 + good[middle + 400 :])
    (folder / "no-pages.pdf").write_bytes(good.replace(b"/Pages", b"/Nopes"))
    (folder / "empty.pdf").write_bytes(b"")
    index = make_index(tmp_path)
    fid = index.add_folder(str(folder))["id"]
    counts = asyncio.run(index.scan(fid))
    problems = {Path(p["path"]).name: p["reason"] for p in index.problems(fid)}
    assert "good.pdf" not in problems
    assert counts["indexed"] + counts["errors"] == 5 and counts["indexed"] >= 1
    assert all(reason and "Traceback" not in reason for reason in problems.values())
    assert set(problems) <= {"cut-short.pdf", "overwritten.pdf", "no-pages.pdf", "empty.pdf"}
    assert "empty.pdf" in problems
    hits = asyncio.run(index.search("When does the allotment gate code change?", folder_ids=[fid])).hits
    assert hits and "gate code" in hits[0].text


@pytest.mark.slow  # about 4.5 minutes on this laptop; CI runs it too
def test_a_folder_of_20000_files_is_read_and_searched(tmp_path: Path) -> None:
    folder = tmp_path / "many"
    for d in range(20):
        sub = folder / f"box-{d:02d}"
        sub.mkdir(parents=True)
        for n in range(1000):
            (sub / f"note-{n:04d}.txt").write_text(f"Seed packet {d}-{n}: sow the beans in row {n % 40}.")
    (folder / "box-07" / "note-0420.txt").write_text("The spare key hangs behind the blue watering can.")
    index = make_index(tmp_path)  # the same reader as the app, without one process per file
    fid = index.add_folder(str(folder))["id"]
    started = time.monotonic()
    counts = asyncio.run(index.scan(fid))
    took = time.monotonic() - started
    assert counts["indexed"] == 20_000 and counts["errors"] == 0
    hit = asyncio.run(index.search("Where is the spare key?")).hits[0]
    assert Path(hit.path) == Path("box-07", "note-0420.txt")
    rescan = asyncio.run(index.scan(fid))
    assert rescan["unchanged"] == 20_000 and rescan["indexed"] == 0
    print(f"20,000 files indexed in {took:.0f} s")  # noqa: T201  (shown with -s)


@pytest.mark.slow  # building 1,000 conversations takes about 25 s
def test_lists_and_search_stay_quick_with_1000_conversations(settings: Settings) -> None:
    s = services_with(settings, Factory())
    for i in range(1000):
        cid = s.conversations.create(title=f"Garden question {i}")["id"]
        for j in range(10):
            role = "user" if j % 2 == 0 else "assistant"
            s.conversations.add_message(cid, role, f"Row {j} of bed {i}: sow beans, carrots and leeks.")
    timings: dict[str, float] = {}
    for query in ("", "carrots", "bed 517", "Garden question 999", "nothing like this"):
        started = time.perf_counter()
        found = s.conversations.search(query)
        timings[query] = time.perf_counter() - started
        assert len(found) == {"": 200, "carrots": 200, "bed 517": 1, "Garden question 999": 1}.get(query, 0)
    assert max(timings.values()) < 0.25, timings  # with the match inside a join, "bed 517" took 0.68 s


def _asked_for_the_gpu(lock: GpuLock, job: str = "style tuning") -> None:
    """A pause request from another live process (this test's parent stands in for it)."""
    lock.request_path.write_text(json.dumps({"pid": os.getppid(), "job": job, "since": time.time()}))


def test_the_gpu_stays_held_while_a_chat_model_loads_onto_it(settings: Settings) -> None:
    """The last scan ending let the GPU lock go while the chat model was still loading onto the GPU,
    so a queued training run could start beside it (round 3 review H1)."""
    world = World()

    async def scenario() -> None:
        loading, finish = asyncio.Event(), asyncio.Event()

        async def slow(model_id: str, device: str) -> Engine:
            if device == "gpu":
                loading.set()
                await finish.wait()
            return await world.factory(model_id, device)

        manager = ModelManager(settings, factory=slow, lock=GpuLock(settings.runs))
        async with manager.indexing():
            assert manager.lock.try_acquire("assistant")  # the scan's GPU embedder took the GPU
            embedder = FakeRetrieval("qwen3-embedding-0.6b")
            manager._retrieval[(manager.embed_model, "gpu")] = embedder  # pyright: ignore[reportPrivateUsage]
            turn = asyncio.create_task(manager.chat_engine("qwen3.5-4b"))
            await loading.wait()
        assert embedder.server.stopped  # the scan ended while the chat model was still loading
        assert manager.gpu_holder() is None and manager.lock.holder() is not None  # still ours
        finish.set()
        choice = await turn
        assert choice.notice is None and world.engines[("qwen3.5-4b", "gpu")] is choice.engine
        await manager.close()

    asyncio.run(scenario())


def test_nothing_new_goes_onto_the_gpu_while_another_job_asks_for_it(settings: Settings) -> None:
    """Chat, search and scans took the GPU back within milliseconds of handing it over, while the job
    that asked for it polled once a second (round 3 review M5)."""
    world = World()

    async def scenario() -> None:
        manager = ModelManager(settings, factory=world.factory, lock=GpuLock(settings.runs))
        _asked_for_the_gpu(manager.lock)
        choice = await manager.chat_engine("qwen3.5-4b")
        assert choice.notice is not None and "on the CPU" in choice.notice
        assert manager.lock.holder() is None  # the asking job can take it
        assert manager._retrieval_device() == "cpu"  # pyright: ignore[reportPrivateUsage]
        manager.lock.request_path.unlink()
        assert (await manager.chat_engine("qwen3.5-4b")).notice is None  # the GPU again, once nobody asks
        await manager.close()

    asyncio.run(scenario())


def test_handing_the_gpu_over_lets_a_streaming_answer_finish(settings: Settings) -> None:
    """The hand-over closed GPU models mid-answer ("stopped while answering"); it now waits for the
    answer, and takes nothing new meanwhile (round 3 review M5)."""
    world = World()

    async def scenario() -> None:
        manager = ModelManager(settings, factory=world.factory, lock=GpuLock(settings.runs))
        engine = (await manager.chat_engine("qwen3.5-4b")).engine
        with manager.using(engine):
            _asked_for_the_gpu(manager.lock)
            handing_over = asyncio.create_task(manager.yield_gpu_if_asked())
            await asyncio.sleep(0.1)
            assert not cast(MockEngine, engine).closed and not handing_over.done()
        assert await handing_over
        assert cast(MockEngine, engine).closed and manager.lock.holder() is None
        await manager.close()

    asyncio.run(scenario())


def test_models_left_on_the_gpu_without_the_lock_are_unloaded(settings: Settings) -> None:
    """Whatever path loses the lock, the watcher never leaves a model on the GPU beside another job."""
    world = World()

    async def scenario() -> None:
        manager = ModelManager(settings, factory=world.factory, lock=GpuLock(settings.runs))
        engine = (await manager.chat_engine("qwen3.5-4b")).engine
        manager.lock.release()
        holder = GpuLock(settings.runs)
        holder.lock_path.write_text(
            json.dumps({"pid": os.getppid(), "job": "f5-fineweb-edu", "since": time.time()})
        )
        assert await manager.keep_gpu_rule()
        assert cast(MockEngine, engine).closed and manager.loaded() == []
        holder.lock_path.unlink()
        await manager.close()

    asyncio.run(scenario())


def test_a_forge_model_that_fails_on_the_gpu_runs_on_the_cpu_and_says_so(settings: Settings) -> None:
    """A CUDA error reached the person as raw text, and the lock stayed taken with nothing on the GPU
    (round 3 review M8)."""
    (settings.runs / "f2-tinystories" / "ckpt").mkdir(parents=True)
    (settings.runs / "f2-tinystories" / "ckpt" / "best.pt").write_bytes(b"")  # listed, never loaded here
    world = World()

    async def factory(model_id: str, device: str) -> Engine:
        if device == "gpu":
            raise RuntimeError("CUDA out of memory")
        return await world.factory(model_id, device)

    async def scenario() -> None:
        manager = ModelManager(settings, factory=factory, lock=GpuLock(settings.runs))
        choice = await manager.chat_engine("forge:f2-tinystories")
        assert (
            choice.notice
            == "Forge f2-tinystories did not fit on the GPU, so it runs on the CPU and will be slower."
        )
        assert ("forge:f2-tinystories", "cpu") in world.engines and manager.lock.holder() is None
        await manager.close()

    asyncio.run(scenario())


@dataclass
class FailingSummariser(MockEngine):
    """The small model breaks when asked to summarise, as when its server dies."""

    async def chat(
        self, messages: Sequence[Message], params: GenerationParams, tools: Sequence[ToolSpec] = ()
    ) -> AsyncIterator[Event]:
        raise httpx.RemoteProtocolError("server disconnected without sending a response")
        yield TextDelta("")  # pragma: no cover  (makes this an async generator)


def test_a_failed_summary_keeps_the_healthy_chat_model(settings: Settings) -> None:
    """A summariser failure was reported as the chat model dying, which was then closed (round 3
    review M1)."""
    chat_engines: list[MockEngine] = []

    async def factory(model_id: str, device: str) -> Engine:
        if model_id == "qwen3.5-0.8b":
            return FailingSummariser()
        engine = MockEngine(
            lambda messages, tools: MockReply("Beans climb."), context_tokens=2000
        )  # the tool descriptions take ~620
        chat_engines.append(engine)
        return engine

    s = services_with(settings, factory)
    cid = s.conversations.create()["id"]
    events: list[dict[str, Any]] = []
    for i in range(8):
        text = f"note {i}: " + "beans " * 120
        events += asyncio.run(collect(s.chat.send(cid, text, TurnOptions(max_tokens=64))))
    errors = [e["message"] for e in events if e["type"] == "error"]
    assert errors and "shortening it failed" in errors[0]
    assert len(chat_engines) == 1 and not chat_engines[0].closed


@dataclass
class ServerErrorEngine(MockEngine):
    """Sends no words, only the error llama-server reports after the answer began."""

    async def chat(
        self, messages: Sequence[Message], params: GenerationParams, tools: Sequence[ToolSpec] = ()
    ) -> AsyncIterator[Event]:
        yield Done("error", error="llama-server: failed to process image")


def test_a_model_that_writes_nothing_gets_a_reason_shown_once(settings: Settings) -> None:
    """The offline check's picture question in the clean clone came back with nothing at all: no
    words, no reason, no saved reply (Phase 12). An empty answer now says so, and an error the model
    reported is shown alone, not followed by a second message."""

    async def empty(model_id: str, device: str) -> Engine:
        return MockEngine(lambda messages, tools: MockReply(""))

    async def failing(model_id: str, device: str) -> Engine:
        if model_id == "qwen3.5-0.8b":  # the title
            return MockEngine(lambda messages, tools: MockReply("Shape colour"))
        return ServerErrorEngine(lambda messages, tools: MockReply(""))

    async def blank(model_id: str, device: str) -> Engine:  # only a line break (round 7, 7.1)
        return MockEngine(lambda messages, tools: MockReply("\n"))

    async def thought_only(model_id: str, device: str) -> Engine:  # thinking, then no answer (7.2)
        return MockEngine(lambda messages, tools: MockReply("", thinking="Red, I think."))

    for factory, expected, saved in (
        (empty, "finished without writing an answer", None),
        (failing, "llama-server: failed to process image", None),
        (blank, "finished without writing an answer", None),
        (thought_only, "finished without writing an answer", "Red, I think."),
    ):
        s = services_with(settings, factory)
        cid = s.conversations.create()["id"]
        events = asyncio.run(
            collect(s.chat.send(cid, "What colour is the shape?", TurnOptions(thinking=True)))
        )
        errors = [e["message"] for e in events if e["type"] == "error"]
        assert len(errors) == 1 and expected in errors[0], errors
        replies = [m for m in s.conversations.messages(cid) if m.role == "assistant"]
        assert [m.thinking for m in replies] == ([saved] if saved else [])  # no blank reply is saved
    assert NO_ANSWER.endswith("Ask again.")


@dataclass
class SilentEngine(MockEngine):
    """Writes one word, then goes quiet without closing the connection, as a stuck server does."""

    async def chat(
        self, messages: Sequence[Message], params: GenerationParams, tools: Sequence[ToolSpec] = ()
    ) -> AsyncIterator[Event]:
        yield TextDelta("Runner")
        await asyncio.Event().wait()


def test_stop_and_the_time_cap_work_while_the_model_is_silent(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop and the five-minute cap were checked only when the model sent something (round 3 review
    M2)."""

    async def factory(model_id: str, device: str) -> Engine:
        return (
            MockEngine(lambda m, t: MockReply("Bean notes")) if model_id == "qwen3.5-0.8b" else SilentEngine()
        )

    s = services_with(settings, factory)
    cid = s.conversations.create()["id"]

    async def press_stop() -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        async for event in s.chat.send(cid, "Why do beans climb?", TurnOptions()):
            events.append(event)
            if event["type"] == "text":
                s.chat.stop(cid)
        return events

    events = asyncio.run(asyncio.wait_for(press_stop(), 5))
    assert next(e for e in events if e["type"] == "done")["stopped"]
    assert s.conversations.messages(cid)[-1].content == "Runner"

    monkeypatch.setattr("assistant.chat.MAX_TURN_SECONDS", 0.3)
    events = asyncio.run(asyncio.wait_for(collect(s.chat.send(cid, "And peas?", TurnOptions())), 5))
    assert next(e for e in events if e["type"] == "done")["stopped"]

    s2 = services_with(settings, lambda model_id, device: asyncio.sleep(0, SilentEngine()))
    monkeypatch.setattr("assistant.chat.TITLE_SECONDS", 0.3)  # a stuck small model ends the title step
    events = asyncio.run(
        asyncio.wait_for(collect(s2.chat.send(s2.conversations.create()["id"], "Hi", TurnOptions())), 5)
    )
    assert any(e["type"] == "done" for e in events)


def test_a_model_that_keeps_calling_tools_still_gives_an_answer_and_keeps_its_words(
    settings: Settings,
) -> None:
    """After five tool steps the turn ended with no answer and nothing saved, and words written before
    a tool call were dropped from the saved answer (round 3 review M7)."""
    calls = 0

    def script(messages: Sequence[Message], tools: Sequence[ToolSpec]) -> MockReply:
        nonlocal calls
        if not tools:
            return MockReply("Two plus two is 4.")
        calls += 1
        call = ToolCall(f"c{calls}", "calculator", json.dumps({"expression": "2+2"}))
        return MockReply("Let me work it out.", tool_calls=(call,))

    s = services_with(settings, lambda model_id, device: asyncio.sleep(0, MockEngine(script)))
    cid = s.conversations.create()["id"]
    events = asyncio.run(collect(s.chat.send(cid, "What is 2+2?", TurnOptions())))
    shown = text_of(events)
    assert shown.endswith("Two plus two is 4.") and shown.startswith("Let me work it out.")
    assert s.conversations.messages(cid)[-1].content == shown
    assert calls == MAX_TOOL_STEPS


def test_the_context_check_counts_the_tool_descriptions(settings: Settings) -> None:
    """The tools' descriptions go to the model with every turn but were left out of the context check,
    so a conversation near the limit had its answer cut short (round 4 review, finding 13)."""
    seen: list[Sequence[ToolSpec]] = []

    def script(messages: Sequence[Message], tools: Sequence[ToolSpec]) -> MockReply:
        seen.append(tools)
        return MockReply("Beans climb.")

    chat = MockEngine(script, context_tokens=2000)

    async def factory(model_id: str, device: str) -> Engine:
        return chat if model_id != "qwen3.5-0.8b" else MockEngine(lambda _m, _t: MockReply("Beans"))

    s = services_with(settings, factory)
    asyncio.run(collect(s.chat.send(s.conversations.create()["id"], "hi", TurnOptions(max_tokens=64))))
    system = chat.calls[0][0].content
    schemas = -(-len(json.dumps([dataclasses.asdict(t) for t in seen[0]])) // 4)
    assert schemas > 200  # the tools really are offered, and take room
    budget_without = 2000 - 64 - 256 - (-(-len(system) // 4) + 8) - 8  # left for the message
    words = "beans " * ((budget_without - schemas // 2) * 4 // 6)  # fits only if the tools are not counted
    events = asyncio.run(
        collect(s.chat.send(s.conversations.create()["id"], words, TurnOptions(max_tokens=64)))
    )
    errors = [e["message"] for e in events if e["type"] == "error"]
    assert errors and "tokens but the model can take" in errors[0]
