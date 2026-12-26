"""Engines: the mock, llama.cpp with a tiny exported model on the CPU, the kill-on-close job, Forge."""

import asyncio
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import httpx
import psutil
import pytest
import torch

from assistant.engines.base import Done, Event, GenerationParams, Message, TextDelta, ToolCall, ToolSpec
from assistant.engines.forge import ForgeEngine, chat_turns
from assistant.engines.llamacpp import LlamaCppEngine, LlamaServer, ServerSpec, server_error
from assistant.engines.mock import MockEngine, MockReply
from forge.chat import chat_ids
from forge.export import export_gguf
from forge.llamacpp import find_llama_server
from forge.model import GPT, ModelConfig
from forge.tokenizer import Tokenizer
from forge.train import TrainConfig, train

needs_llama = pytest.mark.skipif(find_llama_server() is None, reason="llama-server is not installed")


async def collect(stream: object) -> list[Event]:
    return [e async for e in stream]  # type: ignore[attr-defined]


def test_mock_streams_text_then_one_done() -> None:
    engine = MockEngine()
    events = asyncio.run(collect(engine.chat([Message("user", "hello there")], GenerationParams())))
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "You said: hello there"
    assert isinstance(events[-1], Done) and events[-1].finish_reason == "stop"
    assert sum(isinstance(e, Done) for e in events) == 1


def test_mock_reports_tool_calls() -> None:
    call = ToolCall("c1", "calculator", '{"expression": "2+2"}')
    engine = MockEngine(script=lambda _m, _t: MockReply(tool_calls=(call,)))
    tools = [ToolSpec("calculator", "adds", {"type": "object"})]
    events = asyncio.run(collect(engine.chat([Message("user", "2+2?")], GenerationParams(), tools)))
    assert events[-1] == Done("tool_calls", events[-1].prompt_tokens, 0, 0.0, None)  # type: ignore[union-attr]


CHAT_SAMPLE = "<|user|>Mira planted<|end|><|assistant|> beans by the north fence.<|end|>"


def tiny_chat_gguf(tok: Tokenizer, cfg: ModelConfig, path: Path) -> Path:
    """A model trained briefly on one chat exchange, so greedy decoding produces visible text."""
    torch.manual_seed(0)
    model = GPT(cfg)
    ids = torch.tensor((tok.encode(CHAT_SAMPLE) * 64)[: cfg.block_size * 4 + 1])
    x, y = ids[:-1].reshape(4, cfg.block_size), ids[1:].reshape(4, cfg.block_size)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(80):
        _, loss, _ = model(x, y)
        assert loss is not None
        loss.backward()
        opt.step()
        opt.zero_grad()
    return export_gguf(model.eval(), tok, path, "tiny", chat=True)


@needs_llama
def test_llama_engine_streams_counts_and_survives_cancel(
    tiny_tokenizer: Tokenizer, tiny_config: ModelConfig, tmp_path: Path
) -> None:
    binary = find_llama_server()
    assert binary is not None
    gguf = tiny_chat_gguf(tiny_tokenizer, tiny_config, tmp_path / "tiny.gguf")
    spec = ServerSpec(
        binary, gguf, context=256, gpu_layers=0, flash_attention=False, kv_type="f16", threads=2
    )

    async def scenario() -> None:
        engine = LlamaCppEngine(LlamaServer(spec), "tiny", "Tiny", supports_tools=False)
        await engine.server.start()
        try:
            params = GenerationParams(max_tokens=12, temperature=0.0, seed=1)
            events = await collect(engine.chat([Message("user", "Mira planted")], params))
            text = "".join(e.text for e in events if isinstance(e, TextDelta))
            assert "beans" in text
            done = events[-1]
            assert isinstance(done, Done) and done.finish_reason in ("stop", "length")
            assert done.prompt_tokens > 0 and done.completion_tokens > 0
            assert done.time_to_first_token_s is not None
            assert await engine.count_tokens("Mira planted beans") == len(
                tiny_tokenizer.encode("Mira planted beans")
            )

            stream = engine.chat(
                [Message("user", "The kettle")], GenerationParams(max_tokens=200, temperature=0.0)
            )
            async for _event in stream:
                break  # the reader leaves after the first event
            await stream.aclose()  # type: ignore[attr-defined]
            again = await collect(engine.chat([Message("user", "Mira")], params))
            assert isinstance(again[-1], Done) and again[-1].finish_reason != "error"
        finally:
            await engine.close()
        assert not engine.server.running

    asyncio.run(scenario())


CHILD = """
import asyncio, sys
from pathlib import Path
from unittest import mock
from assistant.engines.llamacpp import LlamaServer, ServerSpec
async def main():
    s = LlamaServer(ServerSpec(Path(sys.argv[1]), Path(sys.argv[2]), context=128, gpu_layers=0,
                               flash_attention=False, kv_type="f16", threads=1))
    await s.start()
    print(s.proc.pid, flush=True)
    await asyncio.sleep(600)
asyncio.run(main())
"""


@needs_llama
@pytest.mark.skipif(sys.platform != "win32", reason="Job Objects are Windows-only")
def test_server_dies_when_its_parent_is_killed(
    tiny_tokenizer: Tokenizer, tiny_config: ModelConfig, tmp_path: Path
) -> None:
    gguf = tiny_chat_gguf(tiny_tokenizer, tiny_config, tmp_path / "tiny.gguf")
    with subprocess.Popen(
        [sys.executable, "-c", CHILD, str(find_llama_server()), str(gguf)],
        stdout=subprocess.PIPE,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
    ) as parent:
        assert parent.stdout is not None
        server_pid = int(parent.stdout.readline())
        assert psutil.pid_exists(server_pid)
        parent.kill()  # no cleanup code runs: only the job object can end the server
        parent.wait()
    deadline = time.monotonic() + 10
    while psutil.pid_exists(server_pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not psutil.pid_exists(server_pid)


def test_chat_prompt_matches_the_exported_template(tiny_tokenizer: Tokenizer) -> None:
    turns = chat_turns([Message("system", "Be brief."), Message("user", "Hi"), Message("tool", "x")])
    ids = chat_ids(tiny_tokenizer, turns)
    assert tiny_tokenizer.decode(ids) == "<|system|>Be brief.<|end|><|user|>Hi<|end|><|assistant|>"


def test_forge_engine_streams_from_a_trained_run(
    tmp_path: Path, token_files: tuple[Path, Path, Path], tiny_config: ModelConfig
) -> None:
    train_path, val_path, tok_path = token_files
    cfg = TrainConfig(
        run_id="tiny",
        stage="F2",
        train_tokens=str(train_path),
        val_tokens=str(val_path),
        tokenizer=str(tok_path),
        model=dataclasses.asdict(tiny_config),
        batch_size=4,
        max_steps=6,
        eval_interval=3,
        eval_batches=1,
        log_interval=3,
        device="cpu",
        dtype="float32",
    )
    run = tmp_path / "run"
    train(cfg, run)
    engine = ForgeEngine(run)
    engine.load()
    assert engine.info.kind == "forge" and engine.info.notes  # a base model says it only continues text
    assert engine.info.rolling_context  # so the app never refuses a message for its small context
    params = GenerationParams(max_tokens=8, temperature=0.8, seed=3)
    events = asyncio.run(collect(engine.chat([Message("user", "Mira")], params)))
    done = events[-1]
    assert isinstance(done, Done) and done.completion_tokens > 0
    assert json.loads((run / "summary.json").read_text())["steps"] == 6
    with pytest.raises(ValueError, match="no tool calling"):
        asyncio.run(collect(engine.chat([Message("user", "x")], params, [ToolSpec("t", "d", {})])))
    asyncio.run(engine.close())
    assert engine.info.context_tokens > 0 and engine._model is None  # pyright: ignore[reportPrivateUsage]
    # Closed to free the GPU, it must not load its weights again behind the GPU lock (round 3 review M6).
    with pytest.raises(RuntimeError, match="was closed"):
        asyncio.run(collect(engine.chat([Message("user", "Mira")], params)))

    # A failure inside generation reaches the answer; it once ended it as a normal stop (review L6).
    broken = ForgeEngine(run)
    broken.load()
    with (
        mock.patch(
            "assistant.engines.forge.stream_text",
            side_effect=torch.cuda.OutOfMemoryError("CUDA out of memory"),
        ),
        pytest.raises(torch.cuda.OutOfMemoryError),
    ):
        asyncio.run(collect(broken.chat([Message("user", "Mira")], params)))


class _NeverReady(ServerSpec):
    def args(self, port: int, key: str) -> list[str]:
        return [sys.executable, "-c", "import time; time.sleep(60)"]


def test_a_cancelled_load_leaves_no_server_running(tmp_path: Path) -> None:
    """Switching conversation during a cold load once left llama-server holding GPU memory (review H3)."""
    server = LlamaServer(_NeverReady(tmp_path / "llama-server.exe", tmp_path / "m.gguf", gpu_layers=0))

    async def scenario() -> int:
        task = asyncio.create_task(server.start(timeout_s=30))
        while server.proc is None:
            await asyncio.sleep(0.05)
        pid = server.proc.pid
        await asyncio.sleep(0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return pid

    pid = asyncio.run(scenario())
    assert server.proc is None
    assert not psutil.pid_exists(pid)


_HEALTH_ONLY = """
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


class _HealthOnly(ServerSpec):
    def args(self, port: int, key: str) -> list[str]:
        return [sys.executable, "-c", _HEALTH_ONLY, str(port)]


def test_local_calls_never_go_through_a_system_proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """httpx took the Windows system proxy for 127.0.0.1 too: a remote proxy stopped every model from
    loading, and a local one saw every prompt and the server's key (round 5, row 5.3). The proxy here is
    a closed port, so a call that goes through it fails."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    server = LlamaServer(_HealthOnly(tmp_path / "llama-server.exe", tmp_path / "m.gguf", gpu_layers=0))

    async def scenario() -> None:
        try:
            await server.start(timeout_s=20)
        finally:
            await server.stop()

    asyncio.run(scenario())


def test_every_http_client_ignores_proxy_settings() -> None:
    """Each httpx client or call in the app, Forge and the scripts passes trust_env=False (row 5.3)."""
    import ast

    root = Path(__file__).resolve().parents[1]
    missing: list[str] = []
    for folder in ("assistant", "forge", "scripts", "evals"):
        for path in sorted((root / folder).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                    continue
                owner = node.func.value
                if not (isinstance(owner, ast.Name) and owner.id == "httpx"):
                    continue
                if node.func.attr not in {"AsyncClient", "Client", "get", "post", "stream", "request", "put"}:
                    continue
                off = any(
                    k.arg == "trust_env" and isinstance(k.value, ast.Constant) and k.value.value is False
                    for k in node.keywords
                )
                if not off:
                    missing.append(f"{path.relative_to(root).as_posix()}:{node.lineno}")
    assert missing == []


@pytest.mark.parametrize(
    "line",
    [
        'error: {"code": 500, "message": "failed to process image", "type": "server_error"}',
        'data: {"error": {"code": 500, "message": "failed to process image", "type": "server_error"}}',
        'event: error\ndata: {"code": 500, "message": "failed to process image", "type": "server_error"}',
    ],
)
def test_an_error_llama_server_sends_mid_answer_ends_the_turn_with_its_reason(
    tmp_path: Path, line: str
) -> None:
    """llama-server reports a failure after the answer began as an `error:` line, an error chunk or an
    `event: error`. All were skipped, so the answer ended empty with no reason (Phase 12, the clean clone)."""
    body = f'data: {{"choices": [{{"delta": {{"role": "assistant"}}}}]}}\n\n{line}\n\n'

    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    engine = LlamaCppEngine(LlamaServer(ServerSpec(tmp_path / "s.exe", tmp_path / "m.gguf")), "m", "M")
    engine._client = httpx.AsyncClient(  # pyright: ignore[reportPrivateUsage]
        transport=httpx.MockTransport(reply), base_url="http://127.0.0.1:1", trust_env=False
    )
    events = asyncio.run(
        collect(engine.chat([Message("user", "What colour is the shape?")], GenerationParams()))
    )
    assert events == [Done("error", error="llama-server: failed to process image")]
    assert server_error("not json") == "not json"
    assert server_error('{"error": "plain"}') == "plain"
