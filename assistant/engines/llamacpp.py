"""llama.cpp engine: runs `llama-server` on 127.0.0.1 with a random API key and talks to its
OpenAI-compatible API. The server process belongs to a kill-on-close job, so it never outlives us."""

import asyncio
import base64
import contextlib
import json
import secrets
import socket
import subprocess
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from assistant.engines.base import (
    IMAGE_TOKENS,
    Done,
    EngineInfo,
    Event,
    GenerationParams,
    Message,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolCallEvent,
    ToolSpec,
)
from assistant.winjob import job

# Waiting for the next streamed token may take minutes for a long prompt on the CPU.
STREAM_TIMEOUT = httpx.Timeout(connect=5.0, read=600.0, write=60.0, pool=5.0)


class ServerError(RuntimeError):
    pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class ServerSpec:
    """How to start one llama-server: which files, where, and with which options."""

    binary: Path
    model: Path
    context: int = 8192
    gpu_layers: int = 99  # 0 keeps everything on the CPU
    mmproj: Path | None = None
    lora: Path | None = None
    flash_attention: bool = True
    kv_type: Literal["f16", "q8_0"] = "q8_0"
    mode: Literal["chat", "embedding", "rerank", "tts"] = "chat"
    pooling: Literal["last", "mean", "cls"] = "last"  # for embedding models
    threads: int = 6
    cpu_moe: bool = False
    extra: tuple[str, ...] = ()

    def args(self, port: int, key: str) -> list[str]:
        a = [str(self.binary), "-m", str(self.model), "--host", "127.0.0.1", "--port", str(port)]
        a += ["--api-key", key, "-c", str(self.context), "-np", "1", "-t", str(self.threads)]
        a += ["--no-webui", "--offline", "--log-disable", "--no-slots"]
        if self.gpu_layers > 0:
            a += ["-ngl", str(self.gpu_layers)]
        else:
            a += ["-ngl", "0", "--device", "none"]
        a += ["--flash-attn", "on" if self.flash_attention else "off"]
        a += ["--cache-type-k", self.kv_type, "--cache-type-v", self.kv_type]
        if self.mmproj is not None:
            a += ["--mmproj", str(self.mmproj), "--image-max-tokens", str(IMAGE_TOKENS)]
        else:
            a += ["--no-mmproj"]
        if self.lora is not None:
            a += ["--lora", str(self.lora)]
        if self.cpu_moe:
            a += ["--cpu-moe"]
        if self.mode == "embedding":
            a += ["--embedding", "--pooling", self.pooling]
        elif self.mode == "rerank":
            a += ["--rerank"]
        if self.mode in ("embedding", "rerank"):
            # Each passage must fit in one physical batch to be embedded or scored (passages are at
            # most 240 words, under 2,048 tokens even in Gujarati).
            a += ["-b", "2048", "-ub", "2048"]
        return a + list(self.extra)


@dataclass
class LlamaServer:
    spec: ServerSpec
    port: int = field(default_factory=free_port)
    key: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    proc: subprocess.Popen[bytes] | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}"}

    async def start(self, timeout_s: float = 180.0) -> None:
        flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        self.proc = subprocess.Popen(
            self.spec.args(self.port, self.key),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        try:
            job().assign(self.proc)
            await self._wait_ready(timeout_s)
        except BaseException:
            # A cancelled load (the user switched conversation) or a failed one must not leave a
            # server holding GPU memory. Killing is immediate, so it also works while being cancelled.
            self.proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(5)  # a killed process exits at once; this is only so its memory is free
            self.proc = None
            raise

    async def _wait_ready(self, timeout_s: float) -> None:
        assert self.proc is not None
        deadline = time.monotonic() + timeout_s
        async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
            while True:
                code = self.proc.poll()
                if code is not None:
                    raise ServerError(
                        f"llama-server exited with code {code} while loading {self.spec.model.name}"
                    )
                with contextlib.suppress(httpx.HTTPError):
                    if (await client.get(self.url + "/health")).status_code == 200:
                        return
                if time.monotonic() > deadline:
                    raise ServerError(
                        f"llama-server did not load {self.spec.model.name} in {timeout_s:.0f} s"
                    )
                await asyncio.sleep(0.25)

    async def stop(self) -> None:
        if self.proc is None:
            return
        self.proc.terminate()
        try:
            await asyncio.to_thread(self.proc.wait, 10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.proc = None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None


def server_error(payload: str) -> str:
    """The message in an error llama-server sent after the answer began (`error: {...}`,
    `data: {"error": ...}` or `event: error` then `data: {...}`), cut to 300 characters."""
    try:
        data: object = json.loads(payload)
    except json.JSONDecodeError:
        return payload[:300]
    if isinstance(data, dict):
        found: object = data.get("error", data)
        data = found
    if isinstance(data, dict):
        message: object = data.get("message", data)
        data = message
    return str(data)[:300]


def _wire_message(m: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m.role}
    if m.images:
        parts: list[dict[str, Any]] = [{"type": "text", "text": m.content}]
        for img in m.images:
            mime = "image/png" if img[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
            data = base64.b64encode(img).decode()
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
        out["content"] = parts
    else:
        out["content"] = m.content
    if m.tool_calls:
        out["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in m.tool_calls
        ]
    if m.tool_call_id is not None:
        out["tool_call_id"] = m.tool_call_id
    return out


@dataclass
class LlamaCppEngine:
    server: LlamaServer
    model_id: str
    label: str
    supports_tools: bool = True
    supports_thinking: bool = False
    supports_vision: bool = False
    _client: httpx.AsyncClient | None = None

    @property
    def info(self) -> EngineInfo:
        device: Literal["gpu", "cpu"] = "gpu" if self.server.spec.gpu_layers > 0 else "cpu"
        return EngineInfo(
            id=self.model_id,
            label=self.label,
            kind="llama.cpp",
            context_tokens=self.server.spec.context,
            device=device,
            supports_tools=self.supports_tools,
            supports_thinking=self.supports_thinking,
            supports_vision=self.supports_vision,
        )

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.server.url,
                headers=self.server.headers,
                timeout=STREAM_TIMEOUT,
                trust_env=False,
            )
        return self._client

    def _body(
        self, messages: Sequence[Message], p: GenerationParams, tools: Sequence[ToolSpec]
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "messages": [_wire_message(m) for m in messages],
            "stream": True,
            "max_tokens": p.max_tokens,
            "temperature": p.temperature,
            "top_p": p.top_p,
            "top_k": p.top_k,
            "repeat_penalty": p.repetition_penalty,
            "stream_options": {"include_usage": True},
            "timings_per_token": False,
        }
        if p.stop:
            body["stop"] = list(p.stop)
        if p.seed is not None:
            body["seed"] = p.seed
        if self.supports_thinking:
            # Qwen-style templates read enable_thinking; gpt-oss reads reasoning_effort instead
            # and cannot turn reasoning off.
            effort = "medium" if p.thinking else "low"
            body["chat_template_kwargs"] = {"enable_thinking": p.thinking, "reasoning_effort": effort}
            body["reasoning_format"] = "deepseek"
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ]
            body["parallel_tool_calls"] = False
        return body

    async def chat(
        self, messages: Sequence[Message], params: GenerationParams, tools: Sequence[ToolSpec] = ()
    ) -> AsyncIterator[Event]:
        started = time.perf_counter()
        first: float | None = None
        calls: dict[int, dict[str, str]] = {}
        finish: str = "stop"
        prompt_tokens = completion_tokens = 0
        speed: float | None = None
        try:
            async with self.client.stream(
                "POST", "/v1/chat/completions", json=self._body(messages, params, tools)
            ) as r:
                if r.status_code != 200:
                    text = (await r.aread()).decode(errors="replace")[:300]
                    yield Done("error", error=f"llama-server answered {r.status_code}: {text}")
                    return
                event = ""
                async for line in r.aiter_lines():
                    # A failure after the answer began (an image it could not read, the context full)
                    # comes as an event of its own; skipping it ended the turn with no answer and no reason.
                    if line.startswith("event: "):
                        event = line[7:].strip()
                        continue
                    if line.startswith("error: "):
                        yield Done("error", error=f"llama-server: {server_error(line[7:])}")
                        return
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if "error" in chunk or event == "error":
                        yield Done("error", error=f"llama-server: {server_error(line[6:])}")
                        return
                    event = ""
                    if usage := chunk.get("usage"):
                        prompt_tokens = int(usage.get("prompt_tokens", 0))
                        completion_tokens = int(usage.get("completion_tokens", 0))
                    if timings := chunk.get("timings"):
                        speed = timings.get("predicted_per_second")
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta") or {}
                        if text := delta.get("reasoning_content"):
                            first = first or time.perf_counter()
                            yield ThinkingDelta(text)
                        if text := delta.get("content"):
                            first = first or time.perf_counter()
                            yield TextDelta(text)
                        for tc in delta.get("tool_calls") or []:
                            slot = calls.setdefault(
                                int(tc.get("index", 0)), {"id": "", "name": "", "arguments": ""}
                            )
                            fn = tc.get("function") or {}
                            slot["id"] = tc.get("id") or slot["id"]
                            slot["name"] += fn.get("name") or ""
                            slot["arguments"] += fn.get("arguments") or ""
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
        except httpx.HTTPError as exc:
            yield Done("error", error=f"lost the connection to llama-server: {type(exc).__name__}")
            return
        for i in sorted(calls):
            c = calls[i]
            yield ToolCallEvent(ToolCall(c["id"] or f"call_{i}", c["name"], c["arguments"] or "{}"))
        reason = "tool_calls" if calls else ("length" if finish == "length" else "stop")
        ttft = None if first is None else first - started
        yield Done(reason, prompt_tokens, completion_tokens, ttft, speed)  # type: ignore[arg-type]

    async def count_tokens(self, text: str) -> int:
        r = await self.client.post("/tokenize", json={"content": text, "add_special": False})
        r.raise_for_status()
        return len(r.json()["tokens"])

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        await self.server.stop()


@dataclass
class LlamaCppEmbedder:
    server: LlamaServer
    dimensions: int
    model_id: str = ""
    query_prefix: str = ""
    document_prefix: str = ""
    device: str = "cpu"
    in_flight: int = field(default=0, compare=False)  # calls under way: a GPU hand-over waits for them

    async def embed(self, texts: Sequence[str], kind: Literal["query", "document"]) -> list[list[float]]:
        prefix = self.query_prefix if kind == "query" else self.document_prefix
        inputs = [prefix + t for t in texts]
        self.in_flight += 1
        try:
            async with httpx.AsyncClient(
                base_url=self.server.url, headers=self.server.headers, timeout=120, trust_env=False
            ) as c:
                r = await c.post("/v1/embeddings", json={"input": inputs, "encoding_format": "float"})
                r.raise_for_status()
                data = sorted(r.json()["data"], key=lambda d: d["index"])
        finally:
            self.in_flight -= 1
        return [d["embedding"] for d in data]


@dataclass
class LlamaCppReranker:
    server: LlamaServer
    model_id: str = ""
    device: str = "cpu"
    in_flight: int = field(default=0, compare=False)  # calls under way: a GPU hand-over waits for them

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        self.in_flight += 1
        try:
            async with httpx.AsyncClient(
                base_url=self.server.url, headers=self.server.headers, timeout=120, trust_env=False
            ) as c:
                r = await c.post(
                    "/v1/rerank", json={"query": query, "documents": list(passages), "top_n": len(passages)}
                )
                r.raise_for_status()
                results = r.json()["results"]
        finally:
            self.in_flight -= 1
        scores = [0.0] * len(passages)
        for item in results:
            scores[int(item["index"])] = float(item["relevance_score"])
        return scores


@dataclass
class LlamaCppSpeaker:
    """Kokoro text to speech through llama-server's OpenAI-style speech endpoint (WAV, 24 kHz)."""

    server: LlamaServer
    model_id: str = ""
    _voices: list[str] | None = None

    async def speak(self, text: str, voice: str, speed: float) -> bytes:
        body = {"input": text, "voice": voice, "speed": speed, "response_format": "wav"}
        async with httpx.AsyncClient(
            base_url=self.server.url, headers=self.server.headers, timeout=120, trust_env=False
        ) as c:
            r = await c.post("/v1/audio/speech", json=body)
            r.raise_for_status()
            return r.content

    async def voices(self) -> list[str]:
        if self._voices is None:
            async with httpx.AsyncClient(
                base_url=self.server.url, headers=self.server.headers, timeout=30, trust_env=False
            ) as c:
                r = await c.get("/props")
                r.raise_for_status()
                self._voices = [str(v) for v in r.json().get("voices", [])]
        return self._voices

    async def close(self) -> None:
        await self.server.stop()
