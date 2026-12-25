"""One model served by llama-server for an evaluation, with its load time and GPU memory measured."""

import dataclasses
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from assistant.catalog import entry
from assistant.config import Settings
from assistant.engines.base import (
    GenerationParams,
    Message,
    TextDelta,
    ThinkingDelta,
    ToolCall,
    ToolCallEvent,
    ToolSpec,
)
from assistant.engines.llamacpp import LlamaCppEngine, LlamaServer
from assistant.models import Device, ModelManager
from forge.gpustat import query_gpu

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs" / "evals"


@dataclass
class Reply:
    text: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list[ToolCall])
    finish: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float | None = None
    tokens_per_s: float | None = None
    error: str | None = None


@dataclass
class Session:
    engine: LlamaCppEngine
    load_s: float
    vram_before_mib: float | None
    vram_loaded_mib: float | None

    def vram_now_mib(self) -> float | None:
        gpu = query_gpu()
        return gpu.mem_used_mib if gpu else None


async def ask(
    engine: LlamaCppEngine,
    messages: Sequence[Message],
    max_tokens: int = 512,
    tools: Sequence[ToolSpec] = (),
    thinking: bool = False,
) -> Reply:
    """One greedy completion, collected whole."""
    reply = Reply()
    params = GenerationParams(
        max_tokens=max_tokens, temperature=0.0, top_k=1, top_p=1.0, seed=1, thinking=thinking
    )
    async for event in engine.chat(messages, params, tools):
        if isinstance(event, TextDelta):
            reply.text += event.text
        elif isinstance(event, ThinkingDelta):
            reply.thinking += event.text
        elif isinstance(event, ToolCallEvent):
            reply.tool_calls.append(event.call)
        else:
            reply.finish = event.finish_reason
            reply.prompt_tokens, reply.completion_tokens = event.prompt_tokens, event.completion_tokens
            reply.ttft_s, reply.tokens_per_s, reply.error = (
                event.time_to_first_token_s,
                event.tokens_per_second,
                event.error,
            )
    return reply


@asynccontextmanager
async def serve(
    model_id: str, device: Device = "gpu", context: int = 8192, lora: Path | None = None
) -> AsyncGenerator[Session]:
    """Start llama-server for a catalogued model (with a LoRA adapter, if given) and stop it afterwards."""
    e = entry(model_id)
    manager = ModelManager(Settings(root=ROOT))
    # Text-only: the vision projector is measured separately, when the vision model is chosen.
    spec = dataclasses.replace(manager.server_spec(e, device, context), mmproj=None, lora=lora)
    before = query_gpu()
    started = time.perf_counter()
    server = LlamaServer(spec)
    await server.start(timeout_s=600)
    load_s = time.perf_counter() - started
    after = query_gpu()
    engine = LlamaCppEngine(server, e.id, e.label, e.tools, e.thinking, False)
    try:
        yield Session(
            engine, load_s, before.mem_used_mib if before else None, after.mem_used_mib if after else None
        )
    finally:
        await engine.close()
