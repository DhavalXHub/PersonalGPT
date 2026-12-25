"""A scripted engine for tests: predictable text, tool calls and timing, no model files."""

import asyncio
import hashlib
import math
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from assistant.engines.base import (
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
    Transcript,
)

Script = Callable[[Sequence[Message], Sequence[ToolSpec]], "MockReply"]


@dataclass(frozen=True)
class MockReply:
    text: str = ""
    thinking: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    delay_s: float | None = None  # this reply's pause between chunks, instead of the engine's


def echo(messages: Sequence[Message], _tools: Sequence[ToolSpec]) -> MockReply:
    last = next((m.content for m in reversed(messages) if m.role == "user"), "")
    return MockReply(text=f"You said: {last}")


@dataclass
class MockEngine:
    script: Script = echo
    context_tokens: int = 4096
    delay_s: float = 0.0
    chunk_words: int = 1
    calls: list[list[Message]] = field(default_factory=list[list[Message]])
    closed: bool = False
    vision: bool = False
    rolling_context: bool = False

    @property
    def info(self) -> EngineInfo:
        return EngineInfo(
            id="mock",
            label="Mock (tests)",
            kind="mock",
            context_tokens=self.context_tokens,
            device="cpu",
            supports_tools=True,
            supports_thinking=True,
            supports_vision=self.vision,
            rolling_context=self.rolling_context,
        )

    async def chat(
        self, messages: Sequence[Message], params: GenerationParams, tools: Sequence[ToolSpec] = ()
    ) -> AsyncIterator[Event]:
        self.calls.append(list(messages))
        reply = self.script(messages, tools)
        prompt = sum([await self.count_tokens(m.content) for m in messages])
        if params.thinking and reply.thinking:
            yield ThinkingDelta(reply.thinking)
        words = reply.text.split(" ") if reply.text else []
        sent = 0
        delay = self.delay_s if reply.delay_s is None else reply.delay_s
        for i in range(0, len(words), self.chunk_words):
            if sent >= params.max_tokens:
                yield Done("length", prompt, sent)
                return
            if delay:
                await asyncio.sleep(delay)
            piece = " ".join(words[i : i + self.chunk_words])
            yield TextDelta(piece if i == 0 else " " + piece)
            sent += 1
        for call in reply.tool_calls:
            yield ToolCallEvent(call)
        yield Done("tool_calls" if reply.tool_calls else "stop", prompt, sent, 0.0, None)

    async def count_tokens(self, text: str) -> int:
        return max(1, math.ceil(len(text) / 4)) if text else 0

    async def close(self) -> None:
        self.closed = True


@dataclass
class HashEmbedder:
    """Bag-of-words vectors from hashed words: similar wording gives similar vectors."""

    dimensions: int = 64

    async def embed(self, texts: Sequence[str], kind: Literal["query", "document"]) -> list[list[float]]:  # noqa: ARG002
        out = []
        for text in texts:
            vec = [0.0] * self.dimensions
            for word in text.lower().split():
                digest = hashlib.blake2b(word.strip(".,;:!?\"'()").encode(), digest_size=4).digest()
                vec[int.from_bytes(digest, "little") % self.dimensions] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


@dataclass
class OverlapReranker:
    """Scores a passage by the share of query words it contains."""

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        words = {w.strip(".,;:!?").lower() for w in query.split() if len(w) > 2}
        scores = []
        for p in passages:
            have = {w.strip(".,;:!?").lower() for w in p.split()}
            scores.append(len(words & have) / max(1, len(words)))
        return scores


@dataclass
class MockTranscriber:
    """Returns a fixed transcript; records what it was given."""

    text: str = "What time does the garden open?"
    model_id: str = "mock-stt"
    device: str = "cpu"
    heard: list[tuple[int, str | None]] = field(default_factory=list[tuple[int, str | None]])

    async def transcribe(self, audio: Sequence[float], language: str | None) -> Transcript:
        self.heard.append((len(audio), language))
        return Transcript(self.text, language, round(len(audio) / 16_000, 2))

    async def close(self) -> None:
        return None


@dataclass
class MockSpeaker:
    """A quiet tone as long as the text would take to say (about 15 characters a second)."""

    model_id: str = "mock-tts"
    spoken: list[tuple[str, str, float]] = field(default_factory=list[tuple[str, str, float]])

    async def speak(self, text: str, voice: str, speed: float) -> bytes:
        import numpy as np

        from assistant.voice import encode_wav

        self.spoken.append((text, voice, speed))
        rate, seconds = 24_000, max(0.2, len(text) / 15 / speed)
        t = np.arange(int(rate * seconds)) / rate
        return encode_wav((0.025 * np.sin(2 * math.pi * 220 * t)).astype(np.float32), rate)

    async def voices(self) -> list[str]:
        return ["af_heart", "bf_emma"]

    async def close(self) -> None:
        return None
