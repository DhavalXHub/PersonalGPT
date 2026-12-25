"""The one engine interface. Everything that generates text goes through `Engine`.

Implementations: llama.cpp (`llamacpp.py`), Forge (`forge.py`) and a scripted mock for tests
(`mock.py`). Nothing outside this package imports a model library.
"""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text exactly as the model wrote it; parsed and validated by the caller


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    images: tuple[bytes, ...] = ()  # PNG or JPEG bytes, for vision models only


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of the arguments object


# Most tokens one picture may take (llama-server --image-max-tokens): the context check counts this much
# for each image, so a large photo cannot overflow the prompt.
IMAGE_TOKENS = 1024


@dataclass(frozen=True)
class GenerationParams:
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.0
    stop: tuple[str, ...] = ()
    thinking: bool = False
    seed: int | None = None


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ThinkingDelta:
    text: str


@dataclass(frozen=True)
class ToolCallEvent:
    call: ToolCall


@dataclass(frozen=True)
class Done:
    finish_reason: Literal["stop", "length", "tool_calls", "cancelled", "error"]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    time_to_first_token_s: float | None = None
    tokens_per_second: float | None = None
    error: str | None = None


Event = TextDelta | ThinkingDelta | ToolCallEvent | Done


@dataclass(frozen=True)
class EngineInfo:
    id: str
    label: str
    kind: Literal["llama.cpp", "forge", "mock"]
    context_tokens: int
    device: Literal["gpu", "cpu"]
    supports_tools: bool = False
    supports_thinking: bool = False
    supports_vision: bool = False
    # Keeps only the most recent tokens of a long prompt by itself (Forge), so the app neither
    # summarises the conversation nor refuses a message for it.
    rolling_context: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)


class Engine(Protocol):
    @property
    def info(self) -> EngineInfo: ...

    def chat(
        self, messages: Sequence[Message], params: GenerationParams, tools: Sequence[ToolSpec] = ()
    ) -> AsyncIterator[Event]:
        """Stream one assistant turn. Ends with exactly one `Done`. Closing the iterator cancels."""
        ...

    async def count_tokens(self, text: str) -> int: ...

    async def close(self) -> None: ...


class Embedder(Protocol):
    @property
    def dimensions(self) -> int: ...

    async def embed(self, texts: Sequence[str], kind: Literal["query", "document"]) -> list[list[float]]: ...


class Reranker(Protocol):
    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str | None  # as asked, or None when Whisper chose it
    audio_s: float


class Transcriber(Protocol):
    """Speech to text. `audio` is mono float32 at 16 kHz."""

    model_id: str
    device: str

    async def transcribe(self, audio: Any, language: str | None) -> Transcript: ...

    async def close(self) -> None: ...


class Speaker(Protocol):
    """Text to speech: one WAV per call."""

    model_id: str

    async def speak(self, text: str, voice: str, speed: float) -> bytes: ...

    async def voices(self) -> list[str]: ...

    async def close(self) -> None: ...


def embedder_id(embedder: object) -> str:
    """The name stored beside each vector: the model id, or the class for test embedders."""
    return str(getattr(embedder, "model_id", type(embedder).__name__))
