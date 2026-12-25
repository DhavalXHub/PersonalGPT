"""Forge engine: chat with a model trained in this repository (PyTorch, CPU or GPU).

Chat-tuned runs (stage F6) use the `<|role|>...<|end|>` template; base models continue the latest
user message as plain text, and say so in their notes.
"""

import asyncio
import contextlib
import threading
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch

from assistant.engines.base import Done, EngineInfo, Event, GenerationParams, Message, TextDelta, ToolSpec
from forge.chat import ROLES, chat_ids
from forge.export import load_run_model
from forge.generate import SamplingParams, stream_text
from forge.model import GPT
from forge.tokenizer import CHAT_TOKENS, ENDOFTEXT, CharTokenizer, Tokenizer, load_tokenizer
from forge.train import resolve


def chat_turns(messages: Sequence[Message]) -> list[tuple[str, str]]:
    return [(m.role, m.content) for m in messages if m.role in ROLES]


@dataclass
class ForgeEngine:
    run_dir: Path
    device: Literal["cpu", "cuda"] = "cpu"
    best: bool = True
    _model: GPT | None = None
    _tok: Tokenizer | CharTokenizer | None = None
    _chat: bool = False
    _context: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _closed: bool = False

    def load(self) -> None:
        if self._closed:  # the manager closed it to free the GPU; loading again would bypass the GPU lock
            raise RuntimeError(f"Forge {self.run_dir.name} was closed")
        model, config = load_run_model(
            self.run_dir, best=self.best and (self.run_dir / "ckpt" / "best.pt").exists()
        )
        self._model = model.to(self.device)
        self._tok = load_tokenizer(resolve(str(config["tokenizer"])))
        specials = getattr(self._tok, "specials", {})
        self._chat = config.get("stage") == "F6" and all(t in specials for t in CHAT_TOKENS)
        self._context = model.cfg.block_size

    @property
    def info(self) -> EngineInfo:
        """What the last load found. Reading it never loads weights, so it is safe after close()."""
        notes = (
            () if self._chat else ("Base model: it continues your text and does not follow instructions.",)
        )
        return EngineInfo(
            id=f"forge:{self.run_dir.name}",
            label=f"Forge {self.run_dir.name}",
            kind="forge",
            context_tokens=self._context,
            device="gpu" if self.device == "cuda" else "cpu",
            rolling_context=True,  # forge.generate slides its window when the context is full
            notes=notes,
        )

    def _stop_ids(self) -> tuple[int, ...]:
        specials: dict[str, int] = getattr(self._tok, "specials", {})
        names = ("<|end|>", ENDOFTEXT) if self._chat else (ENDOFTEXT,)
        return tuple(specials[n] for n in names if n in specials)

    async def chat(
        self, messages: Sequence[Message], params: GenerationParams, tools: Sequence[ToolSpec] = ()
    ) -> AsyncIterator[Event]:
        if tools:
            raise ValueError("Forge models have no tool calling; call chat() without tools")
        if self._model is None:
            await asyncio.to_thread(self.load)
        model, tok = self._model, self._tok
        assert model is not None and tok is not None
        prompt: str | list[int]
        if self._chat:
            assert isinstance(tok, Tokenizer)
            prompt = chat_ids(tok, chat_turns(messages))  # message text can never start a new turn
        else:
            prompt = next((m.content for m in reversed(messages) if m.role == "user"), "")
        sampling = SamplingParams(
            max_new_tokens=params.max_tokens,
            temperature=params.temperature,
            top_k=params.top_k,
            top_p=params.top_p,
            repetition_penalty=params.repetition_penalty,
            stop=params.stop,
            seed=params.seed,
        )
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        cancel = threading.Event()
        started = time.perf_counter()
        failed: list[BaseException] = []

        def work() -> None:
            with self._lock, torch.inference_mode():
                try:
                    for piece in stream_text(model, tok, prompt, sampling, self._stop_ids()):
                        if cancel.is_set():
                            break
                        loop.call_soon_threadsafe(queue.put_nowait, piece)
                except Exception as exc:  # noqa: BLE001  (raised again in the answer, below)
                    failed.append(exc)
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        first: float | None = None
        generated: list[str] = []
        try:
            while (piece := await queue.get()) is not None:
                first = first or time.perf_counter()
                generated.append(piece)
                yield TextDelta(piece)
        finally:
            cancel.set()
        if failed:
            raise failed[0]
        elapsed = time.perf_counter() - (first or started)
        completion = await self.count_tokens("".join(generated))
        speed = completion / elapsed if elapsed > 0 and completion else None
        ttft = None if first is None else first - started
        prompt_tokens = len(prompt) if isinstance(prompt, list) else await self.count_tokens(prompt)
        yield Done("stop", prompt_tokens, completion, ttft, speed)

    async def count_tokens(self, text: str) -> int:
        if self._tok is None:
            await asyncio.to_thread(self.load)
        assert self._tok is not None
        return len(self._tok.encode(text))

    async def close(self) -> None:
        self._closed = True
        self._model = None
        if self.device == "cuda":
            with contextlib.suppress(RuntimeError):
                torch.cuda.empty_cache()
