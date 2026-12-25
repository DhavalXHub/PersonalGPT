"""Whisper speech to text through PyTorch and transformers, from the publisher's safetensors only.

The model loads on first use, on the GPU in float16 or on the CPU in float32. Recordings longer than
30 seconds use Whisper's long-form decoding (sequential 30-second windows with timestamps).
"""

import asyncio
import gc
import threading
import time
from pathlib import Path
from typing import Any

from assistant.engines.base import Transcript

RATE = 16_000
WINDOW_S = 30.0


class WhisperTranscriber:
    def __init__(self, model_dir: Path, model_id: str, device: str) -> None:
        self.model_dir, self.model_id, self.device = model_dir, model_id, device
        self._model: Any = None
        self._processor: Any = None
        self._closed = False
        self._lock = threading.Lock()
        self.load_s: float | None = None

    def _load(self) -> tuple[Any, Any]:
        import torch

        if self._closed:  # the manager closed it to free the GPU; loading again would bypass the GPU lock
            raise RuntimeError(f"{self.model_id} was closed")
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        started = time.monotonic()
        dtype = torch.float16 if self.device == "gpu" else torch.float32
        self._processor = WhisperProcessor.from_pretrained(self.model_dir, local_files_only=True)
        model: Any = WhisperForConditionalGeneration.from_pretrained(
            self.model_dir, local_files_only=True, use_safetensors=True, dtype=dtype, use_kernels=False
        )
        self._model = model.to("cuda" if self.device == "gpu" else "cpu").eval()
        self.load_s = round(time.monotonic() - started, 2)
        return self._model, self._processor

    def _run(self, audio: Any, language: str | None) -> Transcript:
        import torch

        with self._lock:
            model, processor = (self._model, self._processor) if self._model is not None else self._load()
            seconds = len(audio) / RATE
            long_form = seconds > WINDOW_S
            inputs = processor(
                audio, sampling_rate=RATE, return_tensors="pt",
                truncation=not long_form, padding="longest" if long_form else "max_length",
                return_attention_mask=True,
            )  # fmt: skip
            target = model.device
            features = inputs.input_features.to(target, dtype=model.dtype)
            kwargs: dict[str, Any] = {
                "task": "transcribe",
                "attention_mask": inputs.attention_mask.to(target),
            }
            if language:
                kwargs["language"] = language
            if long_form:
                kwargs |= {"return_timestamps": True, "condition_on_prev_tokens": False}
            with torch.inference_mode():
                ids = model.generate(features, **kwargs)
            text = processor.batch_decode(ids, skip_special_tokens=True)[0]
        return Transcript(" ".join(text.split()), language, round(seconds, 2))

    async def transcribe(self, audio: Any, language: str | None) -> Transcript:
        return await asyncio.to_thread(self._run, audio, language)

    async def close(self) -> None:
        # A transcription may hold the lock for many seconds: wait in a thread, not on the event loop.
        await asyncio.to_thread(self._release)

    def _release(self) -> None:
        self._closed = True
        with self._lock:
            self._model = self._processor = None
        gc.collect()
        if self.device == "gpu":
            import torch

            torch.cuda.empty_cache()
