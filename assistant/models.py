"""Model manager: which engine answers, on which device, inside the VRAM plan.

The GPU is shared with Forge training through the same lock file (`forge.gpulock`):
- if a training job holds the GPU, chat uses the small model on the CPU and says so;
- while the assistant holds the GPU, a job that asks for it (a pause request) gets it: nothing new
  goes onto the GPU, answers streaming from it finish, then its models are unloaded and the lock released;
- if a model fails to load on the GPU (usually out of memory), it is retried on the CPU, with a notice.

Three rules keep this simple (decision 40): `_claim_gpu` is the only way to take the GPU, a load onto
the GPU counts as use until its engine is registered, and `_release_gpu_if_idle` is the only way to let
it go. The watcher also unloads anything left on the GPU without the lock.
"""

import asyncio
import collections
import contextlib
import dataclasses
import logging
import os
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from assistant import logs
from assistant.catalog import CATALOG, ModelEntry, entry
from assistant.config import Settings
from assistant.engines.base import Embedder, Engine, Reranker, Speaker, Transcriber, embedder_id
from forge.gpulock import ASSISTANT_JOB, GpuLock

Device = Literal["gpu", "cpu"]
EngineFactory = Callable[[str, Device], Awaitable[Engine]]
SMALL_MODEL = "qwen3.5-0.8b"
DEFAULT_MODEL = "qwen3.5-4b"
EMBED_MODEL = "qwen3-embedding-0.6b"
RERANK_MODEL = "qwen3-reranker-0.6b"
RETRIEVAL_CONTEXT = 4096
STT_GPU, STT_CPU = "whisper-large-v3-turbo", "whisper-small"
TTS_MODEL = "kokoro-82m"
VRAM_PLAN_GB = 5.2  # section 7


@dataclass(frozen=True)
class Choice:
    engine: Engine
    notice: str | None = None


class ModelUnavailableError(RuntimeError):
    pass


def forge_runs(runs: Path) -> list[dict[str, Any]]:
    found = []
    for ckpt in sorted(runs.glob("*/ckpt")):
        if (ckpt / "best.pt").exists() or any(ckpt.glob("step_*.pt")):
            name = ckpt.parent.name
            if name.endswith("throughput-test"):
                continue
            found.append({"id": f"forge:{name}", "label": f"Forge {name}", "kind": "forge", "role": "chat"})
    return found


async def _stop(closing: Awaitable[None]) -> None:
    """Close a model server during cleanup. One that already died may raise while closing: that is
    logged, and the cleanup goes on to the next one."""
    try:
        await closing
    except (OSError, RuntimeError, TimeoutError, httpx.HTTPError) as exc:  # a dead process, a closed client
        logs.event("close_failed", logging.WARNING, error=type(exc).__name__, where=logs.frames(exc)[-1:])


def _alive(retrieval: Any) -> bool:
    """False once a retrieval model's server process has stopped, so the next request starts it again."""
    return bool(getattr(retrieval.server, "running", True))


class ModelManager:
    def __init__(
        self,
        settings: Settings,
        factory: EngineFactory | None = None,
        lock: GpuLock | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        transcriber: Transcriber | None = None,
        speaker: Speaker | None = None,
    ) -> None:
        self.settings = settings
        self.factory = factory or self._default_factory
        self.lock = lock or GpuLock(settings.runs)
        self._engines: dict[tuple[str, Device], Engine] = {}
        self._vision: set[str] = set()  # chat models whose GPU server has its vision projector loaded
        self._loading = asyncio.Lock()
        self._gpu_loads = 0  # loads onto the GPU in progress: until registered, nothing else shows them
        self._users: collections.Counter[int] = collections.Counter()  # answers streaming, by engine
        self._idle = asyncio.Event()  # set (and replaced) whenever an answer finishes
        # Retrieval models sit on the GPU beside the chat model, or on the CPU while training holds it.
        self._retrieval: dict[tuple[str, Device], Any] = {}
        self._retrieval_lock = asyncio.Lock()
        # Questions and memories are embedded on the CPU (decision 36); the GPU embedder is loaded only
        # while files are being indexed, and stopped when the last indexing job ends.
        self._query_embedder: Any = None
        self._indexing = 0
        self.embed_model = EMBED_MODEL
        self.rerank_model: str | None = RERANK_MODEL
        self._fixed_embedder, self._fixed_reranker = embedder, reranker  # tests and the demo
        self._fixed_transcriber, self._fixed_speaker = transcriber, speaker
        self._stt: Transcriber | None = None
        self._tts: Speaker | None = None
        self._voice_lock = asyncio.Lock()
        # Model id -> the style adapter to load with it, if one won its evaluation and is switched on.
        self.style_adapter: Callable[[str], Path | None] = lambda _model_id: None

    # -- what exists -------------------------------------------------------------------------------
    def list_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for e in CATALOG:
            if e.role in ("chat", "small"):
                out.append(
                    {
                        "id": e.id,
                        "label": e.label,
                        "kind": "llama.cpp",
                        "role": e.role,
                        "available": e.available(self.settings.models),
                        "thinking": e.thinking,
                        "vision": e.vision,
                        "tools": e.tools,
                    }
                )
        out += [
            {**r, "available": True, "thinking": False, "vision": False, "tools": False}
            for r in forge_runs(self.settings.runs)
        ]
        return out

    def loaded(self) -> list[dict[str, str]]:
        voice = [
            {"id": m.model_id, "device": getattr(m, "device", "cpu")} for m in (self._stt, self._tts) if m
        ]
        return [
            *({"id": mid, "device": dev} for (mid, dev) in self._engines),
            *({"id": mid, "device": dev} for (mid, dev) in self._retrieval),
            *([{"id": self._query_embedder.model_id, "device": "cpu"}] if self._query_embedder else []),
            *voice,
        ]

    def planned_gpu_gb(self) -> float:
        """The VRAM plan of what is on the GPU now, from the catalog's estimates."""
        total = 0.0
        for item in self.loaded():
            if item["device"] == "gpu":
                total += entry(item["id"]).vram_gb if not item["id"].startswith("forge:") else 1.0
        return round(total, 2)

    # -- the GPU -----------------------------------------------------------------------------------
    def _we_hold_gpu(self) -> bool:
        holder = self.lock.holder()
        return holder is not None and holder.get("pid") == os.getpid()

    def gpu_holder(self) -> str | None:
        """The job that holds the GPU, if it is not us."""
        holder = self.lock.holder()
        if holder is None or holder.get("pid") == os.getpid():
            return None
        return str(holder.get("job", "another job"))

    def _claim_gpu(self) -> bool:
        """May a model go onto the GPU? Only while no other job holds it or asks for it: while a request
        waits nothing new goes there, so the hand-over below can finish."""
        if self.lock.pause_requested():
            return False
        return self._we_hold_gpu() or (self.gpu_holder() is None and self.lock.try_acquire(ASSISTANT_JOB))

    @contextlib.contextmanager
    def _gpu_load(self) -> Generator[None]:
        self._gpu_loads += 1
        try:
            yield
        finally:
            self._gpu_loads -= 1

    def _release_gpu_if_idle(self) -> None:
        """The one place the lock is let go: only when nothing is on the GPU or on its way there."""
        if not self._gpu_in_use():
            self.lock.release(ASSISTANT_JOB)  # never the lock an evaluation in this process holds

    def _gpu_busy(self) -> bool:
        """An answer streams from a model on the GPU, or an embedding or rerank call runs there."""
        answers = any(self._users[id(e)] for (_, device), e in self._engines.items() if device == "gpu")
        calls = any(
            getattr(r, "in_flight", 0) for (_, device), r in self._retrieval.items() if device == "gpu"
        )
        return answers or calls

    async def yield_gpu_if_asked(self) -> bool:
        """Give the GPU to a job that asks for it: nothing new goes onto it (`_claim_gpu`), answers
        streaming from it (each capped at the answer limit) and retrieval calls finish, then its models
        are unloaded. Checked again under the locks: a load in progress may have handed a model to a turn."""
        if not self._we_hold_gpu() or not self.lock.pause_requested():
            return False
        while True:
            for engine in [e for (_, device), e in list(self._engines.items()) if device == "gpu"]:
                await self._wait_idle(engine)
            # Loads happen under these locks, so none is in progress once all three are held. No other
            # path holds two of them, so taking all three in this order cannot deadlock.
            async with self._loading, self._retrieval_lock, self._voice_lock:
                if not self._gpu_busy():
                    await self.unload(device="gpu")
                    self.lock.release(ASSISTANT_JOB)
                    break
            await asyncio.sleep(0.05)
        logs.event("gpu_yielded", job=(self.lock.holder() or {}).get("job"))
        return True

    async def keep_gpu_rule(self) -> bool:
        """Models stay on the GPU only while the assistant holds its lock. If the lock was lost anyway,
        take it back, or unload them so they never sit beside another job's work."""
        if self._we_hold_gpu() or not self._gpu_in_use() or self._claim_gpu():
            return False
        async with self._loading, self._retrieval_lock, self._voice_lock:
            if self._we_hold_gpu() or self._claim_gpu():
                return False
            await self.unload(device="gpu")
        logs.event("gpu_models_unloaded", logging.WARNING, holder=self.gpu_holder())
        return True

    async def watch(self, interval_s: float = 3.0) -> None:
        """Apply the two GPU rules every few seconds for as long as the app runs. One failed look is
        logged and the next one tried: a watcher that died would leave training waiting for ever."""
        while True:
            try:
                await self.yield_gpu_if_asked()
                await self.keep_gpu_rule()
            except Exception as exc:  # noqa: BLE001  (logged; the watcher must outlive one failed look)
                logs.event("gpu_watch_failed", logging.ERROR, error=type(exc).__name__, detail=str(exc)[:200])
            await asyncio.sleep(interval_s)

    # -- engines -----------------------------------------------------------------------------------
    async def chat_engine(self, model_id: str | None, vision: bool = False) -> Choice:
        """The engine for a turn. `vision`: the turn has an image, so a model that can see gets its
        vision projector, loaded only now (its server restarts once) and kept until the GPU is freed."""
        model_id = model_id or DEFAULT_MODEL
        if model_id.startswith("forge:"):
            if model_id not in {run["id"] for run in forge_runs(self.settings.runs)}:
                raise ModelUnavailableError(
                    f"There is no Forge run called {model_id.removeprefix('forge:')}."
                )
            try:
                engine = await self._gpu_engine(model_id)
            except Exception as exc:  # noqa: BLE001  (any load failure on the GPU falls back to the CPU, and says so)
                return await self._cpu_after_gpu_failure(
                    model_id, f"Forge {model_id.removeprefix('forge:')}", exc
                )
            return Choice(engine or await self._get(model_id, "cpu"))
        try:
            e = entry(model_id)
        except KeyError:
            raise ModelUnavailableError(f"There is no model called {model_id}.") from None
        if not e.available(self.settings.models):
            raise ModelUnavailableError(f"{e.label} is not downloaded. Run scripts\\setup.ps1 to fetch it.")
        if e.role == "small":
            return Choice(await self._get(model_id, "cpu"))
        if not self._claim_gpu():
            return await self._small_on_cpu(e)
        await self._unload_other_gpu_models(model_id)
        await self._make_room_for(e)
        if vision and e.vision and model_id not in self._vision:
            self._vision.add(model_id)  # the next start of this model brings its vision projector
            for old in await self._pop_idle(lambda key: key == (model_id, "gpu")):
                await old.close()
            logs.event("vision_projector_loaded", model=model_id)
        try:
            engine = await self._gpu_engine(model_id)
        except Exception as exc:  # noqa: BLE001  (any load failure on the GPU falls back to the CPU, and says so)
            return await self._cpu_after_gpu_failure(model_id, e.label, exc)
        return Choice(engine) if engine is not None else await self._small_on_cpu(e)

    async def _cpu_after_gpu_failure(self, model_id: str, label: str, exc: Exception) -> Choice:
        logs.event("gpu_load_failed", logging.WARNING, model=model_id, error=type(exc).__name__)
        self._release_gpu_if_idle()  # what else is on the GPU may be serving another request
        notice = f"{label} did not fit on the GPU, so it runs on the CPU and will be slower."
        return Choice(await self._get(model_id, "cpu"), notice)

    async def _small_on_cpu(self, e: ModelEntry) -> Choice:
        logs.event("cpu_fallback", model=e.id, reason="gpu busy")
        small, busy = entry(SMALL_MODEL), self.gpu_holder() or self.lock.requester()
        where = f"The GPU is busy with {busy}" if busy else "The GPU is busy"
        notice = f"{where}, so {small.label} answers on the CPU instead of {e.label}."
        return Choice(await self._get(SMALL_MODEL, "cpu"), notice)

    async def _gpu_engine(self, model_id: str) -> Engine | None:
        """The model on the GPU as the only chat model there, or None when the GPU went to another job
        while this waited for another conversation's answer. The check and the load happen under one
        lock, so a model still loading for another conversation is never joined by a second one."""
        while True:
            if not self._claim_gpu():
                return None
            await self._unload_other_gpu_models(model_id)
            async with self._loading:
                if not self._claim_gpu():
                    return None
                if not any(dev == "gpu" and mid != model_id for mid, dev in self._engines):
                    with self._gpu_load():
                        return await self._load(model_id, "gpu")

    async def small_engine(self) -> Engine:
        return await self._get(SMALL_MODEL, "cpu")

    async def discard(self, engine: Engine) -> None:
        """Drop an engine that failed (its process died, say), so the next request starts a fresh one."""
        for key, value in list(self._engines.items()):
            if value is engine:
                del self._engines[key]
                self._vision.discard(key[0])
        await _stop(engine.close())

    async def _get(self, model_id: str, device: Device) -> Engine:
        async with self._loading:
            return await self._load(model_id, device)

    async def _load(self, model_id: str, device: Device) -> Engine:
        """The engine, started now if needed or if its server died. The caller holds `_loading`."""
        key = (model_id, device)
        server = getattr(self._engines.get(key), "server", None)
        if server is not None and not getattr(server, "running", True):
            logs.event("engine_restarted", logging.WARNING, model=model_id, device=device)
            dead = self._engines.pop(key)
            await _stop(dead.close())
        if key not in self._engines:
            started = time.perf_counter()
            self._engines[key] = await self.factory(model_id, device)
            logs.event("model_loaded", model=model_id, device=device,
                       seconds=round(time.perf_counter() - started, 1))  # fmt: skip
        return self._engines[key]

    @contextlib.contextmanager
    def using(self, engine: Engine) -> Generator[None]:
        """Mark an engine busy while an answer streams from it."""
        self._users[id(engine)] += 1
        try:
            yield
        finally:
            self._users[id(engine)] -= 1
            if self._users[id(engine)] <= 0:
                del self._users[id(engine)]
            self._idle.set()
            self._idle = asyncio.Event()

    async def _wait_idle(self, engine: Engine) -> None:
        """Wait until no answer streams from the engine: a model switch in one conversation then
        queues behind an answer in another, instead of cutting it off."""
        while self._users[id(engine)] > 0:
            await self._idle.wait()

    async def _unload_other_gpu_models(self, keep: str) -> None:
        for key in [k for k in self._engines if k[1] == "gpu" and k[0] != keep]:
            engine = self._engines.get(key)
            if engine is None:
                continue
            await self._wait_idle(engine)
            if self._engines.get(key) is engine:
                await self._engines.pop(key).close()

    async def embedder(self) -> Embedder:
        if self._fixed_embedder is not None:
            return self._fixed_embedder
        return await self._retrieval_server(self.embed_model, "embedding")

    def embed_model_name(self) -> str:
        """The name stored beside each vector, known without starting the model."""
        return embedder_id(self._fixed_embedder) if self._fixed_embedder is not None else self.embed_model

    async def query_embedder(self) -> Embedder:
        """The embedder for a question or a memory: a few dozen tokens, which the CPU embeds in a fraction
        of a second, so in retrieval mode the GPU holds only the chat model and the reranker. It is never
        the indexing embedder, which a scan ending may stop while a question is being embedded."""
        if self._fixed_embedder is not None:
            return self._fixed_embedder
        async with self._retrieval_lock:
            current = self._query_embedder
            if current is not None and (
                getattr(current, "model_id", None) != self.embed_model or not _alive(current)
            ):
                await _stop(current.server.stop())
                current = self._query_embedder = None
            if current is None:
                current = self._query_embedder = await self._start_retrieval(
                    self.embed_model, "embedding", "cpu"
                )
            return current

    @contextlib.asynccontextmanager
    async def indexing(self) -> AsyncGenerator[None]:
        """Hold the GPU embedder for a scan or a dropped file; the last job to finish stops it."""
        self._indexing += 1
        try:
            yield
        finally:
            self._indexing -= 1
            if self._indexing == 0:
                async with self._retrieval_lock:
                    found = self._retrieval.pop((self.embed_model, "gpu"), None)
                if found is not None:
                    await _stop(found.server.stop())
                    self._release_gpu_if_idle()

    def _gpu_in_use(self) -> bool:
        on_gpu = any(dev == "gpu" for _, dev in [*self._engines, *self._retrieval])
        return self._gpu_loads > 0 or on_gpu or (self._stt is not None and self._stt.device == "gpu")

    async def reranker(self) -> Reranker | None:
        if self._fixed_embedder is not None:
            return self._fixed_reranker
        if self.rerank_model is None or not entry(self.rerank_model).available(self.settings.models):
            return None
        return await self._retrieval_server(self.rerank_model, "rerank")

    def _retrieval_device(self) -> Device:
        """The GPU unless another job holds it; on the GPU these small models share the lock with chat."""
        return "gpu" if self._claim_gpu() else "cpu"

    async def _retrieval_server(self, model_id: str, mode: Literal["embedding", "rerank"]) -> Any:
        async with self._retrieval_lock:
            device = self._retrieval_device()
            found = self._retrieval.get((model_id, device))
            if found is not None and _alive(found):
                return found
            for other in [k for k in self._retrieval if k[0] == model_id]:
                # One still embedding or reranking for another request stays until it is idle: stopping
                # it failed that request (round 5, row 5.6). A GPU one is retired by the hand-over,
                # which waits for its calls; a CPU one by the next switch that finds it idle.
                if not getattr(self._retrieval[other], "in_flight", 0):
                    await _stop(self._retrieval.pop(other).server.stop())
            try:
                with self._gpu_load() if device == "gpu" else contextlib.nullcontext():
                    found = await self._start_retrieval(model_id, mode, device)
            except ModelUnavailableError:
                raise
            except Exception:  # a GPU load failure falls back to the CPU
                if device == "cpu":
                    raise
                device = "cpu"
                self._release_gpu_if_idle()
                found = await self._start_retrieval(model_id, mode, device)
            self._retrieval[(model_id, device)] = found
            return found

    async def _start_retrieval(
        self, model_id: str, mode: Literal["embedding", "rerank"], device: Device
    ) -> Any:
        from assistant.engines.llamacpp import LlamaCppEmbedder, LlamaCppReranker, LlamaServer

        e = entry(model_id)
        if not e.available(self.settings.models):
            raise ModelUnavailableError(f"{e.label} is not downloaded. Run scripts\\setup.ps1 to fetch it.")
        base = self.server_spec(e, device, RETRIEVAL_CONTEXT)
        spec = dataclasses.replace(base, mode=mode, pooling=e.pooling, kv_type="f16")
        server = LlamaServer(spec)
        await server.start()
        if mode == "embedding":
            return LlamaCppEmbedder(server, e.dimensions, e.id, e.query_prefix, e.document_prefix, device)
        return LlamaCppReranker(server, e.id, device)

    # -- speech ------------------------------------------------------------------------------------
    def _stt_placement(self) -> tuple[str, Device]:
        """The best Whisper that fits the plan: turbo on the GPU, else small on the GPU, else on the CPU."""
        current = self._stt
        on_gpu = entry(current.model_id).vram_gb if current is not None and current.device == "gpu" else 0.0
        others = self.planned_gpu_gb() - on_gpu
        for model_id in (STT_GPU, STT_CPU):
            e = entry(model_id)
            if e.available(self.settings.models) and others + e.vram_gb <= VRAM_PLAN_GB:
                if self._retrieval_device() == "gpu":
                    return model_id, "gpu"
                break
        return STT_CPU, "cpu"

    async def transcriber(self) -> Transcriber:
        if self._fixed_transcriber is not None:
            return self._fixed_transcriber
        async with self._voice_lock:
            model_id, device = self._stt_placement()
            if self._stt is not None and (self._stt.model_id, self._stt.device) == (model_id, device):
                return self._stt
            from assistant.engines.whisper import WhisperTranscriber

            e = entry(model_id)
            if not e.available(self.settings.models):
                self._release_gpu_if_idle()
                raise ModelUnavailableError(
                    f"{e.label} is not downloaded. Run scripts\\setup.ps1 to fetch it."
                )
            with self._gpu_load() if device == "gpu" else contextlib.nullcontext():
                if self._stt is not None:
                    await self._stt.close()
                    self._stt = None
                self._stt = WhisperTranscriber(e.path(self.settings.models).parent, model_id, device)
            if device == "cpu":
                self._release_gpu_if_idle()
            return self._stt

    async def _make_room_for(self, e: ModelEntry) -> None:
        """Chat comes first: Whisper leaves the GPU when the chat model would pass the plan beside it."""
        stt = self._stt
        if stt is None or stt.device != "gpu":
            return
        loaded = (e.id, "gpu") in self._engines
        if self.planned_gpu_gb() + (0.0 if loaded else e.vram_gb) > VRAM_PLAN_GB:
            async with self._voice_lock:
                stt = self._stt  # read again: a transcriber may have been replaced while this waited
                if stt is not None and stt.device == "gpu":
                    await stt.close()
                    self._stt = None

    async def speaker(self) -> Speaker:
        """Kokoro on the CPU: it speaks about four times faster than real time there (decision 29)."""
        if self._fixed_speaker is not None:
            return self._fixed_speaker
        async with self._voice_lock:
            if self._tts is None:
                from assistant.engines.llamacpp import LlamaCppSpeaker, LlamaServer

                e = entry(TTS_MODEL)
                if not e.available(self.settings.models):
                    raise ModelUnavailableError(
                        f"{e.label} is not downloaded. Run scripts\\setup.ps1 to fetch it."
                    )
                spec = dataclasses.replace(
                    self.server_spec(e, "cpu", 4096), mode="tts", mmproj=e.mmproj_path(self.settings.models)
                )
                server = LlamaServer(spec)
                await server.start()
                self._tts = LlamaCppSpeaker(server, e.id)
            return self._tts

    async def unload(self, device: Device | None = None) -> None:
        if self._stt is not None and (device is None or self._stt.device == device):
            await _stop(self._stt.close())
            self._stt = None
        if self._tts is not None and device in (None, "cpu"):
            await _stop(self._tts.close())
            self._tts = None
        for key in list(self._engines):
            if device is None or key[1] == device:
                await _stop(self._engines.pop(key).close())
        if device in (None, "gpu"):
            self._vision.clear()
        for key in list(self._retrieval):
            if device is None or key[1] == device:
                await _stop(self._retrieval.pop(key).server.stop())
        if device in (None, "cpu") and self._query_embedder is not None:
            await _stop(self._query_embedder.server.stop())
            self._query_embedder = None
        if device in (None, "gpu"):
            self._release_gpu_if_idle()

    async def close(self) -> None:
        await self.unload()

    async def restart(self, model_id: str) -> None:
        """Close a chat model's servers so the next answer starts it again (after the style changes)."""
        for engine in await self._pop_idle(lambda key: key[0] == model_id):
            await _stop(engine.close())

    async def _pop_idle(self, match: Callable[[tuple[str, Device]], bool]) -> list[Engine]:
        """Take out the matching engines once no answer streams from them; the caller closes them.
        Checked again under `_loading`: a load that was in progress may have handed one to a turn."""
        while True:
            for engine in [v for k, v in self._engines.items() if match(k)]:
                await self._wait_idle(engine)
            async with self._loading:
                keys = [k for k in self._engines if match(k)]
                if not any(self._users[id(self._engines[k])] for k in keys):
                    return [self._engines.pop(k) for k in keys]

    def busy_elsewhere(self, model_id: str) -> str | None:
        """The model answering in another conversation on the GPU that `model_id` would wait for."""
        if model_id == SMALL_MODEL:  # the only small model, which always runs on the CPU
            return None
        for (mid, device), engine in self._engines.items():
            if device == "gpu" and mid != model_id and self._users[id(engine)]:
                return engine.info.label
        return None

    # -- real engines ------------------------------------------------------------------------------
    async def _default_factory(self, model_id: str, device: Device) -> Engine:
        if model_id.startswith("forge:"):
            from assistant.engines.forge import ForgeEngine

            run = self.settings.runs / model_id.removeprefix("forge:")
            engine = ForgeEngine(run, device="cuda" if device == "gpu" else "cpu")
            await asyncio.to_thread(engine.load)  # off the event loop, and before the turn reads its info
            return engine
        from assistant.engines.llamacpp import LlamaCppEngine, LlamaServer

        e = entry(model_id)
        spec = self.chat_spec(e, device)
        server = LlamaServer(spec)
        await server.start()
        return LlamaCppEngine(server, e.id, e.label, e.tools, e.thinking, spec.mmproj is not None)

    def chat_spec(self, e: ModelEntry, device: Device) -> Any:
        """A chat model's server, with its style adapter (llama-server --lora) when one applies, and its
        vision projector only after a turn with an image asked for it."""
        vision = device == "gpu" and e.vision and e.id in self._vision
        return dataclasses.replace(self.server_spec(e, device, vision=vision), lora=self.style_adapter(e.id))

    def server_spec(self, e: ModelEntry, device: Device, context: int = 8192, vision: bool = False) -> Any:
        from assistant.engines.llamacpp import ServerSpec

        binaries = sorted((self.settings.models / "engines").glob("llama.cpp-*/llama-server.exe"))
        if not binaries:
            raise ModelUnavailableError("llama-server is missing. Run scripts\\setup.ps1.")
        return ServerSpec(
            binary=binaries[-1],
            model=e.path(self.settings.models),
            context=context if device == "gpu" else min(context, 4096),
            gpu_layers=99 if device == "gpu" else 0,
            mmproj=e.mmproj_path(self.settings.models) if vision and device == "gpu" else None,
            flash_attention=device == "gpu",
            kv_type="q8_0" if device == "gpu" else "f16",
            cpu_moe=e.cpu_moe,
        )
