"""Model manager: which engine answers, on which device, inside the VRAM plan.

The GPU is shared with Forge training through the same lock file (`forge.gpulock`):
- if a training job holds the GPU, chat uses the small model on the CPU and says so;
- while the assistant holds the GPU, a job that asks for it (a pause request) makes the manager
  unload its GPU models and release the lock at the next check;
- if a model fails to load on the GPU (usually out of memory), it is retried on the CPU, with a notice.
"""

import asyncio
import contextlib
import dataclasses
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from assistant.catalog import CATALOG, ModelEntry, entry
from assistant.config import Settings
from assistant.engines.base import Embedder, Engine, Reranker
from forge.gpulock import GpuLock

Device = Literal["gpu", "cpu"]
EngineFactory = Callable[[str, Device], Awaitable[Engine]]
SMALL_MODEL = "qwen3.5-0.8b"
DEFAULT_MODEL = "qwen3.5-4b"
EMBED_MODEL = "qwen3-embedding-0.6b"
RERANK_MODEL = "qwen3-reranker-0.6b"
RETRIEVAL_CONTEXT = 4096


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


class ModelManager:
    def __init__(
        self,
        settings: Settings,
        factory: EngineFactory | None = None,
        lock: GpuLock | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.factory = factory or self._default_factory
        self.lock = lock or GpuLock(settings.runs)
        self._engines: dict[tuple[str, Device], Engine] = {}
        self._loading = asyncio.Lock()
        # Retrieval models sit on the GPU beside the chat model, or on the CPU while training holds it.
        self._retrieval: dict[tuple[str, Device], Any] = {}
        self._retrieval_lock = asyncio.Lock()
        self.embed_model = EMBED_MODEL
        self.rerank_model: str | None = RERANK_MODEL
        self._fixed_embedder, self._fixed_reranker = embedder, reranker  # tests and the demo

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
        return [{"id": mid, "device": dev} for (mid, dev) in self._engines] + [
            {"id": mid, "device": dev} for (mid, dev) in self._retrieval
        ]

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

    async def yield_gpu_if_asked(self) -> bool:
        """Unload GPU models and release the lock when another job asks for the GPU."""
        if not self._we_hold_gpu() or not self.lock.pause_requested():
            return False
        await self.unload(device="gpu")
        self.lock.release()
        return True

    async def watch(self, interval_s: float = 3.0) -> None:
        while True:
            await self.yield_gpu_if_asked()
            await asyncio.sleep(interval_s)

    # -- engines -----------------------------------------------------------------------------------
    async def chat_engine(self, model_id: str | None) -> Choice:
        model_id = model_id or DEFAULT_MODEL
        if model_id.startswith("forge:"):
            device: Device = "cpu" if self.gpu_holder() else "gpu"
            return Choice(await self._get(model_id, device))
        e = entry(model_id)
        if not e.available(self.settings.models):
            raise ModelUnavailableError(f"{e.label} is not downloaded. Run scripts\\setup.ps1 to fetch it.")
        if e.role == "small":
            return Choice(await self._get(model_id, "cpu"))
        busy = self.gpu_holder()
        if busy is not None:
            small = entry(SMALL_MODEL)
            notice = f"The GPU is busy with {busy}, so {small.label} answers on the CPU instead of {e.label}."
            return Choice(await self._get(SMALL_MODEL, "cpu"), notice)
        if not self._we_hold_gpu() and not self.lock.try_acquire("assistant"):
            small = entry(SMALL_MODEL)
            return Choice(
                await self._get(SMALL_MODEL, "cpu"), f"The GPU is busy, so {small.label} answers on the CPU."
            )
        await self._unload_other_gpu_models(model_id)
        try:
            return Choice(await self._get(model_id, "gpu"))
        except Exception:  # noqa: BLE001  (any load failure on the GPU falls back to the CPU, and says so)
            await self.unload(device="gpu")
            self.lock.release()
            return Choice(
                await self._get(model_id, "cpu"),
                f"{e.label} did not fit on the GPU, so it runs on the CPU and will be slower.",
            )

    async def small_engine(self) -> Engine:
        return await self._get(SMALL_MODEL, "cpu")

    async def _get(self, model_id: str, device: Device) -> Engine:
        async with self._loading:
            key = (model_id, device)
            if key not in self._engines:
                self._engines[key] = await self.factory(model_id, device)
            return self._engines[key]

    async def _unload_other_gpu_models(self, keep: str) -> None:
        for mid, dev in list(self._engines):
            if dev == "gpu" and mid != keep:
                await self._engines.pop((mid, dev)).close()

    async def embedder(self) -> Embedder:
        if self._fixed_embedder is not None:
            return self._fixed_embedder
        return await self._retrieval_server(self.embed_model, "embedding")

    async def reranker(self) -> Reranker | None:
        if self._fixed_embedder is not None:
            return self._fixed_reranker
        if self.rerank_model is None or not entry(self.rerank_model).available(self.settings.models):
            return None
        return await self._retrieval_server(self.rerank_model, "rerank")

    def _retrieval_device(self) -> Device:
        """The GPU unless another job holds it; on the GPU these small models share the lock with chat."""
        if self.gpu_holder() is not None:
            return "cpu"
        return "gpu" if self._we_hold_gpu() or self.lock.try_acquire("assistant") else "cpu"

    async def _retrieval_server(self, model_id: str, mode: Literal["embedding", "rerank"]) -> Any:
        async with self._retrieval_lock:
            device = self._retrieval_device()
            if (model_id, device) in self._retrieval:
                return self._retrieval[(model_id, device)]
            for other in [k for k in self._retrieval if k[0] == model_id]:
                with contextlib.suppress(Exception):
                    await self._retrieval.pop(other).server.stop()
            try:
                found = await self._start_retrieval(model_id, mode, device)
            except ModelUnavailableError:
                raise
            except Exception:  # a GPU load failure falls back to the CPU
                if device == "cpu":
                    raise
                device = "cpu"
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

    async def unload(self, device: Device | None = None) -> None:
        for key in list(self._engines):
            if device is None or key[1] == device:
                with contextlib.suppress(Exception):
                    await self._engines.pop(key).close()
        for key in list(self._retrieval):
            if device is None or key[1] == device:
                with contextlib.suppress(Exception):
                    await self._retrieval.pop(key).server.stop()
        gpu_in_use = any(dev == "gpu" for _, dev in [*self._engines, *self._retrieval])
        if device in (None, "gpu") and not gpu_in_use:
            self.lock.release()

    async def close(self) -> None:
        await self.unload()

    # -- real engines ------------------------------------------------------------------------------
    async def _default_factory(self, model_id: str, device: Device) -> Engine:
        if model_id.startswith("forge:"):
            from assistant.engines.forge import ForgeEngine

            run = self.settings.runs / model_id.removeprefix("forge:")
            return ForgeEngine(run, device="cuda" if device == "gpu" else "cpu")
        from assistant.engines.llamacpp import LlamaCppEngine, LlamaServer

        e = entry(model_id)
        server = LlamaServer(self.server_spec(e, device))
        await server.start()
        return LlamaCppEngine(server, e.id, e.label, e.tools, e.thinking, e.vision and device == "gpu")

    def server_spec(self, e: ModelEntry, device: Device, context: int = 8192) -> Any:
        from assistant.engines.llamacpp import ServerSpec

        binaries = sorted((self.settings.models / "engines").glob("llama.cpp-*/llama-server.exe"))
        if not binaries:
            raise ModelUnavailableError("llama-server is missing. Run scripts\\setup.ps1.")
        return ServerSpec(
            binary=binaries[-1],
            model=e.path(self.settings.models),
            context=context if device == "gpu" else min(context, 4096),
            gpu_layers=99 if device == "gpu" else 0,
            mmproj=e.mmproj_path(self.settings.models) if device == "gpu" else None,
            flash_attention=device == "gpu",
            kv_type="q8_0" if device == "gpu" else "f16",
            cpu_moe=e.cpu_moe,
        )
