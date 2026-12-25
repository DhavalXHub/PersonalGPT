"""The models PersonalGPT knows how to run, where their files live and what they can do.

VRAM figures are planning estimates for 8,192 tokens of context with a q8_0 KV cache; the measured
numbers replace them in docs/BUDGET.md and docs/DECISIONS.md.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Role = Literal["chat", "small", "embed", "rerank", "vision", "stt", "tts"]


@dataclass(frozen=True)
class ModelEntry:
    id: str
    label: str
    role: Role
    file: str  # relative to models/
    mmproj: str | None = None
    vram_gb: float = 0.0
    tools: bool = True
    thinking: bool = False
    vision: bool = False
    cpu_moe: bool = False
    dimensions: int = 0  # embedding size, for embedders
    pooling: Literal["last", "mean", "cls"] = "last"
    query_prefix: str = ""  # each embedder's published retrieval prompts
    document_prefix: str = ""

    def path(self, models: Path) -> Path:
        return models / self.file

    def mmproj_path(self, models: Path) -> Path | None:
        return models / self.mmproj if self.mmproj else None

    def available(self, models: Path) -> bool:
        return self.path(models).exists()


CATALOG: tuple[ModelEntry, ...] = (
    ModelEntry(
        "qwen3.5-4b",
        "Qwen3.5 4B",
        "chat",
        "chat/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf",
        mmproj="chat/qwen3.5-4b/mmproj-Qwen3.5-4B-Q8_0.gguf",
        vram_gb=3.9,
        thinking=True,
        vision=True,
    ),
    ModelEntry(
        "gemma-4-e4b", "Gemma 4 E4B", "chat", "chat/gemma-4-e4b/gemma-4-E4B-it-Q4_0.gguf", vram_gb=5.0
    ),
    ModelEntry(
        "granite-4.2-3b",
        "Granite 4.2 3B",
        "chat",
        "chat/granite-4.2-3b/granite-4.2-3b-Q4_K_M.gguf",
        vram_gb=2.9,
    ),
    ModelEntry(
        "ministral-3-3b",
        "Ministral 3 3B",
        "chat",
        "chat/ministral-3-3b/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        vram_gb=2.8,
    ),
    ModelEntry(
        "gpt-oss-20b",
        "gpt-oss 20B (experts on the CPU)",
        "chat",
        "chat/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf",
        vram_gb=3.0,
        thinking=True,
        cpu_moe=True,
    ),
    ModelEntry(
        "qwen3.5-0.8b", "Qwen3.5 0.8B", "small", "small/qwen3.5-0.8b/Qwen3.5-0.8B-Q4_0.gguf", thinking=True
    ),
    ModelEntry(
        "qwen3-embedding-0.6b",
        "Qwen3 Embedding 0.6B",
        "embed",
        "embed/qwen3-embedding-0.6b/Qwen3-Embedding-0.6B-Q8_0.gguf",
        vram_gb=1.3,  # measured 1,231 MiB with its 2,048-token batch (runs/evals/vram.json)
        tools=False,
        dimensions=1024,
        query_prefix="Instruct: Given a question, retrieve passages from personal documents that answer it\n"
        "Query: ",
    ),
    ModelEntry(
        "embeddinggemma-300m",
        "EmbeddingGemma 300M",
        "embed",
        "embed/embeddinggemma-300m/embeddinggemma-300M-Q8_0.gguf",
        vram_gb=0.5,
        tools=False,
        dimensions=768,
        pooling="mean",
        query_prefix="task: search result | query: ",
        document_prefix="title: none | text: ",
    ),
    ModelEntry(
        "qwen3-reranker-0.6b",
        "Qwen3 Reranker 0.6B",
        "rerank",
        "rerank/qwen3-reranker-0.6b/qwen3-reranker-0.6b-q8_0.gguf",
        vram_gb=1.3,  # measured 1,231 MiB with its 2,048-token batch (runs/evals/vram.json)
        tools=False,
    ),
    # Speech: Whisper through PyTorch (safetensors), Kokoro through llama-server on the CPU.
    ModelEntry(
        "whisper-large-v3-turbo",
        "Whisper large-v3 turbo",
        "stt",
        "stt/whisper-large-v3-turbo/model.safetensors",
        vram_gb=1.8,  # 809 M parameters in float16, plus working memory; measured in docs/BUDGET.md
        tools=False,
    ),
    ModelEntry(
        "whisper-small",
        "Whisper small",
        "stt",
        "stt/whisper-small/model.safetensors",
        vram_gb=0.6,
        tools=False,
    ),
    ModelEntry(
        "kokoro-82m",
        "Kokoro 82M",
        "tts",
        "tts/kokoro-82m/Kokoro-82M-F32.gguf",
        mmproj="tts/kokoro-82m/mmproj-Kokoro-82M-F16.gguf",
        tools=False,
    ),
)


def entry(model_id: str) -> ModelEntry:
    for e in CATALOG:
        if e.id == model_id:
            return e
    raise KeyError(model_id)
