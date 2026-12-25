# Architecture

PersonalGPT is one local web app with two parts: **Forge**, a GPT written and trained from scratch, and the **Assistant**, which runs an open-weights model through llama.cpp with retrieval over your files, memory, tools and voice. Everything runs on one Windows laptop. The only network use is the one-time downloads made by `scripts\setup.ps1`.

```mermaid
flowchart LR
  subgraph Browser["Browser (127.0.0.1 only)"]
    UI["web/ React + Vite + TS + Tailwind"]
  end
  subgraph App["assistant/ FastAPI on 127.0.0.1:8765"]
    SEC["security: Host/Origin check, session cookie, CSP"]
    CHAT["chat: prompts, streaming, summaries"]
    RAG["files: parse worker, index, hybrid search"]
    MEM["memory (approval only)"]
    TOOLS["tools (approval for side effects)"]
    VOICE["voice: Whisper STT, Kokoro TTS"]
    STUDIO["Forge studio API"]
    ENG["engine interface: llama.cpp | Forge | mock"]
    DB[("personal/personalgpt.db: SQLite + FTS5 + vectors")]
  end
  subgraph Engines["Model processes, 127.0.0.1 + API key"]
    LS1["llama-server: chat model"]
    LS2["llama-server: embedder + reranker"]
    LS3["llama-server: small background model (CPU)"]
  end
  FORGE["forge/ PyTorch GPT: train, generate, export"]
  UI -- HTTP/SSE same origin --> SEC --> CHAT
  CHAT --> ENG
  RAG --> ENG
  ENG --> LS1 & LS2 & LS3
  ENG --> FORGE
  CHAT --> RAG & MEM & TOOLS
  RAG & MEM & CHAT --> DB
  STUDIO --> FORGE
```

## Folders

| Folder | In git | Holds |
|---|---|---|
| `forge/` | yes | Tokenizer, model, training, generation, evaluation and export, in plain PyTorch |
| `assistant/` | yes | FastAPI backend, engines, retrieval, memory, tools, voice |
| `web/` | yes | Interface source; `web/dist` is built and served by the backend |
| `evals/` | yes | Evaluation runners and invented data |
| `tests/` | yes | pytest suites (CPU only, mock engine, tiny models) and Playwright tests |
| `scripts/` | yes | `env.ps1`, `setup.ps1`, `start.ps1`, `check.ps1`, `eval.ps1`, `check-offline.ps1` and helpers |
| `docs/` | yes | Plans, decisions, results |
| `models/`, `datasets/`, `runs/` | no | Model files; data and token files; logs and checkpoints |
| `personal/` | no | The app's database, index, chats, memories and writing samples |
| `.cache/`, `.verify/` | no | Every cache; the clean-clone check |

## Components

**API** (`assistant/app.py`, `assistant/api/`, `assistant/services.py`). `create_app` wires one router per area (chat, library, system, studio, voice) to the shared services, adds the request log and wraps everything in `assistant/security.py`'s local-only checks. Each router is a small module; the services are built once by `build_services`.

**Engine interface** (`assistant/engines/base.py`). A chat `Engine` has `info`, `chat` (a stream of events ending in one `Done`), `count_tokens` and `close`; `Embedder`, `Reranker`, `Transcriber` and `Speaker` are separate small protocols. Chat implementations: `LlamaCppEngine` (HTTP to `llama-server`), `ForgeEngine` (PyTorch, in-process) and `MockEngine` (deterministic, for tests). Nothing else imports a model library. The model manager starts and stops `llama-server` processes so the GPU plan in `docs/BUDGET.md` holds. While a training run holds the GPU lock, the small model answers on the CPU; a model that fails to load on the GPU runs on the CPU itself, slower, and the answer says so. Only one chat model is on the GPU at a time, and a switch waits for an answer streaming from another conversation.

**Retrieval** (`assistant/files/`). Each file is parsed in a separate process with caps on size, pages, unpacked size, time and memory. Text is split by structure (headings, pages, paragraphs) with overlap; each piece keeps its page and heading. One SQLite file holds text, an FTS5 index and embedding vectors (float32 blobs, searched in NumPy; decision 23). Search fuses keyword and vector ranks with reciprocal rank fusion, then reranks the top candidates with a local reranker.

**Chat** (`assistant/chat.py`). Builds prompts that label retrieved text, files and tool results as data, streams tokens over Server-Sent Events, links each answer sentence to its cited passages, summarises old turns when the context fills, and records which memories an answer used.

**Memory and tools.** Memories are written only from your own message ("remember …") or a suggestion you approve. Tools have strict JSON schemas. Read-only tools run at once; tools that change anything return a proposal that runs only after you approve it in the interface. File passages, attachments, long pastes, memories and tool results reach the model wrapped as data. Before a tool with arguments runs, `assistant/guard.py` checks where its details came from: a call built from that data rather than from your message is refused, unless your message asks for that kind of action (decision 35).

**Voice.** Speech to text with OpenAI Whisper (safetensors from `openai/`) through PyTorch and `transformers`; text to speech with Kokoro-82M as GGUF in its own `llama-server` on the CPU, through the OpenAI-style `/v1/audio/speech` endpoint (decision 3). The browser records the microphone itself (an AudioWorklet) and sends 16 kHz WAV; recordings stay in memory and are never written to disk. Answers are read aloud a sentence group at a time while they stream (decision 29).

**Style tuning.** `scripts\style-tune.ps1` reads `.txt` and `.md` files from `personal\writing`, holds whole files back for testing, and trains a LoRA on the MLP projections of Qwen3.5 (QLoRA: the base in 4-bit NF4 with `bitsandbytes`, the adapter with `peft`). `assistant/style_train.py` writes the adapter as a llama.cpp LoRA GGUF itself, with the `gguf` package, and `evals/style_eval.py` serves the same model with and without `--lora` to compare style and the other tests. The adapter is used only if it won and only for the model it was tuned on; Settings can switch it off (decision 30).

**Forge** (`forge/`). Byte-level BPE tokenizer; a Llama-layout decoder (RoPE, RMSNorm, SwiGLU, grouped-query attention, optional QK-norm, tied embeddings, KV cache, `scaled_dot_product_attention`); a training loop with bf16 autocast, AdamW, warmup and cosine decay, clipping, accumulation, memory-mapped tokens, exact resume and the training guard; sampling with temperature, top-k, top-p, repetition penalty, stop sequences and streaming; export to Hugging Face Llama format and to GGUF.

**Forge studio** (`assistant/studio.py`, `web/src/features/forge/`). Reads what `forge.train` writes in each run folder (`status.json`, `train.jsonl`, `metrics.jsonl`, `samples.jsonl`), thins long curves to 400 points, writes `control.json` to pause, resume or stop a run, and starts `python -m forge.train` as its own process for a config under `forge/configs` (it then waits for the GPU lock like any other job). Run ids must match a strict pattern and config paths must resolve inside `forge/configs`. `forge/inspect_model.py` recomputes each layer's attention weights and a logit lens from saved weights on the CPU, at most 64 tokens. Routes: `GET /api/forge/runs`, `GET /api/forge/runs/{id}`, `POST /api/forge/runs/{id}/control`, `GET /api/forge/configs`, `POST /api/forge/start`, `POST /api/forge/runs/{id}/inspect`.

**Safety rails shared by every job.** `forge/gpulock.py` (one GPU job at a time, with pause requests), `forge/guard.py` (AC power, GPU temperature, free disk), `assistant/netguard.py` (refuses any socket that is not to the loopback address).

## Versions

Checked on 25 December 2026. `uv.lock` and `web/package-lock.json` hold the exact versions installed.

| Item | Version | Source |
|---|---|---|
| Python | 3.12.9 (uv-managed environment) | python.org / uv |
| PyTorch | 2.16.0+cu132 | download.pytorch.org/whl/cu132 |
| llama.cpp | build b13703, `llama-b13703-bin-win-cuda-12.4-x64.zip` + `cudart-llama-bin-win-cuda-12.4-x64.zip` | github.com/ggml-org/llama.cpp releases |
| FastAPI / Uvicorn | 0.168.4 / 0.58.0 | PyPI |
| transformers / peft / bitsandbytes | 5.27.1 / 0.22.0 / 0.51.0 (style tuning, Whisper, export checks) | PyPI |
| pypdf | 7.4.2 | PyPI |
| React / Vite / TypeScript / Tailwind CSS | 19.3.1 / 8.4.6 / 6.0.3 / 4.3.5 | npm |
| Headless UI | 2.2.10 (dialogs, menus, comboboxes) | npm |
| Playwright / axe-core | 1.66.1 / 4.14.1 | npm |
| Ruff / Pyright / pytest / Hypothesis | 0.17.8 / 1.1.414 / 9.2.0 / 6.178.0 | PyPI |

## Models (chat and vision chosen by measurement, decision 31; retrieval and speech choices follow their evaluations)

| Role | Candidates | Source |
|---|---|---|
| Default chat | **Qwen3.5-4B Q4_K_M** (chosen). Also measured: Gemma 4 E4B-it Q4_0, Granite 4.2 3B Q4_K_M, Ministral 3 3B Instruct Q4_K_M, gpt-oss-20b MXFP4 (experts on the CPU) | `ggml-org/` |
| Small background model | Qwen3.5-0.8B Q4_0 | `ggml-org/` |
| Vision | Qwen3.5-4B projector (mmproj Q8_0), loaded only when a turn has an image; the chat server restarts once with it and keeps it until the GPU is freed | `ggml-org/` |
| Embeddings | Qwen3-Embedding-0.6B Q8_0, EmbeddingGemma-300M Q8_0 | `Qwen/`, `ggml-org/` |
| Reranker | Qwen3-Reranker-0.6B Q8_0 | `ggml-org/` |
| Speech to text | Whisper small, Whisper large-v3-turbo | `openai/` |
| Text to speech | Kokoro-82M (GGUF) | `ggml-org/Kokoro-82M-GGUF` |

## Runtime ports

| Process | Address |
|---|---|
| PersonalGPT backend and interface | `127.0.0.1:8765` |
| Each llama-server (chat, small model, embeddings, reranker, speech) | `127.0.0.1`, a free port picked at start, with a random key per process |
