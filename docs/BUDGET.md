# Budget

Limits come from the master prompt, section 7. Planned figures below are estimates from file sizes and published shapes; each is replaced by a measured value (marked **measured**) as soon as it exists.

## Starting point (measured 25 December 2026)

| Resource | Value |
|---|---|
| GPU | RTX 4050 Laptop, 6,141 MiB total, 347 MiB used at idle, 37 °C |
| RAM | 23.7 GiB usable |
| D: free | 101.7 GB |
| C: free | 25.9 GB (floor: 20 GB) |
| Power | AC online |

## Limits

| Resource | Limit | How it is enforced |
|---|---|---|
| VRAM | 5.2 GB planned at once | Model manager loads by mode; training holds the GPU lock and chat moves to the CPU |
| RAM | 18 GB for our processes | Model choice; parse workers capped at 1 GB each |
| D: | 70 GB for the project; 25 GB always free | `scripts\check.ps1` reports usage; training guard stops below 25 GB free |
| C: | Never below 20 GB because of us | Every cache and temp folder points at `D:\PersonalGpt\.cache` |
| Forge pre-training | 48 GPU hours total, 20 per run | Run configs set token budgets from measured throughput |
| Fine-tuning, data generation, evaluation | 20 GPU hours total | Ledger in `runs/gpu_ledger.jsonl` |

## VRAM plan by mode (planned; measured in Phases 4 to 6)

Measured on this laptop (`runs/evals/vram.json`, `python -m evals.gpu_job vram -- evals.vram`; each figure is the GPU memory added, read with nvidia-smi):

| Mode | On the GPU | Measured |
|---|---|---|
| Chat | Qwen3.5 4B, 8k context, KV cache q8_0 | 3,263 MiB |
| Retrieval (decision 36) | Chat model + reranker; questions embedded on the CPU (0.27 to 0.41 s p50 in two runs) | 4,493 MiB |
| Indexing during a chat | Chat model + embedder + reranker, while a scan runs | 5,179 to 5,709 MiB in three runs (decision 48) |
| Embedder or reranker alone | 0.6B model + 2,048-token batch buffer | 1,231 MiB each |

The plan as first written:

| Mode | On the GPU | Planned |
|---|---|---|
| Chat | Chat model (Qwen3.5-4B Q4_K_M 3.03 GB) + 8k KV cache in q8_0 + compute buffers | ≈ 4.0 GB |
| Retrieval | Chat model + embedder (0.64 GB) + reranker (0.64 GB) | ≈ 5.2 GB; if measured higher, the embedder serves queries on the CPU and uses the GPU only for bulk indexing (measured higher; done, decision 36) |
| Voice | Chat model + the largest Whisper that fits the plan: large-v3 turbo (fp16, ≈ 1.8 GB planned) if it does, else Whisper small (≈ 0.6 GB), else Whisper small on the CPU; Kokoro TTS on the CPU. The chat model comes first and pushes Whisper off the GPU (decision 29) | ≈ 4.5 GB with the 4B model (small on the GPU) |
| Image | Chat model + vision projector (Q8_0, 0.37 GB), loaded only when an image is attached | ≈ 4.6 GB |
| Training | One Forge training job, nothing else; chat uses the small model on the CPU | ≤ 5.2 GB |

The small background model (Qwen3.5-0.8B, 0.56 GB) always runs on the CPU.

## Disk plan (D:)

| Item | Planned | Kept |
|---|---|---|
| Python environment and uv cache (PyTorch cu132 and friends) | 9 GB | yes |
| llama.cpp build b13703 (CUDA 12.4), extracted | 1.3 GB | yes |
| Node modules and Playwright browsers | 1.5 GB | yes |
| Final models (chat, small, embedder, reranker, Whisper, Kokoro, projector) | 7 GB | yes |
| Shortlist models (gpt-oss-20b, Gemma 4 E4B, Granite 4.2 3B, Ministral 3 3B, EmbeddingGemma) | 22 GB | losers deleted after Phase 4 |
| Style-tuning base weights (safetensors) | 1.8 to 9.3 GB | yes, the user reruns it |
| TinyStories text + tokens | 3.5 GB | tokens only |
| FineWeb-Edu shards (3 × 2.15 GB) + tokens (≈ 4.2 GB) | 10.7 GB | tokens only |
| Chat data, HellaSwag, GSM8K, IFEval | 1.5 GB | yes |
| Runs and checkpoints | 6 GB | last two checkpoints per run |
| `personal/`, caches, `.verify/` | 3 GB | yes |
| **Peak, with deletions in order** | **≈ 52 GB** | **≈ 35 GB at the end** |

Order that keeps the peak down: delete FineWeb parquet after tokenizing; delete shortlist losers before downloading style-tuning weights.

## GPU hours plan

| Job | Planned | Notes |
|---|---|---|
| F1 Shakespeare (characters) | 0.3 h | nanoGPT's baby config |
| F2 TinyStories | 1.5 h | sized from measured throughput |
| F3 ablations (6 variants × 3 seeds) | 3 h | small equal-size models, equal tokens |
| F4 scaling (5 sizes) | 2 h | 20 tokens per parameter |
| F5 general base | ≤ 16 h | sized from measured throughput at ≈ 20 tokens per parameter |
| **Pre-training total** | **≤ 23 h of 48** | |
| F6 chat data generation + SFT | 3 h | |
| Model shortlist evaluation (5 models) | 5 h | |
| Retrieval, judge, speech, style tuning, Forge evals | 4 h | |
| **Fine-tuning, generation, evaluation total** | **≤ 12 h of 20** | |

## GPU hours used

From `runs/gpu_ledger.jsonl` (one line per finished or paused job; GPU seconds counted by the job), totalled by
`python -m forge.report ledger` into `runs/gpu_hours.json` on 26 December 2026.

| Stage | Planned | Used | Notes |
|---|---|---|---|
| F1 Shakespeare | 0.3 h | 0.152 h | with its throughput test |
| F2 TinyStories | 1.5 h | 1.492 h | with its throughput test |
| F3 ablations, 18 runs | 3 h | 2.898 h | |
| F4 scaling, 5 sizes | 2 h | 1.479 h | |
| F5 general base | ≤ 16 h | 9.548 h | 9.400 for the run itself, 0.148 for the five throughput probes |
| **Pre-training total** | **≤ 23 h of 48** | **15.569 h** | |
| F6 chat tuning | 3 h | 1.447 h | |
| Evaluations | 9 h | 4.478 h | lower bound, see below |
| Style tuning proof | in the 4 h above | 0.436 h | |
| **Fine-tuning, generation, evaluation total** | **≤ 12 h of 20** | **6.361 h** | |

The ledger keeps one total per job name, and a job that is run again (an evaluation repeated by
`scripts\eval.ps1`) counts once, at its longest run, so the evaluation hours are a lower bound: the
26 December rerun of every evaluation is mostly not in them. HellaSwag (322 s on the GPU,
`runs/f5-fineweb-edu/hellaswag.json`) and the whole-file bits-per-byte runs do not write to the ledger.

## Disk now (measured 26 December 2026, 12:16, `python scripts\disk_report.py`)

| | Value |
|---|---|
| Project folder | 44.7 GB of the 70 GB limit (models 11.32, caches 10.89, datasets 9.75, runs 8.57, Python environment 3.87, web 0.34) |
| D: free | 84.7 GB (floor: 25 GB) |
| C: free | 33.6 GB (floor: 20 GB) |

The four shortlist losers (gpt-oss 20B, Gemma 4 E4B, Granite 4.2 3B, Ministral 3 3B; 20.4 GB) were deleted after the table went into decision 31. `scripts\setup.ps1 -Shortlist` downloads them again to rerun the comparison.

## Downloads (listed before downloading)

| File | Size | Source | SHA-256 published |
|---|---|---|---|
| `llama-b13703-bin-win-cuda-12.4-x64.zip` | 392.4 MB | github.com/ggml-org/llama.cpp release b13703 | yes (release digest) |
| `cudart-llama-bin-win-cuda-12.4-x64.zip` | 391.4 MB | same release | yes |
| PyTorch 2.16.0+cu132 wheel and Python packages | ≈ 4 GB | download.pytorch.org, PyPI | yes (wheel hashes in `uv.lock`) |
| npm packages, Playwright browsers | ≈ 1 GB | npm, Playwright CDN via npm | lockfile integrity |
| `Qwen3.5-4B-Q4_K_M.gguf` + `mmproj-Qwen3.5-4B-Q8_0.gguf` | 3.03 + 0.37 GB | `ggml-org/Qwen3.5-4B-GGUF` | yes (LFS SHA-256) |
| `Qwen3.5-0.8B-Q4_0.gguf` | 0.56 GB | `ggml-org/Qwen3.5-0.8B-GGUF` | yes |
| `gemma-4-E4B-it-Q4_0.gguf` + projector Q8_0 | 4.59 + 0.56 GB | `ggml-org/gemma-4-E4B-it-GGUF` | yes |
| `granite-4.2-3b-Q4_K_M.gguf` | 2.24 GB | `ibm-granite/granite-4.2-3b-GGUF` | yes |
| `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf` | 2.15 GB | `mistralai/Ministral-3-3B-Instruct-2512-GGUF` | yes |
| `gpt-oss-20b-MXFP4.gguf` | 12.11 GB | `ggml-org/gpt-oss-20b-GGUF` | yes |
| `Qwen3-Embedding-0.6B-Q8_0.gguf` | 0.64 GB | `Qwen/Qwen3-Embedding-0.6B-GGUF` | yes |
| `embeddinggemma-300M-Q8_0.gguf` | 0.33 GB | `ggml-org/embeddinggemma-300M-GGUF` | yes |
| `qwen3-reranker-0.6b-q8_0.gguf` | 0.64 GB | `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` | yes |
| Whisper small `model.safetensors` + configs | 0.97 GB | `openai/whisper-small` | yes |
| Whisper large-v3-turbo `model.safetensors` + configs | 1.62 GB | `openai/whisper-large-v3-turbo` | yes |
| `Kokoro-82M-F32.gguf` + `mmproj-Kokoro-82M-F16.gguf` | 0.06 + 0.21 GB | `ggml-org/Kokoro-82M-GGUF` | yes |
| Style-tuning base (safetensors) | 1.75 GB (0.8B) or 9.3 GB (4B) | `Qwen/Qwen3.5-0.8B` or `Qwen/Qwen3.5-4B` | yes |
| `input.txt` (Tiny Shakespeare) | 1.1 MB | github.com/karpathy/char-rnn | no (hash recorded on download) |
| `TinyStoriesV2-GPT4-train.txt`, `-valid.txt` | 2.23 GB + 22.5 MB | `roneneldan/TinyStories` | yes |
| FineWeb-Edu `sample/10BT/000..002_00000.parquet` | 3 × 2.15 GB | `HuggingFaceFW/fineweb-edu` | yes |
| `hellaswag_val.jsonl` | 11 MB | github.com/rowanz/hellaswag | no (hash recorded) |
| GSM8K test parquet | 0.4 MB | `openai/gsm8k` | yes |
| IFEval parquet | 0.2 MB | `google/IFEval` | yes |
| smol-smoltalk train parquet | ≈ 0.9 GB | `HuggingFaceTB/smol-smoltalk` | yes |

## Measured usage

Filled in as phases complete. See `docs/PROGRESS.md` for the latest snapshot.
