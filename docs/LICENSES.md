# Licences

PersonalGPT's own code is © DhavalXHub, all rights reserved. It uses the third-party items below; each one's licence allows personal use and showing the project publicly. Python and npm packages are listed with their licences by `scripts\licenses.py` into `docs/LICENSES-packages.md`.

## Models

| Item | Licence | Source | Used for |
|---|---|---|---|
| Qwen3.5-4B, Qwen3.5-0.8B (GGUF, projectors) | Apache 2.0 | `ggml-org/Qwen3.5-4B-GGUF`, `ggml-org/Qwen3.5-0.8B-GGUF` | Chat candidate, small model, vision |
| Qwen3.5-0.8B (safetensors) | Apache 2.0 | `Qwen/Qwen3.5-0.8B` at commit 2fc06364715b; weights checked against the published SHA-256, small files against their git blob ids | Base weights for style tuning only; the app serves the GGUF |
| Gemma 4 E4B-it (GGUF) | Apache 2.0 | `ggml-org/gemma-4-E4B-it-GGUF` | Chat candidate |
| Granite 4.2 3B (GGUF) | Apache 2.0 | `ibm-granite/granite-4.2-3b-GGUF` | Chat candidate |
| Ministral 3 3B Instruct 2512 (GGUF) | Apache 2.0 | `mistralai/Ministral-3-3B-Instruct-2512-GGUF` | Chat candidate |
| gpt-oss-20b (GGUF) | Apache 2.0 | `ggml-org/gpt-oss-20b-GGUF` | Chat candidate |
| Qwen3-Embedding-0.6B (GGUF) | Apache 2.0 | `Qwen/Qwen3-Embedding-0.6B-GGUF` | Embeddings candidate |
| EmbeddingGemma-300M (GGUF) | Gemma Terms of Use (no licence tag on the GGUF repo) | `ggml-org/embeddinggemma-300M-GGUF` | Embeddings candidate: measured, not used (decision 33); files deleted |
| Qwen3-Reranker-0.6B (GGUF) | Apache 2.0 | `ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF` | Reranker |
| Whisper small, Whisper large-v3-turbo | Apache 2.0, MIT | `openai/whisper-small`, `openai/whisper-large-v3-turbo` | Speech to text |
| Kokoro-82M (GGUF) | Apache 2.0 | `ggml-org/Kokoro-82M-GGUF` (from `hexgrad/Kokoro-82M`) | Text to speech |

## Datasets

| Item | Licence | Source | Used for |
|---|---|---|---|
| Tiny Shakespeare | Public domain text | github.com/karpathy/char-rnn (commit 6f9487a, SHA-256 86c4e6aa…) | F1 |
| FLEURS (dev split: English, Hindi, Gujarati) | CC-BY-4.0 | `google/fleurs` at commit 70bb2e84b976, each archive checked against its published SHA-256 | Speech evaluation: 25 recorded clips per language, used locally and never committed |
| TinyStories (V2, GPT-4) | CDLA-Sharing 1.0 | `roneneldan/TinyStories` | F2, F3, F4 |
| FineWeb-Edu (sample-10BT, first shards) | ODC-By 1.0 | `HuggingFaceFW/fineweb-edu` | F5 |
| HellaSwag (validation) | MIT | `Rowan/hellaswag` (the authors' own Hugging Face copy; see notes) | F5 evaluation |
| GSM8K (test) | MIT | `openai/gsm8k` | Reasoning evaluation |
| IFEval | Apache 2.0 | `google/IFEval` | Instruction-following evaluation |
| smol-smoltalk | Apache 2.0 | `HuggingFaceTB/smol-smoltalk` | F6 chat tuning |

Forge weights trained on TinyStories inherit CDLA-Sharing 1.0's share-alike terms for the data; FineWeb-Edu requires attribution under ODC-By. The `v1.0.0` release attaches no Forge weights; any later release that does carries those notices.

## Software and fonts

Versions are the locked ones (`uv.lock`, `web/package-lock.json`). Nothing here is modified or redistributed by this repository: each package is installed from its own index by `scripts\setup.ps1`.

| Item | Licence | Source |
|---|---|---|
| llama.cpp (build b13703) | MIT | github.com/ggml-org/llama.cpp |
| PyTorch 2.16.0 (cu132) | BSD-3-Clause (bundled parts: Apache-2.0, MIT, BSL-1.0, Zlib and others, per its metadata) | download.pytorch.org |
| NVIDIA CUDA runtime wheels (`nvidia-*`, `cuda-toolkit`), installed with PyTorch | NVIDIA's own licence, which allows this use; not redistributed here | download.pytorch.org |
| FastAPI 0.168, Starlette 1.11, Uvicorn 0.58, Pydantic 2.14 | MIT, BSD-3-Clause, BSD-3-Clause, MIT | PyPI |
| transformers 5.27, tokenizers, safetensors, peft, accelerate | Apache-2.0 | PyPI |
| bitsandbytes 0.51, gguf 0.19 | MIT | PyPI |
| NumPy 2.5, pyarrow 27, pypdf 7.4, psutil 7.2, httpx 0.29, defusedxml 0.7 | BSD-3-Clause (NumPy also bundles 0BSD, MIT, Zlib and CC0 parts), Apache-2.0, BSD-3-Clause, BSD-3-Clause, BSD-3-Clause, PSF | PyPI |
| certifi, tqdm | MPL-2.0; MPL-2.0 and MIT | PyPI |
| The rest of the Python environment (100 packages in all) | MIT, BSD, Apache-2.0, ISC or PSF, each as its metadata states | PyPI |
| React 19, react-markdown 10, remark-gfm 4, rehype-highlight 7, Headless UI 2.2 | MIT | npm |
| Lucide icons (`lucide-react` 1.96) | ISC | npm |
| IBM Plex Sans and IBM Plex Mono (`@fontsource/ibm-plex-sans`, `@fontsource/ibm-plex-mono`), served from the app itself | SIL Open Font License 1.1 | npm |
| Tailwind CSS 4.3 and Vite 8.4 (build only) | MIT (Vite's CSS step uses lightningcss, MPL-2.0) | npm |
| The rest of the web build (464 packages in `web/package-lock.json`) | MIT 368, Apache-2.0 40, ISC 17, MPL-2.0 14, BSD 17, BlueOak 4, 0BSD 2, MIT-0 2, CC-BY-4.0 1 (browser-support data), CC0 1, MIT or CC0 1 | npm |

### Development tools (never shipped with the app)

| Item | Licence | Source |
|---|---|---|
| uv | MIT or Apache-2.0 | winget (user level) |
| ruff 0.17, pyright 1.1.414, pytest 9.2 | MIT | PyPI |
| Hypothesis 6.178 | MPL-2.0 | PyPI |
| Bandit 1.9, pip-audit | Apache-2.0 | PyPI |
| TypeScript 6.0, Playwright 1.66 | Apache-2.0 | npm |
| ESLint 10, typescript-eslint 8, Vitest 5, jsdom 29, Testing Library | MIT | npm |
| axe-core for Playwright 4.14 | MPL-2.0 | npm |
| Lighthouse 13.9.1 (interface speed and accessibility checks) | Apache-2.0 | npm (`lighthouse`) |
| gitleaks | MIT | winget (user level) |
| OSV-Scanner 2.8.1 | Apache-2.0 | winget (user level) |
| Semgrep 1.190.0 (CLI) and the registry rule packs `p/python`, `p/typescript`, `p/react`, `p/secrets` | LGPL-2.1 (CLI); Semgrep Rules License v1.0 (rules: free for internal use, which this is) | PyPI, semgrep.dev registry, run with `--metrics=off` |
| GitHub CLI (`gh`) | MIT | winget (user level) |

## Licence notes

- Qwen and Apache-2.0 model outputs may be used to train other models, so F6 can include answers generated by the local assistant model.
- No item is gated, scraped or taken from a third-party conversion.
- HellaSwag's GitHub home (`rowanz/hellaswag`) has been disabled since September 2026 by a DMCA notice from wikiHow (`github/dmca`, `2026/09/2026-09-14-wikihow.md`), which covers the ActivityNet/wikiHow context text. The validation set is taken from the dataset author's own Hugging Face repository, is used only for local evaluation, and is never committed or redistributed (decision 13). Whether to keep using it is listed under **Needs you**.
