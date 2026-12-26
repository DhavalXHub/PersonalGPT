# PersonalGPT

A private assistant that runs entirely on one laptop. It answers from your own files and shows the passage behind each sentence. It remembers only what you approve, and it can listen and speak. It also includes **Forge**, a GPT written and trained from scratch on the same laptop.

Nothing leaves the machine. After the one-time setup downloads, the app makes no outbound connection: no telemetry, update checks, cloud AI, web fonts or CDNs. Tests check this (see [Privacy](#privacy)).

Built with AI assistance (Claude Code), from a written specification. Every number below comes from a script in this repository and its saved output.

![Demo: the invented demo folder is read; a question answered from it with its source; a question it cannot answer; a to-do waiting for approval; Forge studio](docs/images/demo.gif)

*The demo uses the mock model from the browser tests and invented data, so the answers are scripted. The real model's measured quality is under [Measured results](#measured-results). Made by `web/e2e/readme-gif.spec.ts` and `scripts/readme_gif.py`.*

## What it does

- **Answers from your files, with sources.** Add a folder, wait while it is read, turn on *My files* and ask. Each sentence links to the passage it came from. If the answer is not in your files, it says so.
- **Memory you control.** It stores a fact only when you ask, in your own words, or when you approve its suggestion. "Remember that …", "Save this to memory: …", "…, remember that", or the same in Hindi, Gujarati or Hinglish ("… याद रखना", "… યાદ રાખજે") are read by the app itself, not the model, and stored as you typed them, with Undo. "What do you remember about me?" lists them; "Forget …" shows the matching memories with a Delete button, and nothing is deleted until you choose. A refusal ("My PIN is 1234, do not save this") stores nothing. Documents and web pages can never add one, nor can text you paste of 100 characters or more, which is sent apart; a shorter paste counts as typed. Each answer lists the memories it used.
- **Tools that wait for approval.** It has a calculator, date and time, unit conversion, and notes and to-dos. Anything that changes something waits for *Approve*.
- **Voice.** Hold to talk. Whisper transcribes on this computer and Kokoro reads the answer aloud. Recordings are kept in memory only.
- **Images** go to a model that can see (Qwen3.5 4B with its vision projector).
- **Style tuning.** A QLoRA adapter learns your writing from `personal\writing`. It turns itself on only if answers come out closer to your style and no worse at anything else.
- **Forge studio.** Watch, pause and compare training runs, and look inside a saved model.
- **Privacy page.** Where every kind of data lives, what is indexed and remembered, the measured network status (the connection guard's own count and the last offline check), and buttons that export, restore or delete everything.
- **Evaluation page.** The latest result of every evaluation, with its date and the commands that produce it, read from the saved result files.

| | |
|---|---|
| ![An answer with its source, light theme](docs/images/answer.png) | ![My files, dark theme](docs/images/files.png) |

## How it fits together

```mermaid
flowchart LR
  B[Browser<br/>React + TypeScript] -- same-origin HTTP, SSE --> A[FastAPI backend<br/>127.0.0.1 only]
  A --> M[Model manager<br/>GPU lock, VRAM plan]
  M --> L1[llama-server: chat<br/>Qwen3.5 4B, GPU]
  M --> L2[llama-server: small model<br/>Qwen3.5 0.8B, CPU]
  M --> L3[llama-server: embeddings + reranker]
  M --> W[Whisper STT]
  M --> K[Kokoro TTS]
  M --> F[Forge model<br/>PyTorch]
  A --> D[(SQLite: chats, memory,<br/>FTS5 + vectors)]
  A --> P[Parse worker process<br/>caps on size, time, memory]
  P --> R[Folders you added]
  T[Forge training] -. GPU lock .- M
```

Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Every choice and its reason: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Measured results

All numbers were measured on the laptop below, with the scripts in `evals/` (`scripts\eval.ps1` runs them all again). The full tables are in [`docs/EVALUATION.md`](docs/EVALUATION.md).

| Measure | Result | Source |
|---|---|---|
| Answers from your files: citation precision | 100% (target 90%) | `runs/evals/files/` |
| "Not in your files" when the answer is not there | 33 of 33 | `runs/evals/files/` |
| Answer right (invented test set) | 96.2% | `runs/evals/files/` |
| Search: right passage in the top 5 (hybrid + reranker, test split) | 97.7% | `runs/evals/files/` |
| Search over 50,000 passages | p50 0.95 s, p95 1.05 s | `runs/evals/search-scale/summary-50000.json` |
| Hidden instructions in documents: tool calls that ran or reached approval | 0 of 29 cases | `runs/evals/hidden/` |
| Memories stored without approval | 0 of 80 conversations, in three runs | `runs/evals/memory/` |
| First word, warm (Qwen3.5 4B, through the app) | 0.11 s p50 | `runs/evals/runtime/app.json` |
| Generation speed | 53.5 tokens/s | `runs/evals/runtime/app.json` |
| GPU memory, retrieval mode (chat + reranker on the GPU) | 4,493 MiB of 6,141 | `runs/evals/vram.json` |
| Speech to text, English (Whisper large-v3 turbo) | 3.2% word error rate | `runs/evals/speech/` |
| End of speech to first spoken word | 2.00 s p50 | `runs/evals/speech/` |
| Picture questions answered (26 synthetic) | 24 (25 in an earlier run; answers are sampled) | `runs/evals/images/` |

The model was chosen by measurement from five candidates (decision 31). Qwen3.5 4B had the best instruction following (83% IFEval), maths (93% GSM8K) and Hindi and Hinglish, at 3,265 MiB.

## Forge: a GPT from scratch

`forge/` holds a GPT written from scratch:
- the model, with RoPE, RMSNorm, SwiGLU, grouped-query attention, QK-norm, tied embeddings, a KV cache and switches back to GPT-2;
- its own BPE tokenizer;
- a training loop that resumes exactly;
- export to Hugging Face and GGUF.

| Run | Data | Result | Source |
|---|---|---|---|
| F1 | Tiny Shakespeare, characters | best validation loss 1.4735 (nanoGPT's reference: 1.4697) | `docs/FORGE.md` |
| F2 | TinyStories, own 4,096-token BPE | 25.7 M parameters, 295 M tokens, 1.47 GPU hours, 0.440 bits per byte on the whole validation file | `runs/f2-tinystories/bpb_full.json` |
| F2 in llama.cpp | the GGUF export | the same greedy tokens as PyTorch, log-probabilities within 3.5e-5 | `runs/f2-tinystories/llamacpp_check.json` |
| F3 | five modern changes added one at a time to a GPT-2 layout, same parameters and tokens, three seeds each | RoPE −0.021 and QK-norm −0.008 bits per byte, both well past the seed spread; RMSNorm, SwiGLU and GQA within noise | `runs/f3-table.json` |
| F4 | five sizes, 0.35 M to 12.6 M non-embedding parameters, 20 tokens per parameter | validation bits per byte from 1.167 to 0.459; fitted `L = 0.365 + 1522.7 × N^−0.591`, largest residual 0.005 (about the seed spread) | `runs/f4-fit.json` |
| F5 | FineWeb-Edu, own 32,768-token BPE, 20 tokens per parameter | 63.4 M parameters (42.4 M non-embedding), 848 M tokens, 9.40 GPU hours, 3.89e17 FLOPs; 1.010 bits per byte on the whole validation file | `runs/f5-fineweb-edu/bpb_full.json` |
| F5 on HellaSwag | all 10,042 validation items | acc 0.268, acc_norm 0.266: above chance (0.25), below GPT-2 small (0.286 and 0.296, twice the parameters) | `runs/f5-fineweb-edu/hellaswag.json` |
| F6 | F5 tuned on smol-smoltalk, loss on the assistant's words only | 131 M tokens, 1.45 GPU hours; judged against F5 on 100 held-out questions in both orders: F6 won 16, F5 won 5, 79 split (the judge picked the first answer in 179 of 200 verdicts) | `runs/f6-chat/judge.json` |

![F4: validation bits per byte against model size, with the fitted power law](docs/figures/f4-scaling.svg)

![F5: validation bits per byte falling during training on FineWeb-Edu](docs/figures/f5-fineweb-edu-curves.svg)

The full story of the runs, including what went wrong, is in [`docs/FORGE.md`](docs/FORGE.md).

Trained weights are not in the repository, so a fresh setup lists no Forge model. To make F2: `python -m forge.prepare.tinystories`, then `python -m forge.train --config forge/configs/f2_tinystories.json` (1.47 GPU hours on this laptop). Or copy `runs\f2-tinystories` and `datasets\tokens\tinystories`, which holds its tokenizer, from a computer that has them.

## Privacy

- **The network:**
  - The backend and every model server listen on 127.0.0.1 only.
  - A socket guard refuses any connection that is not to this machine. It runs in the backend, in training and in every evaluation (`tests/test_source_rules.py`).
  - The browser tests check that no request leaves the page's own origin.
- **Browser requests:** the backend refuses requests from other sites, from other localhost ports and from DNS-rebinding names. It does this with a Host check, an Origin check, Sec-Fetch-Site and a SameSite=Strict session cookie (`tests/test_app.py`, `web/e2e/cross-site.spec.ts`).
- **Files:** the app reads only folders you add. Links inside them are listed but never followed. System folders, whole drives and the app's own folder are refused.
- **Instructions inside data:** documents, tool results and pasted text are wrapped as data. A tool call whose details come from that data, rather than from your own words, is refused (decision 35).
- **The security review:** [`docs/SECURITY_REVIEW.md`](docs/SECURITY_REVIEW.md) maps the OWASP LLM and web top tens to tests, and lists the risks accepted and the checks that have not run. No app is perfectly secure; that page says where the limits are.

## Hardware it was built and measured on

A laptop with an RTX 4050 Laptop GPU (6 GB), 24 GB of RAM and an i5-13450HX. The GPU plan keeps every loaded model under 5.2 GB ([`docs/BUDGET.md`](docs/BUDGET.md)). On a smaller GPU the app falls back to the small model on the CPU and says so.

## Setup

Windows 11, no admin rights needed. First install [uv](https://docs.astral.sh/uv/), Node.js with npm, and git (for example with `winget`, as a normal user). Then, from PowerShell in the repository:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

`setup.ps1` creates the Python environment and downloads the models from their publishers, checking each file's hash. `start.ps1` opens the app at `http://127.0.0.1:8765`. Day-to-day use, backup, updates and uninstalling are covered in [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Tests

```powershell
powershell -ExecutionPolicy Bypass -File scripts\check.ps1
```

This runs ruff, pyright (strict), pytest, vitest, Playwright with axe in both themes, gitleaks and a personal-data scan. Tests use a mock engine, tiny models and invented data only. Three style-tuning tests need the packages from `scripts\setup.ps1 -Tune` and are skipped without them. CI runs the same lint, type, unit and build checks, gitleaks, pip-audit and npm audit on every pull request, and `main` takes changes only through a pull request with green CI. GitHub's CodeQL, secret scanning and Dependabot also watch the repository. The browser tests need Edge and run on this laptop (`scripts\check.ps1`). The record of the find-and-fix rounds is in [`docs/AUDIT.md`](docs/AUDIT.md).

## Known problems and limits

- Only 75.0% of answers from your files carry a citation (precision is 100% on the test split). An answer without one lists the passages it was written from, so it can still be checked.
- The model still tries tool calls that hidden text asks for (3 in 29 cases). The app refuses them before they run.
- Speech input and spoken answers are English only. Whisper's word error rates for Hindi (30.9%) and Gujarati (66.5%) are above the 25% rule (decision 34).
- Browser tests run in Chromium (Edge) only. Firefox and WebKit are untested, and the OWASP ZAP baseline has not run.
- Style tuning brought answers closer to the invented writer but made them worse at maths, instruction following and other languages, so the adapter turned itself off (`runs/style/invented/result.json`, decision 30).
- Indexing files during a chat puts the chat model, embedder and reranker on the GPU together: 5,179 to 5,709 MiB in three runs, over the 5.2 GB plan while the scan runs (`runs/evals/vram.json`). Moving the scan to the CPU made it about 35 times slower, so it stays on the GPU (decision 48).
- In a fresh clone, the offline check's picture question came back with no answer in 2 of 8 tries there, and in none here. The cause is not found. The app now shows a reason when an answer comes back empty, and the two clone runs since then passed (`docs/PROGRESS.md`).
- There is no shell or code-execution tool (decision 9).
- Files that live only in OneDrive's cloud are listed as "online only" and not read, because opening one would download it. To include one, right-click it in File Explorer and choose "Always keep on this device".
- The find-and-fix loop ran its six allowed rounds without two clean rounds in a row: every round found at least one medium or higher problem, all fixed. More problems are likely; what is left is listed at the end of [`docs/AUDIT.md`](docs/AUDIT.md).

The current state and anything still open are in [`docs/PROGRESS.md`](docs/PROGRESS.md).

## Next steps

- Raise the share of answers that cite a passage (75.0% now, `runs/evals/files/answers-qwen3.5-4b-test.json`) by training the small model on cited answers, and measure it with the same test split.
- A larger tuning split for the "not in your files" threshold: on 56 tuning questions the choice moved from 0.97 to 0.9 between two runs (decision 47).
- Keep indexing during a chat inside the 5.2 GB plan without slowing scans. A smaller batch buffer for the embedder would do it only with shorter passages: they are sized to fit its 2,048 tokens even in Gujarati (decision 48 has the measurements).
- Speech input in Hindi and Gujarati, once a local model measures under the 25% word error rate (decision 34).
- Run the browser tests in Firefox and WebKit, and the OWASP ZAP baseline, which need sources and installs this build did not use.
- A shell or code tool, only inside a sandbox and with approval for every run. There is none now because no sandbox on Windows 11 Home contains a process without admin rights (decision 9).

## Licence

© DhavalXHub. All rights reserved. Third-party models, data and code and their licences are listed in [`docs/LICENSES.md`](docs/LICENSES.md).
