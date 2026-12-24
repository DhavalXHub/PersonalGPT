# Progress

After a restart: read this file, `git log`, and the newest logs under `runs/`, then continue from **Next**.

## Status

**Phase:** 4 (assistant), with Phase 3's Forge runs continuing in the background as section 4D allows. Phase 4's last exit item, the model shortlist measurement, is running. Phase 5's GPU-free parts are built (decision 10); its measured exits wait for the GPU.

### Done
- Phase 0: machine confirmed (see `docs/BUDGET.md`), versions and licences checked, model options listed; `PLAN.md`, `ARCHITECTURE.md`, `DECISIONS.md`, `BUDGET.md`, `LICENSES.md` and `SECURITY_REVIEW.md` written.
- Phase 1 (`checkpoint-1`, PR #1): uv environment with PyTorch 2.16.0+cu132 (CUDA and bf16 confirmed), `scripts\env.ps1`, `setup.ps1`, `start.ps1`, `check.ps1`, `push.ps1`, download manifest with hash checks, CI (lint, types, tests, gitleaks, pip-audit, file-size and ignored-folder rules) green on GitHub, network guard, training guard (heat, power, disk) and GPU lock with tests.
- Phase 2: own BPE tokenizer, GPT model (RoPE, RMSNorm, SwiGLU, GQA, QK-norm, tied embeddings, KV cache, fused attention, GPT-2 switches), training loop with exact resume, sampling, Hugging Face and GGUF export; 68 tests pass. F1 best validation loss 1.4735 vs nanoGPT's 1.4697 (`docs/FORGE.md`).
- Phase 3 data: TinyStories tokenizer (4,096 tokens) and token files, 543 M training tokens; every validation story decodes exactly. FineWeb-Edu: 2.24 B training and 5.23 M validation tokens, round-trip checked; the raw parquet was deleted afterwards.
- F2 (`runs/f2-tinystories`): 25.7 M parameters, 9,000 steps, 295 M tokens, 1.47 GPU hours, validation bits per byte 0.441. Its GGUF export gives the same greedy tokens in llama.cpp, with log-probabilities within 3.5e-5.
- Phase 4 so far (PR #3, merged into `main` at `00ba1d1`): engine interface (mock, llama.cpp, Forge), model manager sharing the GPU lock, FastAPI backend locked to 127.0.0.1, chat with conversations, personas, search, export, summarising and approval-gated tools, the web interface with three critique rounds (`docs/DESIGN.md`), 7 Playwright browser tests including axe WCAG 2.2 AA in both themes, design lint, and the evaluation harness (IFEval, GSM8K, tool calls, languages, speed).

- Phase 5 so far (PR #4):
  - **My files:** reading in a worker process with limits, chunking with page and heading, a SQLite index with FTS5 and vectors, hybrid search with rank fusion and a reranker, cited answers, "Not in your files", and a passage view.
  - **Memory:** stored only on "remember" or an approved suggestion; suggestions are refused while files are read; answers list the memories they used.
  - **Files and Memory screens.**
  - **Invented evaluation set:** 214 files, 188 answerable and 51 unanswerable questions, 42 hidden-instruction cases and 60 memory conversations, all `ai_drafted`.
  - **Evaluation scripts:** `evals/files_eval.py` and `evals/memory_eval.py`.
  - **Tests:** the full pytest suite passes; 10 Playwright tests pass.

### Running
- One background queue (`runs/after-f2.log`, then `runs/evals/shortlist.log`, then `runs/f3-queue.log`): F2's bits-per-byte report on the CPU, then the shortlist of five chat models on the GPU (speed and memory gates first, then IFEval, GSM8K, tool calls and languages), then the 18 F3 ablation runs.
- PR #4 waiting for CI. Qwen3.5 4B finished the shortlist at 53.8 tokens/s and 3,265 MiB VRAM; Gemma 4 E4B is next.

### Next
- When the shortlist finishes: table into `docs/DECISIONS.md`, choose the default and small models, measure flash attention and KV-cache settings on the default, delete the losers' files, and measure time to first token and tokens per second in the app with the network guard on (Phase 4 exit).
- When F3 finishes: ablation table, layout choice, then F4 scaling runs and fit, then F5.
- When the GPU is free:
  - `python -m evals.files_eval retrieval` for both embedders; choose one and the "not in your files" threshold on the tuning split.
  - Measure the VRAM of chat, embedder and reranker together (decision 24).
  - Then `answers` on the test split, `evals.memory_eval`, and the hidden-instruction run (Phase 5 exit).
- GPU-free meanwhile: the hidden-instruction runner, long dropped files, a 50,000-passage search speed test, then Phase 6 groundwork (speech and images).

### Blocked
- Nothing.

### Needs you
- **C: is below the 20 GB floor (15 GB free on 2026-12-25).** This project keeps no files on C: (decision 21), but its memory use helped grow `C:\pagefile.sys` to 24.7 GB. To free space: restart Windows once (a system-managed page file usually shrinks back), and clear old files you no longer need on C:, for example temporary folders left by other Claude sessions under `%TEMP%\claude\s\` (about 8 GB). The training guard stops GPU jobs if C: drops below 12 GB.
- Run `scripts\check-offline.ps1` once with Wi-Fi off (written in Phase 9).
- Check the `ai_drafted` evaluation labels.
- Add your own folders in the app.
- Run style tuning on your own writing in `personal\writing\`.
- HellaSwag's GitHub home was removed by a wikiHow DMCA notice (September 2026). The F5 HellaSwag score uses the authors' Hugging Face copy for local evaluation only. Decide whether HellaSwag numbers may stay in the public README (decision 13).
- Local git hooks were not installed because auto mode blocked writing `.pre-commit-config.yaml` (decision 15). If you want hooks, add the file yourself; `scripts\push.ps1` and CI run the same checks meanwhile.
- Commit `2b4d78f` on `main` (the GitHub squash merge of PR #1) has your real name and email as its author, because GitHub's web merges use your account's commit email. Rules forbid me to rewrite `main` or force push, so it stays until you choose: (a) approve a one-time rewrite of that single commit to your no-reply address with one force push of `main` and `checkpoint-1` before the repository goes public, or (b) keep the repository private. Either way, turn on GitHub → Settings → Emails → "Keep my email addresses private" and "Block command line pushes that expose my email". Until then `scripts\check.ps1` reports this one history hit and Phase 12 will not make the repository public.

### Known problems
- C: has less than the planned 20 GB free (see Needs you, decision 21).
- Full-history privacy scan fails on commit `2b4d78f` (see Needs you).
- Hindi and Gujarati speech output is not offered (decision 4).
- No shell or code-execution tool (decision 9).

## Definition of done (section 15)

| Item | Proof |
|---|---|
| From a clean clone, `scripts\setup.ps1` and `scripts\start.ps1` give a working app on this laptop. | |
| With the offline checks on, every must-have works and no outside connection is recorded. | |
| Every must-have in section 8 works, or is listed with a measured reason. | |
| Answers from my files cite their sources, and "not in your files" meets its target. | |
| No memory, file change or side-effect tool happens without approval; hidden-instruction tests show 0 tool calls and 0 memory writes. | |
| Forge's tokenizer, model and training are our own code with passing tests. F1 to F6 are done within budget, and HellaSwag, bits per byte, the ablation table and the scaling fit can be reproduced. | |
| A Forge model runs in the app and, after export, in llama.cpp. | |
| The assistant model was chosen by measurement, with the table in `docs/DECISIONS.md`. | |
| Voice works offline; images work or are listed. | |
| Style tuning runs end to end on invented samples. | |
| Evaluation results reproduce offline with one command. | |
| The interface meets section 11, shown by final screenshots. | |
| The find-and-fix loop met its exit rule, and no critical or high security finding is open. | |
| No personal data, weights or secrets are in git history; CI is green; the repository is public with the ruleset on `main`, or the reason is listed. | |
| The budget held, with numbers for disk, VRAM, GPU hours and drive C:. | |
| The README is complete, and `docs/PROGRESS.md` lists every known problem. | |
