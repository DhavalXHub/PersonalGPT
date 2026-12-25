# Plan

Phases follow the master prompt, section 14. Each phase ends with a tag `checkpoint-N` once its exit checks pass. Progress lives in `docs/PROGRESS.md`.

## Acceptance tests for each must-have

Each must-have from section 8 has a test that decides whether it works. Python tests run on the CPU with the mock engine; browser tests run with Playwright against the built app and the mock engine; "live" checks run against real models and save their output under `runs/evals/`. This table names the tests that exist now; the first version named files that were planned and later split differently.

| # | Must-have | Acceptance test |
|---|---|---|
| 1 | One command to set up, one to start | `scripts\setup.ps1` then `scripts\start.ps1` in a fresh clone under `.verify\` give a healthy `/api/health` and an open app (the Phase 12 clean-clone check). |
| 2 | Chat | `tests/test_app.py`: streaming, saving and titles; regenerate and edit; search, pin, rename, Markdown export and delete; personas and the per-chat system prompt; summaries of long conversations. `web/e2e/app.spec.ts`: asking, streaming and reloading; Enter twice, Stop and leaving midway; long pastes. |
| 3 | My files | `tests/test_files.py` (each file type, passages, folder rules, links never followed), `tests/test_file_index.py` (scan, re-scan of changes only, removal, reasons for bad files), `tests/test_files_chat.py` (numbered sources, "not in your files", file tools inside added folders only), `tests/test_attachments.py` (dropped files). `web/e2e/app.spec.ts`: the demo folder searched and opened at the passage. Live: `runs/evals/files/`. |
| 4 | Memory | `tests/test_memory.py`: "remember" stores; suggestions wait for approval; documents cannot lead to memories; the Memory page API. `web/e2e/app.spec.ts`: remember with Undo, edit and delete. Live: `runs/evals/memory/`. |
| 5 | Tools | `tests/test_tools.py` (each tool), `tests/test_tool_guard.py` and the approval tests in `tests/test_app.py` (side effects wait for approval; declined actions never run). `web/e2e/app.spec.ts`: a to-do is saved only after Approve. Live: `runs/evals/hidden/` (0 planted calls ran). |
| 6 | Voice | `tests/test_voice.py` (decoding, transcription, speaking, which device each model uses). `web/e2e/voice.spec.ts`: a spoken question gets a spoken answer, with speed and stop. Live: `runs/evals/speech/`. |
| 7 | Images | `tests/test_app.py`: images reach only a model that can see; the projector loads only when an image comes; pictures are deleted with their conversation. Live: `runs/evals/images/`. |
| 8 | Forge studio | `tests/test_studio.py` (runs, curves, pause, resume, stop, start, the model viewer). `web/e2e/forge.spec.ts`: numbers, curves and a table view; comparing runs; looking inside a model; the tabs from the keyboard. |
| 9 | Style tuning | `scripts\style-tune.ps1` on invented samples trains, exports, compares and decides (`runs/style/invented/result.json`); `tests/test_style.py`. |
| 10 | Privacy page | `tests/test_app.py`: where each kind of data lives, counts of what is indexed and remembered, and the measured network status (the guard's own count and the newest offline check). `tests/test_backup.py`: export, delete everything and restore. `web/e2e/data.spec.ts`: the page and its buttons. |
| 11 | Resources | `tests/test_app.py`: GPU memory, RAM, drives and loaded models; while training holds the GPU, chat uses the small model on the CPU and the answer says so. |
| 12 | Evaluation page | `tests/test_app.py`: every section of `docs/EVALUATION.md` from the saved result files, with the date of the newest one and its commands; a section with no result says so. `web/e2e/data.spec.ts`: the page renders a result table and a command. |

Security acceptance tests (section 13): the first tests in `tests/test_app.py` (Host and Origin checks, DNS rebinding, missing cookie, path escape, oversized input, CSP and other headers), `web/e2e/cross-site.spec.ts` (a page served from another origin, and one on a domain that resolves to 127.0.0.1, can neither read nor act through the API), `tests/test_netguard.py` (connections off the loopback address fail).

## Phases

| Phase | Work | Exit check |
|---|---|---|
| 0 | Confirm the machine; versions, licences and model options; plan, architecture, decisions, budget, licences, threat model | This file's table exists; the budget works on paper |
| 1 | Repository and commit email, `.gitignore`, uv environment with CUDA PyTorch, `env.ps1` and the three scripts, Ruff, Pyright, pytest, pre-commit with gitleaks and a large-file check, CI, socket guard, GPU lock, training guard | CI green; `check.ps1` passes; PyTorch sees the GPU; gitleaks clean; a test shows the guard pausing on simulated battery and heat |
| 2 | Tokenizer, model, training, generation and their tests; F1 | Every section 9A test passes; F1 within 0.1 of nanoGPT's figure or the gap explained |
| 3 | F2, F3, F4; F5 starts in the background | Samples, bits per byte, ablation table and scaling fit rebuilt by one command each; every run repeatable from its config |
| 4 | llama.cpp, shortlist measurement, engine interface, model manager, chat API and interface, conversations, personas; three design directions | Chat end to end with offline checks on; TTFT and tokens per second measured; shortlist table in `DECISIONS.md` |
| 5 | Parsers, index, hybrid search, reranking, citations, memory, tools, the invented person's files, answer-with-sources screen | File, hidden-instruction and memory tests meet targets |
| 6 | Speech in and out, images, QLoRA style tuning with GGUF adapter | Spoken question, spoken answer offline; image works or is listed; style tuning end to end |
| 7 | F5 results, F6, Llama and GGUF export, Forge in the model picker, Forge studio | HellaSwag and bits per byte recorded; Forge chat answers in the app; exported model matches in llama.cpp |
| 8 | All of section 10 on the final setup | `scripts\eval.ps1` reproduces every number offline; `EVALUATION.md` with 8+ failures |
| 9 | Security checks, failure tests, speed and accessibility, finishing | All pass or listed |
| 10 | Find-and-fix loop | Two clean rounds in a row, or six rounds and the rest listed |
| 11 | README, LEARN, INTERVIEW, BRAG | Every claim points to a result file or test |
| 12 | Clean-clone check, history scan, public repository, ruleset, `v1.0.0`, runbook | Clean clone passes; release page live |
