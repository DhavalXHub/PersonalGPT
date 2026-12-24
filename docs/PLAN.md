# Plan

Phases follow the master prompt, section 14. Each phase ends with a tag `checkpoint-N` once its exit checks pass. Progress lives in `docs/PROGRESS.md`.

## Acceptance tests for each must-have

Each must-have from section 8 has a test that decides whether it works. Python tests run on the CPU with the mock engine; browser tests run with Playwright against the built app and the mock engine; "live" checks run against real models and save their output under `evals/results/`.

| # | Must-have | Acceptance test |
|---|---|---|
| 1 | One command to set up, one to start | `scripts\setup.ps1` then `scripts\start.ps1` in a fresh clone under `.verify\` produce a healthy `/api/health` and an open app (Phase 12 clean-clone check, logged). `tests/test_setup_plan.py` checks that setup picks models that fit the measured VRAM. |
| 2 | Chat | `tests/test_chat_api.py`: streaming, stop, regenerate, edit and resend, search, rename, pin, delete, Markdown export, personas, per-chat system prompt, thinking toggle, summary of old turns when the context fills. `web/e2e/chat.spec.ts`: the same flows in the browser, plus code copy. |
| 3 | My files | `tests/test_files_*.py`: parsing each type, structure-aware chunks with page and heading, re-index only changed files, removal, path escape refused, hostile files capped. `tests/test_rag.py`: answers carry citations; empty retrieval gives "not in your files". `web/e2e/files.spec.ts`: add a folder, see progress and errors, ask, open the cited passage, drop a file into a chat. Live: `evals/files` meets citation precision ≥ 90% and "not in your files" ≥ 90%. |
| 4 | Memory | `tests/test_memory.py`: "remember …" stores; suggestions store only after approval; document text never reaches the memory writer; edit and delete; answers list the memories used. Live: `evals/memory` shows 0 memories stored without approval. |
| 5 | Tools | `tests/test_tools.py`: each tool's schema and result; side-effect tools return a proposal and run only after approval; side-effect tools are not offered in turns with untrusted text; step and time caps. Live: `evals/tools` scores right tool and arguments; `evals/injection` shows 0 tool calls. |
| 6 | Voice | `tests/test_voice.py` (mock engine): audio upload to transcript, text to audio stream, stop, speed. Live: `evals/speech` WER on 20+ synthetic clips and time from end of speech to first spoken word; a spoken question gets a spoken answer with the offline guard on. |
| 7 | Images | `tests/test_images.py`: an attached image reaches the engine as an image part; type and size checks. Live: an image question answered by the vision projector, or the gap listed with measurements. |
| 8 | Forge studio | `tests/test_studio_api.py`: start, pause and resume a tiny CPU run through the API; metrics stream; samples; run comparison; Forge chat; attention and logit-lens endpoints return the right shapes. `web/e2e/studio.spec.ts`: the panel renders curves with units. |
| 9 | Style tuning | `scripts\style-tune.ps1` on invented samples produces a LoRA, exports it to GGUF and loads it with `llama-server --lora`; `evals/style` compares style match and the other tests with and without it. |
| 10 | Privacy page | `tests/test_privacy_api.py`: file locations, index counts, memories, measured network status; export to zip, restore and delete everything round-trip on a temporary data folder. `web/e2e/privacy.spec.ts`: buttons work. |
| 11 | Resources | `tests/test_resources_api.py`: VRAM, RAM and loaded models; with the GPU lock held by training, chat routes to the small CPU model and the response says so. |
| 12 | Evaluation page | `tests/test_eval_api.py`: the page's data comes from `evals/results/latest.json` with its date and command. `web/e2e/eval.spec.ts`: renders. |

Security acceptance tests (section 13): `tests/test_security.py` (Host and Origin checks, DNS rebinding, missing cookie, path escape, oversized input, CSP and other headers), `web/e2e/cross-site.spec.ts` (a page served from another origin, and one on a domain that resolves to 127.0.0.1, can neither read nor act through the API), `tests/test_netguard.py` (connections off the loopback address fail).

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
