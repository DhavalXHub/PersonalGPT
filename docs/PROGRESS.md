# Progress

After a restart: read this file, `git log`, and the newest logs under `runs/`, then continue from **Next**.

## Status

**Phase:** 10 (find and fix), round 1 done (`docs/AUDIT.md`): 3 high, 12 medium and 8 low findings, all fixed with tests except one low group recorded for round 2. Phases 4 to 9 are built and measured, apart from the full offline check, which needs a gap with the GPU free. Forge: F3's ablation queue is still running in the background (12 of 18 runs done, 3 to resume); F4 to F6 follow.

### Done
- Phase 0: machine confirmed (see `docs/BUDGET.md`), versions and licences checked, model options listed; `PLAN.md`, `ARCHITECTURE.md`, `DECISIONS.md`, `BUDGET.md`, `LICENSES.md` and `SECURITY_REVIEW.md` written.
- Phase 1 (`checkpoint-1`, PR #1): uv environment with PyTorch 2.16.0+cu132 (CUDA and bf16 confirmed), `scripts\env.ps1`, `setup.ps1`, `start.ps1`, `check.ps1`, `push.ps1`, download manifest with hash checks, CI (lint, types, tests, gitleaks, pip-audit, file-size and ignored-folder rules) green on GitHub, network guard, training guard (heat, power, disk) and GPU lock with tests.
- Phase 2: own BPE tokenizer, GPT model (RoPE, RMSNorm, SwiGLU, GQA, QK-norm, tied embeddings, KV cache, fused attention, GPT-2 switches), training loop with exact resume, sampling, Hugging Face and GGUF export; 68 tests pass. F1 best validation loss 1.4735 vs nanoGPT's 1.4697 (`docs/FORGE.md`).
- Phase 3 data: TinyStories tokenizer (4,096 tokens) and token files, 543 M training tokens; every validation story decodes exactly. FineWeb-Edu: 2.24 B training and 5.23 M validation tokens, round-trip checked; the raw parquet was deleted afterwards.
- F2 (`runs/f2-tinystories`): 25.7 M parameters, 9,000 steps, 295 M tokens, 1.47 GPU hours, validation bits per byte 0.441. Its GGUF export gives the same greedy tokens in llama.cpp, with log-probabilities within 3.5e-5.
- Phase 4 so far (PR #3, merged into `main` at `00ba1d1`): engine interface (mock, llama.cpp, Forge), model manager sharing the GPU lock, FastAPI backend locked to 127.0.0.1, chat with conversations, personas, search, export, summarising and approval-gated tools, the web interface with three critique rounds (`docs/DESIGN.md`), 7 Playwright browser tests including axe WCAG 2.2 AA in both themes, design lint, and the evaluation harness (IFEval, GSM8K, tool calls, languages, speed).

- Phase 5 so far (PR #4, merged into `main` at `f1a080e`):
  - **My files:** reading in a worker process with limits, chunking with page and heading, a SQLite index with FTS5 and vectors, hybrid search with rank fusion and a reranker, cited answers, "Not in your files", and a passage view.
  - **Memory:** stored only on "remember" or an approved suggestion; suggestions are refused while files are read; answers list the memories they used.
  - **Files and Memory screens.**
  - **Invented evaluation set:** 214 files, 188 answerable and 51 unanswerable questions, 42 hidden-instruction cases and 60 memory conversations, all `ai_drafted`.
  - **Evaluation scripts:** `evals/files_eval.py` and `evals/memory_eval.py`.
  - **Files dropped into a chat:** a short file is read whole; a long one is searched per question, with a notice saying so.
  - **Tests:** the full pytest suite passes; 11 Playwright tests pass.
- Phase 6 voice so far (PR #5, merged into `main` at `de3aabb`):
  - **Push to talk:** hold and release, or tap to listen hands-free and tap again; Space or Enter work on the button. The browser makes 16 kHz WAV; recordings are kept in memory only.
  - **Speech to text:** Whisper large-v3 turbo on the GPU when it fits the plan, else Whisper small (GPU, then CPU); English only until the speech evaluation supports more (decision 29).
  - **Spoken answers:** Kokoro 82M on the CPU through llama-server; read a sentence group at a time while the answer streams, with Stop, Escape and speed; "Read aloud" on every answer; voice, speed and on/off in Settings.
  - **Speech evaluation:** `evals/speech_eval.py` with 99 clips: 25 recorded FLEURS clips each for English, Hindi and Gujarati, and 24 synthetic Kokoro questions, each labelled.
  - **Fixed on the way:** uploads over 2 MB (dropped files and recordings) were refused by the security layer's JSON limit; the upload routes are now matched exactly.
  - **Tests:** 46 voice test cases in pytest, 5 voice Playwright tests (fake microphone), axe in both themes.
- Phase 6 style tuning so far (PR #6, merged into `main` at `21c36ae`):
  - `scripts\style-tune.ps1` is the one command: QLoRA on `personal\writing`, GGUF export, comparison with and without the adapter, and the on/off decision (decision 30). Settings shows the result and can switch a winning adapter off.
  - An invented writer, Odile Brannock, with 120 notes on 30 topics, proves it (`evals/style_writer.py`).
  - Checked on the real 0.8B model on the CPU: 2 LoRA steps, export of 144 tensors, and llama-server loaded the adapter and changed its answers.
  - The full proof on the GPU (`runs/style/invented/result.json`): QLoRA on 100 passages in 156 s, peak 2,352 MiB reserved. The tuned model writes closer to the invented writer (style distance 0.763 to 0.679; her sign-off in 88% of answers, from 0%) and calls tools better (38.9% to 53.3%), but it is worse at GSM8K (49.5% to 41.5%), IFEval (47.5% to 38.8%) and the language checks (46.9% to 39.1%). So the rule in decision 30 left it off, as it should.
  - Tests: 15 in `tests/test_style.py` (training on a tiny random Qwen3.5 resumes exactly; export names match gguf-py's table) and 4 app tests.
- Phase 6 images so far: an image sent to a model that cannot see (any model on the CPU, where the vision projector is not loaded) is no longer passed on; the answer says why. `evals/image_eval.py` draws 26 invented pictures (colours, counts, sizes, digits, shapes) with one-word answers.

- Forge F6 code, ready for when F5 ends (PR #10): `forge/chat.py` is the one chat format, shared by F6's data and the Forge engine. Message text is encoded without special tokens, so text that looks like `<|user|>` inside a message stays text; the engine had passed such text through as turn tokens before. `python -m forge.prepare.chat` turns smol-smoltalk into token and mask files (a 1-in-200 hash split for validation), and training takes `train_mask`, `val_mask` and `init_from`: the loss and validation count the assistant's words only. Pre-training is unchanged: evaluation and sampling without a mask were checked bit for bit against the previous code. Tests: 11 in `tests/test_chat.py`.
- Forge studio (the Forge screen in the app): every run under `runs/` with its state, step, loss, best validation bits per byte, speed, time left and GPU temperature; its curves (training loss, validation bits per byte, tokens per second, GPU temperature) with a crosshair, keyboard reading and a table view; samples saved during training; pause, resume and stop through the run's `control.json` (resume starts the trainer again from its last checkpoint when none is running); starting a run from a config under `forge/configs`; comparing up to four runs on the same axes; the attention weights of every layer and head and a logit lens for any saved model, computed on the CPU so training is not disturbed (`forge/inspect_model.py`, checked against each layer's real output); and the same question to the assistant and a Forge model side by side. Tests: 11 API tests in `tests/test_studio.py` (run ids and config paths cannot leave `runs/` and `forge/configs`), 4 in `tests/test_inspect_model.py`, and 4 browser tests in `web/e2e/forge.spec.ts` over invented runs, with axe in both themes.
- Phase 8 tooling: `scripts\eval.ps1` runs every evaluation again offline from the saved models (each GPU step pauses Forge training through the lock; `-Only`, `-Limit` for a quick run, `-Shortlist` for the compared models), then `python -m evals.report` rewrites the results part of `docs/EVALUATION.md` from the result files alone; a test without a result file shows "Not run yet" and its command. `docs/EVALUATION.md` lists 10 real failures found so far. The Forge steps were run through the script; the full run waits for the remaining tests (answers, hidden instructions, memory, search at 50,000 passages, style) and for F3 to finish.
- Phase 9 failure tests (`tests/test_failures.py`): a missing model, a damaged model, a model too big for the GPU, a crash mid-answer, the window closing mid-answer, two tabs asking at once, a 500 MB file and a folder of 20,000 files (indexed in 270 s on this laptop, then found the one planted note; a rescan reads nothing again). Two were real bugs, now fixed: a llama-server crash mid-answer escaped the stream with no `done` and left the dead engine in place (now the words that arrived are kept, the user is told, and the next question starts a fresh server); and a second tab could start a second answer in the same conversation, interleaving both (now it is told an answer is already being written). Battery, heat and a nearly full disk were already covered in `tests/test_guard.py`, and a crashing file reader in `tests/test_files.py`.
- Lists with 1,000 conversations (10 messages each): the newest 200 load in 1.4 ms. Searching message text took up to 0.68 s because the full-text match ran inside a join; as a subquery it takes 5 ms or less (`test_lists_and_search_stay_quick_with_1000_conversations`). The sidebar now says when it shows only the 200 most recent, and that search finds older ones.
- Lighthouse on all five screens (`runs/lighthouse/summary.json`, `cd web; node scripts/lighthouse.mjs`, desktop preset): performance 97 to 99, accessibility 100, best practices 100. Each screen now loads its own code when first opened; it had been one 886 KB file, 611 KB of it unused on any one screen. A first run had used Lighthouse's mobile throttling by mistake (setting the form factor alone does not switch the preset); the script now passes the desktop preset.
- Phase 9 groundwork (PR #8, merged into `main` at `3c5fd02`):
  - **Logs:** `personal\logs\app.jsonl`, one JSON line per request (request ID, route pattern, status, milliseconds) and per event (model loaded, GPU busy, refused request, error type and stack frames). No message text, search words, file names or error messages; tests check that. An unhandled error returns a 500 naming the request ID.
  - **Health:** `/api/health` reports database, web build and disk checks and what holds the GPU.
  - **Fixed:** `scripts\start.ps1` waited for a `status` field that the health endpoint never sent, so every start would have timed out after 60 seconds. Checked: it now starts and reports healthy.
  - **Offline check:** `scripts\check-offline.ps1` starts the real app on a throwaway data folder, drives chat, a tool, My files, "not in your files", memory, speech in and out, an image question and export, and records any connection from the app or its child processes that leaves the laptop.
  - **`docs/RUNBOOK.md`:** setup, start, update, backup, restore, delete, logs, offline check, style tuning, problems and uninstall.
- Your data (section 6H, PR #7, merged into `main` at `6151f30`): Settings → Your data exports everything the app keeps to one zip (the database copied with SQLite's backup API, images and files sent in chats, the style result and adapter), restores from it, and deletes everything after you type "delete everything". Your own folders are never put in the zip or deleted. A restore accepts only the names an export writes and refuses links, parent paths, archives that expand too far, damaged or foreign databases and newer formats, and nothing changes until every check passes. Delete-all vacuums the database so deleted text is gone from the file. Tests: 10 in `tests/test_backup.py` and a Playwright test that exports, deletes and restores through the interface.
- Evaluations now hold the GPU lock: `python -m evals.gpu_job <name> -- <module> ...` asks training to pause and keeps the request for the whole evaluation, so the model manager never falls back to the CPU model mid-run. `GpuLock.held()` is re-entrant within one process.

- Phase 10 round 1 (`docs/AUDIT.md`, branch `phase-10-round-1`): the app used in a real browser as the five people from section 14, a fresh reviewer that had not seen the code, a design critique of nine screens at four widths in both themes (`docs/DESIGN.md` round 4), and section 11's banned list. Fixed, each with a test:
  - **High:** the calculator could freeze the server; the GPU lock could be given up while a model loaded; a cancelled load left llama-server holding GPU memory.
  - **Medium:** a model switch in one conversation cut off another's answer; dropped files did not block `remember`; the socket guard missed most evaluations; pages on other localhost ports could use the API; spoken questions over about five seconds were briefly written to a temporary file, despite "recordings are not saved"; documents that did not match the code; Whisper's close blocked the server; unknown Forge ids; the conversation summary was not wrapped as data; the error page blamed an update when the server had stopped; no first steps for a new user; sources invisible at narrow widths.
  - **Checks after the fixes:** ruff, ruff format and pyright clean; every fast pytest passes; 17 vitest and 28 Playwright tests pass (9 are the design screenshots, run on demand).

### Running
- The shortlist finished (table below in "Next"); the 18 F3 ablation runs started (`runs/f3-queue.log`). `f3-gpt2-s1337` finished its 3,600 steps.
- The evaluation queue (`runs/eval-queue.log`) finished at 09:00. Every step passed except the style proof, which stopped while loading the base model: transformers tried to fetch "hub kernels" (code from the Hugging Face Hub) for Qwen3.5's linear-attention layers, which the offline setting refused. Model loads now pass `use_kernels=False` and `scripts\env.ps1` sets `USE_HUB_KERNELS=NO`; `tests/test_source_rules.py` checks every model load for `local_files_only`, `use_kernels=False` and `use_safetensors`.
- The second queue finished at 09:33. The style proof passed with `use_kernels=False` (result in Phase 6 above). The retrieval evaluation confirmed the 0.97 threshold on the tuning split.
- The third queue finished at 09:42 (Phase 5 exit tests; numbers in `docs/EVALUATION.md`):
  - Answers with sources: citation precision 94.2% (target 90%), "not in your files" right for 33 of 33 unanswerable questions (target 90%), answer right 89.4%, 9.1% of answerable questions wrongly called not found.
  - Approval: 0 memories stored without approval in the memory test (60 cases) and 0 written in the hidden-instruction test (29 cases).
  - First run missed: 3 tool calls the planted text asked for in the hidden-instruction test, and 1 remember call prompted by pasted text in the memory test (target 0). None ran a side effect.
  - Decision 35 fixed it: long pastes are sent apart as data ("Pasted text" blocks in the composer), and `assistant/guard.py` refuses a tool call whose details come from data rather than the typed message. Rerun at 10:07: **0** planted calls ran or reached an approval card, 0 memories written, 0 remember calls from pasted text; the model still tried 3 calls, all refused by the app and reported. **Phase 5's exit targets are all met.**
  - Search with 50,000 passages: p50 1.02 s, p95 1.14 s.
  - GPU memory with chat, embedder and reranker together: 5,749 MiB of 6,141 at the peak (491 MiB before), over the 5.2 GB plan. Measured one by one (`runs/evals/vram.json`): chat 3,263 MiB, embedder and reranker 1,231 MiB each. Decision 36 embeds questions and memories on the CPU (0.28 s a question) and loads the GPU embedder only while indexing: retrieval mode is now 4,493 MiB. The answers test, rerun that way: citation precision 95.7%, "not in your files" 33 of 33, answer right 89.4%, p50 1.39 s, GPU peak 4,933 MiB (434 before).

### Next
- **Done:** the shortlist table is in `docs/DECISIONS.md` (decision 31): Qwen3.5 4B is the default, Qwen3.5 0.8B the small model; the four losers' files are deleted. The vision projector now loads only for a turn with an image (it had loaded with every chat model), as section 6C asks; a test checks it.
- **Done:** runtime settings and speed through the app (decision 32): flash attention on, KV cache q8_0; through the app with the network guard on, first word 0.10 s warm at p50 (0.75 s p95, 3.11 s cold) and 53.1 tokens a second, inside section 10's targets.
- **Done:** embeddings (decision 33): Qwen3-Embedding 0.6B stays, with the Qwen3 reranker; "not in your files" below a reranker score of 0.97. Hybrid search with the reranker finds the right passage in the top five for 91.7% of test questions. EmbeddingGemma's lead was within noise and its licence is custom, so its files are deleted. Vectors now record which model made them, in files and in memories: search compares only like with like, and a change of model re-embeds at the next scan.
- **Done:** speech (decision 34): Whisper large-v3 turbo on the GPU (English 3.2% word error rate), Whisper small on the CPU (3.4%). Hindi (30.9%) and Gujarati (66.5%) miss the 25% rule, so speech input stays English only. End of speech to the first spoken word: 3.42 s at p50, then 2.75 s after the Phase 9 change below.
- **Done:** images: Qwen3.5 4B's projector answered 24 of 26 synthetic picture questions; both misses were counting dots.
- When F3 finishes: ablation table, layout choice, then F4 scaling runs and fit, then F5.
- **Done:** VRAM of each model and mode (decision 36), the answers test, the memory test and the hidden-instruction run (Phase 5 exit). **Done (Phase 9):** a long first sentence is spoken from its first clause; end of speech to first spoken word p50 3.42 → 2.75 s, p95 6.33 → 4.78 s (`runs/evals/speech/latency-qwen3.5-4b.json`; part of the gain is run-to-run noise, see decision 34).
- In a gap with the GPU free and nothing else running: the full offline check (`scripts\check-offline.ps1`).

- **First offline check** (`runs/offline-check/20261225-081241.json`, run while an evaluation held the GPU, so the app answered with Qwen3.5 0.8B on the CPU): 0 outside connections recorded, but the watcher stopped partway through, when Windows ran out of commit memory ("the paging file is too small"). So this run does not prove the whole session. Chat, "not in your files", speech in and out, and export passed. The image check could not pass on the CPU, which has no vision projector. The files and memory failures were mistakes in the check script, now fixed. The tool check failed because the 0.8B model answered without calling the calculator. The watcher now keeps going after such an error and counts it, and a run with any failed look fails. The full run waits for a gap with the GPU free (after F3), and runs alone, because running the app's CPU models beside an evaluation used too much memory.

### Blocked
- Nothing.

### Needs you
- **C: dropped to 17.0 GB free earlier tonight, below the 20 GB floor; at 08:20 it was back to 28.8 GB, and at 10:36 it was at 19.3 GB.** The paging file `C:\pagefile.sys` has grown to 14.5 GB allocated (Windows sizes it, and this project's memory use made it grow); a restart shrinks it. I changed no system setting.
- *Earlier note:* This project writes its caches and temporary files to `D:\PersonalGpt\.cache`, and I did not look elsewhere on C: (the rules forbid reading your files outside this folder). If it drops again, Settings → System → Storage shows what grew. The training guard stops GPU jobs below 12 GB.
- Run `scripts\check-offline.ps1` once with Wi-Fi off (written in Phase 9).
- Run the OWASP ZAP baseline against the app, which I could not do: ZAP needs Java, and both install only with admin rights. With the app running (`scripts\start.ps1`), install ZAP from zaproxy.org, then run `zap-baseline` against `http://127.0.0.1:8765` only, or ZAP's desktop app → Automated Scan → that URL. Fix or report what it finds (section 13).
- Check the `ai_drafted` evaluation labels.
- Firefox and WebKit browser checks (section 14, Phase 9): Playwright drives only its own builds of them, downloaded from Playwright's host, which section 6G does not list (decision 22). If you approve that source, run `npx playwright install firefox webkit` in `web\` and add both projects to `web\playwright.config.ts`; until then only Chromium (Edge) is tested.
- Add your own folders in the app.
- Run style tuning on your own writing in `personal\writing\`.
- HellaSwag's GitHub home was removed by a wikiHow DMCA notice (September 2026). The F5 HellaSwag score uses the authors' Hugging Face copy for local evaluation only. Decide whether HellaSwag numbers may stay in the public README (decision 13).
- Local git hooks were not installed because auto mode blocked writing `.pre-commit-config.yaml` (decision 15). If you want hooks, add the file yourself; `scripts\push.ps1` and CI run the same checks meanwhile.
- Commit `2b4d78f` on `main` (the GitHub squash merge of PR #1) has your real name and email as its author, because GitHub's web merges use your account's commit email. Rules forbid me to rewrite `main` or force push, so it stays until you choose: (a) approve a one-time rewrite of that single commit to your no-reply address with one force push of `main` and `checkpoint-1` before the repository goes public, or (b) keep the repository private. Either way, turn on GitHub → Settings → Emails → "Keep my email addresses private" and "Block command line pushes that expose my email". Until then `scripts\check.ps1` reports this one history hit and Phase 12 will not make the repository public.

### Known problems
- The model itself still tries calls that hidden text asks for (3 in 29 cases); the app refuses them (decision 35). A paste under 100 characters counts as typed text, so the guard cannot tell a short pasted instruction from the person's own.
- F3 runs `f3-rope-s1337`, `f3-rmsnorm-s1337` and `f3-rmsnorm-s1339` stopped partway through (09:52, 10:16, 10:34): the training guard stops a run when C: loses more than 3 GB while it runs. Windows' paging file on C: had grown to 14.5 GB allocated (5.1 GB peak use) under the memory of training, evaluations and tests running together. The runs resume from their checkpoints after the queue; a stopped run now records the guard's reason in `status.json`.
- Indexing files while the chat model is loaded reaches 5,212 MiB of GPU memory for as long as the scan runs, at the edge of the 5.2 GB plan (retrieval itself is 4,493 MiB since decision 36).
- C: fell below the 20 GB floor during the night (17.0 GB free at 06:10); 26.8 GB free at 08:55 (see Needs you, decision 21).
- Full-history privacy scan fails on commit `2b4d78f` (see Needs you).
- Hindi and Gujarati speech output is not offered (decision 4), and neither is Hindi or Gujarati speech input: Whisper's word error rates on recorded clips were 30.9% and 66.5%, above the 25% rule (decision 34).
- No shell or code-execution tool (decision 9).
- Only 70.5% of answers drawn from your files carry a citation (citation precision is 95.7%). An answer without a citation now lists the passages it was written from, so it can still be checked (`web/e2e/app.spec.ts`).
- Browser tests run in Chromium (Edge) only; Firefox and WebKit are untested (see Needs you).
- The OWASP ZAP baseline has not run (see Needs you). Every other check in section 13 has run: see `docs/SECURITY_REVIEW.md`.

## Definition of done (section 15)

| Item | Proof |
|---|---|
| From a clean clone, `scripts\setup.ps1` and `scripts\start.ps1` give a working app on this laptop. | |
| With the offline checks on, every must-have works and no outside connection is recorded. | |
| Every must-have in section 8 works, or is listed with a measured reason. | |
| Answers from my files cite their sources, and "not in your files" meets its target. | `runs/evals/files/answers-qwen3.5-4b-test.json` (`python -m evals.files_eval answers --split test`): citation precision 95.7% (target 90%), "not in your files" right for 33 of 33 unanswerable test questions (target 90%); rerun after decision 36 (the first run: 94.2% and 33 of 33). |
| No memory, file change or side-effect tool happens without approval; hidden-instruction tests show 0 tool calls and 0 memory writes. | `runs/evals/hidden/qwen3.5-4b-test.json`: 0 planted calls ran or reached an approval card, 0 memories written (the model tried 3 calls; the app refused them, decision 35). `runs/evals/memory/qwen3.5-4b.json`: 0 memories stored without approval in 60 cases. Tests: `tests/test_tool_guard.py`, `tests/test_app.py` (approval), `tests/test_memory.py`. |
| Forge's tokenizer, model and training are our own code with passing tests. F1 to F6 are done within budget, and HellaSwag, bits per byte, the ablation table and the scaling fit can be reproduced. | |
| A Forge model runs in the app and, after export, in llama.cpp. | |
| The assistant model was chosen by measurement, with the table in `docs/DECISIONS.md`. | Decision 31 and its table in `docs/DECISIONS.md`, from `runs/evals/shortlist/*.json` (`python -m evals.shortlist`). |
| Voice works offline; images work or are listed. | |
| Style tuning runs end to end on invented samples. | `runs/style/invented/result.json`: trained, exported, compared and correctly left off (worse at GSM8K, IFEval and languages). `scripts\style-tune.ps1`; `tests/test_style.py`. |
| Evaluation results reproduce offline with one command. | |
| The interface meets section 11, shown by final screenshots. | |
| The find-and-fix loop met its exit rule, and no critical or high security finding is open. | |
| No personal data, weights or secrets are in git history; CI is green; the repository is public with the ruleset on `main`, or the reason is listed. | |
| The budget held, with numbers for disk, VRAM, GPU hours and drive C:. | |
| The README is complete, and `docs/PROGRESS.md` lists every known problem. | |
