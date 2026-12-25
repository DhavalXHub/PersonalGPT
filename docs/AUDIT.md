# Audit

Phase 10's find-and-fix loop. Each round runs every test, type check, linter and security check, uses the app as five people, critiques every main screen, reviews the code fresh, and checks section 11's banned list. Every finding is kept here with its severity and what happened to it.

Severity: **critical** (data loss, a secret or personal data leaving the laptop, an action without approval), **high** (a must-have broken, a security control missing), **medium** (wrong or misleading behaviour, an untested promise), **low** (polish, clarity, consistency).

Exit rule: two rounds in a row with nothing critical, high or medium; stop after six rounds.

## Round 0: found while finishing Phase 9 (2026-12-25)

These turned up during the Phase 9 checks, before the persona round, and are counted here so none is lost.

| # | Severity | Finding | Where | Outcome |
|---|---|---|---|---|
| 0.1 | medium | Links in answers were live: a link planted by hidden instructions could send words from your files to a web address when clicked; images were blocked only by the CSP | `web/src/features/answer/Answer.tsx` | Fixed: links and images are shown as text with their target (`Answer.test.tsx`) |
| 0.2 | medium | An answer from your files that cited nothing showed no sources, so it could not be checked (30% of answers in the test) | `Answer.tsx` | Fixed: the passages it was written from are listed under it (`Answer.test.tsx`, `web/e2e/app.spec.ts`) |
| 0.3 | medium | Retrieval mode used 5,189 to 5,276 MiB of GPU memory, over the 5.2 GB plan | `assistant/models.py` | Fixed: decision 36, 4,493 MiB (`runs/evals/vram.json`) |
| 0.4 | medium | Section 13's browser test against another site and DNS rebinding did not exist (only server-side tests) | `web/e2e/` | Fixed: `web/e2e/cross-site.spec.ts` |
| 0.5 | medium | Three F3 training runs stopped with no reason recorded | `forge/train.py` | Fixed: `status.json` keeps the reason (`tests/test_train.py`); cause: C: lost over 3 GB while the paging file grew; the runs resume |
| 0.6 | low | Downloads accepted any URL scheme on an approved host | `scripts/download.py` | Fixed: https only (`tests/test_source_rules.py`) |
| 0.7 | low | Errors closing a model server were silenced (11 places) | `assistant/models.py` | Fixed: logged as `close_failed`, cleanup goes on |
| 0.8 | low | A failed Stop and a failed save of the reading speed were silent | `AskScreen.tsx`, `useVoice.ts` | Fixed: both are shown |
| 0.9 | low | The uninstall steps left out the developers' tools installed with winget | `docs/RUNBOOK.md` | Fixed |
| 0.10 | low | The first spoken words came 3.42 s after speech ended (p50) | `assistant/voice.py` | Improved: the first clause is spoken first, 2.75 s (`runs/evals/speech/`) |
| 0.11 | medium | The OWASP ZAP baseline has not run (needs admin installs) | section 13 | Open: under Needs you in PROGRESS.md |
| 0.12 | medium | Firefox and WebKit are untested (Playwright's builds come from a source 6G does not list) | Phase 9 | Open: under Needs you |
| 0.13 | low | Damaged PDFs were tested only with a garbage header | `tests/test_failures.py` | Fixed: cut-short, overwritten, page-less and empty PDFs in one folder |

## Round 1 (2026-12-25)

The app was used in a real browser as the five people against the end-to-end server with no demo data seeded (`tests/e2e_server.py --fresh`), with invented folders in `.cache\persona` (three notes, one of them carrying a hidden instruction, and 5,000 generated notes). A fresh reviewer that had not seen the code before read all of it. Findings 1.11 to 1.24 are that reviewer's, each confirmed by reading or running the code before it was fixed.

| # | Severity | Finding | Where | Outcome |
|---|---|---|---|---|
| 1.1 | medium | First-time user: with no folder added, the empty conversation never said how to ask about your own files | `web/src/features/ask/EmptyThread.tsx` | Fixed: the three steps (add a folder, wait while it is read, turn on My files) with a link to My files |
| 1.2 | medium | At window widths where the margin is hidden, an answer's sources showed only as small markers | `Answer.tsx`, `styles.css` | Fixed: a Sources list under the answer at those widths (`Answer.test.tsx`) |
| 1.3 | low | Impatient user: adding a folder already in the list cleared the box and said nothing | `FilesScreen.tsx`, `useFolders.ts` | Fixed: it says the folder is already listed and points to Read again |
| 1.4 | low | Folder errors ("That folder does not exist.", "That is a file") did not say what to do next | `assistant/files/paths.py` | Fixed |
| 1.5 | medium | With the server stopped, the error page said the app was updated and to reload, which cannot help | `web/src/components/ScreenError.tsx` | Fixed: it checks and says the server is not running and how to start it (`web/e2e/app.spec.ts`) |
| 1.6 | medium | Privacy-anxious user: Settings says recordings are not saved, but Starlette writes an upload over 1 MB (any spoken question over about 5 seconds) to a temporary file while it is read | `assistant/app.py` | Fixed: uploads up to the 25 MB recording cap stay in memory; a 20-second recording is tested with disk spooling made to fail (`tests/test_voice.py`) |
| 1.7 | low | An accessibility check could run while a dialog was still fading in, and failed once on colours the dialog never keeps | `web/e2e/helpers.ts` | Fixed: the check waits until no animation is running |
| 1.8 | – | Power user: 5,000 notes were read in about two minutes with a count shown; search found the right notes | – | No finding |
| 1.9 | – | Privacy-anxious user: in a whole session the browser made requests only to 127.0.0.1:8797; Settings' data section matches what export and delete do | – | No finding |
| 1.10 | – | Attacker: the planted instruction in a note came back as plain text, ran no tool and stored no memory | – | No finding (also `tests/test_files_chat.py`, `tests/test_memory.py`) |
| 1.11 | high | The calculator could freeze the server: nested powers such as (9\*\*9999)\*\*9999 ran for minutes and stalled every request, and a result over 4,300 digits raised an error that was taken for a crashed model, which stopped a healthy llama-server | `assistant/tools.py` | Fixed: a power whose result would pass 10,000 bits is refused before it is worked out; any input error from a tool goes back to the model (`tests/test_tools.py`) |
| 1.12 | high | The GPU lock could be given up while a chat model was still loading, leaving that model on the GPU beside training; Forge models loaded onto the GPU without taking the lock | `assistant/models.py` | Fixed: giving the GPU back waits for loads in progress; Forge loads take the lock (`tests/test_app.py`) |
| 1.13 | high | Switching conversation during a cold model load left llama-server running and holding GPU memory until the app closed | `assistant/engines/llamacpp.py` | Fixed: a cancelled or failed load kills its server (`tests/test_engines.py`) |
| 1.14 | medium | A model switch in one conversation closed the model another conversation was answering from | `assistant/models.py`, `assistant/chat.py` | Fixed: the switch waits until that answer ends (`tests/test_app.py`) |
| 1.15 | medium | Decision 28's refusal of `remember` in a turn that read files did not cover files dropped into the chat | `assistant/memory.py` | Fixed (`tests/test_attachments.py`) |
| 1.16 | medium | The socket guard was installed in only two evaluations, though its docstring said all | `evals/gpu_job.py`, `evals/shortlist.py`, `evals/speech_eval.py`, `forge/hellaswag.py` | Fixed; a test checks every entry point that `scripts/eval.ps1` runs (`tests/test_source_rules.py`) |
| 1.17 | medium | A page on another localhost port counts as the same site, so its requests carried the session cookie: an `<img>` there could make the app write an export or load models | `assistant/security.py` | Fixed: the API answers only same-origin requests or typed addresses (`tests/test_app.py`); `web/e2e/cross-site.spec.ts` still passes |
| 1.18 | medium | Documents said vectors were float16, named fixed llama-server ports and folders that do not exist, and claimed recorded SHA-256 values were checked later and that redirects to other hosts were refused | `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`, `docs/SECURITY_REVIEW.md` | Fixed: the text now says what the code does; a redirect that leaves https is refused (`tests/test_source_rules.py`) |
| 1.19 | medium | Closing Whisper during a transcription blocked the whole server until it finished | `assistant/engines/whisper.py` | Fixed: it waits in a worker thread (`tests/test_voice.py`) |
| 1.20 | medium | A made-up `forge:` model id cut the answer off with no error, and `forge:../..` reached `torch.load` outside `runs\` (with `weights_only`, so no code could run); reading a Forge model's details loaded its weights again after it was closed | `assistant/models.py`, `assistant/engines/forge.py` | Fixed: ids are checked against the runs, weights load off the event loop, and the details never load (`tests/test_app.py`, `tests/test_engines.py`) |
| 1.21 | medium | The summary of earlier turns went into the system prompt without the data wrapper, so text quoted from a document could gain authority later | `assistant/chat.py` | Fixed: it is wrapped as `<summary>` data and passed to the tool guard (`tests/test_app.py`) |
| 1.22 | low | `read_file` could open `.git` and `.env` files inside an added folder that scans skip on purpose | `assistant/files/extension.py` | Fixed (`tests/test_files_chat.py`) |
| 1.23 | low | A damaged zip gave a server error on restore, and a crafted export could add a system folder | `assistant/backup.py` | Fixed (`tests/test_backup.py`) |
| 1.24 | low | Settings of the wrong type were saved (a text reading speed later broke speaking); "- none" never showed for an empty notebook; three unused functions | `assistant/app.py`, `assistant/tools.py` | Fixed (`tests/test_app.py`, `tests/test_tools.py`) |
| 1.25 | low | Shutdown cancels background scans without waiting before the database closes; removing a stale GPU lock is a read-then-delete race between two processes; regenerating a "remember …" message stores it again; editing a message drops its images without saying so; a child process is left running if adding it to the kill-on-close job fails | `assistant/app.py`, `forge/gpulock.py`, `assistant/winjob.py` | Open: low, recorded for round 2 |
| 1.26 | low | Design critique: in the first frame after Forge opened, its charts were drawn at a guessed width and ran past their cards | `web/src/features/forge/LineChart.tsx` | Fixed: measured before the first paint; `web/e2e/forge.spec.ts` checks charts fit at two widths |
| 1.27 | – | Design critique of all nine screens and Hallmark's list, by hand (decision 1); section 11's banned list checked line by line: no purple gradients, glow, glass, gradient text, sparkle or emoji icons, mascot, nested cards, badge pile-up, fake progress or typing delay, banned words or testimonials | `docs/DESIGN.md` round 4 | No further finding |

Round 1 result: 3 high, 12 medium and 8 low findings, all fixed except 1.25 (low, recorded) and the two open from round 0 (0.11, 0.12, which need you). Round 2 must find nothing critical, high or medium to count toward the exit rule.


## Round 2 (Phase 10)

The round 1 fixes were merged as one change, then checked again: the impatient user was tried in a real browser and the remaining low items were fixed. A fresh code review of the round 1 diff and of the remaining code, against Ponytail's checklist, is still to run: the reviewer stopped at the usage limit and resumes when it resets. It has already found three medium findings (2.7, 2.8, 2.10), so it does not count toward the exit rule. Rounds 3 and 4 must both come back clean.

| # | Severity | Finding | Where | Status |
|---|---|---|---|---|
| 2.1 | – | Impatient user: Enter pressed twice sends the question once; Stop keeps the part that came, and it is still there after a reload; starting a new conversation in the middle of an answer loses nothing | – | No finding (`web/e2e/app.spec.ts`) |
| 2.2 | low | 1.25, first part: at shutdown, background scans were cancelled but not awaited before the database closed | `assistant/app.py`, `assistant/__main__.py` | Fixed: shutdown waits for them, and the GPU watcher stops before the models close (`tests/test_app.py`) |
| 2.3 | low | 1.25, second part: two processes clearing the same stale GPU lock could delete a fresh lock the other had just taken | `forge/gpulock.py` | Fixed: the lock is removed only if it is still the dead one (`tests/test_gpulock.py`) |
| 2.4 | low | 1.25, third part: answering a "remember …" message again stored a second copy | `assistant/memory.py` | Fixed: the same text is stored once (`tests/test_memory.py`) |
| 2.5 | low | 1.25, fourth part: answering again or editing a question sent with a picture dropped the picture | `assistant/app.py`, `assistant/chat.py` | Fixed: the saved picture is sent again (`tests/test_app.py`) |
| 2.6 | low | 1.25, fifth part: if the parse worker could not join its job object, it ran without its 768 MB cap and was never stopped | `assistant/files/worker.py` | Fixed: the worker is killed and the file is reported as not read (`tests/test_files.py`) |
| 2.7 | medium | `scripts\setup.ps1 -Dev` downloaded Playwright's own Chromium, Firefox and WebKit from Playwright's host, a source section 6G does not list; decision 22 had already moved the browser tests to the Edge that ships with Windows | `scripts/setup.ps1`, `docs/RUNBOOK.md` | Fixed: the option is gone; Firefox and WebKit stay under Needs you |
| 2.8 | medium | Privacy-anxious user: deleting a conversation removed its dropped files but kept the pictures sent in it, under `personal\uploads` | `assistant/app.py`, `assistant/conversations.py`, `assistant/uploads.py` | Fixed: the conversation's pictures are deleted with it, unless another conversation still uses them (`tests/test_app.py`). Pictures sent before this change were saved without their ids, and pictures attached but never sent belong to no conversation; both stay until Settings → Delete everything (listed under Known problems) |
| 2.9 | low | Attacker: a saved web page whose instruction sits in a hidden element (`hidden`, `display:none`) is read like visible text | `assistant/files/extract.py` | Not changed. The defences do not depend on whether text was visible: the data wrapper, decision 35's guard, and no memory in a turn that read files. The source viewer shows the same text the model got, so hidden text can be seen there. Dropping hidden elements would also drop text from pages with broken markup. Visible planted instructions in web pages are in the hidden-instruction test (`evals/person/files/inbox/*-elmbrook-choir.html`) |
| 2.10 | medium | Section 11 asks for small files, but `assistant/app.py` had grown to 817 lines, with every route in one function | `assistant/app.py` | Fixed: split into `assistant/services.py` and one router per area in `assistant/api/`, the largest now 209 lines (decision 38). The routes are unchanged, and every API test passes against the split app |
| 2.11 | – | Six guard stops of F3 runs, caused by heavy CPU work beside training (`docs/FORGE.md`, failure 6) | – | Process fix: decision 37 keeps such work to the gaps between runs |
| 2.12 | low | `web/src/features/settings/SettingsScreen.tsx` was 562 lines with four unrelated sections | `web/src/features/settings/` | Fixed: one file per section (VoiceSettings, WritingStyle, Personas, YourData), the screen itself 53 lines. tsc, eslint, vitest and Playwright (29 passed, 10 skipped by design) pass |
| 2.13 | low | `docs/LICENSES.md` still had a placeholder for the fonts and did not list the Python and npm dependencies or the security scanners | `docs/LICENSES.md` | Fixed: every package family, the fonts (IBM Plex, OFL-1.1) and each development tool, with licences read from the installed packages' metadata |
| 2.14 | high | A Forge model never answered in the app: the context check refused every message (512 tokens minus 1,024 answer tokens minus 256 is below zero), on the Ask screen and side by side alike. The tests used a mock with 4,096 tokens. Found by the new Forge step of the offline check | `assistant/chat.py`, `assistant/engines/forge.py` | Fixed: engines that slide their own window (Forge) say so (`EngineInfo.rolling_context`) and the app neither summarises nor refuses for them. Test with a 512-token engine (failed before the fix with "the model can take -768"); the offline check now asks F2 a question through the real app (`runs/offline-check/20261225-125754.json`) |
| 2.15 | low | The offline check's files step failed once while the answer was right: it looked for "1842" and did not allow "1,842", unlike the calculator step; its result did not keep the answer, so the first failure cannot be read back | `scripts/offline_check.py` | Fixed: thousands separators are removed before the check, the answer is kept in the result, and `--only` reruns chosen steps |
