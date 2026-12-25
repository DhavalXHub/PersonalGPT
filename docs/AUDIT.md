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
