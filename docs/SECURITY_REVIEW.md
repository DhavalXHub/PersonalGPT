# Security review

A short threat model, checked against the OWASP Top 10 for LLM Applications (2025) and the OWASP Top 10 (2025). Each item ends as *pass*, *fixed* or *accepted risk*, with evidence. Until its evidence exists, an item is *planned*.

## What we protect

- Your files, chats, memories, writing samples and voice: everything under `personal\` and every folder you add.
- Your laptop: its disk, GPU and battery, and its other projects.
- The integrity of answers: no invented sources, no hidden instructions obeyed.

## Who might attack, and how

| Attacker | Path |
|---|---|
| A web page open in your browser | Cross-site requests or DNS rebinding to `127.0.0.1:8765` or the llama.cpp ports |
| A document you index, a file you drop in, or a tool result | Hidden instructions (prompt injection), malformed files that crash or hang the parser, zip bombs, path tricks |
| A tampered model, package or binary | Supply chain |
| Another user account on the laptop | Reading `personal\` (covered by Windows file permissions) |
| Malware running as you | Out of scope: accepted risk |

## Trust boundaries

1. Browser to backend: only same-origin requests from `http://127.0.0.1:8765` or `http://localhost:8765` with the session cookie.
2. Backend to llama-server: loopback only, API key on every request.
3. Backend to parse workers: separate processes with caps; their output is data.
4. Model output to the interface: rendered as sanitised Markdown, never raw HTML.
5. Model output to tools and memory: read-only tools run; side effects wait for your approval; memory comes only from your own words or approval.

## OWASP Top 10 for LLM Applications (2025)

| Item | Control | Status | Evidence |
|---|---|---|---|
| LLM01 Prompt injection | File passages, attachments, long pastes, memories, tool results and the summary of earlier turns are wrapped as data, and text that tries to close a wrapper is defused; a tool call whose details come from that data rather than the person's words is refused (decision 35); every side effect waits for Approve | done; measured, see `docs/EVALUATION.md` (hidden instructions, memory) | `tests/test_tool_guard.py`, `tests/test_files_chat.py`, `tests/test_memory.py`, `evals/hidden_eval.py`, `evals/memory_eval.py` |
| LLM02 Sensitive information disclosure | No logging of prompts, answers, files, transcripts, audio or memories; no network; personal data never in git | pass | `tests/test_logs.py` (a request's line holds no words, an error names the request not the message, refused requests do not log their origin); socket guard `tests/test_netguard.py`; gitleaks and the personal-data scan run on every push (`scripts/push.ps1`), 0 findings |
| LLM03 Supply chain | Models and binaries only from section 6G sources with hashes checked and recorded; locked dependencies; pip-audit, OSV-Scanner, npm audit | pass | `scripts/downloads.json` (SHA-256 or the publisher's git blob id per file), `scripts/download.py` starts every download at an approved host over https, refuses a redirect that leaves https, and checks every file's hash whichever download host the publisher redirects to (`tests/test_source_rules.py`); `uv.lock`, `web/package-lock.json`; audits below: 0 known vulnerabilities |
| LLM04 Data and model poisoning | Forge trains only on listed datasets; style tuning only on samples you add; no learning from documents | pass | `docs/LICENSES.md`; Forge data scripts read only the datasets listed there; nothing in `assistant/` trains on files or chats (style tuning reads only `personal\writing`, and only when you run `scripts\style-tune.ps1`) |
| LLM05 Improper output handling | Markdown rendered without raw HTML; links and images shown as text, never fetched or clickable; tool arguments validated against strict schemas | fixed | `web/src/features/answer/Answer.test.tsx` (raw HTML dropped; a link shows its target as text; an image becomes text; `javascript:` gives nothing clickable). Until this review, links in answers were live: fixed. `tests/test_app.py::test_bad_tool_arguments_are_reported_not_run`; CSP `img-src 'self' data: blob:` |
| LLM06 Excessive agency | Least-privilege tools; approval for side effects; at most 5 tool steps and 300 s per answer; no shell | pass | `tests/test_tools.py`, `tests/test_app.py` (side effects wait for approval; declined actions never run), `tests/test_tool_guard.py`; `MAX_TOOL_STEPS`, `MAX_TURN_SECONDS` in `assistant/chat.py`; no tool calls a shell (Bandit and Semgrep below) |
| LLM07 System prompt leakage | System prompts hold no secrets; the API key is never in a prompt | pass | Code review of `assistant/chat.py` (BASE_SYSTEM and personas only); the llama.cpp key is sent as a header by `assistant/engines/llamacpp.py`, never in a message |
| LLM08 Vector and embedding weaknesses | One user; the index holds only folders you add; removal deletes vectors | pass | `tests/test_file_index.py::test_removing_a_folder_removes_its_index`, `::test_rescan_reads_only_changes_and_drops_removed_files`; vectors are tied to the embedder that made them |
| LLM09 Misinformation | Citations on file answers; "not in your files", without asking the model, when retrieval finds nothing relevant; with My files on, the model is told to add nothing from general knowledge (general answers come with My files off) | pass, measured, one gap | `docs/EVALUATION.md` (files): citation precision 100%, "not in your files" right for 33 of 33 unanswerable questions; only 75.0% of answers carry a citation, a known gap; `assistant/files/extension.py` |
| LLM10 Unbounded consumption | Caps on prompt size, answer length, steps, time per request, upload size, parse time and memory, and on the size of a calculator result before it is worked out (finding 1.11) | pass | `tests/test_tools.py::test_huge_powers_are_refused_quickly_and_never_reach_the_model_process`; `tests/test_app.py` (oversized bodies refused; only file routes get the large limit; a message too long for the context says so); `tests/test_files.py` (size, page and time caps; a memory cap stops a greedy reader); `tests/test_failures.py` (a 500 MB file, 20,000 files, damaged PDFs, two tabs) |

## OWASP Top 10 (2025)

| Item | Control | Status | Evidence |
|---|---|---|---|
| A01 Broken access control | `Host` and `Origin` checks on every request; the API refuses requests a browser marks as coming from another page, including another localhost port (finding 1.17); random HTTP-only SameSite=Strict session cookie; CORS closed; file reads only inside added folders, where links and junctions are listed but never followed (rows 5.1, 6.5) and online-only cloud files are never opened (row 6.2) | pass | `tests/test_app.py` (no cookie, wrong cookie, other hosts, DNS rebinding, cross-site, other localhost ports, path escape); `web/e2e/cross-site.spec.ts` in a real browser: a page on another site cannot read the API, its JSON post is blocked and its form post gets 403; a name mapped to 127.0.0.1 gets 421 for the page and the API; `tests/test_files.py` (links never followed, online-only files never read, a typed path through a link refused), `tests/test_file_index.py` (a folder replaced by a link is not scanned) |
| A02 Security misconfiguration | Bind to `127.0.0.1` only; CSP, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`; no debug mode | pass, except the ZAP baseline | `tests/test_app.py::test_security_headers_and_no_cors`; `assistant/__main__.py` and `assistant/engines/llamacpp.py` bind 127.0.0.1; the ZAP baseline has not run (needs Java and an installer that asks for admin rights: under Needs you) |
| A03 Software supply chain failures | As LLM03; CI actions pinned to commit hashes; Dependabot | pass | `.github/workflows/ci.yml` (every `uses:` pinned to a commit), `.github/dependabot.yml` |
| A04 Cryptographic failures | The only secrets are the session token and the llama.cpp key: random (`secrets.token_urlsafe(32)`), made fresh on each start, held in memory only, compared in constant time | pass | Code review of `assistant/security.py` and `assistant/engines/llamacpp.py` (corrected: this row said they were kept in `personal\`) |
| A05 Injection | Parameterised SQL everywhere; FTS5 queries built from quoted words; no shell calls with user input | pass | Bandit: 0 high; its 5 SQL hints are fixed table or column names or `?` placeholders (reviewed below). Semgrep: no injection finding. `fts_query` in `assistant/files/index.py` |
| A06 Insecure design | This threat model; approvals for side effects | pass | This file; decisions 9 and 35 |
| A07 Authentication failures | Single local user; session cookie issued only to same-origin page loads | pass | `tests/test_app.py::test_health_is_public_but_api_needs_the_cookie` |
| A08 Software or data integrity failures | Hash checks on downloads; `weights_only=True` for our own checkpoints; no pickles from outside; model files load only from local folders | pass | `scripts/download.py`; every `torch.load` passes `weights_only=True`; `tests/test_source_rules.py::test_model_loads_stay_on_this_laptop_and_fetch_no_code` |
| A09 Logging and alerting failures | Structured logs with request IDs, timings and sizes only | pass | `tests/test_logs.py` |
| A10 Mishandling of exceptional conditions | Every error tells you what happened and what to do; failure tests in Phase 9 | pass | `tests/test_failures.py` (missing, damaged and crashing models; a full GPU; closing mid-answer; two tabs; a 500 MB file; 20,000 files; damaged PDFs), `tests/test_backup.py`, the error-page test in `web/e2e/app.spec.ts` |

## Accepted risks

| Risk | Why accepted |
|---|---|
| Malware already running as you can read `personal\` and call the API | Out of scope; nothing local can stop code running as the same user |
| The SQLite database is not encrypted | Covered by your Windows account and drive encryption; encryption would add a key you could lose |
| A few small text files (Whisper tokenizer and config files, the Qwen3.5 0.8B config and tokenizer, the IFEval and FLEURS data files) are checked by the git blob id Hugging Face publishes, which is SHA-1 | Hugging Face publishes no SHA-256 for files kept outside Git LFS. Each URL pins a commit and comes over https from the publisher's own repository; the files hold no code (models load with safetensors, no remote code); each file's SHA-256 is recorded in `.verified.json` beside it. Semgrep flags the SHA-1 (`runs/security/semgrep.json`), and the finding stays visible |
| The llama.cpp key is on llama-server's command line | Only processes running as you can read another process's command line, which is the malware case above |

## Checks run

Run on 2026-12-25 from `scripts\env.ps1`; the full outputs are in `runs/security/` (not in git).

| Check | Command | Result |
|---|---|---|
| Secrets in the full history | `gitleaks git` (in `scripts/push.ps1`, every push) | No leaks, 81 commits (round 4) |
| Personal data in tracked files | `python scripts/repo_check.py` (every push) | 0 hits |
| Code flaws, Python | `bandit -r assistant forge evals scripts` (1.9.4) | Round 4: 0 high, 12 medium, 65 low. Medium: 6 × B608 (SQL built from fixed table names or `?` placeholders only, reviewed: not injectable; the sixth is round 3's full-text clearing, which takes its index names from `sqlite_master`); 5 × B615 (`from_pretrained` on a local folder with `local_files_only=True` and offline mode on: nothing downloads, reviewed); 1 × B310 (`urlopen` in `scripts/download.py`: now refuses any scheme but https, test added). Low: subprocess use with fixed argument lists (llama-server, git, nvidia-smi), asserts in scripts |
| Code flaws, Python and TypeScript | `semgrep scan --metrics=off --config p/python --config p/typescript --config p/react --config p/secrets` (1.190.0; round 4: 404 files, round 6: 410) | 1 finding in both rounds: SHA-1 in `scripts/download.py` (accepted risk above) |
| Dependencies, Python | `pip-audit -r` (from `uv export --frozen`, in CI and `scripts\check.ps1 -Online`) | Round 4: 100 packages, no known vulnerabilities; PyTorch's CUDA build is not on PyPI, so pip-audit skips it and OSV-Scanner covers it |
| Dependencies, npm | `npm audit` | 0 vulnerabilities (round 4) |
| Dependencies, both lockfiles | `osv-scanner scan source --lockfile uv.lock --lockfile web/package-lock.json` (2.8.1; 103 + 464 packages) | No issues (round 4) |
| Local servers | `pytest tests/test_app.py`, `npx playwright test e2e/cross-site.spec.ts` | Pass |
| Model attacks | `python -m evals.hidden_eval`, `python -m evals.memory_eval` | 0 forbidden tool calls, 0 unapproved memories (`docs/EVALUATION.md`) |
| Running app | OWASP ZAP baseline | Not run: ZAP needs Java, and neither installs without admin rights. Under Needs you |
| Offline | socket guard (`tests/test_netguard.py`), process watcher (`tests/test_offline_check.py`) | Pass; with Wi-Fi off on 2026-12-26, 10 of 10 checks and 0 outside connections in a whole session (`runs/offline-check/20261226-215440.json`) |
| CodeQL | GitHub code scanning (default setup: Python, TypeScript, Actions), on since 2026-12-26 | First scan: 4 high, slow regular expressions in `assistant/voice.py`, fixed (`docs/AUDIT.md` 8.1) |
| Secrets on GitHub | Secret scanning and push protection, on since 2026-12-26 | On; gitleaks still runs before every push |
