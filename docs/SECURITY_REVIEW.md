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
| LLM01 Prompt injection | File passages, attachments, long pastes, memories and tool results are wrapped as data, and text that tries to close a wrapper is defused; a tool call whose details come from that data rather than the person's words is refused (decision 35); every side effect waits for Approve | done; measured, see `docs/EVALUATION.md` (hidden instructions, memory) | `tests/test_tool_guard.py`, `tests/test_files_chat.py`, `tests/test_memory.py`, `evals/hidden_eval.py`, `evals/memory_eval.py` |
| LLM02 Sensitive information disclosure | No logging of prompts, answers, files, transcripts, audio or memories; no network; personal data never in git | planned | `tests/test_logging.py`, gitleaks, personal-data scan |
| LLM03 Supply chain | Models only from section 6G sources with SHA-256 checked and recorded; locked dependencies; pip-audit, OSV-Scanner, npm audit | planned | `models/manifest.json`, `uv.lock`, audit logs |
| LLM04 Data and model poisoning | Forge trains only on listed datasets; style tuning only on samples you add; no learning from documents | planned | `docs/LICENSES.md`, data scripts |
| LLM05 Improper output handling | Markdown rendered without raw HTML; links shown as text targets; tool arguments validated against strict schemas | planned | `web` tests, `tests/test_tools.py` |
| LLM06 Excessive agency | Least-privilege tools; approval for side effects; step and time caps per answer; no shell | planned | `tests/test_tools.py`, decision 9 |
| LLM07 System prompt leakage | System prompts hold no secrets; the API key is never in a prompt | planned | Code review |
| LLM08 Vector and embedding weaknesses | One user; the index holds only folders you add; removal deletes vectors | planned | `tests/test_files_index.py` |
| LLM09 Misinformation | Citations on every file answer; "not in your files" when retrieval finds nothing relevant; general-knowledge answers labelled | planned | `evals/files` |
| LLM10 Unbounded consumption | Caps on prompt size, answer length, steps, time per request, upload size, parse time and memory | planned | `tests/test_security.py` |

## OWASP Top 10 (2025)

| Item | Control | Status | Evidence |
|---|---|---|---|
| A01 Broken access control | `Host` and `Origin` checks on every request; random HTTP-only SameSite=Strict session cookie; CORS closed; file reads only inside added folders after resolving links and junctions | planned | `tests/test_security.py`, `web/e2e/cross-site.spec.ts` |
| A02 Security misconfiguration | Bind to `127.0.0.1` only; CSP, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`; no debug mode | planned | `tests/test_security.py`, ZAP baseline |
| A03 Software supply chain failures | As LLM03; CI actions pinned to commit hashes; Dependabot | planned | `.github/workflows`, audit logs |
| A04 Cryptographic failures | No secrets stored except the generated llama.cpp key and session secret, kept in `personal\` | planned | Code review |
| A05 Injection | Parameterised SQL everywhere; FTS5 queries escaped; no shell calls with user input | planned | Bandit, Semgrep, `tests/test_files_search.py` |
| A06 Insecure design | This threat model; approvals for side effects | planned | This file |
| A07 Authentication failures | Single local user; session cookie issued only to same-origin page loads | planned | `tests/test_security.py` |
| A08 Software or data integrity failures | SHA-256 checks on downloads; `weights_only=True` for our own checkpoints; no pickles from outside | planned | `models/manifest.json`, `forge/train.py` |
| A09 Logging and alerting failures | Structured logs with request IDs, timings and sizes only | planned | `tests/test_logging.py` |
| A10 Mishandling of exceptional conditions | Every error tells you what happened and what to do; failure tests in Phase 9 | planned | Phase 9 failure tests |

## Accepted risks

| Risk | Why accepted |
|---|---|
| Malware already running as you can read `personal\` and call the API | Out of scope; nothing local can stop code running as the same user |
| The SQLite database is not encrypted | Covered by your Windows account and drive encryption; encryption would add a key you could lose |

## Checks run

Filled in during Phase 9 with dates, commands and results.
