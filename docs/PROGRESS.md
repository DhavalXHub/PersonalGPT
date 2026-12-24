# Progress

After a restart: read this file, `git log`, and the newest logs under `runs/`, then continue from **Next**.

## Status

**Phase:** 1 (foundation).

### Done
- Phase 0: machine confirmed (see `docs/BUDGET.md`), versions and licences checked, model options listed; `PLAN.md`, `ARCHITECTURE.md`, `DECISIONS.md`, `BUDGET.md`, `LICENSES.md` and `SECURITY_REVIEW.md` written.

### Running
- Nothing.

### Next
- Phase 1: repository, environment, scripts, CI, guards.

### Blocked
- Nothing.

### Needs you
- Run `scripts\check-offline.ps1` once with Wi-Fi off (written in Phase 9).
- Check the `ai_drafted` evaluation labels.
- Add your own folders in the app.
- Run style tuning on your own writing in `personal\writing\`.

### Known problems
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
