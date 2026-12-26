# Commit ids before the history rewrite

On 2026-12-26, before the repository went public, one commit's author was rewritten to the no-reply address (decision 50). No file, date or message changed, but that commit and every later one got a new id. Ids and pull request numbers written before then, in older commit messages and in the private archive's pull requests, use the old ones. This table maps each old id to the public one, oldest first.

| Old (archive) | Public | Subject |
|---|---|---|
| `cea42ae` | `cea42ae` | Plan PersonalGPT: architecture, budget, licences and threat model |
| `2b4d78f` | `cf8be05` | Phase 1: environment, scripts, CI and machine guards (#1) |
| `c1546e9` | `42bf5a3` | Forge core: tokenizer, model, training, sampling, export; F1 matches nanoGPT |
| `636b228` | `6ada08a` | Merge by fast-forward and scan unpushed commits before each push |
| `86612f5` | `25b2b9f` | Phase 3 tooling: ablations, scaling fit, reports, HellaSwag, FineWeb prep |
| `ab11db3` | `090dd78` | Phase 4: engine layer, backend API, tools and C: guard |
| `761b646` | `d16bd3b` | Phase 4: web interface for chat, design directions, web CI |
| `7a3e0fb` | `1dacc68` | Phase 4: shortlist evaluation harness |
| `592fabe` | `a052634` | Phase 4: browser tests, three critique rounds, design lint |
| `7ee895f` | `20a87f0` | Phase 5: file reading, hybrid index, My files answers, unit names |
| `00ba1d1` | `6025c52` | CI: type-check for Windows, the only platform the app runs on |
| `202b902` | `e23b10e` | Phase 5: the invented person's files, questions and files evaluation |
| `bcbe4cc` | `de14a32` | Phase 5: memory with approval, and the memory evaluation |
| `bde2ac3` | `066046e` | Phase 5: Files and Memory screens, My files toggle, passage view |
| `b600454` | `546f7ec` | Scripts: push and merge a named pull request branch; decisions 27 and 28 |
| `e8b9f26` | `21ab9bd` | Memory: say the similarity threshold is a starting value, not a tuned one |
| `d5f5216` | `67d97ed` | Phase 5: drop a file into a chat; hidden-instruction and search-scale tests |
| `f1a080e` | `fb52824` | Evals: write .docx files with the same bytes on every platform |
| `de3aabb` | `89624a9` | Phase 6: speak a question and hear the answer; images only to models that can see |
| `21c36ae` | `f0eb497` | Phase 6: style tuning with QLoRA, exported to llama.cpp and turned on only if it wins |
| `6151f30` | `d30a165` | Export, restore and delete everything; evaluations that hold the GPU |
| `3c5fd02` | `c2451dc` | Structured logs, real health checks, the offline check and the runbook |
| `5be2968` | `5f31a13` | Choose Qwen3.5 4B by measurement; load the vision projector only for images |
| `4afdb47` | `ada6b65` | Forge F6 code: one chat format, assistant-only loss, start from F5 |
| `8f1190c` | `4b64397` | Forge studio: watch, control and compare runs, and look inside a model |
| `4be518e` | `a95fb8b` | Measured choices: runtime settings, embedder and threshold, speech; no Hub kernels |
| `76ea3a3` | `c6d240d` | Search scale test: store vectors under the real embedder name |
| `698475e` | `0039d7f` | Search scale test: pass the embedder name and check the vector step |
| `f79319a` | `5ef8e65` | Evaluation: one command reruns every test and writes docs/EVALUATION.md |
| `7b08a0a` | `a4aa059` | Failure tests; survive a model crash and refuse a second answer at once |
| `00d9532` | `5d7a332` | Conversation search: run the full-text match once; say when the list is capped |
| `492982c` | `b45c5c7` | Lighthouse on every screen; load each screen when first opened |
| `959bd6f` | `15f1852` | Error page for a screen that fails to draw or load |
| `244d742` | `dcd76c8` | Phase 5 exit results; fix the hidden test result file name |
| `fbabb0d` | `da4e123` | Tool calls must come from the person's words; long pastes are data |
| `8a2fbf7` | `66c86ac` | Hidden-instruction and memory tests: send pastes as the app does; rerun |
| `6807a53` | `b6e1a15` | Embed questions on the CPU so retrieval mode fits the GPU plan (decision 36) |
| `3baec7a` | `57df6c1` | Phase 9 security: scans, cross-site browser test, answer links as text |
| `9dc5a68` | `67da6ac` | List the passages under an answer that cites none; keep a stopped run's reason |
| `488b853` | `62faec0` | Speak a long first sentence from its first clause; log failed closes; audit round 0 |
| `5607423` | `03b809d` | Phase 10 round 1: personas, fresh review and design critique |
| `0b3030e` | `1c51469` | README draft and an impatient-user browser test |
| `d746f5c` | `2469aaf` | docs/LEARN.md: a reading path through Forge, the assistant and the evals |
| `2f9b5b5` | `4770706` | docs: interview notes (20 questions, 5 experiments) and BRAG |
| `2320e07` | `35cea22` | Phase 10 round 2: round 1's low findings fixed; Phase 11 drafts and a demo GIF |
| `14e2c94` | `cc593c3` | Delete a conversation's pictures with it (audit 2.8) |
| `5462aac` | `13de114` | AUDIT 2.9: hidden text in web pages, recorded without a change |
| `a102b84` | `5bc1aa2` | Split app.py into services and one router per area (audit 2.10) |
| `baa7fde` | `e4a861d` | Split the settings screen into one file per section (audit 2.12) |
| `07c006b` | `83f20da` | PROGRESS and AUDIT: round 2 so far, clean-clone setup |
| `31b649f` | `f1c4b9f` | LICENSES: every package family, the fonts and the development tools |
| `090ebe6` | `1e283b7` | AUDIT 2.13 |
| `91fe8ac` | `0d40a1f` | README: say exactly what CI runs |
| `c7cf7aa` | `9452b49` | F3 done: ablation table and the chosen layout (decision 39) |
| `012e38d` | `4188034` | AUDIT 2.12: browser tests pass on the split code |
| `e4afa91` | `4349a5f` | Forge models answer in the app; the offline check asks one (audit 2.14, 2.15) |
| `b98dbf4` | `67b213a` | Restore accepts the app's own folders (round 2 review H1) |
| `079937a` | `edfae74` | Fix round 2 review H2 and M1 to M4 |
| `79ff82a` | `5d7ec68` | Fix the round 2 review's low group; record 2.16 to 2.22 |
| `553fc63` | `ed34352` | F5: size the base model from measured throughput; PROGRESS proof for Forge in the app |
| `5b791df` | `edec6f3` | FORGE failure 7: Forge models never answered in the app; AUDIT round 2 intro |
| `5ada7d7` | `0887871` | forge.report ledger: GPU hours per job and stage from the ledger |
| `17c8da0` | `25bbee9` | F5 run id matches scripts\eval.ps1 (f5-fineweb-edu) |
| `852a83e` | `445c28f` | PROGRESS: running work and next steps as they stand |
| `fdcd577` | `a2200ce` | Design lint catches "Unlock" and "AI-powered" (audit 3.1) |
| `22ed4a9` | `b476dd9` | Figures: training curves per run and F4's residuals plotted |
| `a277361` | `795d8b4` | F5 measurement: each candidate in its own process |
| `20a76de` | `5282725` | F5 saves samples from general prompts during training |
| `691c142` | `6fc8a76` | README: next steps |
| `f595755` | `fcc98c2` | Privacy scan line numbers match git log (audit 3.2) |
| `ecd09d9` | `f23a663` | Fix round 3 review high findings H1 to H4, and M5, M6, M8, L6 |
| `f141384` | `4c683a1` | Fix round 3 review medium and low findings (audit 3.11 to 3.25) |
| `5fd3ec8` | `eee1eab` | F4: five scaling sizes trained and fitted; legends above the plots |
| `e47a915` | `3856b76` | F5 sizing fixes; the guard watches the page file and other GPU users |
| `80140b6` | `2c85942` | Let local folders through on Linux, where paths have no drive letter |
| `eccc69d` | `3db1812` | Check the reason for Windows path forms only where they mean one |
| `c2a7dfe` | `2745d0c` | Let a training job start below 20 GB on C: but never take C: lower |
| `1c6a62c` | `5884bf3` | PROGRESS: F5 is training; local checks pass |
| `00e87bc` | `e0fa4c8` | Phase 10 round 4: fix the review, persona and screen findings |
| `3c3f41f` | `f4590b9` | Phase 10 round 5: fix the review, persona and screen findings |
| `c324b13` | `9c777b4` | Phase 10 round 6: add the Privacy and Evaluation pages, fix the review findings |
| `e403c51` | `7355ac2` | Prepare F6: plan, runner and the local judge's comparison with F5 |
| `9342b31` | `9628b4a` | README: two limits from round 6 |
| `d0d2e2b` | `453c4cd` | Keep Git Bash commands' temporary files and caches on D: |
| `015999d` | `98b6d4e` | PROGRESS: the drive cleanup and the third guard stop of F5 |
| `8edb46d` | `cca6472` | Docs: LEARN covers HellaSwag, chat tuning, voice and style; rerunnable experiments |
| `69f613f` | `54b7dcf` | F6 judge: read verdicts past punctuation, type the sampling settings |
| `c0d14f7` | `598529d` | F6 plan: one pass over smol-smoltalk, 2,006 steps from F5's best weights |
| `97976b1` | `df9096d` | F5 and F6 results, evaluation rerun, llama.cpp check on log-probability ratios |
| `66e9a01` | `9360bff` | Shortlist quality rerun, GPU hours and disk, section 15 proof rows |
| `039acfd` | `4aab5fa` | Clean-clone fixes: self-made speech clip, optional style-tuning tests |
| `9888b8f` | `d3f49a7` | Phase 12: clean-clone results, a reason for empty answers |
| `d3ee25d` | `0572ccb` | Phase 12: final clean-clone runs and disk numbers |
| `56f00ef` | `17e4335` | Phase 10 round 7: fix nine low findings, keep scans on the GPU |
| `f8efebb` | `2519740` | Memory instructions in your own words, read by the app |
