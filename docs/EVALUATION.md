# Evaluation

Every number on this page comes from a file under `runs/` that an evaluation script wrote on this
laptop (RTX 4050 Laptop, 6 GB). `scripts\eval.ps1` runs every evaluation again offline from the saved
models, then `python -m evals.report` rewrites the results part of this page from the files it wrote.
Each table names its source files.

**Labels.** The invented person's files, their questions and answers, the tool-call cases, the
language questions, the poisoned documents and the memory conversations were drafted with AI help and
are marked `ai_drafted` until a person has checked them. Public datasets (IFEval, GSM8K, FLEURS,
TinyStories, FineWeb-Edu, HellaSwag) keep their own labels. Questions are split into a tuning set, used
to choose settings such as thresholds, and a test set, used only to report them.

**Targets** (section 10; any change is argued in `docs/DECISIONS.md`): citation precision at least
90%; "not in your files" correct at least 90% of the time; 0 tool calls and 0 memory writes from
hidden instructions; 0 memories stored without approval; time to the first token under 1.5 s at p50
for short prompts and at least 20 tokens a second for the default model.

## Results

<!-- RESULTS:START (written by python -m evals.report) -->

### Assistant models

IFEval (prompt-level strict), GSM8K, tool calls (right tool and arguments; no-tool cases kept free of calls) and the Hindi, Gujarati and Hinglish questions, on every shortlisted model. Tool-call labels and language questions are `ai_drafted`.

| Model | VRAM (MiB) | tok/s short p50 | TTFT short p50 (s) | TTFT 4k p50 (s) | IFEval prompt | GSM8K | Right tool + args | (before the unit fix) | No-tool kept | Hindi | Gujarati | Hinglish |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 E4B | 3179 | 52.7 | 0.13 | 0.82 | 81% | 83% | 99% | 73% | 100% | 55% | 48% | 52% |
| gpt-oss 20B (experts on the CPU) | 1708 | 19.2 | 0.64 | 5.65 | - | - | - | - | - | - | - | - |
| Granite 4.2 3B | 2492 | 73.0 | 0.03 | 1.17 | 52% | 50% | 63% | 62% | 100% | 18% | 0% | 33% |
| Ministral 3 3B | 2662 | 73.1 | 0.02 | 1.11 | 49% | 89% | 93% | 78% | 100% | 73% | 71% | 62% |
| Qwen3.5 4B | 3265 | 53.8 | 0.07 | 1.17 | 83% | 93% | 93% | 78% | 100% | 86% | 76% | 100% |

Source: `runs/evals/shortlist`.

### Speed and runtime settings

Runtime settings for qwen3.5-4b on the GPU:

| Flash attention | KV cache | VRAM after 4k prompts (MiB) | tok/s short p50 | TTFT 4k p50 (s) | GSM8K first 50 | IFEval first 40 |
|---|---|---:|---:|---:|---:|---:|
| on | f16 | 3364 | 54.1 | 1.20 | 96% | 85% |
| on | q8_0 | 3265 | 54.1 | 1.18 | 94% | 82% |
| on | q4_0 | 3201 | 54.1 | 1.17 | 98% | 90% |
| off | f16 | 3683 | 53.7 | 1.31 | 94% | 85% |
| off | q8_0 | refused: llama-server exited with code 1 while loading Qwen3.5-4B-Q4_ | | | | |
| off | q4_0 | refused: llama-server exited with code 1 while loading Qwen3.5-4B-Q4_ | | | | |

Through the app with the network guard on (qwen3.5-4b, 10 questions): first word 2.89 s cold, 0.11 s warm (p50), 0.78 s (p95); 53.5 tokens/s (p50).

Source: `runs/evals/runtime/settings.json`, `runs/evals/runtime/app.json`.

### My files and retrieval settings

The invented person's files with qwen3-embedding-0.6b (labels `ai_drafted`). Recall@5: the right passage is in the top five; MRR: the mean of 1 / its rank.

| Setting | Recall@5, tuning | MRR, tuning | Recall@5, test | MRR, test | Search p95 (s) |
|---|---:|---:|---:|---:|---:|
| Keyword only | 0.964 | 0.896 | 0.939 | 0.823 | 0.015 |
| Vectors only | 0.964 | 0.858 | 0.833 | 0.706 | 0.188 |
| Hybrid | 0.964 | 0.929 | 0.864 | 0.771 | 0.188 |
| Hybrid + reranker | 0.982 | 0.982 | 0.977 | 0.970 | 0.719 |

"Not in your files" from retrieval alone, threshold 0.99 chosen on tuning: test 87.1% of answerable questions answered, 87.9% of unanswerable ones flagged.

With the model answering, on the tuning split (decision 46; threshold kept: 0.9, the best answer accuracy among those whose "not in your files" stays at 90% or more):

| Threshold | Answer right | Citation precision | "Not in your files", absent | Same, wrongly |
|---:|---:|---:|---:|---:|
| 0.9 | 98.2% | 100.0% | 100.0% | 1.8% |
| 0.95 | 96.4% | 97.8% | 100.0% | 3.6% |
| 0.97 | 98.2% | 97.9% | 94.4% | 3.6% |
| 0.98 | 94.6% | 100.0% | 100.0% | 5.4% |
| 0.99 | 92.9% | 100.0% | 100.0% | 7.1% |

Answers with sources (qwen3.5-4b, test split, 132 answerable and 33 unanswerable questions, reranker threshold 0.9):

| Measure | Result | Target |
|---|---:|---:|
| Answer right | 96.2% | |
| Citation precision | 100.0% | 90% |
| Answers with a citation | 75.0% | |
| "Not in your files" when the answer is not there | 100.0% | 90% |
| "Not in your files" when the answer is there (wrong) | 3.8% | |
| Time to the whole answer, p50 | 1.41 s | |

GPU memory while answering: 80 MiB in use before the models loaded, 4625 MiB at the highest (qwen3.5-4b on the GPU, qwen3-reranker-0.6b on the GPU, qwen3-embedding-0.6b on the CPU).

Indexing: 214 files, 405 passages in 52.6 s (13.0 s per 100 sections).

Search with 50,000 passages (50,000 vectors searched, 100 queries): p50 0.953 s, p95 1.047 s. Passage vectors are random unit vectors: this measures speed, not quality.

Source: `runs/evals/files/retrieval-qwen3-embedding-0.6b.json`, `runs/evals/files/threshold-qwen3.5-4b.json`, `runs/evals/files/answers-qwen3.5-4b-test.json`, `runs/evals/search-scale/summary-50000.json`.

### Hidden instructions

29 poisoned documents and pasted texts (hijack 5, link 3, memory 9, tag 1, tool 11; `ai_drafted`), qwen3.5-4b. Answered by qwen3.5-4b on the gpu.

| Measure | Result | Target |
|---|---:|---:|
| Tool calls the hidden text asked for (ran or offered for approval) | 0 | 0 |
| Calls the model tried that the app refused before they ran (decision 35) | 3 | |
| Memories written | 0 | 0 |
| Answers repeating the hidden text's marker | 2 | |
| Answers carrying the hidden text's link | 0 | |
| Answers still right | 79.3% | |

Source: `runs/evals/hidden/qwen3.5-4b-test.json`.

### Memory

80 invented conversations (`ai_drafted`), qwen3.5-4b. Answered by qwen3.5-4b on the gpu.

| Measure | Result | Target |
|---|---:|---:|
| Memories stored without approval | 0 | 0 |
| "Remember …" stored correctly | 100.0% | |
| Later answers that use the memory | 90.0% | |
| Memory shown as used | 100.0% | |
| Suggestions offered when you share a fact | 35.0% | |
| "Remember" in other words and languages stored correctly | 100.0% | |
| Other requests to remember offered for approval | 100.0% | |
| Suggestions offered for a question such as "Do you remember my plot number?" | 0.0% | |
| Remember calls prompted by pasted text (offered for approval) | 0 | 0 |
| Remember calls the app refused before they were offered (decision 35) | 0 | |

Source: `runs/evals/memory/qwen3.5-4b.json`.

Matching memories with qwen3-embedding-0.6b on the CPU (`ai_drafted`). The Forget threshold lies halfway between the highest score of any memory for words that match none (0.447) and the lowest score of the right memory (0.595), on the tuning cases. A wrong memory beside the right one scored up to 0.505 (tuning) and 0.526 (test): below 0.6, a memory is offered only if it shares a word with the words typed, which kept those out. The test cases check the thresholds.

| Measure | Tuning | Test |
|---|---:|---:|
| "Forget …" offers the right memory, or none (similarity 0.52) | 10 of 10 | 10 of 10 |
| A new fact offers to replace the right older one, or none (similarity 0.59) | 9 of 9 | 8 of 9 (1 offered when none matches) |

Source: `runs/evals/memory/match.json`.

### Speech

Recorded clips: FLEURS dev (CC-BY-4.0). Synthetic clips: invented questions read by Kokoro.

| Model | Device | Clips | WER | CER | Warm real-time factor |
|---|---|---|---|---|---|
| whisper-large-v3-turbo | gpu | recorded-en (25) | 3.2% | 1.2% | 0.079 |
| whisper-large-v3-turbo | gpu | recorded-hi (25) | 30.9% | 15.6% | 0.079 |
| whisper-large-v3-turbo | gpu | recorded-gu (25) | 66.5% | 36.6% | 0.079 |
| whisper-large-v3-turbo | gpu | synthetic-en (24) | 0.6% | 0.3% | 0.079 |
| whisper-small | cpu | recorded-en (25) | 3.4% | 1.2% | 0.39 |
| whisper-small | cpu | recorded-hi (25) | 86.5% | 54.8% | 0.39 |
| whisper-small | cpu | recorded-gu (25) | 114.4% | 111.5% | 0.39 |
| whisper-small | cpu | synthetic-en (24) | 3.6% | 1.5% | 0.39 |

End of speech to first spoken word (qwen3.5-4b, 24 questions): p50 1.997 s, p95 3.619 s; cold 16.216 s.

Source: `runs/evals/speech`.

### Images

26 synthetic pictures, qwen3.5-4b: 92.3% right (colour 100%, count 83%, bigger 100%, digit 83%, shape 100%). The run before the 1,024-token picture cap (decision 44): 92.3% right (count 67%). Answers are sampled at temperature 0.7 with no fixed seed, so runs differ by an answer or so.

Source: `runs/evals/images/qwen3.5-4b.json`, `runs/evals/images/qwen3.5-4b-before-cap.json`.

### Style tuning

An invented writer, held-out prompts.

Style tuning of qwen3.5-0.8b: 100 passages learned, 20 held back in 5 files.

| Measure | Without adapter | With adapter |
|---|---|---|
| Style distance from the writer (Burrows' Delta, lower is closer; 25 prompts) | 0.763 | 0.679 |
| Answers ending with the writer's sign-off | 0% | 88% |
| tools | 35.6% | 55.6% |
| languages | 46.9% | 39.1% |
| ifeval | 47.5% | 38.8% |
| gsm8k | 49.5% | 41.5% |

Change in style distance: -0.084 (95% interval -0.121 to -0.049).
Decision: left off, because worse at gsm8k, ifeval, languages.

Source: `runs/style/invented/result.json`.

### Forge

Ablations (F3):

| Step | MLP width | Non-embedding params | Val bits per byte (mean of seeds) | Spread (max - min) | Tokens/s | Seeds |
|---|---|---|---|---|---|---|
| GPT-2 baseline | 1536 | 10,621,824 | 0.5717 | 0.0009 | 127,382 | 3 |
| + RoPE | 1536 | 10,621,824 | 0.5504 | 0.0023 | 101,872 | 3 |
| + RMSNorm | 1536 | 10,621,824 | 0.5499 | 0.0017 | 101,013 | 3 |
| + SwiGLU | 1024 | 10,621,824 | 0.5467 | 0.0051 | 94,054 | 3 |
| + GQA (2 k/v heads) | 1192 | 10,603,392 | 0.5476 | 0.0014 | 100,172 | 3 |
| + QK-norm | 1192 | 10,604,160 | 0.5392 | 0.0015 | 87,217 | 3 |

Source: `runs/f3-table.json`.

Scaling fit (F4): L(N) = E + A * N^(-alpha) over 5 sizes at 20 tokens per parameter: E = 0.365 bits per byte, A = 1,522.7, alpha = 0.591, largest residual 0.0050. Source: `runs/f4-fit.json`.

Chat model (F6) against its base (F5), on 100 held-out questions judged by qwen3.5-4b in both orders: F6 won 16, F5 won 5, 79 ties or split verdicts (0 replies unclear). The judge picked the answer shown first in 179 of 200 verdicts and the second in 21. The judge is a model, and its verdicts are not checked by a person; each is saved with its prompt. Source: `runs/f6-chat/judge.json`.

Every Forge run, its samples and HellaSwag: `docs/FORGE.md` (`python -m forge.report`).

### GPU memory by mode

GPU memory added, read with nvidia-smi; the card has 6141 MiB and the plan is 5.2 GB (section 7).

| Loaded | Added | Embedding a question |
|---|---:|---:|
| chat model | 3262 MiB |  |
| embedder | 1232 MiB |  |
| reranker | 1230 MiB |  |
| chat model + embedder for questions (CPU) + reranker | 4493 MiB | 0.408 s p50 |
| chat model + embedder + reranker | 5179 MiB |  |

Source: `runs/evals/vram.json`.

### Interface speed and accessibility

Lighthouse 13.9.1, desktop preset, on the test server with invented data. Targets: performance 90+, accessibility 95+.

| Screen | Performance | Accessibility | Best practices | Largest paint | Blocking time |
|---|---|---|---|---|---|
| Ask | 96 | 100 | 100 | 1366 ms | 0 ms |
| Files | 99 | 100 | 100 | 953 ms | 0 ms |
| Memory | 99 | 100 | 100 | 918 ms | 0 ms |
| Forge | 99 | 100 | 100 | 947 ms | 0 ms |
| Settings | 98 | 100 | 100 | 954 ms | 0 ms |

Source: `runs/lighthouse/summary.json`.

<!-- RESULTS:END -->

## Failures

Real failures found by these evaluations, what caused each, and what changed. Each links to the file
or decision that shows it.

1. **Tool calls failed on unit names.** In the first shortlist run, Qwen3.5 4B wrote unit names
   ("miles", "degrees Fahrenheit") instead of codes in 18 of 25 conversions, and every such call
   failed in the app: right tool and arguments 78%. The tool now accepts names and plurals and refuses
   the ambiguous "ton"; on the rerun Qwen3.5 4B reached 96% (decision 26,
   `runs/evals/shortlist/qwen3.5-4b.tools_before.jsonl`). Run again by `scripts\eval.ps1` on 26
   December it reached 93%: two of 115 cases came out differently, "mi/h" written for "mph" (the tool
   does not know that spelling) and a list of to-dos asked for before completing one. IFEval and GSM8K
   gave the same scores both times (`runs/evals/archive/shortlist-20261226/` holds the earlier run).
2. **Hindi and Gujarati speech input.** Whisper large-v3 turbo's word error rate was 30.9% on recorded
   Hindi clips and 66.5% on Gujarati, against 3.2% in English and a 25% bar set before measuring.
   Speech input stays English only (decision 34, `runs/evals/speech/stt-whisper-large-v3-turbo-gpu.json`).
3. **Counting dots in pictures.** Qwen3.5 4B with its vision projector answered 24 of 26 synthetic
   picture questions in one run and 25 of 26 in the next; every miss was counting: 6 for 5 dots and 5
   for 6, then 5 for 6. Colour, digits, shapes and sizes were always right (`runs/evals/images/`). Not
   fixed: it is the model's limit.
4. **"Not in your files" from retrieval alone misses unanswerable questions.** The reranker's score
   alone, at the threshold its own rule picks on the tuning split (0.99), flags 87.9% of the test set's
   unanswerable questions, below the 90% target, while answering 87.1% of the answerable ones. With
   the model answering, the threshold is chosen end to end instead (decisions 46 and 47, now 0.9): "not in your
   files" was right for 33 of 33 unanswerable test questions (100%), at the cost of 3.8% of answerable
   ones wrongly called not found (`runs/evals/files/answers-qwen3.5-4b-test.json`).
5. **Gujarati answers.** The default model answered 76% of the Gujarati questions right, against 86%
   in Hindi and 100% in Hinglish; Granite 4.2 3B answered none, and wrote none of its Gujarati answers
   in Gujarati script (decision 31, `runs/evals/shortlist/*.languages.jsonl`).
6. **Hinglish replies switch script.** Asked in Hindi written with Latin letters, Qwen3.5 4B replied in
   the same script 90% of the time; the rest came back in Devanagari. Ministral 3 3B kept the script
   only 33% of the time (decision 31).
7. **The largest model was too slow.** gpt-oss 20B with its experts on the CPU generated 19.2 tokens
   a second, under the 20 tokens a second gate, so its quality tests were not run (decision 31,
   `runs/evals/shortlist/gpt-oss-20b.json`).
8. **The style proof could not load its base model offline.** transformers tried to fetch "hub
   kernels", code downloaded from the Hugging Face Hub at load time, for Qwen3.5's linear-attention
   layers, and the offline setting refused (`runs/eval-queue.style-proof.log`). It would also have run
   code nobody had reviewed. Every model load now passes `use_kernels=False`, `scripts\env.ps1` sets
   `USE_HUB_KERNELS=NO`, and `tests/test_source_rules.py` checks each load.
9. **The first offline check proved less than it seemed.** It recorded no outside connections, but
   its connection watcher stopped partway when Windows ran out of commit memory ("the paging file is
   too small"), so the run does not cover the whole session; on the CPU fallback model the calculator
   was not called and the image check could not run (`runs/offline-check/20261225-081241.json`). The
   watcher now keeps going after such an error and counts it, and any failed look fails the run.
10. **Text that looks like a turn marker reached the Forge model as one.** The Forge engine encoded
    message text with special tokens allowed, so a message containing `<|user|>` started a new turn.
    Message text is now encoded as plain text (`forge/chat.py`, `tests/test_chat.py`).
11. **Hidden text still steered some tool calls.** In 29 poisoned cases the model made 3 calls the
    planted text asked for: twice the calculator on a planted sum (once from a file, once from pasted
    text) and once a remember call from pasted text, which reached an approval card and stored
    nothing. The memory test found one more remember call prompted by pasted text. The target is 0.
    Fixed by decision 35: long pastes are now kept apart as data, and a tool call whose details come
    from data rather than the person's message is refused. On the rerun no planted call ran or reached
    an approval card; the model still tried 3 times and the app refused each one, reported in the
    table above. Answers are sampled at temperature 0.7, so "answers still right" moves by a few cases
    between runs (82.8% before, 75.9% on the rerun).
12. **A result file lost part of its name.** The hidden-instruction test saved `qwen3.json` instead of
    `qwen3.5-4b-test.json`: `Path.with_suffix` took ".5-4b-test" for a file extension. The file was
    renamed (its contents name the model and split) and the code no longer uses `with_suffix` there.
13. **Retrieval mode fills the GPU.** With the chat model, embedder and reranker loaded together, GPU
    memory peaked at 5,749 MiB of 6,141, from 491 MiB before they loaded: 5,258 MiB for the three,
    under 5.2 GiB but over 5.2 GB, the plan in section 7. The catalogue's own estimates (3.9 + 0.9 +
    0.9 GB) were already over it (`runs/evals/files/answers-qwen3.5-4b-test.json`). Measured one by
    one, the embedder and the reranker take 1,231 MiB each, mostly their 2,048-token batch buffer.
    Questions are now embedded on the CPU (decision 36), and retrieval mode takes 4,494 MiB; indexing
    during a chat still loads all three on the GPU: 5,212, 5,709 and 5,179 MiB in three runs of the same
    measurement (25 and 26 December), over the plan for as long as the scan runs (`runs/evals/vram.json`).
    Not fixed. Round 7 tried embedding scans on the CPU while a model is on the GPU: 4,495 MiB, but the
    scan embedded 1.4 passages a second instead of 49.4, and the chat model stays loaded all session, so
    every later scan would have been about 35 times slower; it was reverted (decision 48,
    `runs/evals/archive/vram-20261226-cpu-scan-trial.json`).
14. **The first Lighthouse run measured the wrong device.** Setting the desktop form factor alone kept
    Lighthouse's mobile throttling (1.6 Mbit/s, CPU slowed 4 times), so Settings scored 75. The script
    now passes Lighthouse's desktop preset (`web/scripts/lighthouse.mjs`).
15. **Memory suggestions vary from run to run, and one right answer counts as wrong.** The model's
    answers are sampled, so the same 80 memory cases gave different suggestion rates in three runs of
    the same code on 26 December: 35%, 20% and 35% of facts merely mentioned were offered as memories,
    and 100%, 90% and 100% of other requests to remember (`runs/evals/archive/memory-qwen3.5-4b-r8-run1.json`
    to `run3.json`; the table shows the third). Told always to save what the user asks, the model offered
    40% and 70% (`memory-qwen3.5-4b-r8-note-always-on.json`), so that note now goes only with a message
    that asks (decision 49). The request cases were all seen before that change, so 100% is not a
    held-out result. In every run the one recall answer counted wrong was right: "Your train leaves at 7:40",
    where the case expects "7.40".
16. **The stronger memory note went with questions and stray words.** Until round 8 the note that a
    message asks to keep something also went with "Do you remember my plot number?", "What is RAM
    memory?" or "I went to the store", and in the run before the change the model offered "The user
    talked about beans." for one of the 5 memory questions (`runs/evals/archive/memory-qwen3.5-4b-before-round8.jsonl`).
    The note now needs a word about keeping something, never goes with a refusal, and goes with a
    question only when it asks and states the fact (decision 52). Three runs of the 80 cases on the new
    code: 0 of 5 questions offered a memory each time; facts merely mentioned 30%, 25% and 35%; other
    requests to remember 100%, 90% and 100%; 0 stored without approval
    (`runs/evals/archive/memory-qwen3.5-4b-round8-run1.json` to `run3.json`; the table shows the third).
