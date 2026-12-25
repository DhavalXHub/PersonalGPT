# Learning from this repository

A reading path through the code, for someone who wants to understand how a private assistant and a small GPT are built. Each stop names the file to open, what to look for, and a small experiment to try. Run the tests named at each stop to see the behaviour for yourself; they use invented data and a mock engine, so no model download is needed unless a stop says so.

## Part 1: a GPT from scratch (`forge/`)

### 1. Text into numbers: the tokenizer
**Open** `forge/tokenizer.py`. `Tokenizer` is byte-level BPE:
- Text is split into chunks with a regular expression (`SPLIT_PATTERN`), so merges never cross a word boundary.
- Training counts adjacent pairs and merges the most frequent one, again and again (`_merge`), until the vocabulary is full.
- `CharTokenizer` is the simpler one-token-per-character version used for F1.

**Try:** `pytest tests/test_tokenizer.py -q`. Then train a 300-token tokenizer on a paragraph and print `encode("running")`. See which merges appear first.

**Why it matters:** the tokenizer sets what "one step of prediction" means. Bits per byte (used throughout `docs/FORGE.md`) divides the loss by the bytes each token covers (`token_byte_lengths` in `forge/train.py`). That makes models with different tokenizers comparable.

### 2. The model
**Open** `forge/model.py`, about 250 lines. Read it top to bottom:
- **`ModelConfig`:** every switch, including the GPT-2 settings (learned positions, LayerNorm, GELU) and the modern ones (RoPE, RMSNorm, SwiGLU, grouped-query attention, QK-norm).
- **`rope_tables` and `apply_rope`:** RoPE rotates each pair of query and key dimensions by an angle that grows with the position, so attention scores depend on the distance between tokens.
- **`Attention`:** with `n_kv_head < n_head`, several query heads share one key/value head (GQA). This shrinks the KV cache.
- **`MLP`:** GELU or SwiGLU. SwiGLU's hidden width is cut to two thirds, so the parameter count matches (see the "MLP width" column in the F3 table).
- **The KV cache:** `Attention.forward` takes a cache; during sampling (`generate_ids` in `forge/generate.py`), keys and values of earlier tokens are kept, not recomputed.
- **`parameter_groups`:** weight decay applies to matrices, not to norms or biases.

**Try:** `pytest tests/test_model.py -q`. One test checks that generating with the KV cache gives exactly the same tokens as recomputing everything. Time 200 tokens from `generate_ids` with `use_cache=True` and with `use_cache=False`.

### 3. Training that can stop and resume exactly
**Open** `forge/train.py`:
- **`lr_at`:** linear warm-up, then cosine decay.
- **`Run`:** owns checkpoints. A checkpoint holds the model, the optimiser, the step and every random generator's state (PyTorch, CUDA and Python), so a resumed run continues bit for bit.
- **`_should_pause` and `_wait`:**
  - training yields the GPU when another job asks through `forge/gpulock.py`;
  - it stops when `forge/guard.py` sees heat, battery power or low disk space;
  - `status.json` records why it stopped.

**Try:** `pytest tests/test_train.py -q`. One test trains, stops, resumes, and compares against an uninterrupted run.

### 4. Experiments that mean something
**Open** `forge/ablations.py` and the F3 section of `docs/FORGE.md`. Each change (RoPE, RMSNorm, SwiGLU, GQA, QK-norm) is added one at a time:
- the parameter count stays the same;
- the token budget is the same;
- each change runs with three seeds.

The table reports the mean and the spread, so a gain smaller than the spread between seeds is not a gain. `forge/scaling.py` fits a power law to runs of several sizes.

### 5. From PyTorch to llama.cpp
**Open** `forge/export.py`. It writes the weights in GGUF with the names llama.cpp expects. F2's export was checked by giving both runtimes the same prompt: the greedy tokens matched, and log-probabilities agreed within 3.5e-5 (`runs/f2-tinystories/llamacpp_check.json`). Any mismatch in RoPE layout or norm epsilon shows up there at once.

### 6. Scoring a base model: HellaSwag
**Open** `forge/hellaswag.py`. Each of the 10,042 validation items has a context and four endings. The model reads the context followed by each ending, and an ending's score is the model's loss on the ending's tokens only. `acc` picks the ending with the lowest total loss; `acc_norm` divides by the number of tokens first, so long endings are not punished. This is the same scoring as karpathy/build-nanogpt's `hellaswag.py`, which reports GPT-2 small (124 M) at acc 0.2859 and acc_norm 0.2955, so the numbers compare directly. Chance is 0.25.

**Try:** `python -m forge.hellaswag --run runs/f2-tinystories --best --limit 200` scores the story model on the first 200 items, on the GPU when there is one (add `--device cpu` to leave the GPU alone).

### 7. Teaching a base model to chat (F6)
**Open** `forge/chat.py`. A conversation becomes one line of tokens: `<|system|>…<|end|><|user|>…<|end|><|assistant|>…<|end|>`. The role markers are special tokens that only this code can produce: if a message contains the text "<|user|>", it is encoded as ordinary text and can never start a new turn.

**Open** `forge/prepare/chat.py`. Next to each token file it writes a mask file: 1 for the assistant's words and the `<|end|>` that closes them, 0 for everything else. Training (`forge/train.py`) computes the loss only where the mask is 1, so the model learns to answer, not to imitate the questions. `forge/f6.py` starts from F5's best weights.

**Open** `evals/f6_judge.py`. The base model and the chat model answer the same 100 held-out questions, and the local assistant model judges each pair twice, in both orders, because judges tend to prefer whichever answer comes first. A model wins a question only if it wins both times. Every verdict is saved with the judge's prompt, so you can read them and disagree.

## Part 2: a private assistant (`assistant/`)

### 8. One interface for every model
**Open** `assistant/engines/base.py`, then `llamacpp.py`, `forge.py` and `mock.py`. The chat loop only sees `Engine.chat()`, which yields events: text, thinking, tool calls, done. `MockEngine` follows a script, which is how almost every test runs without a GPU.

### 9. Sharing a 6 GB GPU
**Open** `assistant/models.py`. The model manager:
- starts llama-server processes;
- keeps the planned VRAM under 5.2 GB (`docs/BUDGET.md`);
- falls back to the small CPU model when training holds the GPU;
- queues a model switch behind an answer that is still streaming (`using()` and `_wait_idle`).

Decision 36 explains why questions are embedded on the CPU: 0.28 s instead of 1.2 GB of VRAM.

**Try:** `pytest tests/test_app.py -q -k gpu`.

### 10. Answering from files with sources
These files make up the retrieval pipeline:
- **`assistant/files/extract.py` and `worker.py`:** every file is parsed in a separate process with limits on size, time and memory, so a hostile PDF cannot hang the app.
- **`assistant/files/chunk.py`:** text is split along headings and pages, and each piece keeps its location.
- **`assistant/files/index.py`:** keyword search (SQLite FTS5) and vector search are fused with reciprocal rank fusion (`fuse`), then a reranker reorders the top candidates. The measured effect of each stage is in `docs/EVALUATION.md` ("My files and retrieval settings"). The reranker lifts the right passage into the top five from 80% to 92% of test questions.
- **`assistant/files/extension.py`:** passages go into the prompt wrapped as `<document n="…">` data, and the answer cites them as [n].

### 11. Prompt injection: treating data as data
**Open** `assistant/chat.py` (`wrap_data`) and `assistant/guard.py`:
- Every piece of outside text is wrapped in a tag the model is told never to obey, and text that tries to close the tag is defused.
- That alone is not enough: in the test, the model still tried 3 of 29 planted tool calls.
- So `guard.refusal` checks each tool call. If its details come from the data and not from what the person typed, it is refused before it runs.

**Try:** `pytest tests/test_tool_guard.py tests/test_files_chat.py -q`, then read `evals/hidden_eval.py`.

### 12. Nothing changes without approval
**Open** `assistant/tools.py`. Tools with side effects never run directly. `ToolBox.propose` stores a pending action, and only `/api/actions/{id}` with `approve: true` runs it. `assistant/memory.py` adds the rule that a turn which read files cannot suggest a memory at all.

### 13. A local web app that other sites cannot use
**Open** `assistant/security.py`. Every request is checked for the right Host header (which defeats DNS rebinding), the Origin, the Sec-Fetch-Site header and a random SameSite=Strict cookie. `web/e2e/cross-site.spec.ts` attacks the app from another site in a real browser.

### 14. Voice
**Open** `assistant/voice.py`. The browser records the microphone and sends 16 kHz mono WAV, so the backend needs only Python's `wave` module to read it. `assistant/engines/whisper.py` turns speech into text with Whisper. For spoken answers, `ready_to_speak` and `first_clause` cut the streaming answer into pieces that can be spoken as soon as they are complete, so the first words play while the rest is still being written. Recordings stay in memory and are never written to disk.

### 15. Learning a writing style
**Open** `assistant/style.py`. It reads writing samples, keeps some back for testing, and measures how close a text's style is to the writer's with Burrows' Delta over simple counts: how often common function words and punctuation marks appear, sentence and word length, and line breaks. `decide` turns the adapter on only if the whole 95% bootstrap interval says the held-out answers came out closer to the writer, and no other test (tools, languages, instruction following, maths) dropped by more than 2 percentage points. `assistant/style_train.py` does the training itself: QLoRA, which trains a few small extra matrices on top of a 4-bit copy of the model, then exports them as a llama.cpp adapter.

**Try:** `python -m assistant.style_train --samples datasets/style/invented --out runs/style/invented` runs it on the invented writer.

## Part 3: measuring instead of guessing (`evals/`)

Every claim in the README comes from a script here and its saved output under `runs/evals/`:
- **`evals/shortlist.py`:** five candidate models on IFEval, GSM8K, tool calls and three languages.
- **`evals/files_eval.py`:** retrieval and answers on an invented person's 214 files.
- **`evals/hidden_eval.py` and `evals/memory_eval.py`:** the safety promises, measured.
- **`evals/report.py`:** rewrites `docs/EVALUATION.md` from the result files, so the document cannot drift from the numbers.

## Where to go next
- **`docs/DECISIONS.md`:** every choice, its reason, and what was measured.
- **`docs/AUDIT.md`:** bugs found by using the app and by reviews, and how each was fixed and tested. It is a good list of mistakes to learn from.
- **`docs/FORGE.md`, "Failures":** what went wrong in training.
