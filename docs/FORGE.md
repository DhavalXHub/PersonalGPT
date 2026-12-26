# Forge

Forge is a GPT written from scratch in plain PyTorch: tokenizer, model, training loop, sampling and
export. Every number on this page comes from a file under `runs/` or `datasets/tokens/`, written by
the scripts named next to it.

## Architecture

```mermaid
flowchart TB
    ids["token ids (B, T)"] --> emb["token embedding (V × d)"]
    emb --> blocks
    subgraph blocks["N × decoder block"]
        direction TB
        n1["RMSNorm"] --> attn["attention: q, k, v projections<br/>RoPE on q and k<br/>grouped-query (fewer k/v heads)<br/>optional per-head QK-norm<br/>causal fused SDPA, KV cache"]
        attn --> add1(("+"))
        add1 --> n2["RMSNorm"] --> mlp["SwiGLU MLP<br/>down(silu(gate(x)) · up(x))"]
        mlp --> add2(("+"))
    end
    blocks --> nf["final RMSNorm"] --> head["output projection<br/>(tied to the embedding)"] --> logits["logits (B, T, V)"]
```

Every modern part can be switched back to its GPT-2 form for the ablations: LayerNorm for RMSNorm,
GELU MLP for SwiGLU, learned positions for RoPE, as many k/v heads as query heads for GQA.

| File | What it holds |
|---|---|
| `forge/tokenizer.py` | Byte-level BPE trainer and encoder (GPT-4-style split, special tokens), character tokenizer |
| `forge/model.py` | `ModelConfig`, attention, MLP, block, `GPT` with KV cache and FLOP count |
| `forge/data.py` | uint16 token files on disk (memory-mapped), seeded batch sampler with saved state |
| `forge/train.py` | Training loop: bf16 autocast, AdamW, warmup + cosine, clipping, accumulation, exact resume, guard, GPU lock |
| `forge/generate.py` | Temperature, top-k, top-p, repetition penalty, stop sequences, streaming, KV cache |
| `forge/export.py` | Hugging Face Llama/Qwen3 export and GGUF export for llama.cpp |
| `forge/sample.py` | Fixed prompts and seeds → `samples_final.jsonl` for the judge |
| `forge/prepare/` | Dataset preparation (one script per dataset), parallel encoder |

Tests (`tests/test_tokenizer.py`, `test_model.py`, `test_train.py`, `test_export.py`, `test_prepare.py`):
exact tokenizer round trip (Hypothesis), shapes, causal mask, KV-cache generation equal to
no-cache generation, overfitting one batch, bit-for-bit save and resume on a tiny CPU model, Hugging
Face export logits equal to ours, parallel encoding equal to sequential, and GGUF in llama.cpp
(`tests/test_llamacpp.py`, below).

### Export check in llama.cpp

`forge/llamacpp.py` exports a model to GGUF (F32), starts `llama-server` (build b13703) on the CPU,
and compares tokenization, greedy continuations and the top-5 log-probabilities at every generated
position with our PyTorch model. **Stated tolerance: 1 × 10⁻⁴ absolute in log-probability.** The
server runs with an F32 KV cache and flash attention off, so only rounding differs.

| Layout | GGUF architecture | Max difference, clean | Max difference, one k-projection weight +0.05 |
|---|---|---|---|
| Llama (no QK-norm) | `llama` (q/k rows permuted) | 1.36 × 10⁻⁶ | 6.04 × 10⁻³ |
| Qwen3 (QK-norm) | `qwen3` | 1.88 × 10⁻⁶ | 7.50 × 10⁻² |

The corrupted-weight column shows that the check catches a single wrong number. Tokenization and
greedy tokens were identical in all four cases. Finished runs are checked with
`python -m forge.llamacpp --run runs/<run>` (result in `runs/<run>/llamacpp_check.json`).

Since F5, the pass mark is on log-probability ratios: the difference between two of the top five at
the same position, which cancels the softmax's normaliser (failure 11). The plain difference is still
reported.

| Run | Plain difference | Ratio difference (pass mark 1 × 10⁻⁴) | Greedy tokens, tokenization |
|---|---|---|---|
| f5-fineweb-edu (best) | 2.43 × 10⁻⁴ | 6.68 × 10⁻⁶ | identical |
| f6-chat (best) | 2.00 × 10⁻⁴ | 9.06 × 10⁻⁶ | identical |

## Throughput measurement (before any long run)

`runs/f1-throughput-test/train.jsonl`, 200 steps of the F1 model (10.7 M parameters, block 256,
batch 64) on the RTX 4050 Laptop GPU:

| Measure | Value |
|---|---|
| Tokens per second | 154,169 |
| Model FLOPs utilisation | 0.45 of 24.3 TFLOPS (first version of the formula); 0.39 of the 27.96 TFLOPS peak at the 2,730 MHz SM clock that was measured |
| Peak VRAM | 1.85 GB |
| GPU temperature, power, SM clock | 60 °C, 74.4 W, 2,730 MHz |

MFU now uses the clock read during each logged step: 20 SMs × 4 tensor cores × 128 bf16 FLOPs per
clock × SM clock. Model FLOPs per token are 6·N + 12·L·d·T (training, attention included).

## Runs

| Run | Stage | Data | Tokens | Best val loss | Val bits per byte | GPU hours | Training FLOPs |
|---|---|---|---|---|---|---|---|
| f1-shakespeare-char | F1 | Tiny Shakespeare, characters | 81,920,000 | 1.4735 (step 2,250) | 2.126 at best, 2.479 at the end | 0.146 | 5.81 × 10¹⁵ |
| f2-tinystories | F2 | TinyStories, own BPE (4,096) | 294,912,000 | 1.2375 (step 9,000, the last) | 0.4401 on the whole validation file | 1.468 | 5.29 × 10¹⁶ |
| f5-fineweb-edu | F5 | FineWeb-Edu, own BPE (32,768) | 848,166,912 | 3.2798 (step 12,942, the last) | 1.0103 on the whole validation file | 9.400 | 3.89 × 10¹⁷ |
| f6-chat | F6 | smol-smoltalk, assistant's words only | 131,465,216 | 1.6589 (step 2,000) | 0.568 on the assistant's words (50 batches) | 1.447 | 6.03 × 10¹⁶ |

### F1: Tiny Shakespeare, character level

Goal: match nanoGPT's `train_shakespeare_char.py`, whose README reports a best validation loss of
1.4697. Same data split (first 90 % train), same model (6 layers, 6 heads, d = 384, block 256,
dropout 0.2, GPT-2 layout), same optimiser settings (lr 1e-3 to 1e-4, 100 warmup steps, β₂ 0.99,
batch 64, 5,000 steps).

Result (`runs/f1-shakespeare-char/metrics.jsonl`): the best validation loss is **1.4735 at step
2,250**, 0.004 above nanoGPT's 1.4697, so F1 meets its target (within 0.1). After step 2,250 the
model memorises the 1 MB training text: training loss falls to 0.87 while validation loss climbs to
1.7186 at step 5,000. nanoGPT keeps only the checkpoint with the best validation loss, which is why
its README reports the minimum; our first F1 run kept only the newest checkpoints, so the best
weights were lost (failure 2 below). Validation loss is measured on 100 evenly spaced windows of the
validation text, where nanoGPT averages 200 random batches, so the two figures carry a little
sampling noise of different kinds.

| Step | 250 | 500 | 1,000 | 1,500 | 2,000 | 2,250 | 2,500 | 3,000 | 4,000 | 5,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Val loss | 2.0776 | 1.7216 | 1.5225 | 1.4819 | 1.4844 | 1.4735 | 1.4933 | 1.5369 | 1.6395 | 1.7186 |

Speed: about 150,000 tokens per second over the run, 0.146 GPU hours, GPU at 73–76 °C late in the
run. Training FLOPs: 70,958,592 per token × 81,920,000 tokens = 5.81 × 10¹⁵ (the run's own
`summary.json` shows 5.80 × 10¹⁵ because it was written before the output projection was counted;
see failure 3).

Sample at step 2,500 (`runs/f1-shakespeare-char/samples.jsonl`, prompt is a newline):

```text
Is this reasonable that fame can with his eye,
To save the false and hours abides his curse
And his cursed unborn the beggar-drops of bark.

ROMEO:
I will despair thee to thee, my lord, when I am a
dear man; though the hasty man so thou art,
With thou then these all the villain deaths of fear.
```

### F2: TinyStories, own BPE tokenizer

Goal: a small model that writes coherent short stories. Config `forge/configs/f2_tinystories.json`:
25,698,816 parameters (23,601,664 without the embedding), 8 layers, 8 query heads and 4 KV heads,
d = 512, SwiGLU hidden size 1,408, RoPE, RMSNorm, tied embeddings, block 512. AdamW at lr 1e-3
falling to 1e-4 by cosine after 300 warmup steps, weight decay 0.1, batch 32 × 2 accumulation
steps (32,768 tokens per step), 9,000 steps: 294,912,000 tokens, about 11.5 tokens per parameter.

Result: validation loss fell every time it was measured, from 1.9847 at step 500 to **1.2375 at
step 9,000**, so the last checkpoint is also the best. Re-evaluated on every one of the 10,706
non-overlapping windows of the validation file (5,481,472 tokens; `python -m forge.report bpb
--run runs\f2-tinystories --best`), the model scores **0.4401 bits per byte** (loss 1.2349); the
50-batch estimate used during training was 0.4412. 1.468 GPU hours, 5.29 × 10¹⁶ training FLOPs.

| Step | 500 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 | 7,000 | 8,000 | 9,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| Val loss | 1.9847 | 1.7238 | 1.5473 | 1.4553 | 1.3926 | 1.3444 | 1.3039 | 1.2711 | 1.2487 | 1.2375 |
| Val bits per byte | 0.7076 | 0.6146 | 0.5517 | 0.5189 | 0.4966 | 0.4794 | 0.4649 | 0.4532 | 0.4452 | 0.4412 |

The curve was still falling at the end (−0.011 loss over the last 1,000 steps), so a longer run
would help; F2's job was a working story model and the data for the judge, so the budget goes to
F3 and F5 instead.

Exported to GGUF, the model gives the same greedy tokens in llama.cpp as in PyTorch on 3 prompts
(48 positions), with the same tokenization and a largest log-probability difference of
3.5 × 10⁻⁵ against a tolerance of 10⁻⁴ (`runs/f2-tinystories/llamacpp_check.json`).

The 50 samples for the Phase 8 judge are in `runs/f2-tinystories/samples_final.jsonl`
(temperature 0.8, top-k 50, top-p 0.95, seed 1000 + index; `python -m forge.sample --run
runs\f2-tinystories --best`). Reading them: the grammar and story shape are right (a problem,
"something unexpected happened", a resolution), names stay consistent within a story, and dialogue
is punctuated correctly. The weaknesses are logic and word choice: in sample 0 Tim looks for Sally
and thinks "Maybe Sally is with me", and the "most original cereal" is repeated three times. Sample 0:

```text
Once upon a time, there was a little boy named Tim. He loved to eat cereal every day. One day,
Tim's mom gave him a big bowl of cereal. It was the most original cereal he had ever seen.
Tim wanted to share the cereal with his friend, Sally. But when he went to find her, she was not
there. Tim felt sad. He thought, "Maybe Sally is with me." So, he went to his mom and asked her to
come with him to eat the original cereal with her.
```


### F3: what each modern change buys (ablations)

One change at a time, starting from a GPT-2 layout (learned positions, LayerNorm, GELU), each row
keeping the ones before (decision 17). Every row has the baseline's 10.6 M non-embedding
parameters (the MLP width absorbs the difference), the same data (TinyStories, own 4,096-token BPE),
the same 3,600 steps of 16,384 tokens (59.0 M tokens) and three seeds. `python -m forge.ablations
table` writes `runs/f3-table.json`.

| Step | MLP width | Val bits per byte, mean of 3 seeds | Each seed | Spread (max − min) | Tokens/s |
|---|---|---|---|---|---|
| GPT-2 baseline | 1,536 | 0.5717 | 0.5711, 0.5719, 0.5720 | 0.0009 | 127,382 |
| + RoPE | 1,536 | 0.5504 | 0.5490, 0.5508, 0.5513 | 0.0023 | 101,872 |
| + RMSNorm | 1,536 | 0.5499 | 0.5496, 0.5509, 0.5492 | 0.0017 | 101,013 |
| + SwiGLU | 1,024 | 0.5467 | 0.5490, 0.5472, 0.5439 | 0.0051 | 94,054 |
| + GQA (2 k/v heads of 6) | 1,192 | 0.5476 | 0.5478, 0.5469, 0.5483 | 0.0014 | 100,172 |
| + QK-norm | 1,192 | 0.5392 | 0.5399, 0.5393, 0.5384 | 0.0015 | 87,217 |

Reading it with one rule: a change counts only if its gain is larger than the spread between seeds
of both rows.

- **RoPE: −0.0213, about nine times the spread. Clear.** It also cost 20% of the throughput at
  this size: the rotation is not fused.
- **RMSNorm: −0.0005, inside the noise.** No measurable effect on quality or speed.
- **SwiGLU: −0.0032, inside its own spread of 0.0051.** One seed gained a lot and one hardly at
  all. It was 7% slower.
- **GQA: +0.0009, inside the noise.** Sharing each key/value head among three query heads cost
  nothing measurable, and the KV cache is three times smaller.
- **QK-norm: −0.0084, more than five times the spread. Clear.** It was 13% slower here.

Chosen layout (decision 39, `forge/configs/layout.json`): RoPE, RMSNorm, SwiGLU, GQA (one
key/value head per three query heads) and QK-norm. RoPE and QK-norm earn their place by the
numbers. RMSNorm and SwiGLU did not, at this size and budget, but the llama.cpp export needs both
(`llama` and `qwen3` architectures), and RMSNorm costs nothing. GQA is kept for memory at
inference. QK-norm's gain is per token. At a fixed time budget, the 13% lower throughput means 13%
fewer tokens, so F4 and F5 size their token budgets from throughput measured with this layout.

The 18 runs took 2.90 GPU hours in all. Four of them were stopped by the system-drive guard and
resumed from their checkpoints (failure 6).

### F4: how loss falls with size, at 20 tokens per parameter

Five sizes with the chosen layout, each trained on 20 tokens per non-embedding parameter (TinyStories,
own 4,096-token BPE, 512-token windows, seed 1337). `python -m forge.scaling run` trains them and
`python -m forge.scaling fit` fits `L(N) = E + A × N^(−alpha)` to the final validation bits per byte
(each the mean over 50 batches of the validation file, as the training loop measures it).

| Run | Layers x width | Non-embedding params | Tokens | Steps | GPU hours | FLOPs | Val bits per byte |
|---|---|---|---|---|---|---|---|
| f4-s1 | 2 x 128 | 353,024 | 7,061,504 | 431 | 0.004 | 4.83e+13 | 1.1665 |
| f4-s2 | 4 x 192 | 1,574,848 | 31,506,432 | 1,923 | 0.032 | 5.95e+14 | 0.6912 |
| f4-s3 | 5 x 256 | 3,403,136 | 68,075,520 | 4,155 | 0.106 | 2.35e+15 | 0.5772 |
| f4-s4 | 6 x 320 | 6,456,128 | 129,138,688 | 7,882 | 0.315 | 7.54e+15 | 0.5129 |
| f4-s5 | 8 x 384 | 12,590,464 | 251,822,080 | 15,370 | 1.022 | 2.62e+16 | 0.4593 |

Fit (`runs/f4-fit.json`): E = 0.365 bits per byte, A = 1,522.7, alpha = 0.591. The largest residual
is 0.0050 bits per byte and the RMSE 0.0033, the same size as the 0.0009 to 0.0051 spread between
seeds in F3's table: with one seed per size, what is left over cannot be told from seed noise. Five points over a 36-fold range of sizes cannot pin down the asymptote: E is where this
curve levels off, not a measured limit, and nothing here says how it extends past 12.6 million
parameters.

![F4 scaling](figures/f4-scaling.svg)

![F4 residuals](figures/f4-residuals.svg)

The five runs took 1.48 GPU hours.

### F5: a base model on FineWeb-Edu

Candidate m2 from the throughput measurement (`forge/configs/f5.json`): 10 layers, 640 wide, 10 query
heads sharing 2 k/v heads, SwiGLU of 1,696, RoPE, QK-norm and tied embeddings. That is 42,408,320
non-embedding parameters, 63,379,840 with the 32,768-token embedding. It read 20 tokens per
non-embedding parameter: 848,166,912 tokens of FineWeb-Edu in 12,942 steps of 65,536 tokens
(micro-batches of 4 windows of 1,024, accumulating 16). AdamW at 6 × 10⁻⁴ falling to 6 × 10⁻⁵ on a
cosine after 129 warmup steps, weight decay 0.1, bf16, seed 1337.

| Measure | Value | File |
|---|---|---|
| Validation bits per byte, 50 batches, last step (also the best) | 0.9999 | `runs/f5-fineweb-edu/metrics.jsonl` |
| Validation bits per byte, whole validation file | 1.0103 (5,112 windows, 5,234,688 tokens) | `runs/f5-fineweb-edu/bpb_full.json` |
| HellaSwag acc, all 10,042 items | 0.2683 | `runs/f5-fineweb-edu/hellaswag.json` |
| HellaSwag acc_norm | 0.2658 | same |
| Chance; GPT-2 small (124 M parameters) | 0.25; acc 0.2859, acc_norm 0.2955 | karpathy/build-nanogpt `hellaswag.py` |
| GPU hours | 9.40 | `runs/f5-fineweb-edu/status.json` |
| Training FLOPs | 3.89 × 10¹⁷ | same |
| Tokens per second, median of 259 logged steps | 24,801 | `runs/f5-fineweb-edu/train.jsonl` |
| Model FLOPs utilisation, median | 0.41 | same |
| VRAM, GPU temperature (median) | 4.19 GB, 72 °C | same |

![F5 validation curve](figures/f5-fineweb-edu-curves.svg)

On HellaSwag it is above chance and below GPT-2 small, which has about twice its parameters (124 M
against 63 M). The whole validation file gives 1.0103 bits per byte, a little above the 0.9999 of
the 50-batch sample that training logs, so the whole-file figure is the one to quote. Scoring took
322 seconds on the GPU (`python -m forge.hellaswag --run runs/f5-fineweb-edu --best`).

Its text reads as fluent English and is often wrong. At the last step, asked to continue "The
French Revolution began", it wrote that it began in 1776 (`runs/f5-fineweb-edu/samples.jsonl`). A
63-million-parameter model that has read 0.85 billion tokens has learned how sentences go, not
which facts are true, which is why the assistant uses the downloaded Qwen models and Forge stays a
learning project.

### F6: teaching the base model to chat

F6 starts from F5's best weights and reads smol-smoltalk once (`forge/configs/f6.json`,
`python -m forge.f6 run`). Each conversation is written as `<|system|>…<|end|><|user|>…<|end|><|assistant|>…<|end|>`,
and the loss counts only the assistant's words and the `<|end|>` that closes them
(`forge/prepare/chat.py` writes the masks). Conversations longer than F5's 1,024-token window are
skipped, not cut: 268,736 were kept and 191,347 skipped (`datasets/tokens/f6/summary.json`). Same model,
batch and tokenizer as F5; AdamW at 3 × 10⁻⁴ (half of F5's peak, as the weights start trained) falling to
3 × 10⁻⁵ after 40 warmup steps.

| Measure | Value | File |
|---|---|---|
| Steps, tokens | 2,006 steps, 131,465,216 tokens (one pass over the 131.4 M training tokens) | `runs/f6-chat/status.json` |
| Validation loss on the assistant's words, first evaluation (step 200) | 1.9573 nats per token | `runs/f6-chat/metrics.jsonl` |
| Same, best (step 2,000) | 1.6589 nats per token, 0.568 bits per byte | same |
| GPU hours, training FLOPs | 1.447, 6.03 × 10¹⁶ | `runs/f6-chat/status.json` |
| Tokens per second (median), VRAM | 24,929, 4.18 GB | `runs/f6-chat/train.jsonl` |

![F6 validation curve](figures/f6-chat-curves.svg)

**Does it chat better than F5?** `evals/f6_judge.py` asks both models the first user message of 100
validation conversations (F6 never trained on them). F5 sees "Question: …\nAnswer:", the plain form a base
model can continue; F6 sees its chat template. Qwen3.5 4B judges each pair twice, in both orders, and a
model wins a question only if it wins both times (`runs/f6-chat/judge.json`).

| Outcome | Questions |
|---|---|
| F6 won both orders | 16 |
| F5 won both orders | 5 |
| Split verdicts (counted as ties) | 79 |

The judge picked the answer shown first in 179 of its 200 verdicts, so the 79 ties are almost all that
lean, not two equal answers (`docs/EVALUATION.md`). Only 21 questions got a verdict that survived the swap,
and F6 took 16 of them. That points the way the samples do: asked about a snail climbing out of a well,
F6 sets up the daily climb and slip the way a worked answer would, while F5 writes about the snail's
size and weight. The evidence is thin, though: a judge this biased decides little, and nobody checked
its verdicts. F6 is still a 63-million-parameter model, and it gets facts and arithmetic wrong; its
answer on a function's domain and range is fluent and wrong.

DPO was not run. The plan allows it only if it measurably helps, and with a judge that decides 21 of
100 questions there is no measurement that could show a gain. Better judging (a person, or a judge
without the lean) would come first.

## Data

| Token file | Tokenizer | Tokens | Bytes per token | Script |
|---|---|---|---|---|
| `shakespeare-char/train.bin` | 65 characters | 1,003,854 | 1.00 | `python -m forge.prepare.shakespeare` |
| `shakespeare-char/val.bin` | 65 characters | 111,540 | 1.00 | same |
| `tinystories/train.bin` | own BPE, 4,096 tokens | 542,976,419 | 4.03 | `python -m forge.prepare.tinystories` |
| `tinystories/val.bin` | own BPE, 4,096 tokens | 5,481,793 | 4.03 | same |
| `fineweb-edu/train.bin` | own BPE, 32,768 tokens | 2,239,477,121 | 4.64 | `python -m forge.prepare.fineweb` |
| `fineweb-edu/val.bin` | own BPE, 32,768 tokens | 5,234,882 | 4.75 | same |

The TinyStories tokenizer is trained on the first 200 MB of the training file (20 s), then both
files are encoded by 8 worker processes (81 s for 2.2 GB). A check decoded all 27,630 validation
stories back to the exact source text.

FineWeb-Edu uses the `sample/10BT` parquet files. Its 32,768-token tokenizer is trained on a
400 MB sample (110 s); encoding the 10.4 GB of text took 836 s with 6 workers. The validation file
holds 24.8 MB of text kept apart from training.

## Failures

Honest record of what went wrong, newest last.

1. **Encoder ran out of memory.** The first TinyStories encode used 14 workers, each holding a 64 MB
   shard plus Python lists of token ids; a worker was killed and the pool broke. Fixed with 16 MB
   shards, at most 8 workers and compact `array('H')` buffers.
2. **F1's best weights were not kept.** The training loop kept the two newest checkpoints only,
   so the step-2,250 weights that gave the best validation loss were overwritten. Runs now also
   save `ckpt/best.pt` (weights at the lowest validation loss); the test in `tests/test_train.py`
   checks it.
3. **FLOP count left out the output projection.** `flops_per_token` used 6 × non-embedding
   parameters, which skips the logits matmul (6 · V · d per token, about 13 % of the total at a
   4,096-token vocabulary). It now counts every weight that multiplies an activation, as PaLM's
   appendix B does; MFU in runs before the fix is slightly low.
4. **First llama.cpp comparison was loose.** The first check showed differences of up to
   7.7 × 10⁻⁴, too large for F32 weights on both sides. Switching the KV cache to F32 changed
   nothing; turning flash attention off brought the difference to 2 × 10⁻⁶, so the error came from
   the F16 arithmetic in llama.cpp's CPU flash-attention path. The check now runs without it, and
   the tolerance was tightened from 10⁻³ to 10⁻⁴.
5. **FineWeb-Edu encode ran out of memory.** After training the 32,768-token tokenizer on 400 MB
   (859,502 unique chunks, 110 s), a worker raised `MemoryError` while encoding. The trainer's
   chunk counts were still alive in the main process while F2 was committing 6.9 GB, and only
   about 9 GB of commit was left on the laptop. Fixes: the tokenizer is trained in its own function
   (its memory is freed before encoding), encoding can reuse the saved tokenizer
   (`--skip-tokenizer`), and runs use 6 workers. While investigating, the chunk encoder got an
   O(n log n) merge for chunks over 64 bytes. The old loop was quadratic, and a long run of
   letters or symbols could stall a worker. A property test shows both paths give identical
   tokens; so did all 35 long chunks in 20 FineWeb row groups.
6. **F3 runs stopped by the system-drive guard.** Four F3 runs stopped partway (rope-s1337 at
   1,550 steps, rmsnorm-s1337 at 192, rmsnorm-s1339 at 1,080 and qknorm-s1337 at 2,967). Each time,
   heavy CPU work ran beside training: evaluations, the full test suite, browser tests. Windows'
   paging file on C: grew under the memory pressure, and the guard stops a job when C: loses more
   than 3 GB while it runs (decision 21), as it was meant to. The runs resume from their
   checkpoints. Two lessons: heavy CPU jobs should not run beside training on a 24 GB laptop, and
   a stopped run should say why. Stopped runs now keep their reason in `status.json`. The queue
   behind these runs started before that change, so their status files have no reason. The first
   three were seen as C: drops while they happened. The fourth is put down to the same cause
   because its timing matches, not because a reason was recorded.
   It happened again after the queue was resumed at 12:11. rmsnorm-s1337 stopped at 1,601 steps
   ("C: lost 3.1 GB while this job ran") and rmsnorm-s1339 at 1,404 ("C: lost 7.7 GB"), while a
   clean-clone setup and the full test suite ran beside them. This time the reason was recorded.
   From then on, heavy CPU work waited for gaps between training runs.
7. **Forge models never answered in the app.** F2 passed its llama.cpp comparison and answered from
   the command line, but in the app every question got an empty answer. The app fits each
   conversation into the model's context before sending it: with F2's 512-token window, the room
   left for the answer was negative ("the model can take -768"), so every message was refused
   before the model saw it. The tests used a mock engine with a large window and never hit this.
   The offline check asking F2 a real question through the app found it (audit 2.14). Forge
   engines slide their own window as they generate, so they now say so and the app skips the fit
   for them. A test with a 512-token mock model failed before the fix, and the offline check now
   asks F2 a question every time it runs.
8. **F5's first size used too much GPU memory.** At micro-batches of 8 sequences, the smallest F5
   candidate (22 million non-embedding parameters) reserved 5.7 GB of VRAM, past the 5.2 GB plan:
   the 32,768-token output layer's logits and their gradient dominate at that batch. It was found by a
   probe run that logged memory, not by the measurement, which had been stopped (failure 9). At
   micro-batches of 4, accumulating 16, a step still holds 65,536 tokens; the same candidate took
   3.2 GB and ran faster, 37,133 tokens/s against 25,200 to 27,000 (decision 41).
9. **The F5 measurement was stopped again and again by the system-drive guard.** First, all four
   candidates stopped within two steps ("C: lost 8.2 GB while this job ran") while I ran tests and
   figure scripts beside them: the lesson of failure 6, broken again. The measurement then reported
   each one as "exit code 0", because the stopped run exited cleanly and its reason was not read. On
   the second and third tries the candidates stopped as they started, with C: at 12.0, 11.6, 8.8 and
   8.7 GB free. That time two programs outside this project were the cause. Something wrote steadily to
   C: (1.2 GiB in two minutes while nothing of this project ran), and another program on the laptop
   loaded a 4.3 GB model onto the GPU. A candidate beside it overflowed the 6 GB card, Windows
   moved GPU memory into system memory, commit reached 39.2 of 39.9 GB, and the page file grew from
   13.2 to 17.4 GB on C:. The GPU lock covers this project's jobs only, so nothing stopped a candidate
   from starting beside that program. Fixes: a stopped candidate records the guard's reason; each candidate
   waits for the GPU's memory to be released; the guard counts the page file growing, the one way
   training takes space on C:, rather than any loss there; and training pauses while another program
   holds more than 1.5 GB of the GPU (decision 41). F5 then waited from 15:05 to 17:43 for C: to reach
   20 GB, held at 19.3 GB by programs outside the project. Waiting for room that was not ours to free
   was a mistake of its own: the guard now lets a job start below 20 GB and stops it if its page file
   grows at all, so this project never takes C: further down (decision 42). m2b and m3 are not measured
   again. m2b reserved 4.61 GB of VRAM at step 30, over the 4.2 GB limit. At 75.5 million parameters,
   m3's 1.51 billion tokens would need 28,000 tokens/s to fit in 15 hours, faster than the smaller m2b
   managed (22,133).
10. **F5's own guard stopped it four times, each time because of my work beside it.** Step 873
    (20:46 on 2026-12-25): a check that imported PyTorch. Step 2,104 (22:42): the secret scan that
    runs before every push. Step 4,466 (00:31 on 2026-12-26): a scan of the sizes of every folder on
    both drives, asked for during a cleanup ("C: has 11.0 GB free"). Step 5,149 (01:11): the CPU test
    suite, which grew the page file by 4.4 GB while I watched only C:'s free space and forgot the
    growth rule. A stop saves a checkpoint, so no step was trained twice; what was lost was the time
    until each restart (`runs/gpu_ledger.jsonl` holds every stop). This is failure 6 again. The rule
    is now strict: while a run trains, nothing that loads PyTorch or scans the drives runs beside it,
    whatever C: shows (decision 42).
11. **F5's llama.cpp check failed by a margin that was not the model's.** Tokens and tokenization were
    identical, but log-probabilities differed by up to 2.43 × 10⁻⁴, past the 1 × 10⁻⁴ tolerance. At
    every position, all five alternatives were off by nearly the same amount: the shifts ranged from
    1.7 × 10⁻⁶ to 2.4 × 10⁻⁴ between positions but by at most 6.7 × 10⁻⁶ within one, and llama.cpp's
    side was always the higher. A shift shared by every token is the normaliser, not the logits:
    llama.cpp adds the probabilities of all 32,768 tokens in float32, and next to a running total near
    1 the smallest ones round away, so its total comes out low. F2's 4,096-token vocabulary left less
    to lose (3.5 × 10⁻⁵). Loosening the tolerance would have hidden a real error too, so the check now
    compares log-probability ratios between alternatives at the same position, which cancel the
    normaliser and still move when any logit does (`tests/test_export.py` shows both), at the same
    1 × 10⁻⁴; the plain difference stays in the result file.
