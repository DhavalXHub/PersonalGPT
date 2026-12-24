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

## Data

| Token file | Tokenizer | Tokens | Bytes per token | Script |
|---|---|---|---|---|
| `shakespeare-char/train.bin` | 65 characters | 1,003,854 | 1.00 | `python -m forge.prepare.shakespeare` |
| `shakespeare-char/val.bin` | 65 characters | 111,540 | 1.00 | same |
| `tinystories/train.bin` | own BPE, 4,096 tokens | 542,976,419 | 4.03 | `python -m forge.prepare.tinystories` |
| `tinystories/val.bin` | own BPE, 4,096 tokens | 5,481,793 | 4.03 | same |

The TinyStories tokenizer is trained on the first 200 MB of the training file (20 s), then both
files are encoded by 8 worker processes (81 s for 2.2 GB). A check decoded all 27,630 validation
stories back to the exact source text.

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
