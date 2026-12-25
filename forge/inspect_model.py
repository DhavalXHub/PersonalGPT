"""Look inside a Forge model: attention weights per layer and head, and a logit lens (what the model
would predict if it stopped after each layer).

The model itself uses fused attention, which never forms the weight matrix, so the viewer recomputes
softmax(q·kᵀ/√d) from each layer's own projections, with the same norms, RoPE and causal mask; a
test checks that multiplying these weights by the values gives the layer's real output. The logit
lens applies the final norm and output layer to the residual stream after each layer, as the last
layer does.
"""

import math
from typing import Any, cast

import torch
from torch import Tensor

from forge.model import GPT, Block
from forge.tokenizer import CharTokenizer, Tokenizer

MAX_TOKENS = 64  # a 64-by-64 map per head stays readable and small enough to send


@torch.no_grad()
def attention_weights(model: GPT, idx: Tensor) -> list[Tensor]:
    """One (heads, T, T) tensor per layer for a single sequence `idx` of shape (1, T)."""
    states, _ = model.hidden_states(idx)
    rope = model._rope_for(0, idx.shape[1], idx.device)  # the same tables the model uses
    out: list[Tensor] = []
    t = idx.shape[1]
    causal = torch.ones(t, t, dtype=torch.bool, device=idx.device).tril()
    for module, x in zip(model.layers, states[:-1], strict=True):
        layer = cast(Block, module)
        q, k, _ = layer.attn.project(layer.input_norm(x), rope)
        if k.shape[1] != q.shape[1]:  # grouped-query attention: each key head serves several query heads
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        out.append(scores.masked_fill(~causal, float("-inf")).softmax(dim=-1)[0])
    return out


@torch.no_grad()
def logit_lens(model: GPT, idx: Tensor, top: int = 3) -> list[list[list[tuple[int, float]]]]:
    """For each layer (0 = the embeddings) and position: the `top` next tokens and their probabilities."""
    states, _ = model.hidden_states(idx)
    rows: list[list[list[tuple[int, float]]]] = []
    for x in states:
        probs = model.lm_head(model.norm(x)).float().softmax(dim=-1)[0]
        values, ids = probs.topk(top, dim=-1)
        rows.append(
            [
                [(int(i), round(float(v), 4)) for i, v in zip(ids[p], values[p], strict=True)]
                for p in range(idx.shape[1])
            ]
        )
    return rows


def inspect_text(model: GPT, tok: Tokenizer | CharTokenizer, text: str) -> dict[str, Any]:
    """Everything the studio's viewer shows for `text`, cut to its first MAX_TOKENS tokens."""
    ids = (
        tok.encode(text)[:MAX_TOKENS]
        if isinstance(tok, CharTokenizer)
        else tok.encode_ordinary(text)[:MAX_TOKENS]
    )
    if not ids:
        raise ValueError("Type some text to inspect.")
    device = next(model.parameters()).device
    idx = torch.tensor([ids], device=device)
    model.eval()
    attention = attention_weights(model, idx)
    lens = logit_lens(model, idx)
    return {
        "tokens": [tok.decode([i]) for i in ids],
        "truncated": len(tok.encode(text)) > MAX_TOKENS,
        "layers": len(attention),
        "heads": attention[0].shape[0],
        "attention": [
            [[[round(float(v), 4) for v in row] for row in head] for head in layer] for layer in attention
        ],
        "lens": [
            [[{"token": tok.decode([i]), "p": p} for i, p in position] for position in layer]
            for layer in lens
        ],
    }
