"""Sampling from a Forge model: temperature, top-k, top-p, repetition penalty, stop sequences,
streaming, with or without the KV cache."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from forge.model import GPT, KVCache
from forge.tokenizer import CharTokenizer, Tokenizer


@dataclass(frozen=True)
class SamplingParams:
    max_new_tokens: int = 200
    temperature: float = 0.8
    top_k: int | None = 50
    top_p: float | None = 0.95
    repetition_penalty: float = 1.0
    stop: tuple[str, ...] = ()
    seed: int | None = None


def pick_token(logits: Tensor, history: Sequence[int], p: SamplingParams, gen: torch.Generator | None) -> int:
    logits = logits.float().clone()
    if p.repetition_penalty != 1.0 and history:
        seen = torch.tensor(sorted(set(history)), device=logits.device)
        values = logits[seen]
        logits[seen] = torch.where(values > 0, values / p.repetition_penalty, values * p.repetition_penalty)
    if p.temperature <= 0:
        return int(torch.argmax(logits))
    logits = logits / p.temperature
    if p.top_k is not None and p.top_k < logits.numel():
        kth = torch.topk(logits, p.top_k).values[-1]
        logits[logits < kth] = float("-inf")
    probs = torch.softmax(logits, dim=-1)
    if p.top_p is not None and p.top_p < 1.0:
        sorted_probs, order = torch.sort(probs, descending=True)
        keep = torch.cumsum(sorted_probs, dim=-1) - sorted_probs < p.top_p
        sorted_probs[~keep] = 0.0
        probs = torch.zeros_like(probs).scatter(0, order, sorted_probs)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=gen))


@torch.no_grad()
def generate_ids(
    model: GPT, prompt: Sequence[int], p: SamplingParams, use_cache: bool = True, stop_ids: Sequence[int] = ()
) -> Iterator[int]:
    """Yield new token ids one at a time."""
    model.eval()
    device = next(model.parameters()).device
    gen = None
    if p.seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(p.seed)
    block = model.cfg.block_size
    tokens = list(prompt) or [0]
    cache: KVCache | None = None
    for _ in range(p.max_new_tokens):
        if not use_cache:
            logits, _, _ = model(torch.tensor([tokens[-block:]], device=device))
        else:
            if cache is not None and cache[0][0].shape[2] >= block:
                cache = None  # context full: start again from the most recent half
            if cache is None:
                context = tokens[-block:] if len(tokens) <= block else tokens[-(block // 2) :]
                logits, _, cache = model(torch.tensor([context], device=device))
            else:
                logits, _, cache = model(torch.tensor([tokens[-1:]], device=device), cache=cache)
        nxt = pick_token(logits[0, -1], tokens, p, gen)
        yield nxt
        if nxt in stop_ids:
            return
        tokens.append(nxt)


def stream_text(
    model: GPT,
    tokenizer: Tokenizer | CharTokenizer,
    prompt: str | list[int],
    p: SamplingParams,
    stop_ids: Sequence[int] = (),
) -> Iterator[str]:
    """Yield text deltas, holding back partial UTF-8 characters and anything that may start a stop.
    `prompt` is text, or token ids already built (a chat prompt from forge.chat)."""
    ids: list[int] = []
    sent = ""
    prompt_ids = tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
    hold = max((len(s) for s in p.stop), default=0)
    for nxt in generate_ids(model, prompt_ids, p, stop_ids=stop_ids):
        if nxt in stop_ids:
            break
        ids.append(nxt)
        text = tokenizer.decode(ids)
        if text.endswith("\ufffd"):
            continue
        cut = min((text.find(s) for s in p.stop if s in text), default=-1)
        if cut >= 0:
            if cut > len(sent):
                yield text[len(sent) : cut]
            return
        safe = len(text) - hold if hold else len(text)
        if safe > len(sent):
            yield text[len(sent) : safe]
            sent = text[:safe]
    final = tokenizer.decode(ids)
    cut = min((final.find(s) for s in p.stop if s in final), default=-1)
    final = final if cut < 0 else final[:cut]
    if len(final) > len(sent):
        yield final[len(sent) :]
