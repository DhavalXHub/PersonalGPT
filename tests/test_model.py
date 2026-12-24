import dataclasses

import pytest
import torch

from forge.generate import SamplingParams, generate_ids, pick_token
from forge.model import GPT, ModelConfig

VARIANTS = {
    "modern": {},
    "gpt2": {"norm": "layer", "mlp": "gelu", "pos": "learned", "n_kv_head": 4, "bias": True},
    "qk_norm": {"qk_norm": True},
    "untied": {"tie_embeddings": False},
}


def build(cfg: ModelConfig, **changes: object) -> GPT:
    torch.manual_seed(0)
    return GPT(dataclasses.replace(cfg, **changes)).eval()


@pytest.mark.parametrize("variant", VARIANTS)
def test_output_shapes(tiny_config: ModelConfig, variant: str) -> None:
    model = build(tiny_config, **VARIANTS[variant])
    idx = torch.randint(0, tiny_config.vocab_size, (3, 17))
    logits, loss, cache = model(idx, idx)
    assert logits.shape == (3, 17, tiny_config.vocab_size)
    assert loss is not None and loss.ndim == 0
    assert len(cache) == tiny_config.n_layer
    assert cache[0][0].shape == (3, model.cfg.n_kv_head, 17, tiny_config.d_model // tiny_config.n_head)


@pytest.mark.parametrize("variant", VARIANTS)
def test_causal_mask_later_tokens_never_change_earlier_logits(tiny_config: ModelConfig, variant: str) -> None:
    model = build(tiny_config, **VARIANTS[variant])
    idx = torch.randint(0, tiny_config.vocab_size, (2, 20))
    changed = idx.clone()
    changed[:, 12:] = torch.randint(0, tiny_config.vocab_size, (2, 8))
    with torch.no_grad():
        a, _, _ = model(idx)
        b, _, _ = model(changed)
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-6)
    assert not torch.allclose(a[:, 12:], b[:, 12:])


@pytest.mark.parametrize("variant", VARIANTS)
def test_kv_cache_generation_equals_full_recompute(tiny_config: ModelConfig, variant: str) -> None:
    model = build(tiny_config, **VARIANTS[variant])
    prompt = [5, 9, 2, 7]
    greedy = SamplingParams(max_new_tokens=24, temperature=0)
    with_cache = list(generate_ids(model, prompt, greedy, use_cache=True))
    without = list(generate_ids(model, prompt, greedy, use_cache=False))
    assert with_cache == without


def test_cached_logits_match_full_forward(tiny_config: ModelConfig) -> None:
    model = build(tiny_config)
    idx = torch.randint(0, tiny_config.vocab_size, (1, 12))
    with torch.no_grad():
        full, _, _ = model(idx)
        _, _, cache = model(idx[:, :8])
        part, _, cache = model(idx[:, 8:10], cache=cache)
        last, _, _ = model(idx[:, 10:11], cache=cache)
    assert torch.allclose(full[:, 8:10], part, atol=1e-5)
    assert torch.allclose(full[:, 10:11], last, atol=1e-5)


@pytest.mark.parametrize("variant", ["modern", "gpt2"])
def test_overfits_one_batch(tiny_config: ModelConfig, variant: str) -> None:
    model = build(tiny_config, **VARIANTS[variant]).train()
    x = torch.randint(0, tiny_config.vocab_size, (4, 24))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    loss = torch.tensor(float("inf"))
    for _ in range(300):
        _, loss, _ = model(x, y)
        assert loss is not None
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert first is not None and loss.item() < 0.05 < first


def test_grouped_query_attention_has_fewer_parameters(tiny_config: ModelConfig) -> None:
    gqa = build(tiny_config, n_kv_head=1).num_params()
    mha = build(tiny_config, n_kv_head=4).num_params()
    assert gqa < mha


def test_tied_embeddings_share_storage(tiny_config: ModelConfig) -> None:
    model = build(tiny_config)
    assert model.lm_head.weight.data_ptr() == model.embed.weight.data_ptr()


def test_invalid_head_layout_rejected(tiny_config: ModelConfig) -> None:
    with pytest.raises(ValueError, match="n_head"):
        dataclasses.replace(tiny_config, n_kv_head=3)


def test_sampling_controls() -> None:
    logits = torch.tensor([0.0, 5.0, 4.0, -2.0])
    greedy = SamplingParams(temperature=0)
    assert pick_token(logits, [], greedy, None) == 1
    penalised = SamplingParams(temperature=0, repetition_penalty=10.0)
    assert pick_token(logits, [1], penalised, None) == 2
    gen = torch.Generator().manual_seed(0)
    top1 = SamplingParams(temperature=1.0, top_k=1)
    assert {pick_token(logits, [], top1, gen) for _ in range(20)} == {1}
    nucleus = SamplingParams(temperature=1.0, top_k=None, top_p=0.5)
    assert {pick_token(logits, [], nucleus, gen) for _ in range(20)} == {1}


def test_flops_per_token_counts_every_matmul() -> None:
    cfg = ModelConfig(
        vocab_size=100, block_size=16, n_layer=2, n_head=4, n_kv_head=2, d_model=32, ffn_hidden=64
    )
    model = GPT(cfg)
    d, kv = 32, 32 // 4 * 2
    per_layer = d * d + 2 * d * kv + d * d + 3 * d * 64 + 2 * d  # q, k, v, o, SwiGLU, two norms
    non_embedding = 2 * per_layer + d  # final norm
    assert model.num_params(non_embedding=True) == non_embedding
    assert model.flops_per_token(16) == 6 * (non_embedding + 100 * d) + 12 * 2 * d * 16
