"""The studio's attention viewer and logit lens agree with what the model really computes."""

import dataclasses
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F

from forge.inspect_model import MAX_TOKENS, attention_weights, inspect_text, logit_lens
from forge.model import GPT, Block, ModelConfig
from forge.tokenizer import Tokenizer


@pytest.mark.parametrize(
    "layout",
    [
        {"pos": "rope", "qk_norm": True, "n_kv_head": 2},  # modern: RoPE, QK-norm, grouped-query
        {"pos": "learned", "qk_norm": False, "n_kv_head": 4},  # GPT-2 style
    ],
)
def test_attention_weights_reproduce_each_layers_output(
    tiny_config: ModelConfig, layout: dict[str, Any]
) -> None:
    cfg = dataclasses.replace(tiny_config, **layout)
    torch.manual_seed(0)
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 12))
    weights = attention_weights(model, idx)
    states, _ = model.hidden_states(idx)
    rope = model._rope_for(0, 12, idx.device)
    for module, x, w in zip(model.layers, states[:-1], weights, strict=True):
        layer = cast(Block, module)
        assert w.shape == (cfg.n_head, 12, 12)
        assert torch.allclose(w.sum(-1), torch.ones(cfg.n_head, 12), atol=1e-5)
        assert float(w.triu(diagonal=1).abs().max()) == 0.0  # causal: nothing from later tokens
        _, _, v = layer.attn.project(layer.input_norm(x), rope)
        v = v.repeat_interleave(cfg.n_head // cfg.n_kv_head, dim=1)
        mine = layer.attn.o_proj((w.unsqueeze(0) @ v).transpose(1, 2).reshape(1, 12, -1))
        with torch.no_grad():
            real, _ = layer.attn(layer.input_norm(x), rope, None)
        assert torch.allclose(mine, real, atol=1e-5)


def test_the_last_lens_row_is_the_models_own_prediction(tiny_config: ModelConfig) -> None:
    torch.manual_seed(1)
    model = GPT(tiny_config).eval()
    idx = torch.randint(0, tiny_config.vocab_size, (1, 10))
    lens = logit_lens(model, idx, top=1)
    assert len(lens) == tiny_config.n_layer + 1 and len(lens[0]) == 10
    with torch.no_grad():
        logits, _, _ = model(idx)
    probs = F.softmax(logits.float(), dim=-1)[0]
    for pos in range(10):
        token, p = lens[-1][pos][0]
        assert token == int(probs[pos].argmax()) and abs(p - float(probs[pos].max())) < 1e-4


def test_inspect_text_cuts_long_text_and_refuses_empty(
    tiny_config: ModelConfig, tiny_tokenizer: Tokenizer
) -> None:
    model = GPT(tiny_config)
    long = "the beans " * 200
    view = inspect_text(model, tiny_tokenizer, long)
    n = len(view["tokens"])
    assert n <= MAX_TOKENS and view["truncated"] is True
    assert n <= tiny_config.block_size or tiny_config.pos == "rope"
    assert len(view["attention"]) == tiny_config.n_layer and len(view["attention"][0][0]) == n
    assert len(view["lens"]) == tiny_config.n_layer + 1 and len(view["lens"][0][0]) == 3
    with pytest.raises(ValueError, match="Type some text"):
        inspect_text(model, tiny_tokenizer, "")
