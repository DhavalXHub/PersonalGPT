"""A Forge model exported to GGUF gives the same tokens and log-probabilities in llama.cpp.

Runs where llama-server is on disk (this laptop after setup); skipped in CI, which has no binaries.
"""

import dataclasses
from pathlib import Path

import pytest
import torch

from forge.export import export_gguf
from forge.llamacpp import TOLERANCE, compare, find_llama_server
from forge.model import GPT, ModelConfig
from forge.tokenizer import Tokenizer
from tests.conftest import INVENTED_TEXT

pytestmark = pytest.mark.skipif(find_llama_server() is None, reason="llama-server is not installed")


def trained(cfg: ModelConfig, tok: Tokenizer) -> GPT:
    """A few steps on invented text, so the distributions are peaked rather than uniform."""
    torch.manual_seed(0)
    model = GPT(cfg)
    ids = torch.tensor(tok.encode(INVENTED_TEXT * 3)[: cfg.block_size * 4 + 1])
    x = ids[:-1].reshape(4, cfg.block_size)
    y = ids[1:].reshape(4, cfg.block_size)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(60):
        _, loss, _ = model(x, y)
        assert loss is not None
        loss.backward()
        opt.step()
        opt.zero_grad()
    return model.eval()


@pytest.mark.parametrize("qk_norm", [False, True], ids=["llama", "qwen3"])
def test_gguf_matches_in_llama_cpp(
    tiny_tokenizer: Tokenizer, tiny_config: ModelConfig, tmp_path: Path, qk_norm: bool
) -> None:
    model = trained(dataclasses.replace(tiny_config, qk_norm=qk_norm), tiny_tokenizer)
    gguf = export_gguf(model, tiny_tokenizer, tmp_path / "tiny.gguf", "tiny")
    result = compare(model, tiny_tokenizer, gguf, ["Mira planted", "The kettle"], n=12)
    assert result.same_tokenization
    assert result.same_greedy_tokens
    assert result.max_abs_logprob_diff <= TOLERANCE  # a tiny vocabulary: no normaliser shift to speak of
    assert result.max_logprob_ratio_diff <= TOLERANCE
    assert result.ok
    assert result.positions == 24
