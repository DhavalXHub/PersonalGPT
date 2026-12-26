import dataclasses
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from forge.export import export_hf
from forge.model import GPT, ModelConfig
from forge.tokenizer import Tokenizer
from tests.conftest import INVENTED_TEXT

# float32 on the CPU: the two implementations differ only by summation order.
LOGIT_TOLERANCE = 1e-4


@pytest.mark.parametrize("qk_norm", [False, True], ids=["llama", "qwen3"])
def test_hugging_face_export_matches_logits(
    tmp_path: Path, tiny_config: ModelConfig, tiny_tokenizer: Tokenizer, qk_norm: bool
) -> None:
    torch.manual_seed(0)
    model = GPT(dataclasses.replace(tiny_config, qk_norm=qk_norm)).eval()
    with torch.no_grad():  # move the norms away from 1 so a missing norm would show
        for name, p in model.named_parameters():
            if "norm" in name:
                p.add_(torch.randn_like(p) * 0.1)
    export_hf(model, tiny_tokenizer, tmp_path)
    hf = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32).eval()
    idx = torch.randint(0, tiny_config.vocab_size, (2, 30))
    with torch.no_grad():
        ours, _, _ = model(idx)
        theirs = hf(idx).logits
    assert (ours - theirs).abs().max().item() < LOGIT_TOLERANCE


def test_hugging_face_tokenizer_matches_ours(
    tmp_path: Path, tiny_config: ModelConfig, tiny_tokenizer: Tokenizer
) -> None:
    export_hf(GPT(tiny_config), tiny_tokenizer, tmp_path)
    hf = PreTrainedTokenizerFast.from_pretrained(tmp_path)
    for text in [INVENTED_TEXT, "Ünïcödé — 東京 🌻 can't  stop\r\n\ttabs", "<|endoftext|>after"]:
        assert hf.encode(text, add_special_tokens=False) == tiny_tokenizer.encode(text)


def test_only_the_modern_layout_exports(
    tmp_path: Path, tiny_config: ModelConfig, tiny_tokenizer: Tokenizer
) -> None:
    gpt2 = GPT(dataclasses.replace(tiny_config, norm="layer", mlp="gelu", pos="learned"))
    with pytest.raises(ValueError, match="modern layout"):
        export_hf(gpt2, tiny_tokenizer, tmp_path)


def test_the_llama_cpp_pass_mark_ignores_a_shared_shift_but_not_a_changed_logit() -> None:
    from forge.llamacpp import TOLERANCE, ratio_diff

    ours = [-0.5, -1.25, -2.0, -3.5, -6.0]
    shifted = [x + 2.4e-4 for x in ours]  # llama.cpp's float32 normaliser: the same for every token
    assert ratio_diff(shifted, ours) < 1e-12
    changed = [ours[0] + 2e-4, *ours[1:]]  # one logit moved: the model itself differs
    assert ratio_diff(changed, ours) > TOLERANCE
