"""Style tuning: samples, the held-back split, the style distance, the on/off rule, training on a tiny
random Qwen3.5 on the CPU (exact resume) and the llama.cpp adapter export."""

import importlib.util
import itertools
import json
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import pytest
import torch

from assistant import style
from assistant.style_train import TuneConfig, add_lora, encode, export_gguf, gguf_name, learning_rate, train
from evals import style_writer

# The style-tuning packages come with `scripts\setup.ps1 -Tune` (CI installs them, so these tests run there).
needs_peft = pytest.mark.skipif(
    importlib.util.find_spec("peft") is None,
    reason="style-tuning packages not installed (scripts\\setup.ps1 -Tune)",
)


def write(folder: Path, name: str, text: str) -> None:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# -- samples and split ----
def test_samples_take_title_notes_and_paragraphs(tmp_path: Path) -> None:
    write(tmp_path, "garden/notes.md", "# Pruning roses\n\nCut above a bud.\n\n---\n\nCut on a slant.\n")
    long_para = " ".join(["word"] * 40)
    write(tmp_path, "letters_to_ann.txt", f"{long_para}.\n\n" * 4 + "Bye.\n")
    write(tmp_path, "picture.png", "not text")
    write(tmp_path, "empty.txt", "   \n")
    found = style.read_samples(tmp_path)
    assert sorted(found) == ["garden/notes.md", "letters_to_ann.txt"]
    notes = found["garden/notes.md"]
    assert [(p.topic, p.text) for p in notes] == [
        ("Pruning roses", "Cut above a bud."),
        ("Pruning roses", "Cut on a slant."),
    ]
    letters = found["letters_to_ann.txt"]
    assert {p.topic for p in letters} == {"letters to ann"}
    assert len(letters) == 2  # 40 + 40 words, 40 + 40, and the short last paragraph folded in
    assert letters[-1].text.endswith("Bye.")


def test_whole_files_are_held_back_and_the_split_is_stable(tmp_path: Path) -> None:
    for i in range(20):
        write(tmp_path, f"f{i:02}.md", f"# Topic {i}\n\nOne.\n\n---\n\nTwo.\n")
    train_a, test_a = style.split(style.read_samples(tmp_path))
    held = {p.source for p in test_a}
    assert len(held) == 3  # 15% of 20 files, rounded up
    assert held.isdisjoint({p.source for p in train_a})
    write(tmp_path, "zz-new.md", "# New\n\nThree.\n")
    _, test_b = style.split(style.read_samples(tmp_path))
    assert held <= {p.source for p in test_b} or len({p.source for p in test_b} - held) <= 1


def test_a_single_file_is_never_held_back(tmp_path: Path) -> None:
    write(tmp_path, "only.md", "# Only\n\nOne.\n\n---\n\nTwo.\n")
    train_set, test_set = style.split(style.read_samples(tmp_path))
    assert len(train_set) == 2 and test_set == []


def test_prompts_cover_held_back_topics_and_the_questions() -> None:
    held = [
        style.Passage("Bees", "x", "a.md"),
        style.Passage("Bees", "y", "a.md"),
        style.Passage("Ants", "z", "b.md"),
    ]
    prompts = style.eval_prompts(held)
    assert prompts[:2] == [
        {"kind": "held-out topic", "prompt": "Write a short piece about Ants."},
        {"kind": "held-out topic", "prompt": "Write a short piece about Bees."},
    ]
    assert len(prompts) == 2 + len(style.QUESTIONS)
    assert style.examples(held[:1]) == [{"prompt": "Write a short piece about Bees.", "answer": "x"}]


# -- the invented writer ----
def test_the_invented_writer_has_her_habits(tmp_path: Path) -> None:
    style_writer.write(tmp_path)
    found = style.read_samples(tmp_path)
    assert len(found) == len(style_writer.TOPICS) == 30
    notes = [p.text for ps in found.values() for p in ps]
    assert len(notes) == 120
    assert all(n.splitlines()[-1] == style_writer.SIGN_OFF for n in notes)
    assert all("!" not in n for n in notes)
    assert style_writer.write(tmp_path / "again") and (tmp_path / "again" / "storing-bread.md").read_text(
        encoding="utf-8"
    ) == (tmp_path / "storing-bread.md").read_text(encoding="utf-8")


# -- style distance and the decision ----
LOUD = [
    "Absolutely, here's a comprehensive guide to help you with that! There are several important factors "
    "to consider, and understanding them will make a significant difference in your results!",
    "Great question! The key is to understand the underlying principles, which can be summarized as "
    "follows: preparation, consistency, and attention to detail. Let me explain each of these!",
    "Certainly! Many people find that the most effective approach involves a combination of strategies, "
    "and it is important to remember that everyone's situation is different!",
]


def test_the_writer_is_closer_to_herself_than_a_chatty_assistant(tmp_path: Path) -> None:
    style_writer.write(tmp_path)
    notes = [p.text for ps in style.read_samples(tmp_path).values() for p in ps]
    writer, own = notes[:40], notes[40:43]
    own_d, loud_d = style.deltas(writer, [own, LOUD])
    assert max(own_d) < min(loud_d)


def test_features_count_words_marks_and_sentences() -> None:
    f = style.features("The cat sat. You run; the dog waits!")
    names = [*style.FUNCTION_WORDS, "comma", "semicolon", "colon", "dash", "exclaim", "question"]
    values = dict(zip(names, f, strict=False))
    assert values["the"] == pytest.approx(100 * 2 / 8)
    assert values["semicolon"] == pytest.approx(100 / 8)
    assert values["exclaim"] == pytest.approx(100 / 8)
    assert f[len(names)] == pytest.approx(8 / 3)  # three sentences, split at . ; and !


def test_the_adapter_is_turned_on_only_when_it_wins() -> None:
    better = [-0.3, -0.25, -0.4, -0.2, -0.35] * 4
    mixed = [-0.3, 0.3, -0.2, 0.25, 0.0] * 4
    on = style.decide(better, {"gsm8k": (0.50, 0.49), "tools": (0.70, 0.70)})
    assert on["turn_on"] and on["style_closer"] and on["reason"] == "better style and no worse elsewhere"
    worse = style.decide(better, {"gsm8k": (0.50, 0.47), "tools": (0.70, 0.71)})
    assert not worse["turn_on"] and worse["worse_at"] == ["gsm8k"]
    unclear = style.decide(mixed, {"gsm8k": (0.5, 0.5)})
    assert not unclear["turn_on"] and not unclear["style_closer"]
    assert not style.decide(better, {})["turn_on"]


def test_the_app_sees_an_adapter_only_with_its_result(tmp_path: Path) -> None:
    assert style.adapter_status(tmp_path) is None
    (tmp_path / "result.json").write_text(json.dumps({"model": "qwen3.5-0.8b", "turn_on": True}))
    assert style.adapter_status(tmp_path) is None  # no adapter file yet
    (tmp_path / "adapter.gguf").write_bytes(b"GGUF")
    status = style.adapter_status(tmp_path)
    assert status is not None and status["turn_on"] and status["adapter"].endswith("adapter.gguf")


# -- training ----
class CharTokenizer:
    """Enough of a chat tokenizer for the tests: one id per character."""

    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> str:
        text = "".join(f"<{m['role'][0]}>{m['content']}\n" for m in conversation)
        return text + ("<a>" if kwargs.get("add_generation_prompt") else "")

    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
        return {"input_ids": [3 + ord(c) % 60 for c in text]}


class EndTokenizer(CharTokenizer):
    def apply_chat_template(self, conversation: Any, **kwargs: Any) -> str:
        if kwargs.get("add_generation_prompt"):
            return f"<u>{conversation[0]['content']}\n<a>"
        return f"<u>{conversation[0]['content']}\n<a>{conversation[1]['content']}$\n"


def tiny_model(seed: int = 0) -> Any:
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"], tie_word_embeddings=True,
        max_position_embeddings=256,
    )  # fmt: skip
    torch.manual_seed(seed)
    model = Qwen3_5ForCausalLM(config)
    with torch.no_grad():  # at the usual 0.02 the frozen, tied output layer caps every logit near ±0.6
        model.model.embed_tokens.weight.normal_(0, 0.3)
    return model


DATA = [{"prompt": f"topic {i}", "answer": "Grey sea. Keep it simple; it works. - O.B."} for i in range(6)]


def test_only_the_answer_and_its_end_are_scored() -> None:
    ids, labels = encode(EndTokenizer(), {"prompt": "hi", "answer": "ok"}, 100)
    prompt_len = len("<u>hi\n<a>")
    assert labels[:prompt_len] == [-100] * prompt_len
    assert labels[prompt_len:] == ids[prompt_len:] and len(ids) == prompt_len + len("ok$")
    ids, labels = encode(EndTokenizer(), {"prompt": "hi", "answer": "x" * 50}, 20)
    assert len(ids) == len(labels) == 20


def test_learning_rate_warms_up_then_falls() -> None:
    cfg = TuneConfig(lr=1e-3, warmup_steps=4)
    rates = [learning_rate(s, 20, cfg) for s in range(20)]
    assert rates[0] == pytest.approx(2.5e-4) and rates[3] == pytest.approx(1e-3)
    assert all(a >= b for a, b in itertools.pairwise(rates[3:])) and rates[-1] < 1e-4


def adapter_weights(folder: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(str(folder / "adapter_model.safetensors"))


@needs_peft
def test_lora_training_learns_and_resumes_exactly(tmp_path: Path) -> None:
    cfg = TuneConfig(rank=4, alpha=8, lr=2e-2, epochs=4, batch=2, warmup_steps=1, max_tokens=64)
    model = add_lora(tiny_model(), cfg)
    straight = train(model, CharTokenizer(), DATA, tmp_path / "a", cfg)
    assert straight.state == "done" and straight.step == 12
    losses = json.loads((tmp_path / "a" / "train.json").read_text())["losses"]
    assert losses[-1] < 0.7 * losses[0]

    calls = {"n": 0}

    def pause_once() -> str:
        calls["n"] += 1
        return "another job asked for the GPU" if calls["n"] == 5 else ""

    first = train(add_lora(tiny_model(), cfg), CharTokenizer(), DATA, tmp_path / "b", cfg, pause_once)
    assert first.state == "paused" and first.step == 5
    second = train(add_lora(tiny_model(), cfg), CharTokenizer(), DATA, tmp_path / "b", cfg)
    assert second.state == "done"
    a, b = adapter_weights(tmp_path / "a" / "adapter"), adapter_weights(tmp_path / "b" / "adapter")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(ValueError, match="other settings"):
        train(add_lora(tiny_model(), cfg), CharTokenizer(), DATA, tmp_path / "b", TuneConfig(rank=8))


@needs_peft
def test_lora_sits_only_on_the_mlp_projections() -> None:
    model = add_lora(tiny_model(), TuneConfig(rank=4))
    lora = sorted(
        {n.split(".lora_")[0].rsplit(".", 1)[-1] for n, _ in model.named_parameters() if "lora_" in n}
    )
    assert lora == ["down_proj", "gate_proj", "up_proj"]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)


# -- export ----
@needs_peft
def test_the_adapter_exports_to_llama_cpp_names_and_shapes(tmp_path: Path) -> None:
    cfg = TuneConfig(rank=4, alpha=8)
    base = tiny_model()
    shapes = {
        n: tuple(m.weight.shape)
        for n, m in base.named_modules()
        if n.endswith(("gate_proj", "up_proj", "down_proj"))
    }
    model = add_lora(base, cfg)
    for name, p in model.named_parameters():  # B starts at zero; give it values so the export is checked
        if "lora_B" in name:
            torch.nn.init.normal_(p)
    model.save_pretrained(tmp_path / "adapter")
    info = export_gguf(tmp_path / "adapter", tmp_path / "adapter.gguf", "qwen35")
    assert info["tensors"] == 4 * 3 * 2 and info["rank"] == 4 and info["alpha"] == 8

    reader = gguf.GGUFReader(tmp_path / "adapter.gguf")
    assert reader.fields["general.type"].contents() == "adapter"
    assert reader.fields["adapter.type"].contents() == "lora"
    assert reader.fields["adapter.lora.alpha"].contents() == 8.0
    assert reader.fields["general.architecture"].contents() == "qwen35"
    official = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN35, 4)
    saved = adapter_weights(tmp_path / "adapter")
    tensors = {t.name: t for t in reader.tensors}
    for hf_name, (out_features, in_features) in shapes.items():
        mapped = official.get_name(hf_name)
        assert mapped is not None, hf_name
        base_name = mapped + ".weight"
        a, b = tensors[base_name + ".lora_a"], tensors[base_name + ".lora_b"]
        # llama.cpp requires a.ne[0] == weight.ne[0], b.ne[1] == weight.ne[1] and a.ne[1] == b.ne[0]
        assert list(a.shape) == [in_features, 4] and list(b.shape) == [4, out_features]
        key = next(k for k in saved if k.endswith(hf_name + ".lora_B.weight"))
        assert np.array_equal(np.asarray(b.data), saved[key].numpy())


def test_an_unknown_adapter_tensor_is_refused() -> None:
    assert (
        gguf_name("base_model.model.model.layers.11.mlp.down_proj.lora_B.weight")
        == "blk.11.ffn_down.weight.lora_b"
    )
    with pytest.raises(ValueError, match=r"no llama\.cpp name"):
        gguf_name("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight")
    with pytest.raises(ValueError, match=r"no llama\.cpp name"):
        gguf_name("base_model.model.mtp.layers.0.mlp.up_proj.lora_A.weight")
