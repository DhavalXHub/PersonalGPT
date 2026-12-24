"""Export a Forge model to Hugging Face format and to GGUF for llama.cpp.

Without QK-norm the layout is Llama (`LlamaForCausalLM`, GGUF arch "llama"); with QK-norm it is
Qwen3 (`Qwen3ForCausalLM`, GGUF arch "qwen3"), which is Llama plus per-head RMSNorm on q and k.
Usage: python -m forge.export --run runs/<id> --out models/forge/<name> [--gguf]
"""

import argparse
import json
from functools import cache
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import save_file

from forge.model import GPT, Block, ModelConfig
from forge.tokenizer import ENDOFTEXT, Tokenizer

CHAT_TEMPLATE = (
    "{% for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] + '<|end|>' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
)


@cache
def byte_to_unicode() -> dict[int, str]:
    """GPT-2's reversible map from bytes to printable characters, used by HF and llama.cpp BPE."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    keep += list(range(ord("®"), ord("ÿ") + 1))
    chars, extra = keep[:], 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(keep, map(chr, chars), strict=True))


def token_strings(tok: Tokenizer) -> tuple[list[str], list[str]]:
    """Vocabulary (in id order) and merges in the printable byte form both runtimes expect."""
    enc = byte_to_unicode()
    vocab = ["".join(enc[b] for b in tok.vocab[i]) for i in range(len(tok.vocab))]
    vocab += sorted(tok.specials, key=tok.specials.__getitem__)
    merges = [f"{vocab[a]} {vocab[b]}" for (a, b) in sorted(tok.merges, key=tok.merges.__getitem__)]
    return vocab, merges


def architecture(cfg: ModelConfig) -> str:
    if cfg.pos != "rope" or cfg.norm != "rms" or cfg.mlp != "swiglu" or cfg.bias:
        raise ValueError("only the modern layout (RoPE, RMSNorm, SwiGLU, no biases) can be exported")
    return "qwen3" if cfg.qk_norm else "llama"


def _weight(module: torch.nn.Module) -> torch.Tensor:
    weight = module.weight
    assert isinstance(weight, torch.Tensor)
    return weight


def hf_state_dict(model: GPT) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": model.embed.weight,
        "model.norm.weight": _weight(model.norm),
    }
    if not model.cfg.tie_embeddings:
        out["lm_head.weight"] = model.lm_head.weight
    for i, layer in enumerate(model.layers):
        assert isinstance(layer, Block)
        p = f"model.layers.{i}."
        attn, mlp = layer.attn, layer.mlp
        out[p + "input_layernorm.weight"] = _weight(layer.input_norm)
        out[p + "post_attention_layernorm.weight"] = _weight(layer.post_attn_norm)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out[p + f"self_attn.{name}.weight"] = getattr(attn, name).weight
        if attn.q_norm is not None and attn.k_norm is not None:
            out[p + "self_attn.q_norm.weight"] = attn.q_norm.weight
            out[p + "self_attn.k_norm.weight"] = attn.k_norm.weight
        assert mlp.gate_proj is not None
        for name in ("gate_proj", "up_proj", "down_proj"):
            out[p + f"mlp.{name}.weight"] = getattr(mlp, name).weight
    return {k: v.detach().float().cpu().contiguous() for k, v in out.items()}


def export_hf(model: GPT, tok: Tokenizer, out_dir: Path) -> Path:
    cfg = model.cfg
    arch = architecture(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    eos = tok.specials[ENDOFTEXT]
    config = {
        "architectures": ["Qwen3ForCausalLM" if arch == "qwen3" else "LlamaForCausalLM"],
        "model_type": arch,
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.d_model,
        "intermediate_size": cfg.ffn_hidden,
        "num_hidden_layers": cfg.n_layer,
        "num_attention_heads": cfg.n_head,
        "num_key_value_heads": cfg.n_kv_head,
        "head_dim": cfg.head_dim,
        "max_position_embeddings": cfg.block_size,
        "rms_norm_eps": cfg.norm_eps,
        "rope_parameters": {"rope_type": "default", "rope_theta": cfg.rope_theta},
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": cfg.tie_embeddings,
        "bos_token_id": eos,
        "eos_token_id": eos,
        "torch_dtype": "float32",
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=1))
    tensors = hf_state_dict(model)
    if cfg.tie_embeddings:
        tensors = {k: v for k, v in tensors.items() if k != "lm_head.weight"}
    save_file(tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    _write_hf_tokenizer(tok, out_dir)
    return out_dir


def _write_hf_tokenizer(tok: Tokenizer, out_dir: Path) -> None:
    from tokenizers import Regex, decoders, models, pre_tokenizers
    from tokenizers import Tokenizer as HFTokenizer

    vocab, merges = token_strings(tok)
    bpe = models.BPE(
        vocab={s: i for i, s in enumerate(vocab)},
        merges=[(a, b) for a, b in (m.split(" ") for m in merges)],
        ignore_merges=False,
    )
    hf = HFTokenizer(bpe)
    hf.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(tok.pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    hf.decoder = decoders.ByteLevel()
    hf.add_special_tokens(sorted(tok.specials, key=tok.specials.__getitem__))
    hf.save(str(out_dir / "tokenizer.json"))
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "eos_token": ENDOFTEXT,
                "bos_token": ENDOFTEXT,
                "chat_template": CHAT_TEMPLATE,
                "model_max_length": 1 << 20,
            },
            indent=1,
        )
    )


def _permute_for_llama(w: np.ndarray, heads: int) -> np.ndarray:
    """llama.cpp's "llama" arch rotates interleaved pairs; reorder rows as its converter does."""
    return w.reshape(heads, 2, w.shape[0] // heads // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def export_gguf(model: GPT, tok: Tokenizer, path: Path, name: str, chat: bool = False) -> Path:
    cfg = model.cfg
    arch = architecture(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_name(name)
    writer.add_context_length(cfg.block_size)
    writer.add_embedding_length(cfg.d_model)
    writer.add_block_count(cfg.n_layer)
    writer.add_feed_forward_length(cfg.ffn_hidden)
    writer.add_head_count(cfg.n_head)
    writer.add_head_count_kv(cfg.n_kv_head)
    writer.add_key_length(cfg.head_dim)
    writer.add_value_length(cfg.head_dim)
    writer.add_rope_dimension_count(cfg.head_dim)
    writer.add_rope_freq_base(cfg.rope_theta)
    writer.add_layer_norm_rms_eps(cfg.norm_eps)
    writer.add_vocab_size(cfg.vocab_size)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    vocab, merges = token_strings(tok)
    vocab += [f"<|unused_{i}|>" for i in range(cfg.vocab_size - len(vocab))]
    types = [gguf.TokenType.NORMAL] * len(vocab)
    for i in tok.specials.values():
        types[i] = gguf.TokenType.CONTROL
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("llama-bpe")
    writer.add_token_list(vocab)
    writer.add_token_types(types)
    writer.add_token_merges(merges)
    eos = tok.specials[ENDOFTEXT]
    writer.add_bos_token_id(eos)
    writer.add_eos_token_id(tok.specials["<|end|>"] if chat else eos)
    writer.add_add_bos_token(False)
    if chat:
        writer.add_chat_template(CHAT_TEMPLATE)
    for hf_name, tensor in hf_state_dict(model).items():
        array = tensor.numpy()
        writer.add_tensor(_gguf_name(hf_name), _for_gguf(hf_name, array, cfg, arch))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _for_gguf(hf_name: str, array: np.ndarray, cfg: ModelConfig, arch: str) -> np.ndarray:
    if arch == "llama" and hf_name.endswith("q_proj.weight"):
        return _permute_for_llama(array, cfg.n_head)
    if arch == "llama" and hf_name.endswith("k_proj.weight"):
        return _permute_for_llama(array, cfg.n_kv_head)
    return array


def _gguf_name(hf_name: str) -> str:
    fixed = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    if hf_name in fixed:
        return fixed[hf_name]
    parts = hf_name.split(".")
    layer, rest = parts[2], ".".join(parts[3:])
    names = {
        "input_layernorm.weight": "attn_norm",
        "post_attention_layernorm.weight": "ffn_norm",
        "self_attn.q_proj.weight": "attn_q",
        "self_attn.k_proj.weight": "attn_k",
        "self_attn.v_proj.weight": "attn_v",
        "self_attn.o_proj.weight": "attn_output",
        "self_attn.q_norm.weight": "attn_q_norm",
        "self_attn.k_norm.weight": "attn_k_norm",
        "mlp.gate_proj.weight": "ffn_gate",
        "mlp.up_proj.weight": "ffn_up",
        "mlp.down_proj.weight": "ffn_down",
    }
    return f"blk.{layer}.{names[rest]}.weight"


def load_run_model(run_dir: Path, best: bool = False) -> tuple[GPT, dict[str, object]]:
    """A run's newest checkpoint (or, with best=True, its lowest-validation-loss weights) on the CPU,
    in eval mode."""
    ckpts = [run_dir / "ckpt" / "best.pt"] if best else sorted((run_dir / "ckpt").glob("step_*.pt"))
    if not ckpts or not ckpts[-1].exists():
        raise FileNotFoundError(f"no checkpoint in {run_dir}")
    state = torch.load(ckpts[-1], map_location="cpu", weights_only=True)
    model = GPT(ModelConfig(**state["config"]["model"]))
    model.load_state_dict(state["model"])
    return model.eval(), state["config"]


def main() -> None:
    from forge.train import resolve

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gguf", action="store_true")
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--best", action="store_true", help="export the lowest-validation-loss weights")
    args = parser.parse_args()
    model, config = load_run_model(args.run, best=args.best)
    tok = Tokenizer.load(resolve(str(config["tokenizer"])))
    export_hf(model, tok, args.out)
    if args.gguf:
        export_gguf(model, tok, args.out / f"{args.out.name}-f32.gguf", args.out.name, chat=args.chat)
    print(f"exported to {args.out}")  # noqa: T201


if __name__ == "__main__":
    main()
