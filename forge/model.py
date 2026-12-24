"""A decoder-only Transformer in plain PyTorch.

The default ("modern") configuration uses the Llama layout: RoPE, RMSNorm, SwiGLU, grouped-query
attention and tied embeddings, with optional per-head QK-norm (the Qwen3 layout). Every part can be
switched back to its GPT-2 form for the ablation study (learned positions, LayerNorm, GELU MLP,
full multi-head attention).
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 1024
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 6
    d_model: int = 384
    ffn_hidden: int = 1024
    norm: Literal["rms", "layer"] = "rms"
    mlp: Literal["swiglu", "gelu"] = "swiglu"
    pos: Literal["rope", "learned"] = "rope"
    qk_norm: bool = False
    bias: bool = False
    tie_embeddings: bool = True
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    extra: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.d_model % self.n_head or self.n_head % self.n_kv_head:
            raise ValueError("d_model must divide by n_head, and n_head by n_kv_head")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


KVCache = list[tuple[Tensor, Tensor]]


def make_norm(cfg: ModelConfig, dim: int) -> nn.Module:
    if cfg.norm == "rms":
        return nn.RMSNorm(dim, eps=cfg.norm_eps)
    return nn.LayerNorm(dim, eps=cfg.norm_eps, bias=cfg.bias)


def rope_tables(head_dim: int, length: int, theta: float, device: torch.device) -> tuple[Tensor, Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv_freq)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate pairs (i, i + d/2), the convention Hugging Face Llama uses."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * hd, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * hd, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * hd, bias=cfg.bias)
        self.o_proj = nn.Linear(cfg.n_head * hd, cfg.d_model, bias=cfg.bias)
        self.q_norm = nn.RMSNorm(hd, eps=cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = nn.RMSNorm(hd, eps=cfg.norm_eps) if cfg.qk_norm else None

    def project(self, x: Tensor, rope: tuple[Tensor, Tensor] | None) -> tuple[Tensor, Tensor, Tensor]:
        b, t, _ = x.shape
        hd = self.cfg.head_dim
        q = self.q_proj(x).view(b, t, self.cfg.n_head, hd).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.cfg.n_kv_head, hd).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.cfg.n_kv_head, hd).transpose(1, 2)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        return q, k, v

    def forward(
        self, x: Tensor, rope: tuple[Tensor, Tensor] | None, cache: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        b, t, _ = x.shape
        q, k, v = self.project(x, rope)
        if cache is not None:
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        past = k.shape[2] - t
        if past == 0:
            mask, causal = None, True
        elif t == 1:
            mask, causal = None, False
        else:
            mask = torch.ones(t, k.shape[2], dtype=torch.bool, device=x.device).tril(diagonal=past)
            causal = False
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            is_causal=causal,
            dropout_p=self.cfg.dropout if self.training else 0.0,
            enable_gqa=self.cfg.n_kv_head != self.cfg.n_head,
        )
        y = y.transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(y), (k, v)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.swiglu = cfg.mlp == "swiglu"
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=cfg.bias) if self.swiglu else None
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=cfg.bias)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=cfg.bias)

    def forward(self, x: Tensor) -> Tensor:
        if self.gate_proj is not None:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.down_proj(F.gelu(self.up_proj(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input_norm = make_norm(cfg, cfg.d_model)
        self.attn = Attention(cfg)
        self.post_attn_norm = make_norm(cfg, cfg.d_model)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self, x: Tensor, rope: tuple[Tensor, Tensor] | None, cache: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        a, new_cache = self.attn(self.input_norm(x), rope, cache)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.post_attn_norm(x)))
        return x, new_cache


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.block_size, cfg.d_model) if cfg.pos == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = make_norm(cfg, cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self._rope: tuple[Tensor, Tensor] | None = None
        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            bias = getattr(module, "bias", None)
            if bias is not None:
                nn.init.zeros_(bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.embed.weight.numel()
            if self.pos_embed is not None:
                total -= self.pos_embed.weight.numel()
        return total

    def flops_per_token(self, seq_len: int) -> float:
        """Training FLOPs per token (PaLM appendix B): 6 per weight that multiplies an activation
        (all non-embedding weights plus the output projection, tied or not) plus 12·L·d·T for
        attention scores and values. The embedding lookup costs no FLOPs."""
        c = self.cfg
        matmul_weights = self.num_params(non_embedding=True) + c.vocab_size * c.d_model
        return 6 * matmul_weights + 12 * c.n_layer * c.d_model * seq_len

    def _rope_for(self, start: int, length: int, device: torch.device) -> tuple[Tensor, Tensor] | None:
        if self.cfg.pos != "rope":
            return None
        needed = start + length
        if self._rope is None or self._rope[0].shape[0] < needed or self._rope[0].device != device:
            size = max(needed, self.cfg.block_size)
            self._rope = rope_tables(self.cfg.head_dim, size, self.cfg.rope_theta, device)
        cos, sin = self._rope
        return cos[start:needed], sin[start:needed]

    def hidden_states(self, idx: Tensor, cache: KVCache | None = None) -> tuple[list[Tensor], KVCache]:
        """Residual stream before each layer and after the last one (used by the logit lens)."""
        _, t = idx.shape
        start = 0 if cache is None else cache[0][0].shape[2]
        if start + t > self.cfg.block_size and self.pos_embed is not None:
            raise ValueError(
                f"sequence of {start + t} tokens is longer than block_size {self.cfg.block_size}"
            )
        x = self.embed(idx)
        if self.pos_embed is not None:
            x = x + self.pos_embed(torch.arange(start, start + t, device=idx.device))
        x = self.drop(x)
        rope = self._rope_for(start, t, idx.device)
        states = [x]
        new_cache: KVCache = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, rope, None if cache is None else cache[i])
            new_cache.append(kv)
            states.append(x)
        return states, new_cache

    def forward(
        self, idx: Tensor, targets: Tensor | None = None, cache: KVCache | None = None
    ) -> tuple[Tensor, Tensor | None, KVCache]:
        states, new_cache = self.hidden_states(idx, cache)
        logits = self.lm_head(self.norm(states[-1]))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
        return logits, loss, new_cache


def parameter_groups(model: GPT, weight_decay: float) -> list[dict[str, object]]:
    """Decay matrices only; norms, biases and embeddings keep their values."""
    decay, no_decay = [], []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        (decay if p.dim() >= 2 and "embed" not in name else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
