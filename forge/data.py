"""Memory-mapped token files and a batch sampler whose state can be saved and restored exactly."""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

DTYPE = np.uint16  # every Forge vocabulary is below 65,536 tokens


@dataclass(frozen=True)
class TokenFile:
    path: Path
    tokens: int
    text_bytes: int
    tokenizer: str

    def array(self) -> NDArray[np.uint16]:
        return np.memmap(self.path, dtype=DTYPE, mode="r")


def write_tokens(
    path: Path, chunks: Iterable[NDArray[np.integer[Any]] | list[int]], text_bytes: int, tokenizer: str
) -> TokenFile:
    """Stream token chunks to `path` (.bin) and write a JSON sidecar describing them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    count = 0
    with tmp.open("wb") as out:
        for chunk in chunks:
            arr = np.asarray(chunk, dtype=np.int64)
            if arr.size and (arr.min() < 0 or arr.max() > np.iinfo(DTYPE).max):
                raise ValueError("token id outside uint16 range")
            out.write(arr.astype(DTYPE).tobytes())
            count += int(arr.size)
    tmp.replace(path)
    meta = {"tokens": count, "text_bytes": text_bytes, "tokenizer": tokenizer, "dtype": "uint16"}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return TokenFile(path, count, text_bytes, tokenizer)


def open_tokens(path: Path) -> TokenFile:
    meta = json.loads(path.with_suffix(".json").read_text())
    return TokenFile(path, meta["tokens"], meta["text_bytes"], meta["tokenizer"])


def open_mask(path: Path, tokens: int) -> NDArray[np.uint8]:
    """A chat mask file (uint8, 1 where the token is a target), one byte per token of its token file."""
    mask = np.memmap(path, dtype=np.uint8, mode="r")
    if len(mask) != tokens:
        raise ValueError(f"{path.name} has {len(mask)} entries for {tokens} tokens")
    return mask


def _targets(
    data: torch.Tensor, mask: NDArray[np.uint8] | None, starts: Iterable[int], block: int
) -> torch.Tensor:
    """Next-token targets; with a mask, -1 (ignored by the loss) wherever the mask is 0."""
    y = data[:, 1:]
    if mask is None:
        return y
    keep = torch.from_numpy(np.stack([mask[s + 1 : s + block + 1] for s in starts]).astype(np.bool_))
    return y.masked_fill(~keep, -1)


class BatchSampler:
    """Random windows from a token file. Its RNG state is part of every checkpoint. With a mask (F6),
    targets outside the assistant's words are -1; the windows drawn are the same as without one."""

    def __init__(
        self,
        tokens: NDArray[np.uint16],
        block_size: int,
        batch_size: int,
        seed: int,
        mask: NDArray[np.uint8] | None = None,
    ) -> None:
        if len(tokens) <= block_size + 1:
            raise ValueError("token file is shorter than one training window")
        self.tokens, self.block_size, self.batch_size, self.mask = tokens, block_size, batch_size, mask
        self.rng = np.random.Generator(np.random.PCG64(seed))

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, len(self.tokens) - self.block_size - 1, size=self.batch_size)
        rows = np.stack([self.tokens[s : s + self.block_size + 1] for s in starts]).astype(np.int64)
        data = torch.from_numpy(rows)
        return data[:, :-1], _targets(data, self.mask, starts.tolist(), self.block_size)

    def state(self) -> dict[str, Any]:
        return dict(self.rng.bit_generator.state)

    def load_state(self, state: dict[str, Any]) -> None:
        self.rng.bit_generator.state = state


def eval_windows(
    tokens: NDArray[np.uint16],
    block_size: int,
    batch_size: int,
    max_batches: int,
    mask: NDArray[np.uint8] | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Non-overlapping windows spread evenly over the file: the same ones every time."""
    n_windows = (len(tokens) - 1) // block_size
    take = min(n_windows, max_batches * batch_size)
    picks = np.linspace(0, n_windows - 1, num=take).astype(np.int64) * block_size
    for i in range(0, take, batch_size):
        starts = picks[i : i + batch_size].tolist()
        rows = np.stack([tokens[s : s + block_size + 1] for s in starts]).astype(np.int64)
        data = torch.from_numpy(rows)
        yield data[:, :-1], _targets(data, mask, starts, block_size)
