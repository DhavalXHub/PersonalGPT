"""Encode many documents into one token file, in parallel worker processes.

Each worker receives a picklable "shard" description, reads its own documents, encodes them with
our tokenizer (each document followed by <|endoftext|>) and writes a part file; the parts are then
joined in order, so the result does not depend on the number of workers.
"""

import os
from array import array
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from forge.data import TokenFile, write_tokens
from forge.tokenizer import ENDOFTEXT, Tokenizer

Reader = Callable[[object], Iterator[str]]


def _encode_shard(args: tuple[Path, Reader, object, Path]) -> tuple[int, int]:
    tok_path, reader, shard, part = args
    tok = Tokenizer.load(tok_path)
    eot = tok.specials[ENDOFTEXT]
    n_bytes = 0
    out = array("H")
    for doc in reader(shard):
        out.extend(tok.encode_ordinary(doc))
        out.append(eot)
        n_bytes += len(doc.encode("utf-8"))
    with part.open("wb") as fh:
        out.tofile(fh)
    return len(out), n_bytes


def encode_documents(
    tok_path: Path, reader: Reader, shards: list[object], out: Path, name: str, workers: int | None = None
) -> TokenFile:
    """Workers default to at most 8, so peak memory stays a few GB (each holds one shard)."""
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 2))
    parts = [out.with_name(f"{out.stem}.part{i:04d}") for i in range(len(shards))]
    jobs = [(tok_path, reader, shard, part) for shard, part in zip(shards, parts, strict=True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_encode_shard, jobs))
    total_bytes = sum(b for _, b in results)

    def chunks() -> Iterator[np.ndarray]:
        for part in parts:
            yield np.fromfile(part, dtype=np.uint16)
            part.unlink()

    return write_tokens(out, chunks(), total_bytes, name)
