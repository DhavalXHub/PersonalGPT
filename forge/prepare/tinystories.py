"""F2 to F4 data: TinyStories (GPT-4 version) with our own 4,096-token BPE.

Usage: python -m forge.prepare.tinystories
"""

import itertools
import time
from collections.abc import Iterator
from pathlib import Path

from forge.paths import DATASETS
from forge.prepare.encode import encode_documents
from forge.tokenizer import Tokenizer, count_chunks

RAW = DATASETS / "raw" / "tinystories"
OUT = DATASETS / "tokens" / "tinystories"
SEPARATOR = "<|endoftext|>"
VOCAB_SIZE = 4096
TOKENIZER_SAMPLE_BYTES = 200_000_000
SHARD_BYTES = 16_000_000


def stories(shard: object) -> Iterator[str]:
    """Stories whose separator-terminated text starts inside the byte range [start, end)."""
    path, start, end = shard  # type: ignore[misc]
    with Path(path).open("rb") as fh:
        fh.seek(start)
        data = fh.read(end - start)
    for story in data.decode("utf-8", errors="replace").split(SEPARATOR):
        story = story.strip()
        if story:
            yield story


def shards(path: Path) -> list[object]:
    """Byte ranges that end right after a separator, so no story is cut in two."""
    size = path.stat().st_size
    marker = SEPARATOR.encode()
    bounds = [0]
    with path.open("rb") as fh:
        while bounds[-1] < size:
            target = bounds[-1] + SHARD_BYTES
            if target >= size:
                bounds.append(size)
                break
            fh.seek(target)
            window = fh.read(10_000)
            hit = window.find(marker)
            bounds.append(target + hit + len(marker) if hit >= 0 else size)
    return [(str(path), a, b) for a, b in itertools.pairwise(bounds)]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train_txt, valid_txt = RAW / "TinyStoriesV2-GPT4-train.txt", RAW / "TinyStoriesV2-GPT4-valid.txt"
    tok_path = OUT / "tokenizer.json"
    started = time.perf_counter()
    sample = (str(train_txt), 0, shards_end(train_txt, TOKENIZER_SAMPLE_BYTES))
    tok = Tokenizer.train(count_chunks(stories(sample)), VOCAB_SIZE)
    tok.save(tok_path)
    print(f"tokenizer: {tok.vocab_size} tokens in {time.perf_counter() - started:.0f} s")  # noqa: T201
    for split, src in (("val", valid_txt), ("train", train_txt)):
        started = time.perf_counter()
        result = encode_documents(tok_path, stories, shards(src), OUT / f"{split}.bin", "tinystories-4096")
        rate = result.text_bytes / result.tokens
        seconds = time.perf_counter() - started
        print(f"{split}: {result.tokens:,} tokens, {rate:.2f} bytes per token, {seconds:.0f} s")  # noqa: T201


def shards_end(path: Path, approx: int) -> int:
    """The byte offset of the first separator after `approx`."""
    with path.open("rb") as fh:
        fh.seek(approx)
        hit = fh.read(10_000).find(SEPARATOR.encode())
    return approx + hit + len(SEPARATOR)


if __name__ == "__main__":
    main()
