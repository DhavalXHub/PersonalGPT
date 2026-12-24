"""F5 data: FineWeb-Edu (sample-10BT, first three shards) with our own 32,768-token BPE.

    python -m forge.prepare.fineweb [--tokenizer-only] [--sample-mb 400]

Validation is the last five row groups of the last shard (about 5,000 documents), never seen in
training or by the tokenizer. The tokenizer trains on the first documents of the first shard.
Every row group is one encoding job, so the work spreads over worker processes.
"""

import argparse
import time
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq

from forge.paths import DATASETS
from forge.prepare.encode import encode_documents
from forge.tokenizer import Tokenizer, count_chunks

RAW = DATASETS / "raw" / "fineweb-edu" / "sample" / "10BT"
OUT = DATASETS / "tokens" / "fineweb-edu"
VOCAB_SIZE = 32768
VAL_ROW_GROUPS = 5


def documents(shard: object) -> Iterator[str]:
    """The texts of one row group: shard is (parquet path, row group index)."""
    path, group = shard  # type: ignore[misc]
    table = pq.ParquetFile(path).read_row_group(group, columns=["text"])
    yield from (t for t in table.column("text").to_pylist() if t)


def row_groups() -> tuple[list[object], list[object]]:
    files = sorted(RAW.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {RAW}; run scripts\\setup.ps1 -ForgeData")
    counts = [pq.ParquetFile(f).metadata.num_row_groups for f in files]
    groups: list[object] = [(str(f), g) for f, n in zip(files, counts, strict=True) for g in range(n)]
    return groups[:-VAL_ROW_GROUPS], groups[-VAL_ROW_GROUPS:]


def tokenizer_sample(train: list[object], sample_bytes: int) -> Iterator[str]:
    seen = 0
    for shard in train:
        for text in documents(shard):
            yield text
            seen += len(text.encode("utf-8"))
            if seen >= sample_bytes:
                return


def train_tokenizer(train: list[object], path: Path, sample_mb: int, vocab: int) -> None:
    """Runs in its own function so the chunk counts are freed before encoding starts."""
    started = time.perf_counter()
    counts = count_chunks(tokenizer_sample(train, sample_mb * 1_000_000))
    counted = time.perf_counter() - started
    tok = Tokenizer.train(counts, vocab)
    tok.save(path)
    seconds = time.perf_counter() - started
    summary = f"{len(counts):,} unique chunks, {counted:.0f} s counting, {seconds:.0f} s total"
    print(f"tokenizer: {tok.vocab_size} tokens, {summary}")  # noqa: T201


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sample-mb", type=int, default=400)
    parser.add_argument("--vocab", type=int, default=VOCAB_SIZE)
    parser.add_argument("--tokenizer-only", action="store_true")
    parser.add_argument("--skip-tokenizer", action="store_true", help="reuse the saved tokenizer.json")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train, val = row_groups()
    tok_path = OUT / "tokenizer.json"
    if not args.skip_tokenizer:
        train_tokenizer(train, tok_path, args.sample_mb, args.vocab)
    if args.tokenizer_only:
        return
    for split, shards in (("val", val), ("train", train)):
        started = time.perf_counter()
        name = f"fineweb-edu-{args.vocab}"
        result = encode_documents(tok_path, documents, shards, OUT / f"{split}.bin", name, args.workers)
        rate = result.text_bytes / result.tokens
        seconds = time.perf_counter() - started
        print(f"{split}: {result.tokens:,} tokens, {rate:.2f} bytes per token, {seconds:.0f} s")  # noqa: T201


if __name__ == "__main__":
    main()
