"""F6 data: smol-smoltalk conversations in Forge's chat format, with a mask for the assistant's words.

    python -m forge.prepare.chat --tokenizer datasets/tokens/fineweb-edu/tokenizer.json [--max-train-tokens N]

Writes `datasets/tokens/f6/{train,val}.bin` (token ids, uint16) and `{train,val}.mask.bin` (uint8,
1 where the token is a target), each conversation followed by <|endoftext|>. A conversation goes to
the validation set when the SHA-256 of its text falls in 1 of 200 buckets, so the split does not
depend on file order or the token limit. Conversations longer than the model's window are skipped.
"""

import argparse
import hashlib
import json
import os
from array import array
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from forge.chat import ChatFormatError, Turn, chat_example
from forge.data import write_tokens
from forge.paths import DATASETS
from forge.tokenizer import Tokenizer

RAW = DATASETS / "raw" / "smol-smoltalk" / "data"
OUT = DATASETS / "tokens" / "f6"
VAL_BUCKETS = 200


def turns_of(row: dict[str, Any]) -> list[Turn]:
    return [(str(m["role"]), str(m["content"])) for m in row["messages"]]


def is_val(turns: list[Turn]) -> bool:
    digest = hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % VAL_BUCKETS == 0


def _encode_group(args: tuple[Path, Path, int, int, Path]) -> dict[str, Any]:
    """One parquet row group → part files for train and val (ids and masks), plus counts."""
    tok_path, parquet, group, max_tokens, part = args
    tok = Tokenizer.load(tok_path)
    out = {name: (array("H"), array("B")) for name in ("train", "val")}
    counts = {"conversations": 0, "skipped_format": 0, "skipped_long": 0}
    text_bytes = {"train": 0, "val": 0}
    for row in pq.ParquetFile(parquet).read_row_group(group, columns=["messages"]).to_pylist():
        turns = turns_of(row)
        try:
            ids, mask = chat_example(tok, turns)
        except (ChatFormatError, KeyError):
            counts["skipped_format"] += 1
            continue
        if len(ids) > max_tokens + 1:
            counts["skipped_long"] += 1
            continue
        name = "val" if is_val(turns) else "train"
        out[name][0].extend(ids)
        out[name][1].extend(mask)
        counts["conversations"] += 1
        text_bytes[name] += sum(len(t.encode("utf-8")) for _, t in turns)
    for name, (ids_arr, mask_arr) in out.items():
        with part.with_suffix(f".{name}.ids").open("wb") as fh:
            ids_arr.tofile(fh)
        with part.with_suffix(f".{name}.mask").open("wb") as fh:
            mask_arr.tofile(fh)
    return {**counts, "text_bytes": text_bytes}


def write_mask(path: Path, chunks: Iterator[np.ndarray]) -> int:
    count = 0
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        for chunk in chunks:
            out.write(chunk.astype(np.uint8).tobytes())
            count += int(chunk.size)
    tmp.replace(path)
    return count


def prepare(
    tok_path: Path, out: Path, max_tokens: int, max_train_tokens: int | None, workers: int
) -> dict[str, Any]:
    files = sorted(RAW.glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {RAW}; run scripts\\setup.ps1 -ForgeData")
    groups = [(f, g) for f in files for g in range(pq.ParquetFile(f).num_row_groups)]
    out.mkdir(parents=True, exist_ok=True)
    parts = [out / f"part{i:05d}" for i in range(len(groups))]
    jobs = [(tok_path, f, g, max_tokens, p) for (f, g), p in zip(groups, parts, strict=True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_encode_group, jobs))
    summary: dict[str, Any] = {
        "source": "HuggingFaceTB/smol-smoltalk",
        "tokenizer": str(tok_path),
        "max_tokens": max_tokens,
        "conversations": sum(r["conversations"] for r in results),
        "skipped_format": sum(r["skipped_format"] for r in results),
        "skipped_long": sum(r["skipped_long"] for r in results),
    }
    for name in ("train", "val"):
        limit = max_train_tokens if name == "train" else None
        kept = {"n": 0}

        def ids_chunks(
            name: str = name, limit: int | None = limit, kept: dict[str, int] = kept
        ) -> Iterator[np.ndarray]:
            for p in parts:
                arr = np.fromfile(p.with_suffix(f".{name}.ids"), dtype=np.uint16)
                if limit is not None and kept["n"] + arr.size > limit:
                    arr = arr[: limit - kept["n"]]
                kept["n"] += int(arr.size)
                yield arr
                if limit is not None and kept["n"] >= limit:
                    return

        text_bytes = sum(r["text_bytes"][name] for r in results)
        token_file = write_tokens(out / f"{name}.bin", ids_chunks(), text_bytes, "f6-chat")
        n = token_file.tokens

        def mask_chunks(name: str = name, n: int = n) -> Iterator[np.ndarray]:
            left = n
            for p in parts:
                if left <= 0:
                    return
                arr = np.fromfile(p.with_suffix(f".{name}.mask"), dtype=np.uint8)[:left]
                left -= int(arr.size)
                yield arr

        masked = write_mask(out / f"{name}.mask.bin", mask_chunks())
        assert masked == n, (name, masked, n)
        targets = int(np.fromfile(out / f"{name}.mask.bin", dtype=np.uint8).sum())
        summary[name] = {"tokens": n, "assistant_tokens": targets}
    for p in parts:
        for name in ("train", "val"):
            for kind in ("ids", "mask"):
                p.with_suffix(f".{name}.{kind}").unlink(missing_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tokenizer", required=True, help="the tokenizer of the model to tune (F5's)")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--max-tokens", type=int, default=1024, help="the model's window")
    parser.add_argument("--max-train-tokens", type=int, default=None)
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    args = parser.parse_args()
    summary = prepare(
        Path(args.tokenizer), Path(args.out), args.max_tokens, args.max_train_tokens, args.workers
    )
    print(json.dumps(summary, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
