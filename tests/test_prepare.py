"""Parallel document encoding gives the same tokens as encoding one document at a time."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from forge.data import open_tokens
from forge.prepare.encode import encode_documents
from forge.tokenizer import ENDOFTEXT, Tokenizer

DOCS = [
    "Mira planted beans by the north fence.",
    "The kettle sang while Tomas read the seed catalogue.",
    "Rain came early; the beans did not mind.",
    "Ünïcode and emoji 🌱 survive the trip.",
    "A short one.",
]


def read_docs(shard: object) -> Iterator[str]:
    start, end = shard  # type: ignore[misc]
    yield from DOCS[start:end]


def test_parallel_encoding_matches_sequential(tiny_tokenizer: Tokenizer, tmp_path: Path) -> None:
    tok_path = tmp_path / "tok.json"
    tiny_tokenizer.save(tok_path)
    shards: list[object] = [(0, 2), (2, 3), (3, 5)]
    one = encode_documents(tok_path, read_docs, shards, tmp_path / "one.bin", "t", workers=1)
    many = encode_documents(tok_path, read_docs, shards, tmp_path / "many.bin", "t", workers=3)

    eot = tiny_tokenizer.specials[ENDOFTEXT]
    expected = [i for doc in DOCS for i in [*tiny_tokenizer.encode_ordinary(doc), eot]]
    for result in (one, many):
        assert result.tokens == len(expected)
        assert result.text_bytes == sum(len(d.encode()) for d in DOCS)
        assert np.array_equal(open_tokens(result.path).array(), np.asarray(expected, dtype=np.uint16))
    assert not list(tmp_path.glob("*.part*"))
