"""Byte-level BPE tokenizer, trained by our own code.

Text is first split with a GPT-4-style pattern (the exact variant Llama 3 uses, which llama.cpp
implements as its "llama-bpe" pre-tokenizer), then each piece is merged byte pair by byte pair in
the order the merges were learned. Every string round-trips exactly.
"""

import heapq
import itertools
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import regex

SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
ENDOFTEXT = "<|endoftext|>"
LONG_CHUNK = 64  # bytes; longer chunks use the O(n log n) merge
CHAT_TOKENS = ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")
DEFAULT_SPECIALS = (ENDOFTEXT, *CHAT_TOKENS)

Pair = tuple[int, int]


def count_chunks(texts: Iterable[str], pattern: str = SPLIT_PATTERN) -> Counter[str]:
    """How often each pre-tokenized chunk occurs: the only statistic BPE training needs."""
    compiled = regex.compile(pattern)
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(compiled.findall(text))
    return counts


class Tokenizer:
    def __init__(self, merges: list[Pair], specials: dict[str, int], pattern: str = SPLIT_PATTERN) -> None:
        self.pattern = pattern
        self._split = regex.compile(pattern)
        self.merges: dict[Pair, int] = {pair: 256 + i for i, pair in enumerate(merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in self.merges.items():
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        self.specials = dict(specials)
        self.special_by_id = {i: s for s, i in specials.items()}
        self._special_split = (
            regex.compile("(" + "|".join(regex.escape(s) for s in specials) + ")") if specials else None
        )
        self._cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.specials)

    @classmethod
    def train(
        cls,
        chunk_counts: Counter[str],
        vocab_size: int,
        specials: Iterable[str] = DEFAULT_SPECIALS,
        pattern: str = SPLIT_PATTERN,
    ) -> "Tokenizer":
        specials = list(specials)
        n_merges = vocab_size - 256 - len(specials)
        if n_merges < 0:
            raise ValueError("vocab_size is smaller than 256 bytes plus the special tokens")
        words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
        weights = list(chunk_counts.values())
        pair_counts: Counter[Pair] = Counter()
        where: dict[Pair, set[int]] = {}
        for w, symbols in enumerate(words):
            for pair in itertools.pairwise(symbols):
                pair_counts[pair] += weights[w]
                where.setdefault(pair, set()).add(w)
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)
        merges: list[Pair] = []
        while len(merges) < n_merges and heap:
            neg, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) != -neg or neg == 0:
                continue  # stale heap entry
            new_id = 256 + len(merges)
            merges.append(pair)
            touched: set[Pair] = set()
            for w in where.pop(pair, ()):
                symbols, weight = words[w], weights[w]
                if not _contains(symbols, pair):
                    continue
                for old in itertools.pairwise(symbols):
                    pair_counts[old] -= weight
                    touched.add(old)
                symbols = _merge(symbols, pair, new_id)
                words[w] = symbols
                for new in itertools.pairwise(symbols):
                    pair_counts[new] += weight
                    where.setdefault(new, set()).add(w)
                    touched.add(new)
            pair_counts.pop(pair, None)
            for p in touched:
                count = pair_counts.get(p, 0)
                if count > 0:
                    heapq.heappush(heap, (-count, p))
                else:
                    pair_counts.pop(p, None)
        first_special = 256 + len(merges)
        return cls(merges, {s: first_special + i for i, s in enumerate(specials)}, pattern)

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        data = chunk.encode("utf-8")
        ids = self._merge_long(data) if len(data) > LONG_CHUNK else self._merge_short(list(data))
        if len(self._cache) > 1_000_000:
            self._cache.clear()
        self._cache[chunk] = ids
        return ids

    def _merge_short(self, ids: list[int]) -> list[int]:
        """Apply the lowest-ranked merge everywhere, repeat. Quadratic, fastest for short chunks."""
        while len(ids) >= 2:
            best = min(itertools.pairwise(ids), key=lambda p: self.merges.get(p, 1 << 30))
            if best not in self.merges:
                break
            ids = _merge(ids, best, self.merges[best])
        return ids

    def _merge_long(self, data: bytes) -> list[int]:
        """The same result as `_merge_short` in O(n log n): a heap of (rank, position) over a linked
        list. Equal ranks pop left to right, like one pass of `_merge`, and a merge can only create
        pairs of higher rank (they contain the new token), so the order of merges is identical."""
        ids = list(data)
        n = len(ids)
        nxt = [*range(1, n), -1]
        prev = list(range(-1, n - 1))
        alive = [True] * n
        merges = self.merges
        heap = [(r, i, ids[i], ids[i + 1]) for i in range(n - 1) if (r := merges.get((ids[i], ids[i + 1])))]
        heapq.heapify(heap)
        while heap:
            rank, i, a, b = heapq.heappop(heap)
            j = nxt[i]
            if not alive[i] or j < 0 or ids[i] != a or ids[j] != b:
                continue  # stale: one side was merged since this entry was pushed
            ids[i], alive[j] = rank, False
            nxt[i] = nxt[j]
            if nxt[j] >= 0:
                prev[nxt[j]] = i
            if (p := prev[i]) >= 0 and (r := merges.get((ids[p], ids[i]))):
                heapq.heappush(heap, (r, p, ids[p], ids[i]))
            if (q := nxt[i]) >= 0 and (r := merges.get((ids[i], ids[q]))):
                heapq.heappush(heap, (r, i, ids[i], ids[q]))
        out, i = [], 0
        while i >= 0:
            out.append(ids[i])
            i = nxt[i]
        return out

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode treating special-token strings as plain text."""
        out: list[int] = []
        for chunk in self._split.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        if not allow_special or self._special_split is None:
            return self.encode_ordinary(text)
        out: list[int] = []
        for part in self._special_split.split(text):
            if part in self.specials:
                out.append(self.specials[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        parts: list[bytes] = []
        for i in ids:
            if i in self.vocab:
                parts.append(self.vocab[i])
            elif i in self.special_by_id:
                parts.append(self.special_by_id[i].encode("utf-8"))
            else:
                raise ValueError(f"unknown token id {i}")
        return b"".join(parts)

    def decode(self, ids: Iterable[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        merges = sorted(self.merges, key=self.merges.__getitem__)
        path.write_text(json.dumps({"pattern": self.pattern, "merges": merges, "specials": self.specials}))

    @classmethod
    def load(cls, path: Path) -> "Tokenizer":
        data = json.loads(path.read_text())
        return cls([tuple(m) for m in data["merges"]], data["specials"], data["pattern"])


class CharTokenizer:
    """One id per character: only for the F1 smoke test, to match nanoGPT's character model."""

    def __init__(self, chars: str) -> None:
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"chars": self.chars}))

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        return cls(json.loads(path.read_text())["chars"])


def load_tokenizer(path: Path) -> Tokenizer | CharTokenizer:
    data = json.loads(path.read_text())
    return CharTokenizer(data["chars"]) if "chars" in data else Tokenizer.load(path)


def _contains(symbols: list[int], pair: Pair) -> bool:
    a, b = pair
    return any(x == a and y == b for x, y in itertools.pairwise(symbols))


def _merge(symbols: list[int], pair: Pair, new_id: int) -> list[int]:
    a, b = pair
    out: list[int] = []
    i, n = 0, len(symbols)
    while i < n:
        if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out
