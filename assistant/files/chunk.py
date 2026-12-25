"""Split sections into passages for retrieval.

Every passage is an exact slice of its section (`section.text[start:end]`), so a citation can open
the file at that passage and highlight precisely what the answer used.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from assistant.files.extract import Section

TARGET_WORDS = 160
MAX_WORDS = 240
# A unit ends after sentence punctuation or at a paragraph break.
UNIT_END = re.compile(r"[.!?]['\")\]]*\s+|\n\s*\n")
# A "word" longer than this (a pasted key, a base64 blob) counts as one word per slice of this size,
# so no passage grows past MAX_CHUNK_CHARS of unbroken text.
LONG_WORD = 24
WORD = re.compile(rf"\S{{1,{LONG_WORD}}}")
MAX_CHUNK_CHARS = MAX_WORDS * (LONG_WORD + 1)


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    section: int
    start: int
    end: int
    text: str
    page: int | None
    heading: str | None


def _units(text: str) -> Iterator[tuple[int, int]]:
    """Sentence and paragraph spans; very long ones are cut by words."""
    start = 0
    for match in UNIT_END.finditer(text):
        yield from _split_long(text, start, match.end())
        start = match.end()
    if start < len(text):
        yield from _split_long(text, start, len(text))


def _split_long(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    words = list(WORD.finditer(text, start, end))
    if len(words) <= MAX_WORDS:
        yield start, end
        return
    for i in range(0, len(words), MAX_WORDS):
        piece = words[i : i + MAX_WORDS]
        piece_end = words[i + MAX_WORDS].start() if i + MAX_WORDS < len(words) else end
        yield (start if i == 0 else piece[0].start()), piece_end


def _count(text: str, start: int, end: int) -> int:
    return sum(1 for _ in WORD.finditer(text, start, end))


def chunk_sections(sections: Sequence[Section]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for index, section in enumerate(sections):
        text = section.text
        units = [(s, e) for s, e in _units(text) if text[s:e].strip()]
        i = 0
        while i < len(units):
            start, end = units[i]
            words = _count(text, start, end)
            j = i + 1
            while j < len(units) and words < TARGET_WORDS:
                extra = _count(text, *units[j])
                if words + extra > MAX_WORDS:
                    break
                end, words = units[j][1], words + extra
                j += 1
            # Trim surrounding whitespace so offsets point at the words themselves.
            lead = len(text[start:end]) - len(text[start:end].lstrip())
            trail = len(text[start:end]) - len(text[start:end].rstrip())
            s, e = start + lead, end - trail
            chunks.append(Chunk(len(chunks), index, s, e, text[s:e], section.page, section.heading))
            # One sentence of overlap keeps a fact that spans the boundary findable from either side.
            i = j - 1 if j - 1 > i and j < len(units) else j
    return chunks
