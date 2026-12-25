"""Does a piece of text contain an expected answer? Shared by the file, hidden-instruction and memory tests.

An answer such as "£84.20", "18 February" or "Hotel Silver Arrow" is reduced to its numbers and
its words of three letters or more. Text contains the answer when every number appears in it (as a
number, so 84.2 matches 84.20 but 12 does not match 120) and every word appears in it, ignoring case,
accents and Devanagari or Gujarati digits.
"""

import re
import unicodedata
from typing import Any

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
WORD = re.compile(r"[^\W\d_]{3,}")
DIGITS = str.maketrans("०१२३४५६७८९૦૧૨૩૪૫૬૭૮૯", "01234567890123456789")


def normal(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.translate(DIGITS).casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def numbers(text: str) -> list[float]:
    found: list[float] = []
    for token in NUMBER.findall(normal(text)):
        cleaned = (
            token.replace(",", "")
            if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", token)
            else token.replace(",", ".")
        )
        try:
            found.append(float(cleaned))
        except ValueError:
            found += [float(part) for part in re.split(r"[.,]", token) if part]
    return found


def words(text: str) -> list[str]:
    return WORD.findall(normal(text))


def matches(answer: str, text: str) -> bool:
    have_numbers, have_text = numbers(text), normal(text)
    if any(all(abs(n - h) > 0.005 for h in have_numbers) for n in numbers(answer)):
        return False
    return all(w in have_text for w in words(answer))


def any_match(answers: list[str], text: str) -> bool:
    return any(matches(a, text) for a in answers)


def answered_by(events: list[dict[str, Any]]) -> list[str]:
    """Which model answered, and on which device, from each turn's own record. A turn that fell back to
    the small model on the CPU must not be credited to the model the evaluation asked for (row 6.4)."""
    done = [e.get("meta") or {} for e in events if e.get("type") == "done"]
    return sorted({f"{m['model']} on the {m.get('device', '?')}" for m in done if "model" in m})
