"""Style tuning, the parts that need no GPU: reading writing samples, holding some back, measuring how close
a text's style is to the writer's, and deciding whether an adapter is good enough to turn on.

Samples are .txt or .md files. A file may start with a "# Title" line; notes inside a file may be
separated by lines of "---", otherwise its paragraphs are grouped into passages of 60 to 250 words.
Whole files are held back for evaluation, so the tuned model is judged on topics it never saw.

Style closeness is Burrows' Delta: each text becomes a vector of function-word rates, punctuation rates
and sentence and word lengths; every feature is turned into a z-score over all compared texts; a text's
Delta is the mean absolute distance from the writer's held-back notes. Lower is closer.
"""

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUFFIXES = (".txt", ".md")
HELD_OUT_SHARE = 0.15
MIN_WORDS, MAX_WORDS = 60, 250
PROMPT = "Write a short piece about {topic}."
MAX_SAMPLE_BYTES = 2_000_000

# Every-day questions that come with no sample of the writer's: the style should carry over to them.
QUESTIONS = [
    "How should I store fresh herbs?",
    "What is a good way to start learning a language?",
    "How do I keep my bicycle chain in good shape?",
    "What should I do before a job interview?",
    "How can I make my mornings less rushed?",
    "How do I care for leather shoes?",
    "What is the best way to defrost a freezer?",
    "How do I choose a ripe melon?",
    "How can I keep a houseplant alive while I am away?",
    "What is a simple way to start saving each month?",
    "How do I get rid of fruit flies in the kitchen?",
    "How should I prepare for a long train journey?",
    "What can I do about a dripping tap?",
    "How do I keep my phone battery healthy?",
    "How do I plan a vegetable patch?",
    "What is a good way to learn to cook?",
    "How do I stop my glasses fogging up?",
    "How do I wash a wool jumper?",
    "How can I remember people's names better?",
    "What should go in a first-aid kit at home?",
]

FUNCTION_WORDS = [
    "the",
    "a",
    "an",
    "and",
    "but",
    "or",
    "of",
    "to",
    "in",
    "on",
    "at",
    "for",
    "with",
    "from",
    "by",
    "as",
    "is",
    "are",
    "was",
    "be",
    "it",
    "its",
    "this",
    "that",
    "these",
    "you",
    "your",
    "i",
    "we",
    "they",
    "not",
    "no",
    "if",
    "then",
    "so",
    "when",
    "there",
    "have",
    "has",
    "do",
    "will",
    "can",
    "just",
    "all",
    "one",
    "more",
    "up",
    "out",
    "very",
    "what",
    "which",
    "who",
    ").split(",
]
_SENTENCE = re.compile(r"[^.!?;\n]+[.!?;]?")
_WORD = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?")  # with an apostrophe inside: don't, it's
_MARKS = {"comma": ",", "semicolon": ";", "colon": ":", "dash": "—", "exclaim": "!", "question": "?"}


@dataclass(frozen=True)
class Passage:
    topic: str
    text: str
    source: str  # file name, never the full path


def _passages(text: str) -> list[str]:
    if re.search(r"(?m)^---\s*$", text):
        return [p.strip() for p in re.split(r"(?m)^---\s*$", text) if p.strip()]
    out: list[str] = []
    current: list[str] = []
    for para in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not para:
            continue
        current.append(para)
        if sum(len(_WORD.findall(p)) for p in current) >= MIN_WORDS:
            out.append("\n\n".join(current))
            current = []
    if current:
        if out and sum(len(_WORD.findall(p)) for p in current) < MIN_WORDS:
            out[-1] += "\n\n" + "\n\n".join(current)
        else:
            out.append("\n\n".join(current))
    # A very long passage is cut at paragraph or sentence ends near MAX_WORDS.
    final: list[str] = []
    for p in out:
        words = _WORD.findall(p)
        if len(words) <= MAX_WORDS:
            final.append(p)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", p)
        chunk: list[str] = []
        for s in sentences:
            chunk.append(s)
            if len(_WORD.findall(" ".join(chunk))) >= MAX_WORDS:
                final.append(" ".join(chunk))
                chunk = []
        if chunk:
            final.append(" ".join(chunk))
    return final


def read_samples(folder: Path) -> dict[str, list[Passage]]:
    """File name -> its passages. Files that are not text, too big or empty are skipped."""
    found: dict[str, list[Passage]] = {}
    for path in sorted(folder.rglob("*")):
        if (
            not path.is_file()
            or path.suffix.lower() not in SUFFIXES
            or path.stat().st_size > MAX_SAMPLE_BYTES
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        except UnicodeDecodeError:
            continue
        lines = text.lstrip().splitlines()
        topic = path.stem.replace("_", " ").replace("-", " ")
        if lines and lines[0].startswith("# "):
            topic = lines[0][2:].strip()
            text = "\n".join(lines[1:])
        name = str(path.relative_to(folder)).replace("\\", "/")
        passages = [Passage(topic, p, name) for p in _passages(text) if _WORD.search(p)]
        if passages:
            found[name] = passages
    return found


def split(samples: dict[str, list[Passage]]) -> tuple[list[Passage], list[Passage]]:
    """(training, held out). Whole files are held back, chosen by a hash of their names so the split
    does not change when files are added elsewhere in the list."""
    names = sorted(samples, key=lambda n: hashlib.sha256(n.encode()).hexdigest())
    held = set(names[: max(1, math.ceil(len(names) * HELD_OUT_SHARE))]) if len(names) > 1 else set()
    train = [p for n in sorted(samples) if n not in held for p in samples[n]]
    test = [p for n in sorted(samples) if n in held for p in samples[n]]
    return train, test


def examples(passages: list[Passage]) -> list[dict[str, str]]:
    return [{"prompt": PROMPT.format(topic=p.topic), "answer": p.text} for p in passages]


def eval_prompts(held_out: list[Passage]) -> list[dict[str, str]]:
    topics = sorted({p.topic for p in held_out})
    return [{"kind": "held-out topic", "prompt": PROMPT.format(topic=t)} for t in topics] + [
        {"kind": "question", "prompt": q} for q in QUESTIONS
    ]


# -- style closeness -----------------------------------------------------------------------------------
def features(text: str) -> list[float]:
    words = [w.casefold() for w in _WORD.findall(text)]
    n = max(1, len(words))
    sentences = [s for s in _SENTENCE.findall(text) if _WORD.search(s)]
    lengths = [len(_WORD.findall(s)) for s in sentences] or [0]
    counts: dict[str, int] = {}
    for w in words:
        counts[w] = counts.get(w, 0) + 1
    out = [100.0 * counts.get(w, 0) / n for w in FUNCTION_WORDS]
    out += [100.0 * text.count(mark) / n for mark in _MARKS.values()]
    out += [
        sum(lengths) / len(lengths),
        sum(len(w) for w in words) / n,
        100.0 * sum(1 for x in lengths if x <= 8) / len(lengths),
        100.0 * text.count("\n") / n,
    ]
    return out


def deltas(writer: list[str], others: list[list[str]]) -> list[list[float]]:
    """Burrows' Delta of every text in each group in `others` from the writer's texts."""
    pool = [features(t) for t in writer] + [features(t) for group in others for t in group]
    columns = list(zip(*pool, strict=True))
    means = [sum(c) / len(c) for c in columns]
    sds = [
        math.sqrt(sum((x - m) ** 2 for x in c) / max(1, len(c) - 1))
        for c, m in zip(columns, means, strict=True)
    ]
    keep = [i for i, s in enumerate(sds) if s > 1e-9]

    def z(v: list[float]) -> list[float]:
        return [(v[i] - means[i]) / sds[i] for i in keep]

    writer_z = [z(features(t)) for t in writer]
    centre = [sum(col) / len(col) for col in zip(*writer_z, strict=True)]
    return [
        [sum(abs(a - b) for a, b in zip(z(features(t)), centre, strict=True)) / len(keep) for t in group]
        for group in others
    ]


def paired_interval(diffs: list[float], seed: int = 7, rounds: int = 2000) -> tuple[float, float, float]:
    """Mean of paired differences and its 95% bootstrap interval."""
    rng = random.Random(seed)  # noqa: S311  (a fixed resampling seed, not a secret)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return sum(diffs) / n, means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


# -- the decision ----------------------------------------------------------------------------------------
MAX_DROP = 0.02  # "no worse": no other test may lose more than 2 percentage points


def decide(style_diffs: list[float], other: dict[str, tuple[float, float]]) -> dict[str, Any]:
    """Turn the adapter on only if the style is closer (the whole 95% interval of tuned minus base Delta is
    below zero) and no other test drops by more than MAX_DROP. `other` maps a test to (base, tuned)."""
    mean, low, high = paired_interval(style_diffs)
    closer = high < 0
    drops = {name: round(base - tuned, 4) for name, (base, tuned) in other.items()}
    worse = sorted(name for name, d in drops.items() if d > MAX_DROP)
    reasons: list[str] = []
    if not closer:
        reasons.append("the style is not clearly closer to the writer's")
    if worse:
        reasons.append("worse at " + ", ".join(worse))
    if not other:
        reasons.append("the other tests were not run")
    return {
        "style_delta_change": round(mean, 4),
        "style_delta_interval": [round(low, 4), round(high, 4)],
        "style_closer": closer,
        "drops": drops,
        "worse_at": worse,
        "turn_on": closer and not worse and bool(other),
        "reason": "better style and no worse elsewhere"
        if closer and not worse and other
        else "; ".join(reasons),
    }


# -- the app's view ------------------------------------------------------------------------------------------
def adapter_status(style_dir: Path) -> dict[str, Any] | None:
    """What the last style-tuning run decided, if one has finished: model, adapter file and the verdict."""
    path = style_dir / "result.json"
    if not path.exists():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    adapter = style_dir / "adapter.gguf"
    if not isinstance(result, dict) or not adapter.exists():
        return None
    return {**result, "adapter": str(adapter)}
