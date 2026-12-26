"""Speech plumbing without any model library: WAV in and out, resampling, and text fit to be spoken.

The browser records the microphone, converts it to 16 kHz mono 16-bit WAV itself, and sends that, so
the backend needs no audio decoder beyond the standard `wave` module. Spoken answers are made one
sentence group at a time, so the first words play while the rest are still being made.
"""

import io
import re
import wave

import numpy as np

STT_RATE = 16_000
# Spoken questions: a language is offered only once evals/speech_eval.py shows Whisper handles it
# (decision 29). "auto" (Whisper detects the language) is offered only when more than one is.
INPUT_LANGUAGES: dict[str, str] = {"en": "English"}
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 300.0
MAX_SPEECH_CHARS = 600  # one request to the speech model
MAX_TEXT_CHARS = 20_000  # one answer to be read aloud


class AudioError(ValueError):
    """Shown to the user as it is."""


NOT_WAV = "The recording is not a WAV file this app can read."


def _chunks(data: bytes) -> dict[bytes, bytes]:
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioError(NOT_WAV)
    found: dict[bytes, bytes] = {}
    pos = 12
    while pos + 8 <= len(data):
        size = int.from_bytes(data[pos + 4 : pos + 8], "little")
        found.setdefault(data[pos : pos + 4], data[pos + 8 : pos + 8 + size])  # a short last chunk is cut
        pos += 8 + size + (size & 1)
    return found


def decode_wav(data: bytes) -> tuple[np.ndarray, int]:
    """Mono float32 samples in [-1, 1] and the sample rate, from PCM (8 to 32 bits) or float WAV."""
    if len(data) > MAX_AUDIO_BYTES:
        raise AudioError("The recording is larger than 25 MB.")
    chunks = _chunks(data)
    fmt, raw = chunks.get(b"fmt "), chunks.get(b"data")
    if fmt is None or raw is None or len(fmt) < 16:
        raise AudioError(NOT_WAV)
    tag, channels = int.from_bytes(fmt[0:2], "little"), int.from_bytes(fmt[2:4], "little")
    rate = int.from_bytes(fmt[4:8], "little")
    align, bits = int.from_bytes(fmt[12:14], "little"), int.from_bytes(fmt[14:16], "little")
    if tag == 0xFFFE and len(fmt) >= 26:  # WAVE_FORMAT_EXTENSIBLE: the real format leads the sub-format
        tag = int.from_bytes(fmt[24:26], "little")
    supported = (tag == 1 and bits in (8, 16, 24, 32)) or (tag == 3 and bits in (32, 64))
    if not supported or not 1 <= channels <= 8 or align != channels * bits // 8:
        raise AudioError(NOT_WAV)
    if rate < 8_000 or rate > 192_000:
        raise AudioError("The recording's sample rate is not supported.")
    raw = raw[: len(raw) // align * align]
    if len(raw) // align / rate > MAX_SECONDS:
        raise AudioError("Recordings can be at most 5 minutes long.")
    if tag == 3:
        samples = np.frombuffer(raw, dtype="<f4" if bits == 32 else "<f8").astype(np.float32)
        samples = np.nan_to_num(np.clip(samples, -1.0, 1.0))
    elif bits == 8:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif bits == 16:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        samples = np.where(ints >= 1 << 23, ints - (1 << 24), ints).astype(np.float32) / (1 << 23)
    else:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / (1 << 31)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples.astype(np.float32), rate


def resample(samples: np.ndarray, rate: int, to: int = STT_RATE) -> np.ndarray:
    """Band-limited resampling through the FFT (content above the new Nyquist frequency is dropped)."""
    if rate == to or len(samples) == 0:
        return samples.astype(np.float32)
    n = round(len(samples) * to / rate)
    spectrum = np.fft.rfft(samples)
    keep = n // 2 + 1
    out = np.zeros(keep, dtype=np.complex128)
    m = min(keep, len(spectrum))
    out[:m] = spectrum[:m]
    return (np.fft.irfft(out, n) * (n / len(samples))).astype(np.float32)


def encode_wav(samples: np.ndarray, rate: int) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return out.getvalue()


_CODE = re.compile(r"```.*?(```|$)", re.DOTALL)
# Every pattern here runs in time linear in the text (up to MAX_TEXT_CHARS): white space is matched only
# within a line, a link's text holds no bracket, its target ends at the line or at a bracket it does not
# close, and underscore runs are judged in code, not by a pattern. CodeQL found the earlier forms slow on
# long runs of tabs, spaces, underscores or brackets, and a run of blank lines took 5 seconds (decision
# 50). Round 8 (audit 8.21) put back what those forms read well: a link with a title, a space or a
# bracket in its target, or text across lines, a lone ">" or "-" line, and a citation starting a line.
_LINK = re.compile(r"\[([^\[\]]+)\]\((?:[^()\n]|\([^()\n]*\))*\)")
_URL = re.compile(r"https?://\S+")
_CITE = re.compile(r"\[\d{1,2}(?:[ \t]*,[ \t]*\d{1,2})*\]")
# Headings, quotes and list marks, followed by a space or alone on their line.
_BLOCK = re.compile(r"^[ \t]*(?:[#>]+|[-+*]|\d+\.)(?:[ \t\u00a0]+|$)", re.MULTILINE)
_INLINE = re.compile(r"[*`~]+|_+")  # marks, and underscore runs judged by _without_inline_marks
_WORD = re.compile(r"\w")
_SENTENCE = re.compile(r"(?<=[.!?…])\s+")


def _without_citations(text: str) -> str:
    """Drop citation numbers ("[1]", "[2, 3]") and the white space before them, line breaks included,
    so a citation that starts a line does not end the line before it."""
    out: list[str] = []
    last = 0
    for match in _CITE.finditer(text):
        out.append(text[last : match.start()].rstrip())
        last = match.end()
    out.append(text[last:])
    return "".join(out)


def _without_inline_marks(text: str) -> str:
    """Drop the marks *, ` and ~, and underscores used as marks ("_word_", "__word__"); keep underscores
    inside a word ("snake_case"). Neighbours are read in the original text, in one pass."""

    def mark_or_name(run: re.Match[str]) -> str:
        if run.group(0)[0] != "_":
            return ""
        before = text[run.start() - 1] if run.start() > 0 else " "
        after = text[run.end()] if run.end() < len(text) else " "
        inside_a_word = _WORD.match(before) is not None and _WORD.match(after) is not None
        return run.group(0) if inside_a_word else ""

    return _INLINE.sub(mark_or_name, text)


def speakable(markdown: str) -> str:
    """The answer as it should sound: no code, citation numbers, link targets or Markdown marks."""
    text = _CODE.sub(" There is a code block here; it is shown on screen. ", markdown[:MAX_TEXT_CHARS])
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("a link", text)
    text = _without_citations(text)
    text = _BLOCK.sub("", text)
    text = _without_inline_marks(text)
    text = text.replace("|", " ")  # table cells; white space is collapsed below
    lines = [line.strip() for line in text.splitlines()]
    # A line without end punctuation (a heading or a list item) is ended so it is read as a sentence.
    joined = " ".join(line if line[-1] in ".!?:;…" else f"{line}." for line in lines if line)
    return " ".join(joined.split())


FIRST_CLAUSE_CHARS = (15, 60)  # a long first sentence is spoken from its first clause in this range
_CLAUSE_END = re.compile(r"[,;:\u2014](?=\s)|\s[\u2013-](?=\s)")


def first_clause(sentence: str) -> int:
    """Where to cut a long first sentence so the voice starts sooner: the last clause end (comma,
    semicolon, colon or dash) within FIRST_CLAUSE_CHARS, or 0 to keep the sentence whole. Only clause
    ends are used, so the pause falls where a speaker would pause anyway."""
    low, high = FIRST_CLAUSE_CHARS
    if len(sentence) <= high:
        return 0
    ends = [m.end() for m in _CLAUSE_END.finditer(sentence, 0, high) if m.end() >= low]
    return ends[-1] if ends else 0


def chunks(text: str, limit: int = MAX_SPEECH_CHARS) -> list[str]:
    """Sentence groups of at most `limit` characters. The first is one sentence, or the first clause of
    a long one, so the first words are made and heard soon (speech starts after it is synthesised)."""
    out: list[str] = []
    for sentence in _SENTENCE.split(text):
        while len(sentence) > limit:  # a very long sentence is split at a comma or space
            cut = max(sentence.rfind(", ", 0, limit), sentence.rfind(" ", 0, limit))
            cut = cut if cut > limit // 2 else limit
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        if not out and (cut := first_clause(sentence)):
            out.extend([sentence[:cut].strip(), sentence[cut:].strip()])
        elif len(out) > 1 and len(out[-1]) + 1 + len(sentence) <= limit:
            out[-1] = f"{out[-1]} {sentence}"
        else:
            out.append(sentence)
    return out


_LATIN = re.compile(r"[A-Za-z]")
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def mostly_latin(text: str) -> bool:
    """Kokoro reads English text only (decision 4); answers in Hindi or Gujarati script are not spoken."""
    letters = _LETTER.findall(text)
    return not letters or len(_LATIN.findall(text)) / len(letters) >= 0.8


_SENTENCE_END = re.compile(r"[.!?…](?=\s)")


def ready_to_speak(text: str, done: bool) -> int:
    """How much of a streaming answer can be spoken now: up to its last sentence end outside code.

    A sentence end needs whitespace after it, so "2." of a half-streamed "2.4" is not taken as one.
    """
    if done:
        return len(text)
    cut = 0
    for m in _SENTENCE_END.finditer(text):
        if text.count("```", 0, m.end()) % 2 == 0:
            cut = m.end()
    return cut
