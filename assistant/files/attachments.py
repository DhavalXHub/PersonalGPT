"""Saving a file dropped into a conversation: a safe name, a size limit, and a supported type."""

import re
from pathlib import Path

from assistant.files.extract import MAX_FILE_BYTES, SUPPORTED

UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)$", re.IGNORECASE)
MAX_STEM = 100


class AttachmentError(ValueError):
    """Shown to the user as it is."""


CONVERSATION_ID = re.compile(r"[0-9a-f]{32}")  # what `new_id` makes


def directory(personal: Path, cid: str) -> Path:
    """Where a conversation's dropped files live. Only an id the app made can name it: on Windows
    `attachments / "C:"` is the C: drive itself, and a restored export could hold any id (row 5.2)."""
    if not CONVERSATION_ID.fullmatch(cid):
        raise ValueError(f"not a conversation id: {cid[:40]!r}")
    return personal / "attachments" / cid


def safe_name(raw: str) -> str:
    """A plain file name: no folders, no characters Windows refuses, no reserved device names."""
    name = re.split(r"[\\/]", raw)[-1]
    name = " ".join(UNSAFE.sub("_", name).split()).lstrip(". ")
    stem, dot, suffix = name.rpartition(".")
    if not dot:
        stem, suffix = name, ""
    stem = stem[:MAX_STEM].rstrip(". ") or "file"
    if RESERVED.match(stem):
        stem = f"_{stem}"
    return f"{stem}.{suffix.lower()}" if suffix else stem


def check_type(name: str) -> None:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        shown = suffix or "files without an extension"
        raise AttachmentError(
            f"PersonalGPT does not read {shown}. It reads text, Markdown, PDF, Word (.docx), web pages, "
            "CSV, JSON and source code."
        )


def unique_path(directory: Path, name: str) -> Path:
    candidate = directory / name
    stem, suffix = candidate.stem, candidate.suffix
    n = 2
    while candidate.exists():
        candidate = directory / f"{stem} ({n}){suffix}"
        n += 1
    return candidate


def too_large(size: int) -> bool:
    return size > MAX_FILE_BYTES


TOO_LARGE = f"The file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB."
