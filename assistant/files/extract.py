"""Turn one file into plain-text sections with page and heading, for indexing and citation.

Runs inside the isolated worker (`assistant.files.worker`), never in the backend process, because
the files are the user's and may be malformed or hostile. Nothing here executes file content.
"""

import html.parser
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_CHARS = 5_000_000
MAX_PDF_PAGES = 3000
MAX_DOCX_XML_BYTES = 64 * 1024 * 1024

_TEXT_SUFFIXES = (
    "txt md markdown rst csv tsv json log yaml yml toml ini cfg tex org "
    "py js ts tsx jsx java c h cpp hpp cs go rs rb php sh ps1 sql r kt swift"
)
TEXT_TYPES = frozenset(f".{s}" for s in _TEXT_SUFFIXES.split(" "))
HTML_TYPES = frozenset({".html", ".htm"})
SUPPORTED = TEXT_TYPES | HTML_TYPES | {".pdf", ".docx"}
MARKDOWN = frozenset({".md", ".markdown"})
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class ExtractError(Exception):
    """A reason the file cannot be read, written for the person who owns it."""


@dataclass(frozen=True)
class Section:
    text: str
    page: int | None = None
    heading: str | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def extract(path: Path, max_chars: int = MAX_CHARS) -> tuple[list[Section], list[str]]:
    """Sections of readable text, and warnings (for example, text cut at the size limit)."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ExtractError(f"{suffix or 'files without an extension'} files are not read")
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ExtractError(f"larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    if suffix == ".pdf":
        sections = _pdf(path)
    elif suffix == ".docx":
        sections = _docx(path)
    else:
        text = decode(path.read_bytes())
        sections = (
            _html(text)
            if suffix in HTML_TYPES
            else _markdown(text)
            if suffix in MARKDOWN
            else [Section(text)]
        )
    return _limit([s for s in sections if s.text.strip()], max_chars)


def decode(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if b"\x00" in data[:8192]:
        raise ExtractError("looks like a binary file")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _limit(sections: list[Section], max_chars: int) -> tuple[list[Section], list[str]]:
    out: list[Section] = []
    used = 0
    for s in sections:
        if used + len(s.text) > max_chars:
            room = max_chars - used
            if room > 0:
                out.append(Section(s.text[:room], s.page, s.heading))
            return out, [f"only the first {max_chars:,} characters were read"]
        out.append(s)
        used += len(s.text)
    return out, []


HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
HEADING_SEP = " / "
# Raise when a change here changes what is stored for a file: at the next start every file is read again.
# 2: headings are paths (row 4.18).
READER_VERSION = 2


def heading_path(stack: list[tuple[int, str]], level: int, text: str) -> str:
    """The new heading under the ones above it, like "Plot 7 journal: 2 March 2026 / Harvest". A passage
    under "Harvest" then says which journal it is from: alone, three weeks' harvests look the same, and
    the model once added them up (round 4, row 4.18). `stack` is updated in place."""
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, text))
    return HEADING_SEP.join(t for _, t in stack)


def _markdown(text: str) -> list[Section]:
    """One section per heading, so a citation can name the heading it sits under."""
    sections: list[Section] = []
    heading: str | None = None
    stack: list[tuple[int, str]] = []
    lines: list[str] = []
    fence = False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fence = not fence
        match = None if fence else HEADING.match(line.rstrip("\r\n"))
        if match:
            if "".join(lines).strip():
                sections.append(Section("".join(lines).strip("\n"), None, heading))
            heading, lines = heading_path(stack, len(match.group(1)), match.group(2)), [line]
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append(Section("".join(lines).strip("\n"), None, heading))
    return sections


class _HtmlText(html.parser.HTMLParser):
    SKIP = frozenset({"script", "style", "noscript", "template", "svg", "head"})
    BLOCK = frozenset(
        {"p", "div", "br", "li", "tr", "section", "article", "h1", "h2", "h3", "h4", "pre", "blockquote"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: list[Section] = []
        self.heading: str | None = None
        self.stack: list[tuple[int, str]] = []
        self.parts: list[str] = []
        self.skip = 0
        self.in_heading: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # noqa: ARG002
        if tag in self.SKIP:
            self.skip += 1
        elif tag in {"h1", "h2", "h3"} and not self.skip:
            self.flush()
            self.in_heading = []
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag in {"h1", "h2", "h3"} and self.in_heading is not None:
            text = " ".join("".join(self.in_heading).split())
            self.heading = heading_path(self.stack, int(tag[1]), text) if text else self.heading
            self.in_heading = None
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip:
            return
        if self.in_heading is not None:
            self.in_heading.append(data)
        self.parts.append(data)

    def flush(self) -> None:
        text = re.sub(r"\n\s*\n\s*", "\n\n", "".join(self.parts)).strip()
        if text:
            self.sections.append(Section(text, None, self.heading))
        self.parts = []


def _html(text: str) -> list[Section]:
    parser = _HtmlText()
    parser.feed(text)
    parser.close()
    parser.flush()
    return parser.sections


def _pdf(path: Path) -> list[Section]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(path, strict=False)
        if reader.is_encrypted:
            raise ExtractError("the PDF is password-protected")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ExtractError(f"more than {MAX_PDF_PAGES:,} pages")
        sections = [Section(page.extract_text() or "", number) for number, page in enumerate(reader.pages, 1)]
    except (PdfReadError, ValueError, KeyError, TypeError) as exc:
        raise ExtractError(f"the PDF could not be read ({type(exc).__name__})") from None
    if not any(s.text.strip() for s in sections):
        raise ExtractError("the PDF has no text layer (scanned pages are not read)")
    return sections


def _docx(path: Path) -> list[Section]:
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_DOCX_XML_BYTES:
                raise ExtractError("the document's text part is too large")
            # A real .docx has no DTD, so any DTD or entity declaration is refused outright.
            root = fromstring(archive.read(info), forbid_dtd=True)
    except (zipfile.BadZipFile, KeyError):
        raise ExtractError("not a valid .docx file") from None
    except (ParseError, DefusedXmlException):
        raise ExtractError("the document's XML could not be read safely") from None
    sections: list[Section] = []
    heading: str | None = None
    stack: list[tuple[int, str]] = []
    lines: list[str] = []
    for para in root.iter(f"{W}p"):
        text = "".join(t.text or "" for t in para.iter(f"{W}t"))
        style = para.find(f"{W}pPr/{W}pStyle")
        name = (style.get(f"{W}val") or "").lower() if style is not None else ""
        if name.startswith(("heading", "title")) and text.strip():
            if "\n".join(lines).strip():
                sections.append(Section("\n".join(lines).strip(), None, heading))
            digits = "".join(ch for ch in name if ch.isdigit())
            level = 0 if name.startswith("title") else int(digits) if digits else 1
            heading, lines = heading_path(stack, level, text.strip()), [text]
        else:
            lines.append(text)
    if "\n".join(lines).strip():
        sections.append(Section("\n".join(lines).strip(), None, heading))
    return sections
