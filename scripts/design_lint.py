"""Check the interface for the patterns section 11 bans: gradients, glass, glow, gradient text,
emoji, hype words, colours and fonts outside the design tokens.

Run: python scripts/design_lint.py [web-root]   (exit 1 when anything is found)
"""

import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKENS_FILE = "src/styles.css"  # the one place colours and fonts are defined

HYPE = (
    "seamless",
    "revolutionary",
    "blazing",
    "supercharge",
    "effortless",
    "unleash",
    "cutting-edge",
    "next-gen",
    "game-chang",
    "lightning-fast",
    "magical",
    "delightful",
    "world-class",
    "unlock",
    "ai-powered",
    "ai powered",
)

RULES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "gradient",
        re.compile(r"(linear|radial|conic)-gradient|bg-gradient|bg-linear-|bg-radial-|bg-conic-"),
        "all",
    ),
    # A declaration or class, not Tailwind's list of properties that `transition` animates.
    ("glass", re.compile(r"backdrop-filter\s*:|backdrop-blur"), "all"),
    ("gradient text", re.compile(r"bg-clip-text|background-clip:\s*text"), "all"),
    ("glow", re.compile(r"text-shadow(\s*:|-)|drop-shadow-\[|shadow-\[0_0_|shadow-accent"), "all"),
    ("emoji", re.compile("[\U0001f300-\U0001faff\u2600-\u27bf\u2b50\u2b55]"), "source"),
    ("hype word", re.compile(r"\b(" + "|".join(re.escape(w) for w in HYPE) + r")", re.IGNORECASE), "source"),
    ("raw colour", re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(rgb|rgba|hsl|hsla|oklch)\("), "outside-tokens"),
    ("font outside tokens", re.compile(r"font-family|@fontsource/(?!ibm-plex)"), "outside-tokens"),
]


@dataclass(frozen=True)
class Finding:
    rule: str
    path: Path
    line: int
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.text.strip()[:100]}"


def _files(web: Path) -> Iterator[tuple[Path, str]]:
    for path in sorted((web / "src").rglob("*")):
        if path.suffix in {".ts", ".tsx", ".css"} and ".test." not in path.name:
            yield path, "source"
    if (web / "index.html").exists():
        yield web / "index.html", "source"
    for path in sorted((web / "dist" / "assets").glob("*.css")):
        yield path, "built"


def lint(web: Path) -> list[Finding]:
    found: list[Finding] = []
    tokens = (web / TOKENS_FILE).resolve()
    for path, kind in _files(web):
        text = path.read_text(encoding="utf-8")
        for name, pattern, scope in RULES:
            if scope == "source" and kind != "source":
                continue
            if scope == "outside-tokens" and (kind != "source" or path.resolve() == tokens):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    found.append(Finding(name, path.relative_to(web), number, line))
    return found


def main() -> int:
    web = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "web"
    found = lint(web)
    for f in found:
        print(f)
    print(f"design lint: {len(found)} finding(s)")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
