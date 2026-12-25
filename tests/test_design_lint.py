"""The design lint finds each banned pattern, and the real interface has none."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("design_lint", ROOT / "scripts" / "design_lint.py")
assert spec is not None and spec.loader is not None
design_lint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(design_lint)


@pytest.mark.parametrize(
    ("rule", "line"),
    [
        ("gradient", '<div className="bg-linear-to-r from-accent to-ink" />'),
        ("glass", '<div className="backdrop-blur-md" />'),
        ("gradient text", '<h1 className="bg-clip-text text-transparent">Hi</h1>'),
        ("glow", '<div className="shadow-[0_0_24px_var(--accent)]" />'),
        ("emoji", "<p>Ready \u2728</p>"),
        ("hype word", "<p>A seamless way to chat</p>"),
        ("hype word", "<p>Unlock your notes</p>"),
        ("hype word", "<p>An AI-powered assistant</p>"),
        ("raw colour", '<p style={{ color: "#ff0066" }}>x</p>'),
        ("font outside tokens", 'const s = { fontFamily: "x" }; // font-family: Inter'),
    ],
)
def test_each_rule_fires(tmp_path: Path, rule: str, line: str) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "styles.css").write_text(":root { --ink: oklch(0.2 0 0); }\n", encoding="utf-8")
    (tmp_path / "src" / "Bad.tsx").write_text(line + "\n", encoding="utf-8")
    rules = {f.rule for f in design_lint.lint(tmp_path)}
    assert rule in rules


def test_tokens_file_may_define_colours(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "styles.css").write_text(":root { --ink: oklch(0.2 0 0); }\n", encoding="utf-8")
    assert design_lint.lint(tmp_path) == []


def test_the_interface_is_clean() -> None:
    found = design_lint.lint(ROOT / "web")
    assert found == [], "\n".join(str(f) for f in found)
