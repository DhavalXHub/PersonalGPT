"""The privacy scan reports lines that `git log` and an editor can find."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("privacy_scan", ROOT / "scripts" / "privacy_scan.py")
assert spec is not None and spec.loader is not None
privacy_scan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(privacy_scan)


def test_line_numbers_count_newlines_only() -> None:
    # A form feed inside a diff once shifted every later line number (str.splitlines splits on it).
    text = "commit 1\npage one\x0cpage two\nAda Example <ada@example.invalid>\n"
    hits = privacy_scan.scan_text("history", text, [re.compile(r"ada@example\.invalid")])
    assert hits == ["history:3"]


def test_only_an_accepted_line_as_a_whole_is_passed_over() -> None:
    """Round 8 (audit 8.14): a merge committer line GitHub wrote is accepted, and nothing more."""
    line = "Ada Example <1+ada@users.noreply.invalid>"
    text = f"commit 1\n{line}\nAda Example wrote this in a diff\n{line} and more\n"
    pats = [re.compile(r"Ada Example")]
    assert privacy_scan.scan_text("history", text, pats, frozenset({line})) == ["history:3", "history:4"]


def test_a_worktree_reads_the_patterns_of_its_main_checkout() -> None:
    """Round 8 (audit 8.14): scans run from a git worktree had no personal/ folder and missed its patterns."""
    main = privacy_scan.main_checkout()
    assert (main / ".git").is_dir()
    assert main == ROOT or (ROOT / ".git").is_file()  # the checkout itself, or a worktree of it
