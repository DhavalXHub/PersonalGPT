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
