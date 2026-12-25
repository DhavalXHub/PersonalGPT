"""Rules about our own source that a unit test of behaviour would not catch."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("assistant", "evals", "forge", "scripts")


def model_loads() -> list[tuple[str, int, ast.Call]]:
    """Every `<Something>Model<...>.from_pretrained(...)` call (tokenizers and processors load no code)."""
    found = []
    for package in PACKAGES:
        for path in sorted((ROOT / package).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "from_pretrained"
                    and isinstance(node.func.value, ast.Name)
                    and ("Model" in node.func.value.id or "ForConditionalGeneration" in node.func.value.id)
                ):
                    found.append((path.relative_to(ROOT).as_posix(), node.lineno, node))
    return found


def keyword(call: ast.Call, name: str) -> object:
    for kw in call.keywords:
        if kw.arg == name and isinstance(kw.value, ast.Constant):
            return kw.value.value
    return None


def test_model_loads_stay_on_this_laptop_and_fetch_no_code() -> None:
    loads = model_loads()
    assert loads, "expected to find the Whisper and style-tuning model loads"
    for where, line, call in loads:
        assert keyword(call, "local_files_only") is True, f"{where}:{line} may download"
        assert keyword(call, "use_kernels") is False, f"{where}:{line} may fetch and run Hub kernel code"
        assert keyword(call, "use_safetensors") is True, f"{where}:{line} may load a pickle"


def test_downloads_take_only_https_from_the_approved_hosts(tmp_path: Path) -> None:
    """scripts/download.py refuses other schemes (file:, http:) and hosts before it opens anything."""
    import pytest

    from scripts.download import VerifyError, fetch

    for url in (
        "file:///C:/Windows/win.ini",
        "http://huggingface.co/x.gguf",
        "https://example.com/x.gguf",
        "ftp://github.com/x",
    ):
        with pytest.raises(VerifyError):
            fetch(url, tmp_path / "x.gguf", 1)
    assert not list(tmp_path.iterdir())
