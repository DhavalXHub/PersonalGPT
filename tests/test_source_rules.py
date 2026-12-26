"""Rules about our own source that a unit test of behaviour would not catch."""

import ast
import re
from pathlib import Path
from typing import Any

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


def test_a_download_redirected_away_from_https_is_refused(tmp_path: Path, monkeypatch: Any) -> None:
    import io
    import urllib.request

    import pytest

    from scripts.download import VerifyError, fetch

    class Redirected(io.BytesIO):
        status = 200

        def geturl(self) -> str:
            return "http://cdn.example/x.gguf"

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Redirected(b"model"))
    with pytest.raises(VerifyError, match="not https"):
        fetch("https://huggingface.co/x.gguf", tmp_path / "x.gguf", 5)
    assert not (tmp_path / "x.gguf").exists()


def test_every_evaluation_and_training_entry_point_refuses_the_network() -> None:
    """The socket guard was once installed in only two evaluations (Phase 10 review, M3)."""
    entry_points = [
        "assistant/__main__.py", "evals/gpu_job.py", "evals/runtime.py", "evals/shortlist.py",
        "evals/speech_eval.py", "evals/style_eval.py", "forge/train.py", "forge/hellaswag.py",
        "assistant/style_train.py", "evals/memory_match.py",
    ]  # fmt: skip
    for name in entry_points:
        assert "netguard.install()" in (ROOT / name).read_text(encoding="utf-8"), name
    runner = (ROOT / "scripts" / "eval.ps1").read_text(encoding="utf-8")
    direct = set(re.findall(r"Step '[^']+' \(?@\('-m', '([\w.]+)'", runner))
    wrapped = {m.replace(".", "/") + ".py" for m in direct}
    assert wrapped <= {*entry_points, "forge/report.py", "forge/ablations.py", "forge/scaling.py"}, wrapped
