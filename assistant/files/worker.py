"""Read one file in a separate process, with a time limit and a memory cap.

The backend calls `extract_isolated`, which starts `python -m assistant.files.worker`, sends the
path on stdin and reads JSON from stdout. A file that crashes the parser, loops, or tries to use a
lot of memory costs only this short-lived process.
"""

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assistant.files.extract import MAX_CHARS, ExtractError, Section, extract
from assistant.winjob import KillOnCloseJob

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_S = 60.0
MEMORY_LIMIT = 768 * 1024 * 1024


@dataclass
class Extracted:
    sections: list[Section] = field(default_factory=list[Section])
    warnings: list[str] = field(default_factory=list[str])
    error: str | None = None


def extract_isolated(path: Path, timeout_s: float = TIMEOUT_S, max_chars: int = MAX_CHARS) -> Extracted:
    request = json.dumps({"path": str(path), "max_chars": max_chars})
    job = KillOnCloseJob(memory_limit_bytes=MEMORY_LIMIT)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "assistant.files.worker"],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        job.assign(proc)
        try:
            out, _ = proc.communicate(request.encode(), timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return Extracted(error=f"reading took longer than {timeout_s:.0f} s")
    finally:
        job.close()
    if proc.returncode != 0 or not out:
        return Extracted(error="the reader stopped unexpectedly (the file may be damaged or too large)")
    data: dict[str, Any] = json.loads(out)
    if data.get("error"):
        return Extracted(error=str(data["error"]))
    return Extracted(
        sections=[Section(s["text"], s.get("page"), s.get("heading")) for s in data["sections"]],
        warnings=list(data.get("warnings", [])),
    )


def main() -> None:
    request = json.loads(sys.stdin.read())
    try:
        sections, warnings = extract(Path(request["path"]), int(request.get("max_chars", MAX_CHARS)))
        reply: dict[str, Any] = {"sections": [s.to_json() for s in sections], "warnings": warnings}
    except ExtractError as exc:
        reply = {"error": str(exc)}
    except (OSError, MemoryError, RecursionError) as exc:
        reply = {"error": f"the file could not be read ({type(exc).__name__})"}
    sys.stdout.write(json.dumps(reply))


if __name__ == "__main__":
    main()
