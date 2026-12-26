"""Read files in a separate process, with a time limit per file and a memory cap.

The backend keeps one worker (`python -m assistant.files.worker`) for a scan and sends it one path per
line; the worker answers each with one line of JSON. A file that crashes the parser, loops or tries
to use a lot of memory costs only that process: it is killed and a fresh one reads the next file.
The worker is also replaced after every 100 files, so memory left behind by one file cannot add up.
"""

import json
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from assistant import netguard
from assistant.files.extract import MAX_CHARS, ExtractError, Section, extract
from assistant.winjob import KillOnCloseJob

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_S = 60.0
MEMORY_LIMIT = 768 * 1024 * 1024
RECYCLE_AFTER = 100
CRASHED = "the reader stopped unexpectedly (the file may be damaged or too large)"


NO_LIMITS = "the file reader could not start with its memory limit, so the file was not read"


@dataclass
class Extracted:
    sections: list[Section] = field(default_factory=list[Section])
    warnings: list[str] = field(default_factory=list[str])
    error: str | None = None


def _pump(stream: IO[bytes], lines: "queue.Queue[bytes]") -> None:
    try:
        for line in iter(stream.readline, b""):
            lines.put(line)
    except (OSError, ValueError):  # the pipe was closed while it was read: a stopped worker, as below
        pass
    lines.put(b"")  # end of output: the worker has stopped


class IsolatedReader:
    """One worker process reused for many files. Thread-safe; reads one file at a time."""

    def __init__(
        self, timeout_s: float = TIMEOUT_S, max_chars: int = MAX_CHARS, recycle_after: int = RECYCLE_AFTER
    ) -> None:
        self.timeout_s, self.max_chars, self.recycle_after = timeout_s, max_chars, recycle_after
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._job: KillOnCloseJob | None = None
        self._lines: queue.Queue[bytes] = queue.Queue()
        self._served = 0

    def read(self, path: Path) -> Extracted:
        request = json.dumps({"path": str(path), "max_chars": self.max_chars}).encode() + b"\n"
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or self._served >= self.recycle_after:
                try:
                    self._start()
                except OSError:
                    return Extracted(error=NO_LIMITS)
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(request)
                self._proc.stdin.flush()
                line = self._lines.get(timeout=self.timeout_s)
            except queue.Empty:
                self._stop()
                return Extracted(error=f"reading took longer than {self.timeout_s:.0f} s")
            except OSError:
                line = b""
            if not line:
                self._stop()
                return Extracted(error=CRASHED)
            self._served += 1
        return _extracted(json.loads(line))

    def close(self) -> None:
        with self._lock:
            self._stop()

    def __enter__(self) -> "IsolatedReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _start(self) -> None:
        self._stop()
        job = KillOnCloseJob(memory_limit_bytes=MEMORY_LIMIT)
        proc = subprocess.Popen(
            [sys.executable, "-m", "assistant.files.worker"],
            cwd=ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            job.assign(proc)  # the memory cap and kill-on-close come from the job
        except OSError:
            proc.kill()  # never leave a reader running without its limits
            proc.wait()
            raise
        assert proc.stdout is not None
        self._lines = queue.Queue()
        threading.Thread(target=_pump, args=(proc.stdout, self._lines), daemon=True).start()
        self._proc, self._job, self._served = proc, job, 0

    def _stop(self) -> None:
        proc, job = self._proc, self._job
        self._proc = self._job = None
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    stream.close()
        if job is not None:
            job.close()


def extract_isolated(path: Path, timeout_s: float = TIMEOUT_S, max_chars: int = MAX_CHARS) -> Extracted:
    """Read a single file in its own worker."""
    with IsolatedReader(timeout_s, max_chars) as reader:
        return reader.read(path)


def _extracted(data: dict[str, Any]) -> Extracted:
    refused = data.get("refused", 0)
    if isinstance(refused, int):  # the reader's own guard refused these while reading (round 7, row 7.9)
        netguard.add_refused(refused)
    if data.get("error"):
        return Extracted(error=str(data["error"]))
    return Extracted(
        sections=[Section(s["text"], s.get("page"), s.get("heading")) for s in data["sections"]],
        warnings=list(data.get("warnings", [])),
    )


def _read(request: dict[str, Any]) -> dict[str, Any]:
    try:
        sections, warnings = extract(Path(request["path"]), int(request.get("max_chars", MAX_CHARS)))
        return {"sections": [s.to_json() for s in sections], "warnings": warnings}
    except ExtractError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001  (a broken file must not stop the files after it)
        return {"error": f"the file could not be read ({type(exc).__name__})"}


def main() -> None:
    netguard.install()  # a parser reading an untrusted file must not reach the network either
    reported = 0
    for raw in sys.stdin.buffer:
        if raw.strip():
            reply = _read(json.loads(raw))
            # What the guard refused while reading this file, for the Privacy page's count (row 7.9).
            now = netguard.refused()
            reply["refused"], reported = now - reported, now
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
