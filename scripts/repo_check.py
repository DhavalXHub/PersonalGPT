"""Fail if git tracks a file over 5 MB, anything from a private or large folder, or a model file."""

import subprocess
import sys
from pathlib import Path

MAX_BYTES = 5 * 1024 * 1024
FORBIDDEN_DIRS = ("models/", "datasets/", "runs/", "personal/", ".cache/", ".verify/")
FORBIDDEN_SUFFIXES = (".gguf", ".safetensors", ".pt", ".pth", ".bin", ".parquet", ".npy")


def tracked_files(root: Path, staged: bool) -> list[str]:
    args = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"] if staged else ["git", "ls-files"]
    out = subprocess.run(args, cwd=root, capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def problems(root: Path, files: list[str]) -> list[str]:
    found: list[str] = []
    for name in files:
        posix = name.replace("\\", "/")
        if posix.startswith(FORBIDDEN_DIRS):
            found.append(f"{posix}: inside a folder that must stay out of git")
        if posix.lower().endswith(FORBIDDEN_SUFFIXES):
            found.append(f"{posix}: model or data file")
        path = root / posix
        if path.is_file() and path.stat().st_size > MAX_BYTES:
            found.append(f"{posix}: {path.stat().st_size / 1e6:.1f} MB is over the 5 MB limit")
    return found


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    found = problems(root, tracked_files(root, staged="--staged" in sys.argv))
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
