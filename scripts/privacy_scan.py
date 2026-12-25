"""Search tracked files and the full git history for personal details.

    python scripts/privacy_scan.py             # tracked files and every commit (check.ps1, Phase 12)
    python scripts/privacy_scan.py --unpushed  # tracked files and commits not yet on GitHub (push.ps1)

Patterns come from this machine (home folder, account name) and from the untracked file
personal/scan-patterns.txt, one per line, so the patterns themselves never enter git.
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def patterns() -> list[re.Pattern[str]]:
    found: list[str] = []
    home = os.environ.get("USERPROFILE") or str(Path.home())
    found += [re.escape(home), re.escape(home.replace("\\", "/"))]
    user = os.environ.get("USERNAME")
    if user:
        # The public GitHub account name (user + "XHub") is allowed; the bare name is not.
        found.append(rf"\b{re.escape(user)}\b(?!XHub)")
    extra = ROOT / "personal" / "scan-patterns.txt"
    if extra.exists():
        found += [re.escape(line.strip()) for line in extra.read_text().splitlines() if line.strip()]
    return [re.compile(p, re.IGNORECASE) for p in found]


def scan_text(label: str, text: str, pats: list[re.Pattern[str]]) -> list[str]:
    hits: list[str] = []
    for number, line in enumerate(text.split("\n"), 1):  # as git and editors count lines
        if any(p.search(line) for p in pats):
            hits.append(f"{label}:{number}")
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--unpushed", action="store_true", help="only commits that no remote has yet")
    args = parser.parse_args()
    pats = patterns()
    hits: list[str] = []
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for name in files.splitlines():
        path = ROOT / name
        if path.is_file():
            hits += scan_text(name, path.read_text(errors="replace"), pats)
    revs = ["HEAD", "--not", "--remotes"] if args.unpushed else ["--all"]
    history = subprocess.run(
        ["git", "log", *revs, "-p", "--format=commit %H%n%an <%ae>%n%cn <%ce>%n%s%n%b"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    ).stdout
    hits += scan_text("history", history, pats)
    for hit in hits:
        print(f"personal detail found at {hit}", file=sys.stderr)
    scope = "unpushed commits" if args.unpushed else "history"
    print(f"privacy scan: {len(hits)} hit(s) across tracked files and {scope}")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
