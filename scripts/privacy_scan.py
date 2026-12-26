"""Search tracked files and the full git history for personal details.

    python scripts/privacy_scan.py             # tracked files and every commit (check.ps1, Phase 12)
    python scripts/privacy_scan.py --unpushed  # tracked files and commits not yet on GitHub (push.ps1)
    python scripts/privacy_scan.py --range origin/main..HEAD  # a pull request's commits (merge.ps1)

Patterns come from this machine (home folder, account name) and from the untracked file
personal/scan-patterns.txt, one per line, so the patterns themselves never enter git. Lines accepted
as they stand, such as a merge committer line GitHub wrote that main cannot lose, go whole in the
untracked file personal/scan-allowed.txt, one per line. Both are read from the main checkout, so a scan
run from a git worktree uses them too (round 8, audit 8.14).
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main_checkout() -> Path:
    """The main checkout: ROOT itself, or the checkout a git worktree at ROOT belongs to."""
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return Path(common).parent


def personal_lines(name: str) -> list[str]:
    path = main_checkout() / "personal" / name
    return [line.strip() for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def patterns() -> list[re.Pattern[str]]:
    found: list[str] = []
    home = os.environ.get("USERPROFILE") or str(Path.home())
    found += [re.escape(home), re.escape(home.replace("\\", "/"))]
    user = os.environ.get("USERNAME")
    if user:
        # The public GitHub account name (user + "XHub") is allowed; the bare name is not.
        found.append(rf"\b{re.escape(user)}\b(?!XHub)")
    found += [re.escape(line) for line in personal_lines("scan-patterns.txt")]
    return [re.compile(p, re.IGNORECASE) for p in found]


def scan_text(
    label: str, text: str, pats: list[re.Pattern[str]], allowed: frozenset[str] = frozenset()
) -> list[str]:
    hits: list[str] = []
    for number, line in enumerate(text.split("\n"), 1):  # as git and editors count lines
        if line.strip() not in allowed and any(p.search(line) for p in pats):
            hits.append(f"{label}:{number}")
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--unpushed", action="store_true", help="only commits that no remote has yet")
    which.add_argument("--range", help="only the commits in this range, such as origin/main..HEAD")
    args = parser.parse_args()
    pats = patterns()
    allowed = frozenset(personal_lines("scan-allowed.txt"))
    hits: list[str] = []
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    for name in files.splitlines():
        path = ROOT / name
        if path.is_file():
            hits += scan_text(name, path.read_text(errors="replace"), pats)
    revs = ["HEAD", "--not", "--remotes"] if args.unpushed else [args.range] if args.range else ["--all"]
    history = subprocess.run(
        ["git", "log", *revs, "-p", "--format=commit %H%n%an <%ae>%n%cn <%ce>%n%s%n%b"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    ).stdout
    hits += scan_text("history", history, pats, allowed)
    for hit in hits:
        print(f"personal detail found at {hit}", file=sys.stderr)
    scope = "unpushed commits" if args.unpushed else f"commits {args.range}" if args.range else "history"
    mine, kept = len(personal_lines("scan-patterns.txt")), len(allowed)
    extra = f"; {mine} pattern(s) and {kept} accepted line(s) from personal/" if mine or kept else ""
    print(f"privacy scan: {len(hits)} hit(s) across tracked files and {scope}{extra}")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
