"""Report project disk use and fail if the budget's disk limits are broken."""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT_LIMIT_GB = 70.0
D_FLOOR_GB = 25.0
C_FLOOR_GB = 20.0


def folder_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def main() -> int:
    sizes = {p.name: folder_size(p) / 1e9 for p in sorted(ROOT.iterdir()) if p.is_dir() and p.name != ".git"}
    project = sum(sizes.values())
    d_free = shutil.disk_usage(ROOT).free / 1e9
    c_free = shutil.disk_usage("C:\\").free / 1e9 if sys.platform == "win32" else float("inf")
    for name, gb in sizes.items():
        if gb >= 0.05:
            print(f"  {name:<12} {gb:7.2f} GB")
    print(f"project {project:.1f} GB (limit {PROJECT_LIMIT_GB})")
    print(f"D: free {d_free:.1f} GB, C: free {c_free:.1f} GB")
    problems = []
    if project > PROJECT_LIMIT_GB:
        problems.append("project is over 70 GB")
    if d_free < D_FLOOR_GB:
        problems.append("D: has less than 25 GB free")
    if c_free < C_FLOOR_GB:
        problems.append("C: has less than 20 GB free")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
