"""Which folders may be added, and which files inside them may be read.

The app reads only folders the person adds. Every file is resolved (symbolic links and junctions
included) and must still lie inside the folder it was found in; links that lead elsewhere are
skipped, and linked directories are never entered.
"""

import os
from collections.abc import Iterator
from pathlib import Path

from assistant.files.extract import SUPPORTED

SKIP_DIRS = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "$recycle.bin", "system volume information"}
)


class FolderError(ValueError):
    """Why a folder cannot be added, in words for the person adding it."""


def _system_dirs() -> list[Path]:
    found: list[Path] = []
    for name in ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData", "LOCALAPPDATA", "APPDATA"):
        value = os.environ.get(name)
        if value:
            found.append(Path(value).resolve())
    return found


def check_folder(raw: str, app_root: Path) -> Path:
    """The resolved folder, or FolderError with the reason it cannot be added."""
    text = raw.strip().strip('"')
    if not text:
        raise FolderError("Type the full path of a folder, for example D:\\Notes.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise FolderError("Use the full path, starting with the drive letter.")
    try:
        folder = path.resolve(strict=True)
    except OSError:
        raise FolderError(
            "That folder does not exist. Check the spelling, or copy the path from File Explorer."
        ) from None
    if not folder.is_dir():
        raise FolderError("That is a file, not a folder. Add the folder that holds it.")
    if folder.parent == folder:
        raise FolderError("A whole drive is too broad. Add the folders you want instead.")
    for system in _system_dirs():
        if folder == system or folder.is_relative_to(system):
            raise FolderError("System and program folders cannot be added.")
    root = app_root.resolve()
    if folder == root or folder.is_relative_to(root) or root.is_relative_to(folder):
        raise FolderError("The app's own folder cannot be added.")
    return folder


def inside(folder: Path, candidate: Path) -> Path | None:
    """The file's real path if it lies inside `folder` (already resolved), else None."""
    try:
        real = candidate.resolve(strict=True)
    except OSError:
        return None
    return real if real.is_relative_to(folder) and real.is_file() else None


def _is_link(entry: os.DirEntry[str]) -> bool:
    return entry.is_symlink() or entry.is_junction()


def readable(folder: Path, path: Path) -> bool:
    """Whether `walk` would read this file (already resolved, inside `folder`): the same skip rules
    apply when the model asks for a file by name."""
    parts = path.relative_to(folder).parts
    hidden = any(p.lower() in SKIP_DIRS or p.startswith(".") for p in parts[:-1])
    return not hidden and not path.name.startswith("~$") and path.suffix.lower() in SUPPORTED


def walk(folder: Path) -> Iterator[tuple[Path, str | None]]:
    """Every file under `folder` with None if it can be read, or the reason it is skipped."""
    stack = [folder]
    while stack:
        current = stack.pop()
        try:
            entries = sorted(os.scandir(current), key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False) or (entry.is_junction() and not entry.is_symlink()):
                if (
                    not _is_link(entry)
                    and entry.name.lower() not in SKIP_DIRS
                    and not entry.name.startswith(".")
                ):
                    stack.append(path)
                continue
            if entry.name.startswith("~$"):
                continue  # Office lock files
            if path.suffix.lower() not in SUPPORTED:
                yield path, "type not read"
            elif inside(folder, path) is None:
                yield path, "a link that leads outside the folder"
            else:
                yield path, None
