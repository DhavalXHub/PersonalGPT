"""Which folders may be added, and which files inside them may be read.

The app reads only folders the person adds. Links and junctions are listed but never followed, and
files that exist only in the cloud (OneDrive and similar) are listed but never read, because reading
one makes the sync client download it.
"""

import os
import re
import sys
from collections.abc import Iterable, Iterator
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


LOCAL_ONLY = "Only folders on this computer's own drives can be added, not network folders."
_DRIVE_LETTER = re.compile(r"[A-Za-z]:")
_DRIVE_REMOTE = 4  # GetDriveTypeW: a mapped network drive


def on_local_drive(path: Path) -> bool:
    """A path on one of this computer's drives. Network shares are read over the network, where the
    socket guard cannot see, and a device-path prefix ("//?/") would get past the folder checks below."""
    if sys.platform != "win32":  # CI runs on Linux: no drive letters; "//" starts a network path there
        return path.is_absolute() and not str(path).startswith("//")
    if not _DRIVE_LETTER.fullmatch(path.drive):
        return False
    import ctypes

    return int(ctypes.windll.kernel32.GetDriveTypeW(f"{path.drive}\\")) != _DRIVE_REMOTE


def through_link(path: Path) -> bool:
    """Whether the path, or a folder above it, is a link or junction, looked at without following any.
    A folder is stored by its real path, so a link there later means it was replaced (round 6, row 6.5).
    Looked at from the drive down: looking at a folder follows any link above it, so each step is looked
    at only once the steps above it were found not to be links (round 7, row 7.7)."""
    return any(p.is_symlink() or p.is_junction() for p in reversed((path, *path.parents)))


THROUGH_LINK = "That path goes through a link. Type the folder's real path: links are not followed."


def check_place(folder: Path, app_root: Path) -> None:
    """The rules that need only the path: not a whole drive, a system folder or the app's own folder."""
    if folder.parent == folder:
        raise FolderError("A whole drive is too broad. Add the folders you want instead.")
    for system in _system_dirs():
        if folder == system or folder.is_relative_to(system):
            raise FolderError("System and program folders cannot be added.")
    root = app_root.resolve()
    if folder == root or folder.is_relative_to(root) or root.is_relative_to(folder):
        raise FolderError("The app's own folder cannot be added.")


def check_folder(raw: str, app_root: Path) -> Path:
    """The resolved folder, or FolderError with the reason it cannot be added."""
    text = raw.strip().strip('"')
    if not text:
        raise FolderError("Type the full path of a folder, for example D:\\Notes.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        raise FolderError("Use the full path, starting with the drive letter.")
    if not on_local_drive(path):  # checked before resolving, which would already contact a share
        raise FolderError(LOCAL_ONLY)
    if through_link(path):  # a link's target can be a network path: resolving it would contact that host
        raise FolderError(THROUGH_LINK)
    try:
        folder = path.resolve(strict=True)
    except OSError:
        raise FolderError(
            "That folder does not exist. Check the spelling, or copy the path from File Explorer."
        ) from None
    if not on_local_drive(folder):  # a link can lead to a network folder
        raise FolderError(LOCAL_ONLY)
    if not folder.is_dir():
        raise FolderError("That is a file, not a folder. Add the folder that holds it.")
    check_place(folder, app_root)
    return folder


def overlap(folder: Path, added: Iterable[Path]) -> str | None:
    """Why `folder` cannot join folders already added: one inside another shares their files, and each
    file is indexed once."""
    for other in added:
        if folder != other and folder.is_relative_to(other):
            return f"That folder is inside {other}, which is already added, so its files are read already."
        if folder != other and other.is_relative_to(folder):
            return f"That folder holds {other}, which is already added. Remove that one, then add this one."
    return None


def within(folder: Path, candidate: Path) -> Path | None:
    """`candidate` made absolute, if its text alone puts it inside `folder` on a local drive, else None.
    Checked before anything touches the path: resolving a network path (//host/share) makes Windows
    contact that host, and send it the person's sign-in, where the socket guard cannot see."""
    lexical = Path(os.path.abspath(candidate))  # noqa: PTH100  (removes ".." without reading the disk; resolve() would read it)
    return lexical if lexical.is_relative_to(folder) and on_local_drive(lexical) else None


def inside(folder: Path, candidate: Path) -> Path | None:
    """The file's real path if it lies inside `folder` (already resolved), else None. A link or junction
    anywhere on the way is refused before anything follows it: its target could be a network path, and
    following it would contact that host (round 5, row 5.1). Each step is looked at without following
    it, and only after the steps before it were found not to be links."""
    lexical = within(folder, candidate)
    if lexical is None:
        return None
    step = folder
    for part in lexical.relative_to(folder).parts:
        step = step / part
        if step.is_symlink() or step.is_junction() or _online_only(step):
            return None
    try:
        real = lexical.resolve(strict=True)
    except OSError:
        return None
    return real if real.is_relative_to(folder) and real.is_file() else None


LINK_NOT_FOLLOWED = "a link (links are not followed)"
ONLINE_ONLY = "online only (not downloaded, and not read)"
# FILE_ATTRIBUTE_OFFLINE, RECALL_ON_OPEN and RECALL_ON_DATA_ACCESS: a cloud placeholder (OneDrive and
# similar). Opening or reading one makes the sync client download it: a connection the app caused, out
# of the socket guard's sight, and gigabytes written to the drive (round 6, row 6.2).
_RECALL = 0x1000 | 0x40000 | 0x400000


def _attributes_say_online_only(st: os.stat_result) -> bool:
    return bool(getattr(st, "st_file_attributes", 0) & _RECALL)  # Windows only; 0 elsewhere


def _online_only(path: Path) -> bool:
    try:
        return _attributes_say_online_only(path.lstat())  # lstat reads the entry, never the contents
    except OSError:
        return False


def _is_link(entry: os.DirEntry[str]) -> bool:
    return entry.is_symlink() or entry.is_junction()


def _entry_online_only(entry: os.DirEntry[str]) -> bool:
    try:
        return _attributes_say_online_only(entry.stat(follow_symlinks=False))  # from the listing itself
    except OSError:
        return False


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
            if _is_link(entry):
                yield path, LINK_NOT_FOLLOWED  # nothing reads, stats or resolves a link (row 5.1)
                continue
            if _entry_online_only(entry):
                yield path, ONLINE_ONLY  # a folder of these is not listed either: that fetches it too
                continue
            if entry.is_dir(follow_symlinks=False):
                if entry.name.lower() not in SKIP_DIRS and not entry.name.startswith("."):
                    stack.append(path)
                continue
            if entry.name.startswith("~$"):
                continue  # Office lock files
            if path.suffix.lower() not in SUPPORTED:
                yield path, "type not read"
            elif inside(folder, path) is None:
                yield path, "could not be opened"  # gone since it was listed, or not a regular file
            else:
                yield path, None
