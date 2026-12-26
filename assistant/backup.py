"""Export everything the app keeps to one zip, restore from it, and delete everything (section 6H).

What the app keeps: the SQLite database (chats, memories, notes, to-dos, settings, personas and the
file index), images sent in chats (`uploads/`), files dropped into chats (`attachments/`) and the
style-tuning result and adapter (`style/`). Your own folders, such as `personal/writing` or folders
added to My files, are never put in the zip and never deleted: they stay where they are.

A restore accepts only the names an export writes, refuses links, absolute or parent paths and
archives that expand far beyond their size, and checks the database before anything is replaced.
"""

import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from assistant.db import MIGRATIONS, Database
from assistant.files import attachments
from assistant.files.paths import FolderError, check_folder, check_place, on_local_drive, overlap, within

FORMAT = 1
DIRS = ("uploads", "attachments", "style")
STYLE_FILES = ("result.json", "adapter.gguf", "table.md")
MAX_MEMBERS = 100_000
MAX_TOTAL_BYTES = 8 * 1024**3
MAX_RATIO = 200  # a member may expand at most 200 times (text compresses well; bombs expand far more)
REQUIRED_TABLES = {"conversations", "messages", "memories", "settings", "personas", "folders"}
_NAME = re.compile(
    r"^(?:manifest\.json|personalgpt\.db"
    r"|uploads/[0-9a-f]{32}\.(?:png|jpg|gif|webp)"
    r"|attachments/[A-Za-z0-9_-]{1,64}/[^\\:*?\"<>|]{1,400}"
    r"|style/(?:result\.json|adapter\.gguf|table\.md))$"
)
FILES_IN_FOLDERS = "SELECT f.path, d.path FROM files f JOIN folders d ON d.id = f.folder_id"
# Deleting children before parents keeps foreign keys happy; tables added later are wiped at the end.
DELETE_ORDER = ["pending_actions", "todos", "notes", "memories", "chunks", "sections", "files", "folders",
                "messages", "conversations", "personas", "settings"]  # fmt: skip


class BackupError(ValueError):
    pass


def counts(db: Database) -> dict[str, int]:
    return {
        t: int((db.one(f"SELECT COUNT(*) AS n FROM {t}") or {"n": 0})["n"])  # noqa: S608  (fixed names)
        for t in ("conversations", "messages", "memories", "notes", "todos", "personas", "folders")
    }


def _files(personal: Path) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for name in ("uploads", "attachments"):
        base = personal / name
        if base.is_dir():
            out += [
                (p, f"{name}/{p.relative_to(base).as_posix()}")
                for p in sorted(base.rglob("*"))
                if p.is_file()
            ]
    out += [(personal / "style" / f, f"style/{f}") for f in STYLE_FILES if (personal / "style" / f).is_file()]
    return out


def export_zip(db: Database, personal: Path, out: Path) -> dict[str, Any]:
    """Write everything to `out`. The database is copied with SQLite's backup API, so it is consistent."""
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        snapshot = Path(tmp) / "personalgpt.db"
        db.backup_to(snapshot)
        manifest = {"format": FORMAT, "created": time.time(), "schema": len(MIGRATIONS), "counts": counts(db)}
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("manifest.json", json.dumps(manifest, indent=1))
            z.write(snapshot, "personalgpt.db")
            for path, name in _files(personal):
                z.write(path, name)
    return manifest


def _check_members(z: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = z.infolist()
    if len(members) > MAX_MEMBERS:
        raise BackupError("This archive has too many files to be a PersonalGPT export.")
    total = 0
    for m in members:
        if m.is_dir():
            continue
        name = m.filename
        if not _NAME.match(name) or ".." in name.split("/") or name.startswith("/"):
            raise BackupError(f"This is not a PersonalGPT export: it contains {name[:80]!r}.")
        if (m.external_attr >> 16) & 0o170000 == 0o120000:
            raise BackupError("This archive contains a link, which an export never does.")
        if m.compress_size and m.file_size / m.compress_size > MAX_RATIO and m.file_size > 1_000_000:
            raise BackupError("This archive expands far beyond its size, so it was not opened.")
        total += m.file_size
    if total > MAX_TOTAL_BYTES:
        raise BackupError("This archive would take more than 8 GB, so it was not opened.")
    names = {m.filename for m in members}
    if "manifest.json" not in names or "personalgpt.db" not in names:
        raise BackupError("This is not a PersonalGPT export: the manifest or the database is missing.")
    return [m for m in members if not m.is_dir()]


def _check_database(path: Path, app_root: Path, own: tuple[Path, Path]) -> None:
    if path.read_bytes()[:16] != b"SQLite format 3\x00":
        raise BackupError("The database in this archive is not an SQLite database.")
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise BackupError("The database in this archive is damaged.")
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        columns = {r[1] for r in conn.execute("PRAGMA table_info(folders)")}
        query = "SELECT path, kind FROM folders" if "kind" in columns else "SELECT path, 'user' FROM folders"
        folders = [(str(r[0]), str(r[1])) for r in conn.execute(query)] if "folders" in tables else []
        files = (
            [(str(r[0]), str(r[1])) for r in conn.execute(FILES_IN_FOLDERS)]
            if {"files", "folders"} <= tables
            else []
        )
        has_conversations = "conversations" in tables
        conversation_ids = (
            [str(r[0]) for r in conn.execute("SELECT id FROM conversations")] if has_conversations else []
        )
    finally:
        conn.close()
    if version > len(MIGRATIONS):
        raise BackupError("This export comes from a newer version of PersonalGPT.")
    if not tables >= REQUIRED_TABLES:
        raise BackupError("The database in this archive is missing PersonalGPT's tables.")
    added: list[Path] = []
    for folder, kind in folders:
        _check_folder(folder, kind, app_root, own)
        if kind != "attachment":
            if overlap(Path(folder), added):
                raise BackupError(f"This export lists folders inside one another: {folder}.")
            added.append(Path(folder))
    for cid in conversation_ids:  # an id names the folder that deleting the conversation removes
        if not attachments.CONVERSATION_ID.fullmatch(cid):
            shown = cid[:40]
            raise BackupError(f"This export lists a conversation with an id PersonalGPT never makes: {shown}")
    for file, folder in files:  # Remove on a dropped file deletes it: only ever inside its own folder
        if within(Path(folder), Path(file)) is None:
            raise BackupError(f"This export lists a file outside its folder: {file[:200]}.")


def _check_folder(folder: str, kind: str, app_root: Path, own: tuple[Path, Path]) -> None:
    """The rules for adding a folder by hand, except for the two folders the app adds inside its own:
    the invented demo files, and the folders of files dropped into a conversation."""
    if not on_local_drive(Path(folder)):  # before resolving it, which would already contact a share
        raise BackupError(f"This export lists a folder that cannot be added: {folder}.")
    demo, attachments = (p.resolve() for p in own)
    path = Path(os.path.abspath(folder))  # noqa: PTH100  (resolving would follow a link to a share, row 7.7)
    if path == demo if kind != "attachment" else path.is_relative_to(attachments):
        return
    try:
        check_folder(folder, app_root)
    except FolderError as exc:
        if "does not exist" not in str(exc):  # a folder on another computer may be missing here
            raise BackupError(f"This export lists a folder that cannot be added: {folder}.") from None
        try:  # missing, but the rules that need only its path still apply (round 6, row 6.6), also with
            # the short names in its existing part expanded: C:\PROGRA~3 is C:\ProgramData (round 7, 7.8).
            # check_folder refused a path through a link above, so resolving it follows none.
            check_place(Path(os.path.abspath(folder)), app_root)  # noqa: PTH100  (reads nothing on disk)
            check_place(Path(folder).resolve(), app_root)
        except FolderError:
            raise BackupError(f"This export lists a folder that cannot be added: {folder}.") from None


def restore_zip(
    db: Database, personal: Path, archive: Path, app_root: Path, demo_files: Path
) -> dict[str, Any]:
    """Replace everything with the archive's contents. Nothing changes unless every check passes."""
    try:
        z = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as exc:
        raise BackupError("This file is not a zip archive.") from exc
    with (
        z,
        tempfile.TemporaryDirectory(dir=personal, prefix=".restore-") as tmp,
    ):  # delete_everything finds a leftover
        members = _check_members(z)
        manifest = json.loads(z.read("manifest.json"))
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
            raise BackupError("This export's format is not one this version can read.")
        staged = Path(tmp) / "staged"
        for m in members:
            target = (staged / m.filename).resolve()
            if not target.is_relative_to(staged.resolve()):
                raise BackupError("This archive tries to write outside its folder.")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with z.open(m) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
            except (zipfile.BadZipFile, zlib.error, EOFError) as exc:  # a CRC mismatch is BadZipFile
                raise BackupError("This archive is damaged, so nothing was restored.") from exc
        _check_database(staged / "personalgpt.db", app_root, (demo_files, personal / "attachments"))
        _swap_in(staged, personal, lambda: db.restore_from(staged / "personalgpt.db"))
    if (personal / "style" / "result.json").exists():
        # A style adapter from an archive stays switched off until the person switches it on in
        # Settings: the archive's verdict says it won, but its file is not one this computer made.
        db.set_setting("style_adapter", False)
    return {"restored": counts(db), "exported": manifest.get("created")}


def _swap_in(staged: Path, personal: Path, restore_database: Callable[[], None]) -> None:
    """Move the archive's folders into place, then restore the database. If anything fails, the
    person's own folders go back where they were. They wait in a folder of their own, never inside a
    temporary one that is deleted on the way out, and are removed only once everything succeeded."""
    old = personal / f".restore-old-{time.strftime('%Y%m%d-%H%M%S')}"
    old.mkdir()
    moved_out: list[str] = []
    moved_in: list[str] = []
    try:
        for name in DIRS:
            if (personal / name).exists():
                (personal / name).replace(old / name)
                moved_out.append(name)
            if (staged / name).exists():
                (staged / name).replace(personal / name)
                moved_in.append(name)
        restore_database()
    except Exception as exc:
        try:
            for name in moved_in:
                (personal / name).replace(staged / name)
            for name in moved_out:
                (old / name).replace(personal / name)
        except OSError:
            raise BackupError(
                f"The restore failed partway and your files could not all be put back. They are in {old}."
            ) from exc
        old.rmdir()
        raise BackupError(
            f"Nothing was restored ({type(exc).__name__}). Close what is using the app's files and try again."
        ) from exc
    shutil.rmtree(old)


def delete_everything(db: Database, personal: Path) -> dict[str, int]:
    """Delete every chat, memory, note, to-do, setting, persona and index entry, and the app's files."""
    before = counts(db)
    rows = db.all("SELECT name, sql FROM sqlite_master WHERE type = 'table'")
    search = [r["name"] for r in rows if "USING fts5" in (r["sql"] or "")]
    plain = [r["name"] for r in rows if not r["name"].startswith("sqlite_") and "_fts" not in r["name"]]
    order = [t for t in DELETE_ORDER if t in plain] + [t for t in plain if t not in DELETE_ORDER]
    with db.transaction() as conn:
        for table in order:
            conn.execute(f"DELETE FROM {table}")  # noqa: S608  (names from sqlite_master)
        # Deleting rows only adds delete markers to a full-text index; its segments still hold every word.
        for index in search:
            conn.execute(f"INSERT INTO {index}({index}) VALUES ('delete-all')")  # noqa: S608
    db.compact()  # VACUUM, so deleted text does not stay in the file's free pages
    # Exports and restores left behind by a closed app hold full copies of the data.
    folders = [personal / name for name in DIRS] + [*personal.glob(".export-*"), *personal.glob(".restore-*")]
    left: list[str] = []
    for folder in folders:
        try:
            shutil.rmtree(folder)
        except FileNotFoundError:
            continue
        except OSError:
            left.append(folder.name)
    if left:
        raise BackupError(
            "Everything in the database was deleted, but these folders could not be removed because a file "
            f"in them is in use: {', '.join(left)}. Close what is using them and delete again."
        )
    return before
