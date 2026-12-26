"""Export everything, restore it, delete everything (section 6H), through the API and on hostile archives."""

import contextlib
import io
import json
import sqlite3
import sys
import time
import zipfile
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from assistant import backup
from assistant.app import create_app
from assistant.config import Settings
from assistant.db import Database
from assistant.models import ModelManager
from assistant.services import build_services
from forge.gpulock import GpuLock
from tests.test_app import BASE, TOKEN, World, app_settings, events

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return app_settings(tmp_path)


@contextlib.contextmanager
def running(settings: Settings) -> Generator[TestClient]:
    world = World()
    manager = ModelManager(settings, factory=world.factory, lock=GpuLock(settings.runs))
    app = create_app(build_services(settings, models=manager), token=TOKEN)
    with TestClient(app, base_url=BASE) as c:
        c.cookies.set("pgpt_session", TOKEN)
        yield c


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with running(settings) as c:
        yield c


def fill(client: TestClient, settings: Settings) -> str:
    """Invented data of every kind the app keeps."""
    cid = client.post("/api/conversations", json={"title": "Bean planting"}).json()["id"]
    events(client.post(f"/api/conversations/{cid}/messages", json={"text": "When do runner beans go out?"}))
    client.put("/api/settings", json={"values": {"theme": "dark"}})
    client.post("/api/personas", json={"name": "Gardener", "system_prompt": "Talk about plants."})
    client.post("/api/images", files={"file": ("leaf.png", PNG)})
    client.post(f"/api/conversations/{cid}/attachments", files={"file": ("plan.txt", b"Sow beans in May.")})
    style = settings.personal / "style"
    style.mkdir(parents=True)
    (style / "result.json").write_text(json.dumps({"model": "qwen3.5-0.8b", "turn_on": False}))
    (style / "adapter.gguf").write_bytes(b"GGUF")
    (style / "checkpoint").mkdir()  # training leftovers are not exported
    writing = settings.personal / "writing"
    writing.mkdir()
    (writing / "mine.txt").write_text("My own writing stays where it is.")
    return cid


def export(client: TestClient) -> bytes:
    response = client.get("/api/privacy/export")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert "attachment" in response.headers["content-disposition"]
    return response.content


def test_delete_everything_leaves_no_word_in_the_search_indexes(
    client: TestClient, settings: Settings
) -> None:
    """The full-text indexes keep every word of every message and passage, and deleting the rows only
    added delete markers: single words stayed in the file after VACUUM (round 3 review H4). The phrase
    checked before, "runner beans", is never stored side by side, so that check could not see it."""
    cid = fill(client, settings)
    events(client.post(f"/api/conversations/{cid}/messages", json={"text": "Is quillerbyfen soil acid?"}))
    database = settings.personal / "personalgpt.db"
    with contextlib.closing(sqlite3.connect(database)) as conn, conn:
        conn.execute(
            "INSERT INTO folders (id, path, added) VALUES ('f', ?, 0)", (str(settings.personal / "notes"),)
        )
        conn.execute(
            "INSERT INTO files (id, folder_id, path, size, mtime, state)"
            " VALUES ('x', 'f', 'x.txt', 1, 0, 'done')"
        )
        conn.execute(
            "INSERT INTO sections (id, file_id, ordinal, text) VALUES (1, 'x', 0, 'The marrowvale floods.')"
        )
        conn.execute(
            "INSERT INTO chunks (file_id, section_id, ordinal, start, end, text)"
            " VALUES ('x', 1, 0, 0, 22, 'The marrowvale floods.')"
        )
    stored = b"".join(f.read_bytes() for f in settings.personal.glob("personalgpt.db*"))
    assert b"quillerbyfen" in stored and b"marrowvale" in stored

    client.post("/api/privacy/delete-all", json={"confirm": "delete everything"})
    leftover = b"".join(f.read_bytes() for f in settings.personal.glob("personalgpt.db*"))
    assert b"quillerbyfen" not in leftover and b"marrowvale" not in leftover


def test_export_holds_everything_the_app_keeps_and_nothing_else(
    client: TestClient, settings: Settings
) -> None:
    fill(client, settings)
    names = set(zipfile.ZipFile(io.BytesIO(export(client))).namelist())
    assert {"manifest.json", "personalgpt.db", "style/result.json", "style/adapter.gguf"} <= names
    assert any(n.startswith("uploads/") and n.endswith(".png") for n in names)
    assert any(n.startswith("attachments/") and n.endswith("plan.txt") for n in names)
    assert not any("writing" in n or "checkpoint" in n for n in names)


def test_delete_everything_then_restore_brings_it_all_back(client: TestClient, settings: Settings) -> None:
    cid = fill(client, settings)
    archive = export(client)
    refused = client.post("/api/privacy/delete-all", json={"confirm": "yes"})
    assert refused.status_code == 400
    assert client.get("/api/conversations").json()  # nothing was deleted

    deleted = client.post("/api/privacy/delete-all", json={"confirm": "delete everything"}).json()
    assert deleted["deleted"]["conversations"] == 1 and deleted["deleted"]["personas"] == 1
    assert client.get("/api/conversations").json() == []
    assert client.get("/api/personas").json() == []
    assert client.get("/api/settings").json()["theme"] is None
    assert not (settings.personal / "uploads").exists() and not (settings.personal / "style").exists()
    assert (settings.personal / "writing" / "mine.txt").exists()  # the user's own files are never deleted
    db_bytes = (settings.personal / "personalgpt.db").read_bytes()
    assert b"runner beans" not in db_bytes  # vacuumed: the deleted text is gone from the file

    restored = client.post("/api/privacy/restore", files={"file": ("export.zip", archive, "application/zip")})
    assert restored.status_code == 200, restored.text
    assert restored.json()["restored"]["conversations"] == 1
    titles = [c["title"] for c in client.get("/api/conversations").json()]
    assert titles == ["Bean planting"]
    texts = [m["content"] for m in client.get(f"/api/conversations/{cid}").json()["messages"]]
    assert "When do runner beans go out?" in texts
    assert client.get("/api/settings").json()["theme"] == "dark"
    assert (settings.personal / "style" / "adapter.gguf").read_bytes() == b"GGUF"
    assert list((settings.personal / "uploads").glob("*.png"))


def test_restoring_a_normal_export_over_a_working_install(settings: Settings) -> None:
    """Every normal export was refused: the demo folder and the dropped-file folders lie inside the app's
    folder, and restore checked them like folders typed by hand (round 2 review H1)."""
    settings.demo_files.mkdir(parents=True)
    (settings.demo_files / "plot.md").write_text("The plot fee is 40 pounds a year.")
    with running(settings) as client:
        fill(client, settings)
        deadline = time.time() + 10
        while not any(f["path"] == str(settings.demo_files.resolve()) for f in folders(client)):
            assert time.time() < deadline, "the demo folder was never added"
            time.sleep(0.05)
        archive = export(client)
        restored = client.post("/api/privacy/restore", files={"file": ("e.zip", archive, "application/zip")})
        assert restored.status_code == 200, restored.text
        assert restored.json()["restored"]["conversations"] == 1


def folders(client: TestClient) -> list[dict[str, Any]]:
    return client.get("/api/folders").json()["folders"]


def hostile(entries: dict[str, bytes], manifest: dict[str, Any] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest or {"format": 1}))
        for name, data in entries.items():
            z.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ({"personalgpt.db": b"x", "../evil.txt": b"x"}, "not a PersonalGPT export"),
        ({"personalgpt.db": b"x", "uploads/../../evil.png": b"x"}, "not a PersonalGPT export"),
        ({"personalgpt.db": b"x", "scripts/run.ps1": b"x"}, "not a PersonalGPT export"),
        ({"personalgpt.db": b"not a database at all"}, "not an SQLite database"),
        ({"uploads/" + "a" * 32 + ".png": PNG}, "database is missing"),
        ({"personalgpt.db": b"\x00" * 50_000_000}, "expands far beyond"),
    ],
)
def test_hostile_archives_change_nothing(
    client: TestClient, settings: Settings, entries: dict[str, bytes], message: str
) -> None:
    fill(client, settings)
    response = client.post(
        "/api/privacy/restore", files={"file": ("x.zip", hostile(entries), "application/zip")}
    )
    assert response.status_code == 400 and message in response.json()["detail"]
    assert [c["title"] for c in client.get("/api/conversations").json()] == ["Bean planting"]
    assert not (settings.root / "evil.txt").exists()


def test_a_damaged_or_foreign_database_is_refused(tmp_path: Path, settings: Settings) -> None:
    import sqlite3

    foreign = tmp_path / "other.db"
    conn = sqlite3.connect(foreign)
    conn.execute("CREATE TABLE things (x)")
    conn.commit()
    conn.close()
    archive = tmp_path / "x.zip"
    archive.write_bytes(hostile({"personalgpt.db": foreign.read_bytes()}))
    from assistant.db import Database

    db = Database(settings.personal / "personalgpt.db")
    with pytest.raises(backup.BackupError, match="missing PersonalGPT's tables"):
        backup.restore_zip(db, settings.personal, archive, settings.root, settings.demo_files)
    archive.write_bytes(b"not a zip")
    with pytest.raises(backup.BackupError, match="not a zip"):
        backup.restore_zip(db, settings.personal, archive, settings.root, settings.demo_files)
    db.close()


def test_a_newer_format_is_refused(client: TestClient, settings: Settings) -> None:
    fill(client, settings)
    z = zipfile.ZipFile(io.BytesIO(export(client)))
    entries = {n: z.read(n) for n in z.namelist() if n != "manifest.json"}
    response = client.post(
        "/api/privacy/restore", files={"file": ("x.zip", hostile(entries, {"format": 99}), "application/zip")}
    )
    assert response.status_code == 400 and "format" in response.json()["detail"]


def test_an_export_that_lists_a_system_folder_or_has_a_bad_checksum_is_refused(
    client: TestClient, settings: Settings, tmp_path: Path
) -> None:
    """A crafted export could register C:\\Windows, and a CRC error was a 500 (Phase 10 review)."""
    import os
    import sqlite3

    fill(client, settings)
    original = export(client)
    db_bytes = zipfile.ZipFile(io.BytesIO(original)).read("personalgpt.db")
    system = os.environ.get("SYSTEMROOT", "C:\\Windows")
    share = "\\\\host.invalid\\share\\notes"  # a network folder: refused before anything contacts it (M4)
    rows = [(system, "user"), (system, "attachment"), (share, "user"), (share, "attachment")]
    for n, (path, kind) in enumerate(rows):  # a dropped-file folder is accepted only inside the app's own
        crafted = tmp_path / f"crafted-{n}.db"
        crafted.write_bytes(db_bytes)
        conn = sqlite3.connect(crafted)
        conn.execute("INSERT INTO folders(id, path, added, kind) VALUES ('x', ?, 0, ?)", (path, kind))
        conn.commit()
        conn.close()
        response = client.post(
            "/api/privacy/restore",
            files={"file": ("x.zip", hostile({"personalgpt.db": crafted.read_bytes()}), "application/zip")},
        )
        assert response.status_code == 400 and "cannot be added" in response.json()["detail"]

    nested = tmp_path / "crafted-nested.db"  # one folder inside another would share files (M3)
    nested.write_bytes(db_bytes)
    conn = sqlite3.connect(nested)
    outside = tmp_path.parent / f"{tmp_path.name}-notes"  # outside the app's folder, which is refused first
    for fid, path in (("x", outside), ("y", outside / "sub")):
        conn.execute("INSERT INTO folders(id, path, added, kind) VALUES (?, ?, 0, 'user')", (fid, str(path)))
    conn.commit()
    conn.close()
    response = client.post(
        "/api/privacy/restore",
        files={"file": ("x.zip", hostile({"personalgpt.db": nested.read_bytes()}), "application/zip")},
    )
    assert response.status_code == 400 and "inside one another" in response.json()["detail"]

    damaged = bytearray(hostile({"personalgpt.db": db_bytes}))
    at = bytes(damaged).index(b"personalgpt.db") + len(b"personalgpt.db") + 40  # inside the compressed data
    damaged[at] ^= 0xFF
    response = client.post(
        "/api/privacy/restore", files={"file": ("x.zip", bytes(damaged), "application/zip")}
    )
    assert response.status_code == 400 and "damaged" in response.json()["detail"]
    assert [c["title"] for c in client.get("/api/conversations").json()] == ["Bean planting"]


def test_a_missing_folder_is_still_checked_against_the_system_and_app_folders(
    client: TestClient, settings: Settings, tmp_path: Path
) -> None:
    """Round 6, row 6.6: a folder missing at restore time skipped every rule after "does not exist", so a
    crafted export could list a folder inside the app or a system folder, to be read once it appears."""
    import os

    fill(client, settings)
    db_bytes = zipfile.ZipFile(io.BytesIO(export(client))).read("personalgpt.db")

    def restore(folder: Path) -> Any:
        crafted = tmp_path / "crafted.db"
        crafted.write_bytes(db_bytes)
        conn = sqlite3.connect(crafted)
        conn.execute("INSERT INTO folders(id, path, added, kind) VALUES ('x', ?, 0, 'user')", (str(folder),))
        conn.commit()
        conn.close()
        archive = hostile({"personalgpt.db": crafted.read_bytes()})
        return client.post("/api/privacy/restore", files={"file": ("x.zip", archive, "application/zip")})

    refused = [settings.root / "personal" / "style" / "not-yet"]
    if sys.platform == "win32":
        import ctypes

        program_data = os.environ.get("PROGRAMDATA", "C:\\ProgramData")
        refused.append(Path(program_data) / "SomeApp" / "logs-not-yet")
        short = ctypes.create_unicode_buffer(260)  # C:\PROGRA~3 where the drive keeps short names (row 7.8)
        if ctypes.windll.kernel32.GetShortPathNameW(program_data, short, 260) and short.value != program_data:
            refused.append(Path(short.value) / "SomeApp" / "short-name-not-yet")
    for folder in refused:
        response = restore(folder)
        assert response.status_code == 400 and "cannot be added" in response.json()["detail"], folder
    elsewhere = tmp_path.parent / f"{tmp_path.name}-on-another-computer"  # missing, and allowed: not here
    assert restore(elsewhere).status_code == 200


@pytest.mark.parametrize("cid", ["C:", "..", "../../x", "a" * 31, "A" * 32])
def test_an_export_with_a_conversation_id_the_app_never_makes_is_refused(
    client: TestClient, settings: Settings, tmp_path: Path, cid: str
) -> None:
    """Deleting a conversation removes personal/attachments/<id>. On Windows attachments / "C:" is the
    C: drive itself, and an export's ids were never checked, so a crafted one could make Delete remove
    files across that drive (round 5, row 5.2)."""
    import sqlite3

    fill(client, settings)
    crafted = tmp_path / "crafted.db"
    crafted.write_bytes(zipfile.ZipFile(io.BytesIO(export(client))).read("personalgpt.db"))
    conn = sqlite3.connect(crafted)
    first = "SELECT MIN(rowid) FROM conversations"
    conn.execute(f"UPDATE conversations SET id = ? WHERE rowid = ({first})", (cid,))
    conn.commit()
    conn.close()
    response = client.post(
        "/api/privacy/restore",
        files={"file": ("x.zip", hostile({"personalgpt.db": crafted.read_bytes()}), "application/zip")},
    )
    assert response.status_code == 400 and "an id PersonalGPT never makes" in response.json()["detail"]
    assert [c["title"] for c in client.get("/api/conversations").json()] == ["Bean planting"]


def test_attachment_folders_are_named_only_by_ids_the_app_makes(tmp_path: Path) -> None:
    """The second guard, where the folder is built: a bad id names no folder (row 5.2)."""
    from assistant.files import attachments

    good = "0123456789abcdef0123456789abcdef"
    assert attachments.directory(tmp_path, good) == tmp_path / "attachments" / good
    for bad in ("C:", "..", "", "x/../..", good.upper()):
        with pytest.raises(ValueError, match="not a conversation id"):
            attachments.directory(tmp_path, bad)


def test_a_restore_that_fails_partway_puts_the_persons_files_back(
    client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure after the folders were swapped deleted the person's own folders with the temporary
    folder they had been moved into (round 3 review L3)."""
    fill(client, settings)
    archive = export(client)
    (settings.personal / "style" / "adapter.gguf").write_bytes(b"NEWER")  # changed since the export

    def broken(*_args: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(Database, "restore_from", broken)
    response = client.post("/api/privacy/restore", files={"file": ("export.zip", archive, "application/zip")})
    assert response.status_code == 400 and "Nothing was restored" in response.json()["detail"]
    assert (settings.personal / "style" / "adapter.gguf").read_bytes() == b"NEWER"
    assert list((settings.personal / "uploads").glob("*.png"))
    assert not list(settings.personal.glob(".restore-*"))  # nothing left behind


def test_delete_everything_removes_leftover_exports_and_says_what_it_could_not_delete(
    client: TestClient, settings: Settings
) -> None:
    """An export left behind by a closed app held a full copy of the data, and folders that could not
    be removed were ignored while the answer said everything was deleted (round 3 review L4)."""
    fill(client, settings)
    leftover = settings.personal / ".export-old"
    leftover.mkdir()
    (leftover / "personalgpt-export.zip").write_bytes(export(client))
    deleted = client.post("/api/privacy/delete-all", json={"confirm": "delete everything"})
    assert deleted.status_code == 200 and not leftover.exists()
    if sys.platform == "win32":  # an open file cannot be deleted on Windows
        client.post("/api/images", files={"file": ("leaf.png", PNG)})
        held = next((settings.personal / "uploads").glob("*.png")).open("rb")
        with held:
            refused = client.post("/api/privacy/delete-all", json={"confirm": "delete everything"})
        assert refused.status_code == 409 and "uploads" in refused.json()["detail"]


def test_a_restore_stages_its_files_where_delete_everything_looks(
    client: TestClient, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restore staged the archive in personal/tmp..., which delete everything did not remove, so a
    full copy of an export survived it if the app was closed mid-restore (round 4 review, finding 9)."""
    fill(client, settings)
    archive = export(client)
    seen: list[str] = []
    check = backup._check_database  # pyright: ignore[reportPrivateUsage]

    def spy(path: Path, *args: Any) -> None:
        seen.extend(p.name for p in settings.personal.iterdir() if p.is_dir())
        check(path, *args)

    monkeypatch.setattr(backup, "_check_database", spy)
    response = client.post("/api/privacy/restore", files={"file": ("export.zip", archive, "application/zip")})
    assert response.status_code == 200
    staging = [name for name in seen if name.startswith((".", "tmp"))]
    assert staging and all(name.startswith(".restore-") for name in staging)


def test_a_restore_keeps_dropped_files_in_their_folders_and_the_style_switched_off(
    client: TestClient, settings: Settings, tmp_path: Path
) -> None:
    """A crafted export could point a dropped file anywhere, and Remove then deleted that path; and an
    archive's style verdict switched on an adapter file this computer never made (round 4, finding 10)."""
    fill(client, settings)
    original = export(client)
    db_bytes = zipfile.ZipFile(io.BytesIO(original)).read("personalgpt.db")
    crafted = tmp_path / "crafted.db"
    crafted.write_bytes(db_bytes)
    conn = sqlite3.connect(crafted)
    victim = str(tmp_path / "someone-elses.txt")
    assert conn.execute(
        "UPDATE files SET path = ? WHERE rowid = (SELECT MIN(rowid) FROM files)", (victim,)
    ).rowcount
    conn.commit()
    conn.close()
    response = client.post(
        "/api/privacy/restore",
        files={"file": ("x.zip", hostile({"personalgpt.db": crafted.read_bytes()}), "application/zip")},
    )
    assert response.status_code == 400 and "outside its folder" in response.json()["detail"]

    won = json.dumps({"model": "qwen3.5-0.8b", "turn_on": True}).encode()
    with zipfile.ZipFile(io.BytesIO(original)) as z:
        entries = {name: z.read(name) for name in z.namelist() if name != "manifest.json"}
    entries["style/result.json"] = won
    response = client.post(
        "/api/privacy/restore", files={"file": ("x.zip", hostile(entries), "application/zip")}
    )
    assert response.status_code == 200, response.text
    assert client.get("/api/style").json()["state"] == "switched off"
