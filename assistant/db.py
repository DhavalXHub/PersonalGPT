"""One SQLite file for chats, memory, settings, notes and (from Phase 5) the file index.

Migrations are numbered SQL scripts applied in order; `PRAGMA user_version` records the last one.
A single connection is shared behind a lock: requests are short and SQLite serialises writes anyway.
"""

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE personas (
        id TEXT PRIMARY KEY, name TEXT NOT NULL, system_prompt TEXT NOT NULL, created REAL NOT NULL
    );
    CREATE TABLE conversations (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL DEFAULT 'New conversation',
        persona_id TEXT REFERENCES personas(id) ON DELETE SET NULL,
        system_prompt TEXT NOT NULL DEFAULT '',
        model_id TEXT,
        mode TEXT NOT NULL DEFAULT 'chat',
        pinned INTEGER NOT NULL DEFAULT 0,
        summary TEXT NOT NULL DEFAULT '',
        summary_upto INTEGER NOT NULL DEFAULT 0,
        created REAL NOT NULL,
        updated REAL NOT NULL
    );
    CREATE TABLE messages (
        id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
        position INTEGER NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        thinking TEXT NOT NULL DEFAULT '',
        tool_calls TEXT NOT NULL DEFAULT '[]',
        tool_call_id TEXT,
        meta TEXT NOT NULL DEFAULT '{}',
        created REAL NOT NULL,
        UNIQUE (conversation_id, position)
    );
    CREATE VIRTUAL TABLE messages_fts USING fts5(content, content='messages', content_rowid='rowid');
    CREATE TRIGGER messages_ai AFTER INSERT ON messages BEGIN
        INSERT INTO messages_fts(rowid, content) VALUES (new.rowid, new.content);
    END;
    CREATE TRIGGER messages_ad AFTER DELETE ON messages BEGIN
        INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
    END;
    CREATE TRIGGER messages_au AFTER UPDATE OF content ON messages BEGIN
        INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.rowid, old.content);
        INSERT INTO messages_fts(rowid, content) VALUES (new.rowid, new.content);
    END;
    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE memories (
        id TEXT PRIMARY KEY, text TEXT NOT NULL, origin TEXT NOT NULL,
        created REAL NOT NULL, updated REAL NOT NULL
    );
    CREATE TABLE notes (
        id TEXT PRIMARY KEY, title TEXT NOT NULL, body TEXT NOT NULL,
        created REAL NOT NULL, updated REAL NOT NULL
    );
    CREATE TABLE todos (
        id TEXT PRIMARY KEY, text TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL
    );
    CREATE TABLE pending_actions (
        id TEXT PRIMARY KEY,
        conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        payload TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        created REAL NOT NULL,
        decided REAL
    );
    CREATE INDEX messages_by_conversation ON messages(conversation_id, position);
    """,
    # 2: the index of the folders the person adds. Sections keep the extracted text, so a citation
    # can show its passage in context even after the file changes; chunks are exact slices of them.
    """
    CREATE TABLE folders (
        id TEXT PRIMARY KEY, path TEXT NOT NULL UNIQUE, added REAL NOT NULL, scanned REAL,
        state TEXT NOT NULL DEFAULT 'new', message TEXT
    );
    CREATE TABLE files (
        id TEXT PRIMARY KEY,
        folder_id TEXT NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
        path TEXT NOT NULL UNIQUE, size INTEGER NOT NULL, mtime REAL NOT NULL,
        state TEXT NOT NULL, reason TEXT, warnings TEXT, indexed REAL
    );
    CREATE INDEX files_by_folder ON files(folder_id);
    CREATE TABLE sections (
        id INTEGER PRIMARY KEY,
        file_id TEXT NOT NULL REFERENCES files(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL, page INTEGER, heading TEXT, text TEXT NOT NULL
    );
    CREATE INDEX sections_by_file ON sections(file_id);
    CREATE TABLE chunks (
        id INTEGER PRIMARY KEY,
        file_id TEXT NOT NULL REFERENCES files(id) ON DELETE CASCADE,
        section_id INTEGER NOT NULL REFERENCES sections(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
        page INTEGER, heading TEXT, text TEXT NOT NULL,
        embedding BLOB, embed_model TEXT
    );
    CREATE INDEX chunks_by_file ON chunks(file_id);
    CREATE VIRTUAL TABLE chunks_fts USING fts5(
        text, heading, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
    );
    CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
        INSERT INTO chunks_fts(rowid, text, heading) VALUES (new.id, new.text, coalesce(new.heading, ''));
    END;
    CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
        INSERT INTO chunks_fts(chunks_fts, rowid, text, heading)
        VALUES ('delete', old.id, old.text, coalesce(old.heading, ''));
    END;
    ALTER TABLE memories ADD COLUMN embedding BLOB;
    """,
    # 3: files dropped into a conversation live in a folder of kind 'attachment', removed with it
    """
    ALTER TABLE folders ADD COLUMN kind TEXT NOT NULL DEFAULT 'user';
    ALTER TABLE folders ADD COLUMN conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE;
    CREATE INDEX folders_by_conversation ON folders(conversation_id);
    """,
    # 4: memories record which embedding model made their vector, so a change of model re-embeds them
    """
    ALTER TABLE memories ADD COLUMN embed_model TEXT;
    """,
)


def new_id() -> str:
    return uuid.uuid4().hex


def now() -> float:
    return time.time()


class Database:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=5000")
        self.migrate()

    def migrate(self) -> None:
        with self._lock:
            version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
                self._conn.executescript(f"BEGIN; {script}; PRAGMA user_version = {number}; COMMIT;")

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        with self._lock:
            return self._conn.execute(sql, params).rowcount

    def all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def get_setting(self, key: str, default: Any = None) -> Any:
        row = self.one("SELECT value FROM settings WHERE key = ?", (key,))
        return default if row is None else json.loads(row["value"])

    def set_setting(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO settings(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)),
        )

    def backup_to(self, path: Path) -> None:
        """A consistent copy of the whole database in another file (SQLite's online backup)."""
        dest = sqlite3.connect(path)
        try:
            with self._lock:
                self._conn.backup(dest)
        finally:
            dest.close()

    def restore_from(self, path: Path) -> None:
        """Replace this database's contents with another file's, then bring its schema up to date."""
        src = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        try:
            with self._lock:
                src.backup(self._conn)
        finally:
            src.close()
        self.migrate()

    def compact(self) -> None:
        """Rewrite the file without free pages, so deleted rows cannot be read from it afterwards."""
        with self._lock:
            self._conn.execute("VACUUM")
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
