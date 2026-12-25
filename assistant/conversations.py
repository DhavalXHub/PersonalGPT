"""Conversations, messages and personas in SQLite."""

import json
from dataclasses import dataclass, field
from typing import Any

from assistant.db import Database, new_id, now


@dataclass(frozen=True)
class StoredMessage:
    id: str
    position: int
    role: str
    content: str
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    tool_call_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict[str, Any])
    created: float = 0.0

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "StoredMessage":
        return cls(
            id=row["id"],
            position=row["position"],
            role=row["role"],
            content=row["content"],
            thinking=row["thinking"],
            tool_calls=json.loads(row["tool_calls"]),
            tool_call_id=row["tool_call_id"],
            meta=json.loads(row["meta"]),
            created=row["created"],
        )


class Conversations:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create(
        self,
        title: str = "New conversation",
        persona_id: str | None = None,
        system_prompt: str = "",
        model_id: str | None = None,
        mode: str = "chat",
    ) -> dict[str, Any]:
        cid, t = new_id(), now()
        self.db.execute(
            "INSERT INTO conversations(id, title, persona_id, system_prompt, model_id, mode, "
            "created, updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, title, persona_id, system_prompt, model_id, mode, t, t),
        )
        conv = self.get(cid)
        assert conv is not None
        return conv

    def get(self, cid: str) -> dict[str, Any] | None:
        row = self.db.one("SELECT * FROM conversations WHERE id = ?", (cid,))
        if row is not None:
            row["pinned"] = bool(row["pinned"])
        return row

    def search(self, query: str = "", limit: int = 200) -> list[dict[str, Any]]:
        if query.strip():
            phrase = '"' + query.replace('"', '""') + '"'
            # The full-text match runs once, as a subquery: inside a join it ran per message.
            rows = self.db.all(
                "SELECT c.* FROM conversations c "
                "WHERE c.title LIKE ? OR c.id IN ("
                "  SELECT m.conversation_id FROM messages_fts f JOIN messages m ON m.rowid = f.rowid "
                "  WHERE messages_fts MATCH ?) "
                "ORDER BY c.pinned DESC, c.updated DESC LIMIT ?",
                (f"%{query}%", phrase, limit),
            )
        else:
            rows = self.db.all(
                "SELECT * FROM conversations ORDER BY pinned DESC, updated DESC LIMIT ?", (limit,)
            )
        for r in rows:
            r["pinned"] = bool(r["pinned"])
        return rows

    def update(self, cid: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "title",
            "pinned",
            "system_prompt",
            "persona_id",
            "model_id",
            "mode",
            "summary",
            "summary_upto",
        }
        changes = {k: v for k, v in fields.items() if k in allowed}
        if changes:
            sets = ", ".join(f"{k} = ?" for k in changes)
            values = [int(v) if k == "pinned" else v for k, v in changes.items()]
            # Column names come from the fixed `allowed` set above; values are bound parameters.
            sql = f"UPDATE conversations SET {sets}, updated = ? WHERE id = ?"  # noqa: S608
            self.db.execute(sql, (*values, now(), cid))
        return self.get(cid)

    def touch(self, cid: str) -> None:
        self.db.execute("UPDATE conversations SET updated = ? WHERE id = ?", (now(), cid))

    def delete(self, cid: str) -> bool:
        return self.db.execute("DELETE FROM conversations WHERE id = ?", (cid,)) > 0

    def messages(self, cid: str) -> list[StoredMessage]:
        rows = self.db.all("SELECT * FROM messages WHERE conversation_id = ? ORDER BY position", (cid,))
        return [StoredMessage.from_row(r) for r in rows]

    def add_message(
        self,
        cid: str,
        role: str,
        content: str,
        thinking: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> StoredMessage:
        mid, t = new_id(), now()
        with self.db.transaction() as conn:
            pos = conn.execute(
                "SELECT COALESCE(MAX(position), -1) + 1 FROM messages WHERE conversation_id = ?", (cid,)
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO messages(id, conversation_id, position, role, content, thinking, tool_calls, "
                "tool_call_id, meta, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (mid, cid, pos, role, content, thinking, json.dumps(tool_calls or []), tool_call_id,
                 json.dumps(meta or {}), t),
            )  # fmt: skip
            conn.execute("UPDATE conversations SET updated = ? WHERE id = ?", (t, cid))
        return StoredMessage(mid, pos, role, content, thinking, tool_calls or [], tool_call_id, meta or {}, t)

    def update_message(self, mid: str, content: str, thinking: str, meta: dict[str, Any]) -> None:
        self.db.execute(
            "UPDATE messages SET content = ?, thinking = ?, meta = ? WHERE id = ?",
            (content, thinking, json.dumps(meta), mid),
        )

    def truncate_from(self, cid: str, position: int) -> None:
        """Delete the message at `position` and everything after it (edit and resend, regenerate)."""
        self.db.execute("DELETE FROM messages WHERE conversation_id = ? AND position >= ?", (cid, position))
        conv = self.get(cid)
        if conv is not None and conv["summary_upto"] > position:
            self.update(cid, summary="", summary_upto=0)

    def to_markdown(self, cid: str) -> str:
        conv = self.get(cid)
        if conv is None:
            raise KeyError(cid)
        lines = [f"# {conv['title']}", ""]
        if conv["system_prompt"]:
            lines += ["**System prompt:** " + conv["system_prompt"], ""]
        names = {"user": "You", "assistant": "Assistant"}
        for m in self.messages(cid):
            if m.role not in names:
                continue
            lines += [f"## {names[m.role]}", "", m.content, ""]
            sources = m.meta.get("sources") or []
            if sources:
                lines += ["Sources:"] + [f"- {s.get('label', s.get('path', ''))}" for s in sources] + [""]
        return "\n".join(lines)


class Personas:
    def __init__(self, db: Database) -> None:
        self.db = db

    def all(self) -> list[dict[str, Any]]:
        return self.db.all("SELECT * FROM personas ORDER BY name")

    def get(self, pid: str) -> dict[str, Any] | None:
        return self.db.one("SELECT * FROM personas WHERE id = ?", (pid,))

    def create(self, name: str, system_prompt: str) -> dict[str, Any]:
        pid = new_id()
        self.db.execute(
            "INSERT INTO personas(id, name, system_prompt, created) VALUES (?, ?, ?, ?)",
            (pid, name, system_prompt, now()),
        )
        persona = self.get(pid)
        assert persona is not None
        return persona

    def update(self, pid: str, name: str, system_prompt: str) -> dict[str, Any] | None:
        self.db.execute(
            "UPDATE personas SET name = ?, system_prompt = ? WHERE id = ?", (name, system_prompt, pid)
        )
        return self.get(pid)

    def delete(self, pid: str) -> bool:
        return self.db.execute("DELETE FROM personas WHERE id = ?", (pid,)) > 0
