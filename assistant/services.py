"""The objects the backend is made of, built once and shared by every route."""

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from assistant import logs, style
from assistant.catalog import CATALOG
from assistant.chat import ChatService, Extension
from assistant.config import Settings
from assistant.conversations import Conversations, Personas
from assistant.db import Database
from assistant.files.extension import FilesExtension
from assistant.files.extract import READER_VERSION
from assistant.files.index import FileIndex
from assistant.memory import MemoryExtension, MemoryStore
from assistant.models import ModelManager
from assistant.tools import ToolBox
from assistant.uploads import Uploads


@dataclass
class Services:
    settings: Settings
    db: Database
    conversations: Conversations
    personas: Personas
    models: ModelManager
    tools: ToolBox
    chat: ChatService
    uploads: Uploads
    files: FileIndex
    memory: MemoryStore
    extra: dict[str, Any] = field(default_factory=dict[str, Any])
    tasks: set[asyncio.Task[Any]] = field(default_factory=set[asyncio.Task[Any]])

    def background(self, coro: Any) -> None:
        """Run work after the response, keeping a reference so it is not collected mid-way."""
        task = asyncio.get_running_loop().create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task[Any]) -> None:
        self.tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:  # never failing unseen
            logs.event(
                "background_failed", logging.ERROR, error=type(exc).__name__, where=logs.frames(exc)[-3:]
            )


def build_services(
    settings: Settings,
    models: ModelManager | None = None,
    extensions: Callable[[Services], Sequence[Extension]] | None = None,
) -> Services:
    db = Database(settings.db_path)
    conversations, personas = Conversations(db), Personas(db)
    manager = models or ModelManager(settings)
    tools = ToolBox(db)
    files = FileIndex(
        db,
        settings.root,
        manager.embedder,
        manager.reranker,
        query_embedder=manager.query_embedder,
        indexing=manager.indexing,
        embed_model=manager.embed_model_name,
    )
    memory = MemoryStore(db, manager.query_embedder)  # memories are short: the CPU embedder
    extensions_ = [FilesExtension(files), MemoryExtension(memory, tools, conversations), tools]
    chat = ChatService(conversations, personas, manager, extensions_)
    uploads = Uploads(settings.personal / "uploads")
    services = Services(settings, db, conversations, personas, manager, tools, chat, uploads, files, memory)
    if extensions is not None:
        chat.extensions = [*extensions(services), *chat.extensions]
    manager.style_adapter = lambda model_id: _style_adapter(services, model_id)
    return services


def style_view(s: Services) -> dict[str, Any]:
    """The last style-tuning run as the Settings screen shows it. "left off" means it did not win."""
    status = style.adapter_status(s.settings.personal / "style")
    if status is None:
        return {"state": "none"}
    model = str(status.get("model"))
    if not status.get("turn_on"):
        state = "left off"
    else:
        state = "switched off" if s.db.get_setting("style_adapter") is False else "on"
    view: dict[str, Any] = {
        "state": state,
        "model": model,
        "label": next((e.label for e in CATALOG if e.id == model), model),
        "reason": status.get("reason"),
        "trained_at": status.get("time"),
        "train_passages": status.get("train_passages"),
    }
    comparison = status.get("comparison")
    if isinstance(comparison, dict):
        view["style_distance"] = [comparison.get("style_delta_base"), comparison.get("style_delta_tuned")]
        view["tests"] = comparison.get("other")
    return view


def style_model(s: Services) -> str | None:
    """The model a winning style adapter was trained for, or None."""
    status = style.adapter_status(s.settings.personal / "style")
    return str(status["model"]) if status and status.get("turn_on") else None


def _style_adapter(s: Services, model_id: str) -> Path | None:
    view = style_view(s)
    if view["state"] != "on" or view["model"] != model_id:
        return None
    return s.settings.personal / "style" / "adapter.gguf"


async def scan_all(s: Services) -> None:
    """At start: add the invented demo files once, then re-index whatever changed while closed."""
    if s.db.get_setting("reader_version") != READER_VERSION:
        s.db.execute("UPDATE files SET mtime = -1")  # stored text came from an older reader: read it again
        s.db.set_setting("reader_version", READER_VERSION)
    if s.db.get_setting("demo_files_added") is None and s.settings.demo_files.is_dir():
        s.files.add_folder(str(s.settings.demo_files), demo=True)
        s.db.set_setting("demo_files_added", True)
    for folder in s.files.folders():
        await s.files.scan(folder["id"])
