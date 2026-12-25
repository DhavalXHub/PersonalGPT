"""The PersonalGPT backend: a FastAPI app served only on 127.0.0.1.

`create_app()` takes its collaborators as arguments so tests run it with a mock engine and a
temporary database. `assistant.__main__` builds the real one.
"""

import asyncio
import contextlib
import dataclasses
import shutil
import tempfile
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import psutil
from fastapi import FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator
from starlette.formparsers import MultiPartParser

from assistant import backup, style
from assistant import voice as speech
from assistant.catalog import CATALOG
from assistant.chat import ChatService, Extension, TurnOptions, sse
from assistant.config import Settings
from assistant.conversations import Conversations, Personas
from assistant.db import Database
from assistant.files import attachments
from assistant.files.extension import INLINE_CHARS, FilesExtension
from assistant.files.index import FileIndex
from assistant.files.paths import FolderError
from assistant.logs import RequestLog
from assistant.memory import MemoryExtension, MemoryStore
from assistant.models import STT_CPU, ModelManager, ModelUnavailableError
from assistant.security import LocalOnly
from assistant.studio import Studio, StudioError
from assistant.tools import ToolBox
from assistant.uploads import UploadError, Uploads

PLACEHOLDER = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>PersonalGPT</title></head>
<body><main><h1>PersonalGPT</h1>
<p>The interface has not been built yet. Run <code>scripts\\setup.ps1</code>.</p>
</main></body></html>"""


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
        task.add_done_callback(self.tasks.discard)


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
    )
    memory = MemoryStore(db, manager.query_embedder)  # memories are short: the CPU embedder
    extensions_ = [FilesExtension(files), MemoryExtension(memory, tools), tools]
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


def _style_model(s: Services) -> str | None:
    status = style.adapter_status(s.settings.personal / "style")
    return str(status["model"]) if status and status.get("turn_on") else None


def _style_adapter(s: Services, model_id: str) -> Path | None:
    view = style_view(s)
    if view["state"] != "on" or view["model"] != model_id:
        return None
    return s.settings.personal / "style" / "adapter.gguf"


async def scan_all(s: Services) -> None:
    """At start: add the invented demo files once, then re-index whatever changed while closed."""
    if s.db.get_setting("demo_files_added") is None and s.settings.demo_files.is_dir():
        s.files.add_folder(str(s.settings.demo_files), demo=True)
        s.db.set_setting("demo_files_added", True)
    for folder in s.files.folders():
        await s.files.scan(folder["id"])


# -- request bodies --------------------------------------------------------------------------------
class ControlBody(BaseModel):
    action: str = Field(pattern="^(pause|resume|stop)$")


class StartBody(BaseModel):
    config: str = Field(max_length=300)


class InspectBody(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class DeleteAllBody(BaseModel):
    confirm: str = Field(max_length=40)


class NewConversation(BaseModel):
    title: str = Field("New conversation", max_length=200)
    persona_id: str | None = Field(None, max_length=64)
    system_prompt: str = Field("", max_length=8000)
    model_id: str | None = Field(None, max_length=120)
    mode: str = Field("chat", pattern="^(chat|files)$")


class ConversationPatch(BaseModel):
    title: str | None = Field(None, max_length=200)
    pinned: bool | None = None
    system_prompt: str | None = Field(None, max_length=8000)
    persona_id: str | None = Field(None, max_length=64)
    model_id: str | None = Field(None, max_length=120)
    mode: str | None = Field(None, pattern="^(chat|files)$")


class SendBody(BaseModel):
    text: str = Field(..., max_length=200_000)
    # Long pastes, kept apart from the typed text: the model gets them as data, never as instructions.
    pasted: list[Annotated[str, Field(min_length=1, max_length=200_000)]] = Field(
        default_factory=list[str], max_length=8
    )
    thinking: bool = False
    model_id: str | None = Field(None, max_length=120)
    image_ids: list[str] = Field(default_factory=list[str], max_length=4)
    max_tokens: int = Field(1024, ge=16, le=8192)

    @model_validator(mode="after")
    def _something_to_send(self) -> "SendBody":
        if not self.text.strip() and not self.pasted:
            raise ValueError("Type a message or paste some text.")
        return self


class TurnBody(BaseModel):
    thinking: bool = False
    model_id: str | None = Field(None, max_length=120)
    max_tokens: int = Field(1024, ge=16, le=8192)


class PersonaBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    system_prompt: str = Field(..., max_length=8000)


class Decision(BaseModel):
    approve: bool


class SettingsBody(BaseModel):
    values: dict[str, Any]


class FolderBody(BaseModel):
    path: str = Field(..., min_length=1, max_length=1000)


class MemoryBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class PlanBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=speech.MAX_TEXT_CHARS)


class SayBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=speech.MAX_SPEECH_CHARS)
    voice: str | None = Field(None, max_length=40)
    speed: float | None = Field(None, ge=0.5, le=2.0)


DEFAULT_VOICE = "af_heart"
SILENCE_RMS = 0.003  # below this a recording is treated as silence (Whisper invents words for silence)

# Each setting and the type it must have (web/src/api/types.ts); None clears a setting.
SETTING_TYPES: dict[str, type | tuple[type, ...]] = {
    "theme": str,
    "default_model": str,
    "thinking": bool,
    "speech_rate": (int, float),
    "voice": str,
    "speech_language": str,
    "speak_replies": bool,
    "style_adapter": bool,
    "send_on_enter": bool,
    "font_scale": (int, float),
}
ALLOWED_SETTINGS = frozenset(SETTING_TYPES)


def _fits(value: object, expected: type | tuple[type, ...]) -> bool:
    """None clears a setting; True is not a number here, although Python counts it as one."""
    if value is None:
        return True
    return isinstance(value, expected) and (expected is bool or not isinstance(value, bool))


def create_app(services: Services, token: str | None = None) -> Any:
    s = services
    # Starlette writes an upload larger than 1 MB to a temporary file while the request runs. Keeping
    # uploads up to the recording cap in memory means a spoken question never touches the disk.
    MultiPartParser.spool_max_size = max(MultiPartParser.spool_max_size, speech.MAX_AUDIO_BYTES)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        if s.extra.get("scan_on_start", True):
            s.background(scan_all(s))
        yield
        tasks = list(s.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)  # let each stop before the database closes
        await s.models.close()
        s.db.close()

    app = FastAPI(title="PersonalGPT", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.services = s

    def conversation_or_404(cid: str) -> dict[str, Any]:
        conv = s.conversations.get(cid)
        if conv is None:
            raise HTTPException(404, "No such conversation.")
        return conv

    def stream(events: AsyncIterator[dict[str, Any]]) -> StreamingResponse:
        async def body() -> AsyncIterator[bytes]:
            async for event in events:
                yield sse(event)

        return StreamingResponse(body(), media_type="text/event-stream", headers={"x-accel-buffering": "no"})

    # -- health and resources ----------------------------------------------------------------------
    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        """Is the app able to work? Public (no session cookie) so start.ps1 can wait for it; it holds
        nothing personal."""
        try:
            database = s.db.one("PRAGMA quick_check") == {"quick_check": "ok"}
        except Exception:  # noqa: BLE001  (a broken database is what this reports)
            database = False
        free_gb = shutil.disk_usage(s.settings.personal.anchor or ".").free / 1024**3
        checks = {"database": database, "web": (s.settings.web_dist / "index.html").exists(),
                  "disk": free_gb >= 2.0}  # fmt: skip
        return {"ok": all(checks.values()), "checks": checks, "disk_free_gb": round(free_gb, 1),
                "gpu_busy_with": s.models.gpu_holder()}  # fmt: skip

    @app.get("/api/resources")
    async def resources() -> dict[str, Any]:
        from forge.gpustat import query_gpu

        gpu = query_gpu()
        me = psutil.Process()
        procs = [me, *me.children(recursive=True)]
        rss = 0
        for p in procs:
            try:
                rss += p.memory_info().rss
            except psutil.Error:
                continue
        drives = {}
        for name, path in (("project", s.settings.root), ("system", Path(Path.cwd().anchor))):
            usage = shutil.disk_usage(path)
            drives[name] = {"free_gb": round(usage.free / 1e9, 1), "total_gb": round(usage.total / 1e9, 1)}
        return {
            "gpu": None
            if gpu is None
            else {
                "used_mib": gpu.mem_used_mib,
                "total_mib": gpu.mem_total_mib,
                "temp_c": gpu.temp_c,
                "util_pct": gpu.util_pct,
            },
            "gpu_busy_with": s.models.gpu_holder(),
            "loaded": s.models.loaded(),
            "ram": {
                "app_gb": round(rss / 1e9, 2),
                "free_gb": round(psutil.virtual_memory().available / 1e9, 1),
            },
            "drives": drives,
        }

    @app.get("/api/models")
    async def models() -> dict[str, Any]:
        return {
            "models": s.models.list_models(),
            "loaded": s.models.loaded(),
            "gpu_busy_with": s.models.gpu_holder(),
        }

    # -- conversations -----------------------------------------------------------------------------
    @app.get("/api/conversations")
    async def list_conversations(q: Annotated[str, Query(max_length=200)] = "") -> list[dict[str, Any]]:
        return s.conversations.search(q)

    @app.post("/api/conversations", status_code=201)
    async def create_conversation(body: NewConversation) -> dict[str, Any]:
        return s.conversations.create(**body.model_dump())

    @app.get("/api/conversations/{cid}")
    async def get_conversation(cid: str) -> dict[str, Any]:
        conv = conversation_or_404(cid)
        messages = [m.__dict__ for m in s.conversations.messages(cid)]
        return {**conv, "messages": messages, "pending_actions": s.tools.pending(cid)}

    @app.patch("/api/conversations/{cid}")
    async def patch_conversation(cid: str, body: ConversationPatch) -> dict[str, Any]:
        conversation_or_404(cid)
        updated = s.conversations.update(cid, **body.model_dump(exclude_unset=True))
        assert updated is not None
        return updated

    @app.delete("/api/conversations/{cid}", status_code=204)
    async def delete_conversation(cid: str) -> Response:
        sent = s.conversations.image_ids(cid)
        if not s.conversations.delete(cid):
            raise HTTPException(404, "No such conversation.")
        s.uploads.delete(sent - s.conversations.image_ids())  # keep a picture another chat still uses
        s.files.forget_cached_vectors()  # its dropped files went with it (foreign keys cascade)
        shutil.rmtree(s.settings.personal / "attachments" / cid, ignore_errors=True)
        return Response(status_code=204)

    @app.get("/api/conversations/{cid}/export.md")
    async def export_conversation(cid: str) -> PlainTextResponse:
        conversation_or_404(cid)
        text = s.conversations.to_markdown(cid)
        headers = {"content-disposition": 'attachment; filename="conversation.md"'}
        return PlainTextResponse(text, media_type="text/markdown; charset=utf-8", headers=headers)

    # -- chat --------------------------------------------------------------------------------------
    def with_images(opts: TurnOptions, ids: Sequence[str]) -> TurnOptions:
        try:
            images = tuple(s.uploads.read_image(i) for i in ids)
        except UploadError as exc:
            raise HTTPException(400, str(exc)) from None
        return dataclasses.replace(opts, images=images, image_ids=tuple(ids))

    def saved_image_ids(cid: str, mid: str | None) -> list[str]:
        """The pictures sent with a question (the last one when `mid` is None), to send them again."""
        users = [m for m in s.conversations.messages(cid) if m.role == "user" and mid in (None, m.id)]
        return list(users[-1].meta.get("image_ids", [])) if users else []

    @app.post("/api/conversations/{cid}/messages")
    async def send(cid: str, body: SendBody) -> StreamingResponse:
        conversation_or_404(cid)
        opts = TurnOptions(
            thinking=body.thinking,
            model_id=body.model_id,
            max_tokens=body.max_tokens,
            pasted=tuple(body.pasted),
        )
        return stream(s.chat.send(cid, body.text, with_images(opts, body.image_ids)))

    @app.post("/api/conversations/{cid}/regenerate")
    async def regenerate(cid: str, body: TurnBody) -> StreamingResponse:
        conversation_or_404(cid)
        opts = TurnOptions(thinking=body.thinking, model_id=body.model_id, max_tokens=body.max_tokens)
        return stream(s.chat.regenerate(cid, with_images(opts, saved_image_ids(cid, None))))

    @app.post("/api/conversations/{cid}/messages/{mid}/edit")
    async def edit(cid: str, mid: str, body: SendBody) -> StreamingResponse:
        conversation_or_404(cid)
        opts = TurnOptions(
            thinking=body.thinking,
            model_id=body.model_id,
            max_tokens=body.max_tokens,
            pasted=tuple(body.pasted),
        )
        ids = body.image_ids or saved_image_ids(cid, mid)
        return stream(s.chat.edit(cid, mid, body.text, with_images(opts, ids)))

    @app.post("/api/conversations/{cid}/stop")
    async def stop(cid: str) -> dict[str, bool]:
        return {"stopped": s.chat.stop(cid)}

    # -- approvals ---------------------------------------------------------------------------------
    @app.get("/api/actions")
    async def actions() -> list[dict[str, Any]]:
        return s.tools.pending()

    @app.post("/api/actions/{aid}")
    async def decide(aid: str, body: Decision) -> dict[str, Any]:
        try:
            return s.tools.decide(aid, body.approve)
        except KeyError:
            raise HTTPException(404, "This action was already decided or does not exist.") from None

    # -- notes and to-dos (the user's own edits need no approval: they are the user's action) ------
    @app.get("/api/notes")
    async def notes() -> dict[str, Any]:
        return {
            "notes": s.db.all("SELECT * FROM notes ORDER BY updated DESC"),
            "todos": [
                {**t, "done": bool(t["done"])} for t in s.db.all("SELECT * FROM todos ORDER BY created")
            ],
        }

    @app.delete("/api/notes/{nid}", status_code=204)
    async def delete_note(nid: str) -> Response:
        s.db.execute("DELETE FROM notes WHERE id = ?", (nid,))
        return Response(status_code=204)

    @app.delete("/api/todos/{tid}", status_code=204)
    async def delete_todo(tid: str) -> Response:
        s.db.execute("DELETE FROM todos WHERE id = ?", (tid,))
        return Response(status_code=204)

    # -- files -------------------------------------------------------------------------------------
    def folder_or_404(fid: str) -> dict[str, Any]:
        folder = next((f for f in s.files.folders() if f["id"] == fid), None)
        if folder is None:
            raise HTTPException(404, "No such folder.")
        return folder

    @app.get("/api/folders")
    async def folders() -> dict[str, Any]:
        demo = str(s.settings.demo_files.resolve())
        listed = [{**f, "demo": f["path"] == demo} for f in s.files.folders()]
        return {"folders": listed, "types": s.files.supported()}

    @app.post("/api/folders", status_code=201)
    async def add_folder(body: FolderBody) -> dict[str, Any]:
        try:
            folder = s.files.add_folder(body.path)
        except FolderError as exc:
            raise HTTPException(400, str(exc)) from None
        s.background(s.files.scan(folder["id"]))
        return folder

    @app.post("/api/folders/{fid}/scan", status_code=202)
    async def rescan_folder(fid: str) -> dict[str, Any]:
        folder = folder_or_404(fid)
        s.background(s.files.scan(fid))
        return folder

    @app.delete("/api/folders/{fid}", status_code=204)
    async def remove_folder(fid: str) -> Response:
        folder_or_404(fid)
        s.files.remove_folder(fid)
        return Response(status_code=204)

    @app.get("/api/folders/{fid}/problems")
    async def folder_problems(fid: str) -> list[dict[str, Any]]:
        folder_or_404(fid)
        return s.files.problems(fid)

    @app.get("/api/passages/{chunk_id}")
    async def passage(chunk_id: int) -> dict[str, Any]:
        found = s.files.passage(chunk_id)
        if found is None:
            raise HTTPException(404, "That passage is no longer in the index. The file may have changed.")
        return found

    @app.get("/api/search")
    async def search(q: Annotated[str, Query(min_length=1, max_length=500)]) -> dict[str, Any]:
        result = await s.files.search(q)
        return {
            "found": result.found,
            "best": result.best,
            "hits": [h.source(i + 1) for i, h in enumerate(result.hits)],
        }

    # -- memory (the user's own edits on the Memory page need no approval) ---------------------------
    @app.get("/api/memories")
    async def memories() -> list[dict[str, Any]]:
        return s.memory.all()

    @app.post("/api/memories", status_code=201)
    async def add_memory(body: MemoryBody) -> dict[str, Any]:
        try:
            return s.memory.add(body.text, "user")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.patch("/api/memories/{mid}")
    async def edit_memory(mid: str, body: MemoryBody) -> dict[str, Any]:
        try:
            memory = s.memory.update(mid, body.text)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if memory is None:
            raise HTTPException(404, "No such memory.")
        return memory

    @app.delete("/api/memories/{mid}", status_code=204)
    async def delete_memory(mid: str) -> Response:
        if not s.memory.delete(mid):
            raise HTTPException(404, "No such memory.")
        return Response(status_code=204)

    # -- personas ----------------------------------------------------------------------------------
    @app.get("/api/personas")
    async def personas() -> list[dict[str, Any]]:
        return s.personas.all()

    @app.post("/api/personas", status_code=201)
    async def create_persona(body: PersonaBody) -> dict[str, Any]:
        return s.personas.create(body.name, body.system_prompt)

    @app.put("/api/personas/{pid}")
    async def update_persona(pid: str, body: PersonaBody) -> dict[str, Any]:
        persona = s.personas.update(pid, body.name, body.system_prompt)
        if persona is None:
            raise HTTPException(404, "No such persona.")
        return persona

    @app.delete("/api/personas/{pid}", status_code=204)
    async def delete_persona(pid: str) -> Response:
        if not s.personas.delete(pid):
            raise HTTPException(404, "No such persona.")
        return Response(status_code=204)

    # -- settings ----------------------------------------------------------------------------------
    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return {k: s.db.get_setting(k) for k in sorted(ALLOWED_SETTINGS)}

    @app.put("/api/settings")
    async def put_settings(body: SettingsBody) -> dict[str, Any]:
        unknown = set(body.values) - ALLOWED_SETTINGS
        if unknown:
            raise HTTPException(400, f"Unknown setting(s): {', '.join(sorted(unknown))}")
        wrong = sorted(key for key, value in body.values.items() if not _fits(value, SETTING_TYPES[key]))
        if wrong:
            raise HTTPException(400, f"Wrong type for setting(s): {', '.join(wrong)}")
        style_before = _style_model(s)
        for key, value in body.values.items():
            s.db.set_setting(key, value)
        if "style_adapter" in body.values and style_before is not None:
            await s.models.restart(style_before)  # the next answer starts it with or without the adapter
        return await get_settings()

    @app.get("/api/style")
    async def get_style() -> dict[str, Any]:
        return style_view(s)

    # -- Forge studio ---------------------------------------------------------------------------------
    studio = Studio(s.settings.root, s.settings.runs, s.models.lock)

    def studio_call(fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except KeyError:
            raise HTTPException(404, "No such run.") from None
        except StudioError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.get("/api/forge/runs")
    async def forge_runs() -> list[dict[str, Any]]:
        return await asyncio.to_thread(studio.all_runs)

    @app.get("/api/forge/runs/{run_id}")
    async def forge_run(run_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(studio_call, lambda: studio.detail(run_id))

    @app.post("/api/forge/runs/{run_id}/control")
    async def forge_control(run_id: str, body: ControlBody) -> dict[str, Any]:
        return studio_call(lambda: studio.control(run_id, body.action))

    @app.get("/api/forge/configs")
    async def forge_configs() -> list[dict[str, Any]]:
        return await asyncio.to_thread(studio.config_files)

    @app.post("/api/forge/start")
    async def forge_start(body: StartBody) -> dict[str, Any]:
        return studio_call(lambda: studio.start(body.config))

    @app.post("/api/forge/runs/{run_id}/inspect")
    async def forge_inspect(run_id: str, body: InspectBody) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(studio_call, lambda: studio.inspect(run_id, body.text))
        except ValueError as exc:  # empty after tokenising
            raise HTTPException(400, str(exc)) from None

    # -- your data: export, restore, delete everything (section 6H) ------------------------------------
    from starlette.background import BackgroundTask

    @app.get("/api/privacy/export")
    async def export_everything() -> FileResponse:
        s.settings.personal.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=s.settings.personal, prefix=".export-"))
        name = f"personalgpt-export-{time.strftime('%Y-%m-%d')}.zip"
        await asyncio.to_thread(backup.export_zip, s.db, s.settings.personal, folder / name)
        return FileResponse(
            folder / name, media_type="application/zip", filename=name,
            background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True),
        )  # fmt: skip

    @app.post("/api/privacy/restore")
    async def restore_everything(file: UploadFile) -> dict[str, Any]:
        s.settings.personal.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=s.settings.personal, prefix=".restore-") as tmp:
            archive = Path(tmp) / "export.zip"
            with archive.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    out.write(chunk)
            try:
                result = await asyncio.to_thread(
                    backup.restore_zip, s.db, s.settings.personal, archive, s.settings.root
                )
            except backup.BackupError as exc:
                raise HTTPException(400, str(exc)) from exc
        s.files.forget_cached_vectors()
        return result

    @app.post("/api/privacy/delete-all")
    async def delete_everything(body: DeleteAllBody) -> dict[str, Any]:
        if body.confirm != "delete everything":
            raise HTTPException(400, 'Type "delete everything" to confirm.')
        deleted = await asyncio.to_thread(backup.delete_everything, s.db, s.settings.personal)
        s.files.forget_cached_vectors()
        return {"deleted": deleted}

    # -- uploads -----------------------------------------------------------------------------------

    @app.post("/api/images", status_code=201)
    async def upload_image(file: UploadFile) -> dict[str, Any]:
        data = await file.read()
        try:
            return s.uploads.save_image(data)
        except UploadError as exc:
            raise HTTPException(400, str(exc)) from None

    # -- speech --------------------------------------------------------------------------------------
    # Recordings are kept in memory only: never written to disk, logged or stored with the conversation.
    @app.post("/api/speech/transcribe")
    async def transcribe(file: UploadFile, language: str | None = None) -> dict[str, Any]:
        wanted = language or s.db.get_setting("speech_language") or "en"
        detect = wanted == "auto" and len(speech.INPUT_LANGUAGES) > 1
        if not detect and wanted not in speech.INPUT_LANGUAGES:
            names = ", ".join(speech.INPUT_LANGUAGES.values())
            raise HTTPException(400, f"Spoken questions can be in: {names}.")
        data = bytearray()
        while chunk := await file.read(1024 * 1024):
            data += chunk
            if len(data) > speech.MAX_AUDIO_BYTES:
                raise HTTPException(413, "The recording is larger than 25 MB.")
        try:
            samples, rate = speech.decode_wav(bytes(data))
        except speech.AudioError as exc:
            raise HTTPException(400, str(exc)) from None
        audio = speech.resample(samples, rate)
        if len(audio) < speech.STT_RATE // 4 or float(np.sqrt(np.mean(audio**2))) < SILENCE_RMS:
            return {"text": "", "notice": "No speech was heard. Check the microphone and try again."}
        try:
            stt = await s.models.transcriber()
        except ModelUnavailableError as exc:
            raise HTTPException(503, str(exc)) from None
        chosen = None if detect else wanted
        result = await stt.transcribe(audio, chosen)
        notice = None
        if stt.model_id == STT_CPU:
            notice = "Transcribed with Whisper small (the larger one does not fit now), so check the words."
        if not result.text:
            notice = "No words were recognised. Try again a little closer to the microphone."
        return {
            "text": result.text,
            "language": chosen,
            "audio_s": result.audio_s,
            "model": stt.model_id,
            "device": stt.device,
            "notice": notice,
        }

    @app.post("/api/speech/plan")
    async def speech_plan(body: PlanBody) -> dict[str, Any]:
        """Split an answer into the pieces that are spoken one after another."""
        text = speech.speakable(body.text)
        if not text:
            return {"chunks": [], "reason": "There is nothing to read aloud in this answer."}
        if not speech.mostly_latin(text):
            return {
                "chunks": [],
                "reason": "Spoken replies are in English only, so this answer is shown but not read aloud.",
            }
        return {"chunks": speech.chunks(text), "reason": None}

    @app.get("/api/speech/voices")
    async def speech_voices() -> dict[str, Any]:
        try:
            speaker = await s.models.speaker()
        except ModelUnavailableError as exc:
            raise HTTPException(503, str(exc)) from None
        # Kokoro reads English text only: American (a) and British (b) English voices (decision 4).
        english = [v for v in await speaker.voices() if v[:1] in ("a", "b")]
        languages = [{"code": k, "name": v} for k, v in speech.INPUT_LANGUAGES.items()]
        if len(languages) > 1:
            languages.insert(0, {"code": "auto", "name": "Detect automatically"})
        return {"voices": english, "default": DEFAULT_VOICE, "languages": languages}

    @app.post("/api/speech/say")
    async def say(body: SayBody) -> Response:
        try:
            speaker = await s.models.speaker()
        except ModelUnavailableError as exc:
            raise HTTPException(503, str(exc)) from None
        name = body.voice or s.db.get_setting("voice") or DEFAULT_VOICE
        if name not in await speaker.voices() or name[:1] not in ("a", "b"):
            raise HTTPException(400, f"Unknown voice: {name}")
        speed = body.speed or float(s.db.get_setting("speech_rate") or 1.0)
        audio = await speaker.speak(body.text, name, min(2.0, max(0.5, speed)))
        return Response(audio, media_type="audio/wav")  # the security middleware adds no-store

    # -- files dropped into a conversation -----------------------------------------------------------
    @app.get("/api/conversations/{cid}/attachments")
    async def list_attachments(cid: str) -> dict[str, Any]:
        conversation_or_404(cid)
        files = s.files.attachments(cid)
        whole = sum(f["chars"] for f in files if f["state"] == "indexed") <= INLINE_CHARS
        return {"files": files, "read_whole": whole, "inline_chars": INLINE_CHARS}

    @app.post("/api/conversations/{cid}/attachments", status_code=201)
    async def attach_file(cid: str, file: UploadFile) -> dict[str, Any]:
        conversation_or_404(cid)
        name = attachments.safe_name(file.filename or "file")
        try:
            attachments.check_type(name)
        except attachments.AttachmentError as exc:
            raise HTTPException(400, str(exc)) from None
        data = bytearray()
        while chunk := await file.read(1024 * 1024):
            data += chunk
            if attachments.too_large(len(data)):
                raise HTTPException(413, attachments.TOO_LARGE)
        directory = s.settings.personal / "attachments" / cid
        directory.mkdir(parents=True, exist_ok=True)
        target = attachments.unique_path(directory, name)
        target.write_bytes(bytes(data))
        folder_id = s.files.attachment_folder(cid, directory)
        return await s.files.add_attachment(folder_id, target)

    @app.delete("/api/conversations/{cid}/attachments/{file_id}", status_code=204)
    async def remove_attachment(cid: str, file_id: str) -> Response:
        path = s.files.remove_attachment(cid, file_id)
        if path is None:
            raise HTTPException(404, "No such file in this conversation.")
        path.unlink(missing_ok=True)
        return Response(status_code=204)

    # -- the web interface -------------------------------------------------------------------------
    dist = s.settings.web_dist

    @app.get("/{path:path}", include_in_schema=False)
    async def web(path: str) -> Response:
        if path.startswith("api/"):
            raise HTTPException(404, "No such endpoint.")
        if not (dist / "index.html").exists():
            return HTMLResponse(PLACEHOLDER)
        candidate = (dist / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(dist.resolve()):
            return FileResponse(candidate)
        return FileResponse(dist / "index.html", headers={"cache-control": "no-cache"})

    app.add_middleware(RequestLog)
    return LocalOnly(app, s.settings, token)  # type: ignore[arg-type]
