"""The app itself: health, resources and models, settings, and your data (section 6H)."""

import asyncio
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import psutil
from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from assistant import backup, privacy
from assistant.services import Services, style_model, style_view

# Each setting and the type it must have (web/src/api/types.ts); None clears a setting.
SETTING_TYPES: dict[str, type | tuple[type, ...]] = {
    "theme": str,
    "speech_rate": (int, float),
    "voice": str,
    "speech_language": str,
    "speak_replies": bool,
    "style_adapter": bool,
}
ALLOWED_SETTINGS = frozenset(SETTING_TYPES)


class SettingsBody(BaseModel):
    values: dict[str, Any]


class DeleteAllBody(BaseModel):
    confirm: str = Field(max_length=40)


def _fits(value: object, expected: type | tuple[type, ...]) -> bool:
    """None clears a setting. True is not a number here, although Python counts it as one, and neither
    are NaN and infinity, which Python's JSON reader accepts but no JSON reply can carry."""
    if value is None:
        return True
    if isinstance(value, float) and not math.isfinite(value):
        return False
    return isinstance(value, expected) and (expected is bool or not isinstance(value, bool))


def routes(s: Services) -> APIRouter:
    router = APIRouter()

    # -- health, resources and models --------------------------------------------------------------
    @router.get("/api/health")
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

    @router.get("/api/resources")
    async def resources() -> dict[str, Any]:
        # nvidia-smi and the process walk take up to a second: off the event loop, so answers keep streaming.
        return await asyncio.to_thread(read_resources)

    def read_resources() -> dict[str, Any]:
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

    # -- privacy and evaluation pages --------------------------------------------------------------
    @router.get("/api/privacy")
    async def privacy_page() -> dict[str, Any]:
        demo = str(s.settings.demo_files.resolve())
        folders = [f for f in s.files.folders() if f["path"] != demo]
        notes = s.db.one("SELECT COUNT(*) AS n FROM notes")
        todos = s.db.one("SELECT COUNT(*) AS n FROM todos")
        return {
            "network": privacy.network(s.settings.runs),
            "locations": privacy.locations(s.settings),
            "indexed": {
                "folders": len(folders),
                "files": sum(f["indexed_files"] for f in folders),
                "passages": sum(f["passages"] for f in folders),
            },
            "remembered": {
                "memories": len(s.memory.all()),
                "notes": notes["n"] if notes else 0,
                "todos": todos["n"] if todos else 0,
            },
        }

    @router.get("/api/evaluations")
    async def evaluations() -> dict[str, Any]:
        """The section 10 results as `docs/EVALUATION.md` shows them, each with its commands and the date
        of its newest result file. Built from the saved files on each request: nothing is cached."""
        return await asyncio.to_thread(read_evaluations)

    def read_evaluations() -> dict[str, Any]:
        from evals import report

        sections = [
            {"title": sec.title, "markdown": sec.build().strip(), "commands": list(sec.commands),
             "updated": report.updated(sec)}
            for sec in report.SECTIONS
        ]  # fmt: skip
        return {"command": r"scripts\eval.ps1", "sections": sections}

    @router.get("/api/models")
    async def models() -> dict[str, Any]:
        return {
            "models": s.models.list_models(),
            "loaded": s.models.loaded(),
            "gpu_busy_with": s.models.gpu_holder(),
        }

    # -- settings ----------------------------------------------------------------------------------
    @router.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return {k: s.db.get_setting(k) for k in sorted(ALLOWED_SETTINGS)}

    @router.put("/api/settings")
    async def put_settings(body: SettingsBody) -> dict[str, Any]:
        unknown = set(body.values) - ALLOWED_SETTINGS
        if unknown:
            raise HTTPException(400, f"Unknown setting(s): {', '.join(sorted(unknown))}")
        wrong = sorted(key for key, value in body.values.items() if not _fits(value, SETTING_TYPES[key]))
        if wrong:
            raise HTTPException(400, f"Wrong type for setting(s): {', '.join(wrong)}")
        style_before = style_model(s)
        for key, value in body.values.items():
            s.db.set_setting(key, value)
        if "style_adapter" in body.values and style_before is not None:
            await s.models.restart(style_before)  # the next answer starts it with or without the adapter
        return await get_settings()

    @router.get("/api/style")
    async def get_style() -> dict[str, Any]:
        return style_view(s)

    # -- your data: export, restore, delete everything ---------------------------------------------
    @router.get("/api/privacy/export")
    async def export_everything() -> FileResponse:
        s.settings.personal.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=s.settings.personal, prefix=".export-"))
        name = f"personalgpt-export-{time.strftime('%Y-%m-%d')}.zip"
        await asyncio.to_thread(backup.export_zip, s.db, s.settings.personal, folder / name)
        return FileResponse(
            folder / name, media_type="application/zip", filename=name,
            background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True),
        )  # fmt: skip

    @router.post("/api/privacy/restore")
    async def restore_everything(file: UploadFile) -> dict[str, Any]:
        s.settings.personal.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=s.settings.personal, prefix=".restore-") as tmp:
            archive = Path(tmp) / "export.zip"
            with archive.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    out.write(chunk)
            try:
                result = await asyncio.to_thread(
                    backup.restore_zip,
                    s.db,
                    s.settings.personal,
                    archive,
                    s.settings.root,
                    s.settings.demo_files,
                )
            except backup.BackupError as exc:
                raise HTTPException(400, str(exc)) from exc
        s.files.forget_cached_vectors()
        return result

    @router.post("/api/privacy/delete-all")
    async def delete_everything(body: DeleteAllBody) -> dict[str, Any]:
        if body.confirm != "delete everything":
            raise HTTPException(400, 'Type "delete everything" to confirm.')
        try:
            deleted = await asyncio.to_thread(backup.delete_everything, s.db, s.settings.personal)
        except backup.BackupError as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            s.files.forget_cached_vectors()
        return {"deleted": deleted}

    return router
