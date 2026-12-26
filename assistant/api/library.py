"""What the person keeps: folders and their passages, memories, notes and to-dos, personas.

The person's own edits here need no approval: they are the person's action, not the model's.
"""

from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from assistant.files.paths import FolderError
from assistant.services import Services


class FolderBody(BaseModel):
    path: str = Field(..., min_length=1, max_length=1000)


class MemoryBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class PersonaBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    system_prompt: str = Field(..., max_length=8000)


def routes(s: Services) -> APIRouter:
    router = APIRouter()

    # -- folders and passages ----------------------------------------------------------------------
    def folder_or_404(fid: str) -> dict[str, Any]:
        folder = next((f for f in s.files.folders() if f["id"] == fid), None)
        if folder is None:
            raise HTTPException(404, "No such folder.")
        return folder

    @router.get("/api/folders")
    async def folders() -> dict[str, Any]:
        demo = str(s.settings.demo_files.resolve())
        listed = [{**f, "demo": f["path"] == demo} for f in s.files.folders()]
        return {"folders": listed, "types": s.files.supported()}

    @router.post("/api/folders", status_code=201)
    async def add_folder(body: FolderBody) -> dict[str, Any]:
        try:
            folder = s.files.add_folder(body.path)
        except FolderError as exc:
            raise HTTPException(400, str(exc)) from None
        s.background(s.files.scan(folder["id"]))
        return folder

    @router.post("/api/folders/{fid}/scan", status_code=202)
    async def rescan_folder(fid: str) -> dict[str, Any]:
        folder = folder_or_404(fid)
        s.background(s.files.scan(fid))
        return folder

    @router.delete("/api/folders/{fid}", status_code=204)
    async def remove_folder(fid: str) -> Response:
        folder_or_404(fid)
        s.files.remove_folder(fid)
        return Response(status_code=204)

    @router.get("/api/folders/{fid}/problems")
    async def folder_problems(fid: str) -> list[dict[str, Any]]:
        folder_or_404(fid)
        return s.files.problems(fid)

    @router.get("/api/passages/{chunk_id}")
    async def passage(chunk_id: int) -> dict[str, Any]:
        found = s.files.passage(chunk_id)
        if found is None:
            raise HTTPException(404, "That passage is no longer in the index. The file may have changed.")
        return found

    @router.get("/api/search")
    async def search(q: Annotated[str, Query(min_length=1, max_length=500)]) -> dict[str, Any]:
        result = await s.files.search(q)
        return {
            "found": result.found,
            "best": result.best,
            "hits": [h.source(i + 1) for i, h in enumerate(result.hits)],
        }

    # -- memories ----------------------------------------------------------------------------------
    @router.get("/api/memories")
    async def memories() -> list[dict[str, Any]]:
        return s.memory.all()

    @router.post("/api/memories", status_code=201)
    async def add_memory(body: MemoryBody) -> dict[str, Any]:
        try:
            return s.memory.add(body.text, "user")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @router.patch("/api/memories/{mid}")
    async def edit_memory(mid: str, body: MemoryBody) -> dict[str, Any]:
        try:
            memory = s.memory.update(mid, body.text)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if memory is None:
            raise HTTPException(404, "No such memory.")
        return memory

    @router.delete("/api/memories/{mid}", status_code=204)
    async def delete_memory(mid: str, updated: Annotated[float | None, Query()] = None) -> Response:
        """`updated`: delete only if the memory is unchanged since then (buttons in chat answers)."""
        if not s.memory.delete(mid, updated):
            if s.memory.get(mid) is not None:
                raise HTTPException(409, "This memory was edited after that answer.")
            raise HTTPException(404, "No such memory.")
        return Response(status_code=204)

    # -- notes and to-dos --------------------------------------------------------------------------
    @router.get("/api/notes")
    async def notes() -> dict[str, Any]:
        return {
            "notes": s.db.all("SELECT * FROM notes ORDER BY updated DESC"),
            "todos": [
                {**t, "done": bool(t["done"])} for t in s.db.all("SELECT * FROM todos ORDER BY created")
            ],
        }

    @router.delete("/api/notes/{nid}", status_code=204)
    async def delete_note(nid: str) -> Response:
        s.db.execute("DELETE FROM notes WHERE id = ?", (nid,))
        return Response(status_code=204)

    @router.delete("/api/todos/{tid}", status_code=204)
    async def delete_todo(tid: str) -> Response:
        s.db.execute("DELETE FROM todos WHERE id = ?", (tid,))
        return Response(status_code=204)

    # -- personas ----------------------------------------------------------------------------------
    @router.get("/api/personas")
    async def personas() -> list[dict[str, Any]]:
        return s.personas.all()

    @router.post("/api/personas", status_code=201)
    async def create_persona(body: PersonaBody) -> dict[str, Any]:
        return s.personas.create(body.name, body.system_prompt)

    @router.put("/api/personas/{pid}")
    async def update_persona(pid: str, body: PersonaBody) -> dict[str, Any]:
        persona = s.personas.update(pid, body.name, body.system_prompt)
        if persona is None:
            raise HTTPException(404, "No such persona.")
        return persona

    @router.delete("/api/personas/{pid}", status_code=204)
    async def delete_persona(pid: str) -> Response:
        if not s.personas.delete(pid):
            raise HTTPException(404, "No such persona.")
        return Response(status_code=204)

    return router
