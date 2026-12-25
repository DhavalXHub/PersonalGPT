"""The PersonalGPT backend: a FastAPI app served only on 127.0.0.1.

`create_app()` takes its services as an argument so tests run it with a mock engine and a temporary
database. `assistant.__main__` builds the real one. The routes live in `assistant.api`.
"""

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from starlette.formparsers import MultiPartParser

from assistant import voice as speech
from assistant.api import chat, library, studio, system, voice
from assistant.files.paths import inside
from assistant.logs import RequestLog
from assistant.security import LocalOnly
from assistant.services import Services, scan_all

# Starlette writes an upload larger than 1 MB to a temporary file while the request runs. Keeping
# uploads up to the recording cap in memory means a spoken question never touches the disk.
MultiPartParser.spool_max_size = max(MultiPartParser.spool_max_size, speech.MAX_AUDIO_BYTES)

PLACEHOLDER = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>PersonalGPT</title></head>
<body><main><h1>PersonalGPT</h1>
<p>The interface has not been built yet. Run <code>scripts\\setup.ps1</code>.</p>
</main></body></html>"""


def create_app(services: Services, token: str | None = None) -> Any:
    s = services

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
    for area in (system, chat, library, studio, voice):
        app.include_router(area.routes(s))

    dist = s.settings.web_dist.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    async def web(path: str) -> Response:
        if path.startswith("api/"):
            raise HTTPException(404, "No such endpoint.")
        if not (dist / "index.html").exists():
            return HTMLResponse(PLACEHOLDER)
        found = inside(dist, dist / path) if path else None  # a network path is refused unread
        if found is not None:
            return FileResponse(found)
        return FileResponse(dist / "index.html", headers={"cache-control": "no-cache"})

    app.add_middleware(RequestLog)
    return LocalOnly(app, s.settings, token)  # type: ignore[arg-type]
