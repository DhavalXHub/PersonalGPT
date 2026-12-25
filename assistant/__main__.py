"""Start the backend: `python -m assistant` (scripts\\start.ps1 does this).

Binds to 127.0.0.1 only, installs the socket guard before anything else runs, and keeps no
access log (URLs can carry search words).
"""

import asyncio
import contextlib
import logging
from collections.abc import AsyncGenerator
from typing import Any

import uvicorn

from assistant import logs, netguard
from assistant.app import create_app
from assistant.config import Settings
from assistant.services import build_services

HOST = "127.0.0.1"


def main() -> None:
    netguard.install()
    settings = Settings.from_env()
    logs.setup(settings.personal / "logs")
    logs.event("started", port=settings.port)
    services = build_services(settings)
    app = create_app(services)
    inner: Any = app.app

    original = inner.router.lifespan_context

    @contextlib.asynccontextmanager
    async def lifespan(a: Any) -> AsyncGenerator[None]:
        watcher = asyncio.create_task(services.models.watch())
        async with original(a):
            try:
                yield
            finally:
                watcher.cancel()  # before the models close, so it cannot unload one mid-shutdown

    inner.router.lifespan_context = lifespan
    logging.getLogger("uvicorn.access").disabled = True
    uvicorn.run(
        app, host=HOST, port=settings.port, access_log=False, log_level="warning", server_header=False
    )


if __name__ == "__main__":
    main()
