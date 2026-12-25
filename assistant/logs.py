"""Structured logs: one JSON line per request and per notable event, in `personal/logs/app.jsonl`.

A log line never holds what you wrote or read: no request or answer text, no query strings (they can
carry search words), no file names and no exception messages (they can quote a file path or a
passage). It records the route pattern (`/api/conversations/{cid}`), the status, the time taken, a
request ID that the reply carries in `X-Request-ID`, and for an error its type and stack frames.
"""

import json
import logging
import logging.handlers
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

LOGGER = "personalgpt"
log = logging.getLogger(LOGGER)
log.addHandler(logging.NullHandler())  # until setup() runs, lines go nowhere (not to the console)


class JsonLines(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, Any] = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created))
            + f".{int(record.msecs):03d}",
            "level": record.levelname.lower(),
            "event": record.getMessage(),
        }
        line.update(getattr(record, "fields", {}))
        return json.dumps(line, ensure_ascii=False)


def setup(folder: Path, max_bytes: int = 2 * 1024 * 1024, keep: int = 3) -> Path:
    """Send this app's log lines to a rotating file (2 MB, three old files kept)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "app.jsonl"
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    handler = logging.handlers.RotatingFileHandler(
        path, maxBytes=max_bytes, backupCount=keep, encoding="utf-8"
    )
    handler.setFormatter(JsonLines())
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    return path


def event(name: str, level: int = logging.INFO, **fields: Any) -> None:
    log.log(level, name, extra={"fields": fields})


def frames(exc: BaseException) -> list[str]:
    """Where an error happened, without its message: `file:line in function` for each frame."""
    return [
        f"{Path(f.filename).name}:{f.lineno} in {f.name}" for f in traceback.extract_tb(exc.__traceback__)
    ]


class RequestLog:
    """Give every request an ID, log it when it ends, and turn an unhandled error into a 500 that
    names the request ID instead of a stack trace."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = uuid.uuid4().hex[:12]
        scope.setdefault("state", {})["request_id"] = rid
        started = time.perf_counter()
        status = 0
        replied = False

        async def send_with_id(message: Message) -> None:
            nonlocal status, replied
            if message["type"] == "http.response.start":
                status = int(message["status"])
                replied = True
                message["headers"] = [*message.get("headers", []), (b"x-request-id", rid.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception as exc:  # noqa: BLE001  (every unhandled error gets a logged 500)
            status = 500
            event("error", logging.ERROR, request_id=rid, route=_route(scope), error=type(exc).__name__,
                  frames=frames(exc))  # fmt: skip
            if not replied:
                body = json.dumps(
                    {"detail": f"Something went wrong. The log names this request {rid}."}
                ).encode()
                await send({"type": "http.response.start", "status": 500, "headers": [
                    (b"content-type", b"application/json"), (b"x-request-id", rid.encode())]})  # fmt: skip
                await send({"type": "http.response.body", "body": body})
        finally:
            ms = round((time.perf_counter() - started) * 1000, 1)
            level = logging.WARNING if status >= 500 else logging.INFO
            event("request", level, request_id=rid, method=scope.get("method"), route=_route(scope),
                  status=status, ms=ms)  # fmt: skip


def _route(scope: Scope) -> str:
    route = scope.get("route")
    template = getattr(route, "path", None)
    if isinstance(template, str):
        return template
    return "(no route)"
