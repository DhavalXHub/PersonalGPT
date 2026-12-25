"""Local-server protection: only this machine's browser, on our own origin, with our cookie.

- `Host` must be 127.0.0.1:<port> or localhost:<port>: a DNS-rebinding domain that resolves to
  127.0.0.1 still sends its own name and is refused.
- `Origin`, when sent, must be ours; `Sec-Fetch-Site: cross-site` is refused outright.
- Every /api route except /api/health needs the session cookie: random per server start,
  HTTP-only, SameSite=Strict, set when our page loads. Other sites can neither read it nor send it.
- No CORS headers are ever sent. Every response carries CSP, frame, no-sniff and referrer rules.
- Request bodies are capped by size.
"""

import logging
import re
import secrets
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from assistant import logs
from assistant.config import Settings

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

COOKIE = "pgpt_session"
PUBLIC_API = frozenset({"/api/health"})
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_RESTORE_BYTES = 8 * 1024**3  # a whole export, with every image, dropped file and style adapter
# Routes that take a file get the larger limit; each route also checks its own, smaller limit.
UPLOAD_ROUTES = re.compile(
    r"^/api/(?:images|speech/transcribe|privacy/restore|conversations/[A-Za-z0-9_-]{1,64}/attachments)$"
)

CSP = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data: blob:",
        "media-src 'self' blob:",
        "font-src 'self'",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)
HEADERS = [
    (b"content-security-policy", CSP.encode()),
    (b"x-frame-options", b"DENY"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"permissions-policy", b"microphone=(self), camera=(), geolocation=(), payment=(), usb=()"),
]


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", []):
        if key == name:
            return value.decode("latin-1")
    return None


def _cookie(scope: Scope, name: str) -> str | None:
    raw = _header(scope, b"cookie")
    if not raw:
        return None
    for part in raw.split(";"):
        key, _, value = part.strip().partition("=")
        if key == name:
            return value
    return None


class LocalOnly:
    def __init__(self, app: ASGIApp, settings: Settings, token: str | None = None) -> None:
        self.app = app
        self.settings = settings
        self.token = token or secrets.token_urlsafe(32)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        path: str = scope.get("path", "")
        refusal = self._refusal(scope, path)
        if refusal is not None:
            logs.event("refused", logging.WARNING, status=refusal[0], api=path.startswith("/api/"))
            await _plain(send, refusal[0], refusal[1])
            return
        if scope["type"] == "http":
            limit = MAX_UPLOAD_BYTES if UPLOAD_ROUTES.match(path) else MAX_JSON_BYTES
            if path == "/api/privacy/restore":
                limit = MAX_RESTORE_BYTES
            length = _header(scope, b"content-length")
            if length is not None and (not length.isdigit() or int(length) > limit):
                await _plain(send, 413, "Request too large.")
                return
            receive = _capped(receive, limit)
        set_cookie = scope["type"] == "http" and not path.startswith("/api/") and scope.get("method") == "GET"

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [h for h in message.get("headers", []) if not h[0].startswith(b"access-control-")]
                headers += HEADERS
                if path.startswith("/api/"):
                    headers.append((b"cache-control", b"no-store"))
                if set_cookie:
                    value = f"{COOKIE}={self.token}; HttpOnly; SameSite=Strict; Path=/"
                    headers.append((b"set-cookie", value.encode()))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)

    def _refusal(self, scope: Scope, path: str) -> tuple[int, str] | None:
        host = _header(scope, b"host")
        if host not in self.settings.hosts:
            return 421, "This server only answers at 127.0.0.1 or localhost."
        origin = _header(scope, b"origin")
        if origin is not None and origin not in self.settings.origins:
            return 403, "Requests from other sites are refused."
        fetch_site = _header(scope, b"sec-fetch-site")
        if fetch_site == "cross-site":
            return 403, "Requests from other sites are refused."
        # A page on another localhost port is "same-site" and its requests carry the session cookie,
        # so the API answers only this page's own requests ("same-origin") or a typed address ("none").
        if path.startswith("/api/") and fetch_site not in (None, "same-origin", "none"):
            return 403, "Requests from other sites are refused."
        if path.startswith("/api/") and path not in PUBLIC_API:
            cookie = _cookie(scope, COOKIE)
            if cookie is None or not secrets.compare_digest(cookie, self.token):
                return 401, "Session missing or expired: reload the page."
        return None


def _capped(receive: Receive, limit: int) -> Receive:
    seen = 0

    async def inner() -> Message:
        nonlocal seen
        message = await receive()
        if message["type"] == "http.request":
            seen += len(message.get("body", b""))
            if seen > limit:
                raise ValueError("request body over the size limit")
        return message

    return inner


async def _plain(send: Send, status: int, text: str) -> None:
    body = text.encode()
    headers = [(b"content-type", b"text/plain; charset=utf-8"), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": headers + HEADERS})
    await send({"type": "http.response.body", "body": body})
