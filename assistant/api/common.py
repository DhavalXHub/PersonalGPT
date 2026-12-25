"""Helpers more than one router needs."""

from collections.abc import AsyncIterator
from typing import Any

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from assistant.chat import sse
from assistant.services import Services


def conversation_or_404(s: Services, cid: str) -> dict[str, Any]:
    conv = s.conversations.get(cid)
    if conv is None:
        raise HTTPException(404, "No such conversation.")
    return conv


def stream(events: AsyncIterator[dict[str, Any]]) -> StreamingResponse:
    async def body() -> AsyncIterator[bytes]:
        async for event in events:
            yield sse(event)

    return StreamingResponse(body(), media_type="text/event-stream", headers={"x-accel-buffering": "no"})
