"""Conversations and answers: messages, approvals, and the pictures and files sent with them."""

import contextlib
import dataclasses
import shutil
from collections.abc import AsyncIterator, Sequence
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, UploadFile
from fastapi.responses import PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from assistant.api.common import conversation_or_404, stream
from assistant.chat import TurnOptions
from assistant.files import attachments
from assistant.files.extension import INLINE_CHARS
from assistant.services import Services
from assistant.uploads import UploadError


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


class Decision(BaseModel):
    approve: bool


def routes(s: Services) -> APIRouter:
    router = APIRouter()

    def persona_or_400(persona_id: str | None) -> None:
        if persona_id and s.personas.get(persona_id) is None:
            raise HTTPException(400, "That persona no longer exists. Choose another one.")

    # -- conversations -----------------------------------------------------------------------------
    @router.get("/api/conversations")
    async def list_conversations(q: Annotated[str, Query(max_length=200)] = "") -> list[dict[str, Any]]:
        return s.conversations.search(q)

    @router.post("/api/conversations", status_code=201)
    async def create_conversation(body: NewConversation) -> dict[str, Any]:
        persona_or_400(body.persona_id)
        return s.conversations.create(**body.model_dump())

    @router.get("/api/conversations/{cid}")
    async def get_conversation(cid: str) -> dict[str, Any]:
        conv = conversation_or_404(s, cid)
        messages = [m.__dict__ for m in s.conversations.messages(cid)]
        return {**conv, "messages": messages, "pending_actions": s.tools.pending(cid)}

    @router.patch("/api/conversations/{cid}")
    async def patch_conversation(cid: str, body: ConversationPatch) -> dict[str, Any]:
        conversation_or_404(s, cid)
        persona_or_400(body.persona_id)
        updated = s.conversations.update(cid, **body.model_dump(exclude_unset=True))
        assert updated is not None
        return updated

    @router.delete("/api/conversations/{cid}", status_code=204)
    async def delete_conversation(cid: str) -> Response:
        sent = s.conversations.image_ids(cid)
        if not s.conversations.delete(cid):
            raise HTTPException(404, "No such conversation.")
        s.uploads.delete(sent - s.conversations.image_ids())  # keep a picture another chat still uses
        s.files.forget_cached_vectors()  # its dropped files went with it (foreign keys cascade)
        with contextlib.suppress(ValueError):  # an id the app never made names no folder (row 5.2)
            shutil.rmtree(attachments.directory(s.settings.personal, cid), ignore_errors=True)
        return Response(status_code=204)

    @router.get("/api/conversations/{cid}/export.md")
    async def export_conversation(cid: str) -> PlainTextResponse:
        conversation_or_404(s, cid)
        text = s.conversations.to_markdown(cid)
        headers = {"content-disposition": 'attachment; filename="conversation.md"'}
        return PlainTextResponse(text, media_type="text/markdown; charset=utf-8", headers=headers)

    # -- answers -----------------------------------------------------------------------------------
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

    async def tidied(cid: str, events: AsyncIterator[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        """An edit or a new answer replaces questions; their pictures go once no message uses them."""
        before = s.conversations.image_ids(cid)
        try:
            async for event in events:
                yield event
        finally:
            s.uploads.delete(before - s.conversations.image_ids())

    @router.post("/api/conversations/{cid}/messages")
    async def send(cid: str, body: SendBody) -> StreamingResponse:
        conversation_or_404(s, cid)
        opts = TurnOptions(
            thinking=body.thinking,
            model_id=body.model_id,
            max_tokens=body.max_tokens,
            pasted=tuple(body.pasted),
        )
        return stream(s.chat.send(cid, body.text, with_images(opts, body.image_ids)))

    @router.post("/api/conversations/{cid}/regenerate")
    async def regenerate(cid: str, body: TurnBody) -> StreamingResponse:
        conversation_or_404(s, cid)
        opts = TurnOptions(thinking=body.thinking, model_id=body.model_id, max_tokens=body.max_tokens)
        return stream(tidied(cid, s.chat.regenerate(cid, with_images(opts, saved_image_ids(cid, None)))))

    @router.post("/api/conversations/{cid}/messages/{mid}/edit")
    async def edit(cid: str, mid: str, body: SendBody) -> StreamingResponse:
        conversation_or_404(s, cid)
        opts = TurnOptions(
            thinking=body.thinking,
            model_id=body.model_id,
            max_tokens=body.max_tokens,
            pasted=tuple(body.pasted),
        )
        ids = body.image_ids or saved_image_ids(cid, mid)
        return stream(tidied(cid, s.chat.edit(cid, mid, body.text, with_images(opts, ids))))

    @router.post("/api/conversations/{cid}/stop")
    async def stop(cid: str) -> dict[str, bool]:
        return {"stopped": s.chat.stop(cid)}

    # -- approvals ---------------------------------------------------------------------------------
    @router.get("/api/actions")
    async def actions() -> list[dict[str, Any]]:
        return s.tools.pending()

    @router.post("/api/actions/{aid}")
    async def decide(aid: str, body: Decision) -> dict[str, Any]:
        try:
            return s.tools.decide(aid, body.approve)
        except KeyError:
            raise HTTPException(404, "This action was already decided or does not exist.") from None

    # -- pictures and files sent in a conversation -------------------------------------------------
    @router.post("/api/images", status_code=201)
    async def upload_image(file: UploadFile) -> dict[str, Any]:
        data = await file.read()
        try:
            return s.uploads.save_image(data)
        except UploadError as exc:
            raise HTTPException(400, str(exc)) from None

    @router.get("/api/conversations/{cid}/attachments")
    async def list_attachments(cid: str) -> dict[str, Any]:
        conversation_or_404(s, cid)
        files = s.files.attachments(cid)
        whole = sum(f["chars"] for f in files if f["state"] == "indexed") <= INLINE_CHARS
        return {"files": files, "read_whole": whole, "inline_chars": INLINE_CHARS}

    @router.post("/api/conversations/{cid}/attachments", status_code=201)
    async def attach_file(cid: str, file: UploadFile) -> dict[str, Any]:
        conversation_or_404(s, cid)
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
        directory = attachments.directory(s.settings.personal, cid)
        directory.mkdir(parents=True, exist_ok=True)
        target = attachments.unique_path(directory, name)
        target.write_bytes(bytes(data))
        folder_id = s.files.attachment_folder(cid, directory)
        return await s.files.add_attachment(folder_id, target)

    @router.delete("/api/conversations/{cid}/attachments/{file_id}", status_code=204)
    async def remove_attachment(cid: str, file_id: str) -> Response:
        path = s.files.remove_attachment(cid, file_id)
        if path is None:
            raise HTTPException(404, "No such file in this conversation.")
        path.unlink(missing_ok=True)
        return Response(status_code=204)

    return router
