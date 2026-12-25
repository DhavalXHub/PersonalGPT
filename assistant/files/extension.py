"""Files in chat: dropped files, "My files" mode with citations, and the search_files and read_file tools.

A file dropped into a conversation is given to the model whole when it is short. When it is longer
than INLINE_CHARS, the answer says so and only the passages most relevant to the question are given:
it is searched, never cut off silently.

In "My files" mode the question is searched first. If nothing relevant is found, the answer says so
without asking the model, so it cannot fill the gap from general knowledge. Otherwise the passages
go into the prompt as numbered, tagged data, and the model is asked to cite them as [n].
"""

import asyncio
from pathlib import Path
from typing import Any

from assistant.chat import ToolOutcome, TurnContext, wrap_data
from assistant.engines.base import ToolCall, ToolSpec
from assistant.files.index import FileIndex, Hit
from assistant.files.paths import inside, on_local_drive, readable, through_link
from assistant.files.worker import extract_isolated
from assistant.tools import ToolInputError, check_args

READ_LIMIT = 12_000  # characters of one file the model may read at once
INLINE_CHARS = 12_000  # dropped files up to this size (about 3,000 tokens) go to the model whole
ATTACHED_TOP = 6
ATTACH_NOTE = (
    "The user dropped files into this conversation; their text is in the numbered <document> passages. "
    "Use them to answer when the question is about them, and after each sentence that uses a passage "
    "add its number in square brackets, like [2]."
)
NOT_FOUND = (
    "Not in your files. I searched the folders you added and found nothing that answers this. "
    "Turn off My files for a general answer, or add the folder that holds it."
)
NO_FOLDERS = "You have not added any folders yet. Add one on the Files page, then ask again."
CITE_NOTE = (
    "Answer the question using only the numbered <document> passages in the user's message. "
    "After each sentence that uses a passage, add its number in square brackets, like [2]. "
    "If the passages do not answer the question, reply exactly: Not in your files. "
    "Do not add facts from general knowledge."
)
TOOLS_NOTE = (
    "search_files searches the folders the user added and returns numbered passages; cite them as [n]. "
    "read_file reads one file from those folders by the path a search returned."
)

SEARCH_SPEC = ToolSpec(
    "search_files",
    "Search the user's added folders for passages relevant to a query.",
    {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "What to look for", "maxLength": 500}},
        "required": ["query"],
    },
)
READ_SPEC = ToolSpec(
    "read_file",
    "Read the text of one file from the user's added folders.",
    {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "The file's path as search_files gave it",
                "maxLength": 1000,
            }
        },
        "required": ["path"],
    },
)


def location(hit: Hit) -> str:
    parts = [f"page {hit.page}" if hit.page else "", hit.heading or ""]
    return ", ".join(p for p in parts if p)


class FilesExtension:
    def __init__(self, index: FileIndex) -> None:
        self.index = index

    def _sources(self, ctx: TurnContext) -> list[dict[str, Any]]:
        return ctx.meta.setdefault("sources", [])

    def _documents(self, ctx: TurnContext, hits: list[Hit]) -> tuple[str, list[dict[str, Any]]]:
        sources = self._sources(ctx)
        added: list[dict[str, Any]] = []
        blocks: list[str] = []
        for hit in hits:
            n = len(sources) + 1
            source = hit.source(n)
            sources.append(source)
            added.append(source)
            attrs = {"n": str(n), "file": hit.path}
            if location(hit):
                attrs["location"] = location(hit)
            blocks.append(wrap_data("document", hit.text, **attrs))
        return "\n\n".join(blocks), added

    async def _attached(self, ctx: TurnContext) -> bool:
        """Adds the conversation's dropped files: whole when short, searched when long."""
        cid = ctx.conversation.get("id")
        files = [a for a in self.index.attachments(cid) if a["state"] == "indexed"] if cid else []
        if not files:
            return False
        if sum(a["chars"] for a in files) <= INLINE_CHARS:
            hits = self.index.file_hits([a["id"] for a in files])
        else:
            folder = [files[0]["folder_id"]]
            hits = (await self.index.search(ctx.user_text, top=ATTACHED_TOP, folder_ids=folder)).hits
            names = ", ".join(f"“{a['name']}”" for a in files)
            words = self.index.word_count([a["id"] for a in files])
            verb = "is" if len(files) == 1 else "are"
            note = (
                f"{names} {verb} too long to read whole ({words:,} words), so this answer uses "
                f"the {len(hits)} passages most relevant to your question."
            )
            ctx.meta.setdefault("notices", []).append(note)
            ctx.events.append({"type": "notice", "message": note})
        if not hits:
            return False
        block, _ = self._documents(ctx, hits)
        ctx.data_blocks.append(block)
        ctx.system_notes.append(ATTACH_NOTE)
        return True

    async def prepare(self, ctx: TurnContext) -> None:
        attached = await self._attached(ctx)
        if attached:
            ctx.events.append({"type": "sources", "sources": self._sources(ctx)})
        has_folders = bool(self.index.folders())
        if has_folders:
            ctx.tools += [SEARCH_SPEC, READ_SPEC]
            ctx.system_notes.append(TOOLS_NOTE)
        if ctx.options.mode != "files" or (attached and not has_folders):
            return
        if not has_folders:
            ctx.answer_override = NO_FOLDERS
            ctx.meta["not_in_files"] = True
            return
        result = await self.index.search(ctx.user_text)
        ctx.meta["retrieval"] = {"best": result.best, "found": result.found}
        if not result.found and attached:
            return  # the dropped file may still answer it
        if not result.found:
            ctx.answer_override = NOT_FOUND
            ctx.meta["not_in_files"] = True
            ctx.events.append({"type": "sources", "sources": []})
            return
        block, _ = self._documents(ctx, result.hits)
        ctx.data_blocks.append(block)
        ctx.system_notes.append(CITE_NOTE)
        ctx.events.append({"type": "sources", "sources": self._sources(ctx)})

    async def run_tool(self, call: ToolCall, ctx: TurnContext) -> ToolOutcome | None:
        if call.name not in ("search_files", "read_file"):
            return None
        try:
            if call.name == "search_files":
                args = check_args(SEARCH_SPEC.parameters, call.arguments)
                return await self._search(args["query"], ctx)
            args = check_args(READ_SPEC.parameters, call.arguments)
            return await self._read(args["path"])
        except ToolInputError as exc:
            return ToolOutcome(
                f"Error: {exc}", {"type": "tool", "name": call.name, "status": "error", "error": str(exc)}
            )

    async def _search(self, query: str, ctx: TurnContext) -> ToolOutcome:
        result = await self.index.search(query, top=5)
        if not result.found:
            event = {"type": "tool", "name": "search_files", "status": "ok", "arguments": {"query": query},
                     "result": "Nothing relevant found"}  # fmt: skip
            return ToolOutcome("No relevant passages were found in the user's files.", event)
        block, sources = self._documents(ctx, result.hits)
        event = {"type": "tool", "name": "search_files", "status": "ok", "arguments": {"query": query},
                 "result": f"Found {len(sources)} passages"}  # fmt: skip
        return ToolOutcome(block, event, extra_events=({"type": "sources", "sources": self._sources(ctx)},))

    def _resolve(self, raw: str) -> Path | None:
        """The file, if it lies inside an added folder (never through a link). A name found in more
        than one folder is refused with their full paths, rather than reading whichever comes first,
        which could be the wrong document (round 5, row 5.5)."""
        matches: list[Path] = []
        for folder in self.index.folders():
            root = Path(folder["path"])
            if not on_local_drive(root) or through_link(root):  # a share, or now a link (rows 5.1, 6.5)
                continue
            candidate = Path(raw)
            found = inside(root, candidate if candidate.is_absolute() else root / candidate)
            if found is not None and readable(root, found) and found not in matches:
                matches.append(found)
        if len(matches) > 1:
            listed = "; ".join(str(m) for m in matches[:5])
            raise ToolInputError(f"that name is in more than one added folder; give the full path: {listed}")
        return matches[0] if matches else None

    async def _read(self, raw: str) -> ToolOutcome:
        path = self._resolve(raw)
        if path is None:
            raise ToolInputError("that file is not in a folder the user added")
        result = await asyncio.to_thread(extract_isolated, path)
        if result.error is not None:
            raise ToolInputError(f"the file could not be read: {result.error}")
        text = "\n\n".join(s.text for s in result.sections)
        note = ""
        if len(text) > READ_LIMIT:
            text = text[:READ_LIMIT]
            note = f" (only the first {READ_LIMIT:,} characters; use search_files for the rest)"
        event = {"type": "tool", "name": "read_file", "status": "ok", "arguments": {"path": raw},
                 "result": f"Read {path.name}{note}"}  # fmt: skip
        return ToolOutcome(wrap_data("file", text, path=raw) + note, event)
