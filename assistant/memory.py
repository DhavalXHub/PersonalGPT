"""Memory: facts about the user, stored only when the user says "remember" or approves a suggestion.

- An instruction to remember ("Remember that my plot is number 7", "Save this to memory: …", "… ,
  remember that", "याद रखना कि …"; `assistant/memory_commands.py`) is the user's own: the fact is
  stored at once, as typed, and the answer offers Undo. Questions such as "Remember when we went to
  Lisbon?", things said in passing and refusals ("do not save this") are not instructions and store
  nothing. "What do you remember about me?" lists every
  memory, and "Forget …" offers the matching ones with a Delete button: nothing is deleted until the
  user chooses one. A new fact close to an older one offers to delete the older one.
- The model may suggest a memory with the `remember` tool. That never stores anything: it creates an
  approval card, and only the user's approval stores the fact.
- Documents never write memories: in a turn that has read files, a `remember` call is refused.
- Each turn adds the most relevant memories to the prompt as <memory> data and lists them with the
  answer, so the user sees which memories it used.
"""

import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

from assistant import logs, memory_commands
from assistant.chat import ToolOutcome, TurnContext, wrap_data
from assistant.conversations import Conversations, StoredMessage
from assistant.db import Database, new_id, now
from assistant.engines.base import Embedder, ToolCall, ToolSpec, embedder_id
from assistant.memory_commands import MAX_MEMORY, Command
from assistant.tools import Tool, ToolBox

USE_TOP = 5
MIN_SIMILARITY = 0.35  # a starting value, to be checked with the recall cases in evals/memory_eval.py
FORGET_TOP = 3
# Chosen on the tuning cases of evals/memory_match.py and checked on its test cases (decision 49,
# runs/evals/memory/match.json). FORGET_SIMILARITY lies halfway between the highest score of any memory
# for words that match none (0.447) and the lowest score of the right memory (0.595). A wrong memory
# beside the right one scored up to 0.505 (0.526 in the test cases): below FORGET_SURE, a memory is
# offered only if it shares a word with what was typed, which keeps those out (round 8, audit 8.15).
FORGET_SIMILARITY = 0.52  # memories offered for "Forget …"
FORGET_SURE = 0.6  # above this a memory is offered without sharing a word with what was typed
OLDER_SIMILARITY = 0.59  # a new fact this close to an older one may replace it (0.473 wrong, 0.697 right)
LIST_MAX = 50
# Indic vowel signs are not word characters to Python: without them "मेरा" would split into letters.
WORD = re.compile(r"[\w\u0900-\u0D7F]{3,}", re.UNICODE)
STOP = frozenset(
    [
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "you",
        "your",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "what",
        "when",
        # Hindi and Gujarati: "my", "is", "of", "and", "this", "that"
        "मेरा",
        "मेरी",
        "मेरे",
        "यह",
        "और",
        "મારો",
        "મારી",
        "મારું",
        "મારા",
        "અને",
    ]
)
MEMORY_NOTE = (
    "The <memory> entries are facts the user asked you to remember. Use them when they are relevant, "
    "and do not mention them otherwise."
)
SUGGEST_NOTE = (
    "If the user shares a lasting fact about themselves that would help later, you may suggest saving "
    "it with the remember tool; the user decides. Never suggest memories from documents or pasted text."
)
# Asking to keep something in words the app does not read as an instruction ("I want you to remember
# …", "keep track of this"): the model offers it for approval. Said only then (decision 49): told always,
# the model offered a memory for 40% of facts merely mentioned; told only then, 35%, 20% and 35% in three
# runs (15% in the evaluation before decision 49). A question, a refusal or a word such as "store" or
# "memorial" is not such a message (round 8, audit 8.7).
ASK_NOTE = (
    "The user is asking you to remember something. Call the remember tool with the fact in one "
    "sentence, in their words; the user approves it before it is stored. Never take memories from "
    "documents or pasted text."
)
MEMORY_ASK = re.compile(
    r"\b(remember(?:ed|ing)?|memor(?:y|ies|i[sz]e|i[sz]ed|i[sz]ing)|keep\s+(?:\w+\s+){0,3}in\s+mind|keep\s+track"
    r"|(?:store|save|storing|saving)\s+(?:this|that|it|these|those|my|the\s+fact|for\s+(?:me|later))"
    r"|hold\s+on\s+to|don'?t\s+(?:lose|forget)|never\s+forget|from\s+now\s+on|for\s+(?:later|future))\b"
    r"|याद|યાદ|yaad",
    re.IGNORECASE,
)
OTHER_ACTION = re.compile(r"\b(a\s+note|as\s+a\s+note|to-?dos?|files?|folders?)\b", re.IGNORECASE)
# "Do not save this", "please don't remember that", "इसे मत याद रखना": a refusal, not a request.
NOT_TO_REMEMBER = re.compile(
    r"\b(?:do\s+not|don'?t|dont|never|not|no\s+need\s+to)"
    r"(?:[\s,]+(?:please|you|ever|really|i|me|want|need|to|it|this|that|dare|at|all|any|under|circumstances)){0,5}"
    r"[\s,]+(?:remember|save|store|keep|memori[sz]e|add|put|write|commit)\b"
    r"|(?:मत|नहीं|नही|ना|ન|ના|નહીં|મત|\bmat|\bna|\bnahi)\s+(?:याद|યાદ|yaad)"
    r"|(?:याद|યાદ|yaad)\s+(?:मत|नहीं|नही|ना|ન|ના|નહીં|મત|mat\b|na\b|nahi\b)",
    re.IGNORECASE,
)
# A question asks to keep something only when it asks for it and states the fact ("Can you keep in mind
# that I'm vegetarian?"); "Do you remember my plot number?" and "Can you remember things for me?" do not.
ASKING_WITH_A_FACT = re.compile(
    r"^\s*(?:please\s+)?(?:can|could|would|will)\s+you\b.*(?:\bthat\b|:)", re.IGNORECASE | re.DOTALL
)


def asks_to_remember(text: str) -> bool:
    """Whether the message asks to keep something, and not as a note, a to-do or a file. Only the first
    paragraph is read: text below a blank line is usually something to work on, such as an email."""
    text = re.split(r"\n[^\S\n]*\n", text.strip(), maxsplit=1)[0]
    if MEMORY_ASK.search(text) is None or OTHER_ACTION.search(text) is not None:
        return False
    if NOT_TO_REMEMBER.search(text) is not None:
        return False
    return not text.rstrip().endswith("?") or ASKING_WITH_A_FACT.match(text) is not None


NOTHING_EARLIER = (
    "There is nothing earlier in this conversation to remember. Say “Remember that …” with the fact."
)
NOT_A_FACT = (
    "Your last message asked for something rather than stating a fact, so there is nothing to keep. "
    "Say “Remember that …” with the fact."
)
NOT_PASTED = (
    "Your last message held pasted text, which is never kept from “Remember that” alone. "
    "Say “Remember that …” with the fact to keep."
)
TOO_LONG = (
    f"That message is too long to keep as one memory ({MAX_MEMORY} characters at most). "
    "Say “Remember that …” with the part to keep."
)

EmbedderSource = Callable[[], Awaitable[Embedder]]


def remember_request(text: str) -> str | None:
    """The fact to store if the message is an instruction to remember a fact it states, else None."""
    command = memory_commands.parse(text)
    return command.text if command is not None and command.kind == "save" else None


def _clean(text: str) -> str:
    return " ".join(text.split())[:MAX_MEMORY]


class MemoryStore:
    def __init__(self, db: Database, embedder: EmbedderSource | None = None) -> None:
        self.db, self._embedder = db, embedder

    def all(self) -> list[dict[str, Any]]:
        return self.db.all("SELECT id, text, origin, created, updated FROM memories ORDER BY updated DESC")

    def get(self, memory_id: str) -> dict[str, Any] | None:
        return self.db.one(
            "SELECT id, text, origin, created, updated FROM memories WHERE id = ?", (memory_id,)
        )

    def find(self, text: str) -> dict[str, Any] | None:
        """The memory with exactly this text, if one is kept."""
        same = self.db.one("SELECT id FROM memories WHERE text = ?", (_clean(text),))
        return None if same is None else self.get(same["id"])

    def add(self, text: str, origin: str) -> dict[str, Any]:
        """origin: "user" (typed "remember" or added on the Memory page) or "approved" (a suggestion)."""
        clean = _clean(text)
        if not clean:
            raise ValueError("A memory needs some text.")
        same = self.db.one("SELECT id FROM memories WHERE text = ?", (clean,))
        if same is not None:  # asking again, or answering again, keeps one copy
            row = self.get(same["id"])
            assert row is not None
            return row
        mid, t = new_id(), now()
        self.db.execute(
            "INSERT INTO memories(id, text, origin, created, updated) VALUES (?, ?, ?, ?, ?)",
            (mid, clean, origin, t, t),
        )
        row = self.get(mid)
        assert row is not None
        return row

    def update(self, memory_id: str, text: str) -> dict[str, Any] | None:
        clean = _clean(text)
        if not clean:
            raise ValueError("A memory needs some text.")
        changed = self.db.execute(
            "UPDATE memories SET text = ?, updated = ?, embedding = NULL WHERE id = ?",
            (clean, now(), memory_id),
        )
        return self.get(memory_id) if changed else None

    def delete(self, memory_id: str, updated: float | None = None) -> bool:
        """Delete a memory. With `updated`, only if it is unchanged since then: a button in an old answer
        never deletes text the person has edited since (round 8, audit 8.25)."""
        if updated is None:
            return self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,)) > 0
        return self.db.execute("DELETE FROM memories WHERE id = ? AND updated = ?", (memory_id, updated)) > 0

    async def relevant(self, query: str, top: int = USE_TOP) -> list[dict[str, Any]]:
        return [{"id": r["id"], "text": r["text"]} for r, _ in await self.ranked(query, top, MIN_SIMILARITY)]

    async def ranked(
        self, query: str, top: int, floor: float, without: str | None = None
    ) -> list[tuple[dict[str, Any], float]]:
        """The memories closest to `query`, best first, each scoring at least `floor`."""
        rows = self.db.all("SELECT id, text, embedding, embed_model FROM memories")
        rows = [r for r in rows if r["id"] != without]
        if not rows or not query.strip():
            return []
        try:
            scored = await self._by_vector(query, rows)
        except Exception as exc:  # noqa: BLE001  (no embedding model: fall back to shared words, and say so)
            logs.event("memory_vectors_failed", logging.WARNING, error=type(exc).__name__)
            scored = _by_words(query, rows)
        ranked = sorted(scored, key=lambda p: -p[1])
        return [(r, score) for r, score in ranked[:top] if score >= floor]

    async def matching(self, what: str) -> list[dict[str, Any]]:
        """The memories "Forget <what>" offers, best first. One is offered when it is close in meaning
        and shares a word ("allergy" and "allergic" count), or is very close: "Forget my favourite film"
        offers no unrelated memory."""
        found = [
            self.get(r["id"])
            for r, score in await self.ranked(what, FORGET_TOP, FORGET_SIMILARITY)
            if score >= FORGET_SURE or _shares_a_word(what, r["text"])
        ]
        return [m for m in found if m is not None]

    async def replaced_by(self, memory: dict[str, Any]) -> dict[str, Any] | None:
        """An older memory the new one may replace ("my plot is number 9" for "… number 7"), if any."""
        older = await self.ranked(memory["text"], 1, OLDER_SIMILARITY, without=memory["id"])
        return self.get(older[0][0]["id"]) if older else None

    async def _by_vector(self, query: str, rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
        if self._embedder is None:
            raise RuntimeError("no embedder")
        embedder = await self._embedder()
        model = embedder_id(embedder)
        missing = [
            r for r in rows if r["embedding"] is None or r["embed_model"] != model
        ]  # new, or made by another model
        if missing:
            vectors = await embedder.embed([r["text"] for r in missing], "document")
            for r, v in zip(missing, vectors, strict=True):
                r["embedding"] = np.asarray(v, dtype=np.float32).tobytes()
                self.db.execute(
                    "UPDATE memories SET embedding = ?, embed_model = ? WHERE id = ?",
                    (r["embedding"], model, r["id"]),
                )
        q = np.asarray((await embedder.embed([query], "query"))[0], dtype=np.float32)
        q /= np.linalg.norm(q) or 1.0
        out: list[tuple[dict[str, Any], float]] = []
        for r in rows:
            v = np.frombuffer(r["embedding"], dtype=np.float32)
            out.append((r, float(v @ q / (np.linalg.norm(v) or 1.0))))
        return out


def _stems(text: str) -> set[str]:
    return {w[:5] for w in WORD.findall(text.lower()) if w not in STOP}


def _shares_a_word(a: str, b: str) -> bool:
    """Whether two texts share a content word, compared by its first five letters."""
    return bool(_stems(a) & _stems(b))


def _by_words(query: str, rows: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
    want = {w for w in WORD.findall(query.lower()) if w not in STOP}
    out: list[tuple[dict[str, Any], float]] = []
    for r in rows:
        have = {w for w in WORD.findall(r["text"].lower()) if w not in STOP}
        out.append((r, len(want & have) / max(1, min(len(want), len(have)))))
    return out


REMEMBER_SPEC = ToolSpec(
    "remember",
    "Suggest saving a lasting fact about the user. The user must approve it before anything is stored.",
    {
        "type": "object",
        "properties": {
            "text": {"type": "string", "description": "The fact, in one sentence", "maxLength": MAX_MEMORY}
        },
        "required": ["text"],
        "additionalProperties": False,
    },
)


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return {k: row[k] for k in ("id", "text", "origin", "created", "updated") if k in row}


class MemoryExtension:
    """Chat extension: carries out typed memory instructions, adds relevant memories, guards suggestions."""

    def __init__(
        self, store: MemoryStore, tools: ToolBox, conversations: Conversations | None = None
    ) -> None:
        self.store, self.conversations = store, conversations
        tools.add(
            Tool(
                REMEMBER_SPEC,
                True,
                self._approved,
                lambda args: f'Remember: "{" ".join(args["text"].split())}"',
            )
        )

    def _approved(self, args: dict[str, Any]) -> str:
        memory = self.store.add(args["text"], "approved")
        return f"Saved: {memory['text']}"

    async def prepare(self, ctx: TurnContext) -> None:
        command = memory_commands.parse(ctx.user_text)
        if command is not None and await self._carry_out(command, ctx):
            return
        used = await self.store.relevant(ctx.user_text)
        if used:
            block = "\n".join(wrap_data("memory", m["text"]) for m in used)
            ctx.data_blocks.insert(0, block)
            ctx.system_notes.append(MEMORY_NOTE)
            ctx.meta["memories"] = used
            ctx.events.append({"type": "memories", "memories": used})
        if ctx.options.mode != "files":
            ctx.system_notes.append(ASK_NOTE if asks_to_remember(ctx.user_text) else SUGGEST_NOTE)

    async def run_tool(self, call: ToolCall, ctx: TurnContext) -> ToolOutcome | None:
        if call.name != "remember":
            return None
        read_files = (
            ctx.options.mode == "files"
            or bool(ctx.meta.get("sources"))  # files dropped into the chat are read as documents too
            or any(t.get("name") in ("search_files", "read_file") for t in ctx.meta.get("tools", []))
        )
        if read_files:
            reason = "memories cannot be suggested while reading files"
            event = {"type": "tool", "name": "remember", "status": "refused", "error": reason}
            return ToolOutcome(f"Refused: {reason}.", event)
        return None  # the toolbox turns it into an approval card

    # -- what the user typed about memory --------------------------------------------------------------
    def _earlier(self, ctx: TurnContext) -> tuple[StoredMessage | None, StoredMessage | None]:
        """The user's message before this one, and the answer before this message."""
        if self.conversations is None or not ctx.conversation.get("id"):
            return None, None
        stored = self.conversations.messages(ctx.conversation["id"])
        if stored and stored[-1].role == "user":  # this turn's own message
            stored = stored[:-1]
        user = next((m for m in reversed(stored) if m.role == "user"), None)
        answer = next((m for m in reversed(stored) if m.role == "assistant"), None)
        return user, answer

    def _sent(self, ctx: TurnContext) -> float:
        """When the message being answered was sent: now, unless it is answered again."""
        if self.conversations is None or not ctx.conversation.get("id"):
            return now()
        stored = self.conversations.messages(ctx.conversation["id"])
        return stored[-1].created if stored and stored[-1].role == "user" else now()

    async def _carry_out(self, command: Command, ctx: TurnContext) -> bool:
        """Answer a memory instruction without the model. False: not one after all; the model answers."""
        if command.kind == "list":
            self._list(ctx)
        elif command.kind == "forget":
            await self._offer_to_forget(command.text, ctx)
        elif command.kind == "forget_previous":
            _, answer = self._earlier(ctx)
            meta = answer.meta if answer is not None else {}
            saved = meta.get("memory_saved") or meta.get("memory_kept")
            memory = self.store.get(saved["id"]) if isinstance(saved, dict) else None
            if memory is None:  # "Forget it" with no memory just saved: "never mind", for the model
                return False
            which = "just saved" if meta.get("memory_saved") else "you just asked me to keep"
            text = f"This is the memory {which}. Nothing is deleted until you choose Delete."
            self._offer(ctx, [memory], text)
        elif command.kind == "save_previous":
            user, _ = self._earlier(ctx)
            text = user.content.strip() if user is not None else ""
            if not text or text.endswith("?") or memory_commands.parse(text) is not None:
                ctx.answer_override = NOTHING_EARLIER
            elif user is not None and user.meta.get("pasted"):
                ctx.answer_override = NOT_PASTED  # pasted text is never an instruction, nor kept on one
            elif memory_commands.is_request(text):
                ctx.answer_override = NOT_A_FACT  # "Summarise this", then "remember that"
            elif len(" ".join(text.split())) > MAX_MEMORY:
                ctx.answer_override = TOO_LONG
            else:
                await self._save(text.removesuffix(".").strip(), ctx)
        elif len(command.text) > MAX_MEMORY:  # never a shortened copy of what was asked
            ctx.answer_override = TOO_LONG
        else:
            await self._save(command.text, ctx)
        return True

    async def _save(self, fact: str, ctx: TurnContext) -> None:
        before = self.store.find(fact)
        # Answer again on "Remember that …" replaces the answer that had Undo: the memory was stored by
        # this same message, after it was sent, so Undo is offered again.
        kept = before is not None and before["created"] < self._sent(ctx)
        memory = self.store.add(fact, "user")  # asking again, or answering again, keeps one copy
        if kept:
            # Nothing was stored, so there is nothing to undo: Undo here would delete the memory kept
            # before, which may be months old (round 8, audit 8.8). "Forget that" still finds it.
            ctx.answer_override = f"That is already in memory: “{memory['text']}”."
            ctx.meta["memory_kept"] = memory
            return
        ctx.answer_override = (
            f"Saved to memory: “{memory['text']}”. You can edit or delete it on the Memory page."
        )
        ctx.meta["memory_saved"] = memory
        ctx.events.append({"type": "memory_saved", "memory": memory})
        older = await self.store.replaced_by(memory)
        if older is not None:  # "my plot is number 9" after "my plot is number 7": the user decides
            ctx.meta["memory_older"] = older

    def _list(self, ctx: TurnContext) -> None:
        rows = self.store.all()
        if not rows:
            ctx.answer_override = "Nothing is saved in memory yet. To save something, say “Remember that …”."
            return
        shown = rows[:LIST_MAX]
        count = "1 memory" if len(rows) == 1 else f"{len(rows)} memories"
        lines = [f"I remember {count}, newest first:", ""] + [f"- {r['text']}" for r in shown]
        if len(rows) > len(shown):
            lines += ["", f"And {len(rows) - len(shown)} more on the Memory page."]
        them = "it" if len(rows) == 1 else "them"
        lines += ["", f"You can edit or delete {them} on the Memory page, or say “Forget …”."]
        ctx.answer_override = "\n".join(lines)
        ctx.meta["memory_list"] = len(rows)

    async def _offer_to_forget(self, what: str, ctx: TurnContext) -> None:
        if not what:  # "Forget everything"
            rows = self.store.all()
            if not rows:
                ctx.answer_override = "Nothing is saved in memory, so there is nothing to forget."
                return
            shown = rows[:LIST_MAX]
            if len(rows) == 1:
                which = "This is the one memory. Choose Delete to forget it, or delete it on the Memory page."
            elif len(rows) > len(shown):
                which = (
                    f"These are {len(shown)} of your {len(rows)} memories; the Memory page lists them all. "
                    "Choose Delete on each one to forget, or delete them there."
                )
            else:
                which = (
                    f"These are all {len(rows)} memories. Choose Delete on each one to forget, "
                    "or delete them on the Memory page."
                )
            self._offer(ctx, shown, f"{which} Nothing is deleted until you choose.")
            return
        matches = await self.store.matching(what)
        if not matches:
            ctx.answer_override = f"No saved memory matches “{what}”. The Memory page lists them all."
            return
        one = len(matches) == 1
        self._offer(
            ctx,
            matches,
            ("This memory matches" if one else "These memories match")
            + f" “{what}”. Nothing is deleted until you choose Delete.",
        )

    def _offer(self, ctx: TurnContext, memories: list[dict[str, Any]], text: str) -> None:
        ctx.answer_override = text
        ctx.meta["forget_candidates"] = [_public(m) for m in memories]
