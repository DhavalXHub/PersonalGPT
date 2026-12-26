"""The index of the person's folders: scanning, hybrid search and passages for citations.

Text, full-text search (FTS5) and vectors all live in the one SQLite database, so a backup is one
file. Vectors are float32 BLOBs searched exactly with NumPy, which is quick at personal scale
(tens of thousands of passages). Keyword and vector results are fused by rank (reciprocal rank
fusion), then a small local reranker orders the best candidates.
"""

import asyncio
import contextlib
import json
import logging
import os
import re
import sqlite3
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from assistant import logs
from assistant.db import Database, new_id, now
from assistant.engines.base import Embedder, Reranker, embedder_id
from assistant.files.chunk import chunk_sections
from assistant.files.extract import SUPPORTED
from assistant.files.paths import (
    FolderError,
    check_folder,
    inside,
    on_local_drive,
    overlap,
    through_link,
    walk,
    within,
)
from assistant.files.worker import Extracted, IsolatedReader, extract_isolated

EMBED_BATCH = 16
RRF_K = 60
CANDIDATES = 30
CPU_CANDIDATES = 6  # the CPU reranks about 220 tokens a second, so fewer candidates there (decision 24)
TOP = 6
# Reranker relevance below which nothing counts as an answer, per reranker model, chosen with the model
# answering (decisions 46 and 47, `runs/evals/files/threshold-qwen3.5-4b.json`). Each model has its own scale;
# rerankers not tuned here, such as the test one (a share of query words), use the default.
FOUND_SCORE = {"qwen3-reranker-0.6b": 0.9}
DEFAULT_FOUND_SCORE = 0.5
WORDS = re.compile(r"\w+", re.UNICODE)

Extractor = Callable[[Path], Extracted]
SearchMode = Literal["keyword", "vector", "hybrid", "rerank"]
EmbedderSource = Callable[[], Awaitable[Embedder]]
RerankerSource = Callable[[], Awaitable[Reranker | None]]
Indexing = Callable[[], contextlib.AbstractAsyncContextManager[None]]


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    file_id: str
    path: str
    label: str
    page: int | None
    heading: str | None
    text: str
    score: float

    def source(self, n: int) -> dict[str, Any]:
        """The citation the interface shows for marker [n]."""
        return {
            "n": n,
            "chunk_id": self.chunk_id,
            "path": self.path,
            "label": self.label,
            "page": self.page,
            "heading": self.heading,
            "text": self.text,
        }


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    found: bool
    best: float | None


def fts_query(text: str, limit: int = 32) -> str:
    """Words of the question as an FTS5 OR query, each quoted so no word acts as an operator."""
    words = [w for w in WORDS.findall(text.lower()) if len(w) > 1][:limit]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


def fuse(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank) for every id it contains."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: -scores[i])


class FileIndex:
    def __init__(
        self,
        db: Database,
        app_root: Path,
        embedder: EmbedderSource,
        reranker: RerankerSource,
        extractor: Extractor | None = None,
        query_embedder: EmbedderSource | None = None,
        indexing: Indexing | None = None,
        embed_model: Callable[[], str] | None = None,
    ) -> None:
        self.db, self.app_root = db, app_root
        self._reader = IsolatedReader()
        self._embedder, self._reranker = embedder, reranker
        # Questions may use a different process of the same model (on the CPU, decision 36); indexing
        # holds the bulk embedder while it runs.
        self._query_embedder = query_embedder or embedder
        self._indexing: Indexing = indexing or contextlib.nullcontext
        self._embed_model = embed_model  # the name vectors should carry, known without starting the model
        self._extract: Extractor = extractor or self._reader.read
        self._scan_lock = asyncio.Lock()
        self.candidates = CANDIDATES
        self.found_score: float | None = None  # set by the evaluations; None: the reranker's own
        self._matrix: tuple[str, np.ndarray[Any, Any], list[int], np.ndarray[Any, Any]] | None = None

    # -- folders ------------------------------------------------------------------------------------
    def folders(self) -> list[dict[str, Any]]:
        return self.db.all(
            "SELECT f.*, "
            "(SELECT COUNT(*) FROM files WHERE folder_id = f.id AND state = 'indexed') AS indexed_files, "
            "(SELECT COUNT(*) FROM files WHERE folder_id = f.id AND state = 'error') AS error_files, "
            "(SELECT COUNT(*) FROM files WHERE folder_id = f.id AND state = 'skipped') AS skipped_files, "
            "(SELECT COUNT(*) FROM chunks c JOIN files x ON x.id = c.file_id WHERE x.folder_id = f.id) "
            "AS passages FROM folders f WHERE f.kind != 'attachment' ORDER BY f.added"
        )

    def add_folder(self, raw: str, demo: bool = False) -> dict[str, Any]:
        folder = Path(raw).resolve() if demo else check_folder(raw, self.app_root)
        existing = self.db.one("SELECT * FROM folders WHERE path = ?", (str(folder),))
        if existing:
            return existing
        added = [Path(r["path"]) for r in self.db.all("SELECT path FROM folders WHERE kind != 'attachment'")]
        reason = overlap(folder, added)
        if reason:
            raise FolderError(reason)
        fid = new_id()
        self.db.execute("INSERT INTO folders(id, path, added) VALUES (?, ?, ?)", (fid, str(folder), now()))
        row = self.db.one("SELECT * FROM folders WHERE id = ?", (fid,))
        assert row is not None
        return row

    def remove_folder(self, folder_id: str) -> bool:
        removed = self.db.execute("DELETE FROM folders WHERE id = ?", (folder_id,))
        self._matrix = None
        return removed > 0

    def problems(self, folder_id: str) -> list[dict[str, Any]]:
        return self.db.all(
            "SELECT path, state, reason FROM files WHERE folder_id = ? AND state IN ('error', 'skipped') "
            "ORDER BY state, path",
            (folder_id,),
        )

    # -- files dropped into a conversation ----------------------------------------------------------
    def attachment_folder(self, conversation_id: str, directory: Path) -> str:
        """The conversation's hidden folder of dropped files; removed with the conversation."""
        row = self.db.one(
            "SELECT id FROM folders WHERE conversation_id = ? AND kind = 'attachment'", (conversation_id,)
        )
        if row:
            return str(row["id"])
        fid = new_id()
        self.db.execute(
            "INSERT INTO folders(id, path, added, state, kind, conversation_id) "
            "VALUES (?, ?, ?, 'ready', 'attachment', ?)",
            (fid, str(directory.resolve()), now(), conversation_id),
        )
        return fid

    async def add_attachment(self, folder_id: str, path: Path) -> dict[str, Any]:
        """Read and index one dropped file at once, in its own reader, without waiting for a scan."""
        folder = self.db.one("SELECT path, conversation_id FROM folders WHERE id = ?", (folder_id,))
        assert folder is not None
        row = self.db.one("SELECT * FROM files WHERE path = ?", (str(path),))
        async with self._indexing():
            await self._index_file(folder_id, Path(folder["path"]), row, path, path.stat(), extract_isolated)
        self._matrix = None
        return next(a for a in self.attachments(folder["conversation_id"]) if a["path"] == str(path))

    def attachments(self, conversation_id: str) -> list[dict[str, Any]]:
        rows = self.db.all(
            "SELECT f.id, f.folder_id, f.path, f.state, f.reason, f.size, "
            "(SELECT COALESCE(SUM(LENGTH(text)), 0) FROM sections WHERE file_id = f.id) AS chars, "
            "(SELECT COUNT(*) FROM chunks WHERE file_id = f.id) AS passages "
            "FROM files f JOIN folders d ON d.id = f.folder_id "
            "WHERE d.conversation_id = ? AND d.kind = 'attachment' ORDER BY f.indexed",
            (conversation_id,),
        )
        return [{**r, "name": Path(r["path"]).name} for r in rows]

    def file_hits(self, file_ids: Sequence[str]) -> list[Hit]:
        """Every passage of these files, in reading order."""
        if not file_ids:
            return []
        marks = ",".join("?" * len(file_ids))  # only "?" placeholders are put into the SQL text
        sql = (
            "SELECT c.id, c.file_id, c.page, c.heading, c.text, f.path, f.folder_id, d.path AS folder_path "
            "FROM chunks c JOIN files f ON f.id = c.file_id JOIN folders d ON d.id = f.folder_id "
            "WHERE c.file_id IN (" + marks + ") ORDER BY f.indexed, c.ordinal"
        )
        return [_hit(r, 1.0) for r in self.db.all(sql, tuple(file_ids))]

    def word_count(self, file_ids: Sequence[str]) -> int:
        marks = ",".join("?" * len(file_ids))  # only "?" placeholders are put into the SQL text
        head = "SELECT text FROM sections WHERE file_id IN "
        rows = self.db.all(head + "(" + marks + ")", tuple(file_ids))
        return sum(len(r["text"].split()) for r in rows)

    def remove_attachment(self, conversation_id: str, file_id: str) -> Path | None:
        row = self.db.one(
            "SELECT f.path, d.path AS folder FROM files f JOIN folders d ON d.id = f.folder_id "
            "WHERE f.id = ? AND d.conversation_id = ? AND d.kind = 'attachment'",
            (file_id, conversation_id),
        )
        if row is None:
            return None
        self.db.execute("DELETE FROM files WHERE id = ?", (file_id,))
        self._matrix = None
        return within(Path(row["folder"]), Path(row["path"]))  # the caller deletes it: never outside

    def forget_cached_vectors(self) -> None:
        """Call after rows were deleted or replaced elsewhere (a conversation and its dropped files, a
        restore, delete everything)."""
        self._matrix = None

    # -- scanning -----------------------------------------------------------------------------------
    async def scan(self, folder_id: str) -> dict[str, int]:
        """Index new and changed files, drop vanished ones. Only one scan runs at a time."""
        async with self._scan_lock, self._indexing():
            try:
                return await self._scan(folder_id)
            except Exception as exc:  # noqa: BLE001  (the folder shows the failure; the log says where)
                logs.event(
                    "scan_failed", logging.ERROR, error=type(exc).__name__, where=logs.frames(exc)[-3:]
                )
                if self._exists(folder_id):
                    self._set_state(
                        folder_id, "error", "Reading this folder failed. Choose Read again to try once more."
                    )
                return {}
            finally:
                await asyncio.to_thread(self._reader.close)  # no reader process waits between scans

    async def _scan(self, folder_id: str) -> dict[str, int]:
        folder = self.db.one("SELECT * FROM folders WHERE id = ?", (folder_id,))
        if folder is None:
            return {}
        root = Path(folder["path"])
        if not on_local_drive(root):  # its drive letter now names a network share (row 5.1)
            self._set_state(folder_id, "error", "This folder is no longer on a drive of this computer.")
            return {}
        if through_link(root):  # replaced by a link since it was added: never followed (row 6.5)
            self._set_state(
                folder_id, "error", "This folder, or one above it, is now a link. Links are not followed."
            )
            return {}
        if not root.is_dir():
            self._set_state(folder_id, "error", "The folder is no longer there.")
            return {}
        known = {r["path"]: r for r in self.db.all("SELECT * FROM files WHERE folder_id = ?", (folder_id,))}
        found = await asyncio.to_thread(lambda: list(walk(root)))
        seen: set[str] = set()
        counts = {"indexed": 0, "unchanged": 0, "skipped": 0, "errors": 0, "removed": 0}
        todo: list[tuple[Path, os.stat_result]] = []
        for path, reason in found:
            key = str(path)
            seen.add(key)
            try:
                stat = path.lstat()  # never follows a link: walk lists links without reading them
            except OSError:
                continue
            row = known.get(key)
            same = row is not None and row["size"] == stat.st_size and row["mtime"] == stat.st_mtime
            if reason is not None:
                if not (same and row is not None and row["state"] == "skipped" and row["reason"] == reason):
                    self._record(folder_id, row, path, stat, "skipped", reason)  # only when something changed
                counts["skipped"] += 1
            elif same and row is not None and row["state"] != "error":
                counts["unchanged"] += 1
            else:
                todo.append((path, stat))
        for i, (path, stat) in enumerate(todo, 1):
            if not self._exists(folder_id):
                return counts  # removed while scanning
            self._set_state(folder_id, "indexing", f"Reading {i} of {len(todo)}: {path.name}")
            try:
                ok = await self._index_file(folder_id, root, known.get(str(path)), path, stat)
            except sqlite3.IntegrityError:
                if self._exists(folder_id):
                    raise  # a real conflict, not a folder removed while this file was read
                return counts
            counts["indexed" if ok else "errors"] += 1
        for key, row in known.items():
            if key not in seen:
                self.db.execute("DELETE FROM files WHERE id = ?", (row["id"],))
                counts["removed"] += 1
        counts["re_embedded"] = await self._refresh_vectors(folder_id)
        self._matrix = None
        self.db.execute("UPDATE folders SET scanned = ? WHERE id = ?", (now(), folder_id))
        self._set_state(folder_id, "ready", None)
        return counts

    async def _refresh_vectors(self, folder_id: str) -> int:
        """Re-embed passages whose vector came from another embedding model (the default changed), so
        vector search compares like with like. Until then search uses keywords for those passages."""
        if self._embed_model is not None and not self._has_old_vectors(folder_id, self._embed_model()):
            return 0  # nothing to do: the embedding model is not started (on the GPU) for nothing
        try:
            embedder = await self._embedder()
        except Exception:  # noqa: BLE001  (no embedding model now: try again at the next scan)
            return 0
        model = embedder_id(embedder)
        stale = self.db.all(
            "SELECT c.id, c.text FROM chunks c JOIN files f ON f.id = c.file_id "
            "WHERE f.folder_id = ? AND (c.embed_model IS NOT ? OR c.embedding IS NULL) ORDER BY c.id",
            (folder_id, model),
        )
        done = 0
        for i in range(0, len(stale), EMBED_BATCH):
            batch = stale[i : i + EMBED_BATCH]
            if not self._exists(folder_id):
                break
            self._set_state(
                folder_id, "indexing", f"Updating search vectors: {i + len(batch)} of {len(stale)}"
            )
            try:  # fetched per batch: a GPU hand-over between batches moves the embedder to the CPU
                embedder = await self._embedder()
                vectors = await embedder.embed([r["text"] for r in batch], "document")
            except Exception:  # noqa: BLE001  (left for the next scan; keyword search still finds them)
                break
            with self.db.transaction() as conn:
                for r, v in zip(batch, vectors, strict=True):
                    conn.execute(
                        "UPDATE chunks SET embedding = ?, embed_model = ? WHERE id = ?",
                        (_blob(v), model, r["id"]),
                    )
            done += len(batch)
        return done

    def _has_old_vectors(self, folder_id: str, model: str) -> bool:
        return (
            self.db.one(
                "SELECT 1 AS x FROM chunks c JOIN files f ON f.id = c.file_id "
                "WHERE f.folder_id = ? AND (c.embed_model IS NOT ? OR c.embedding IS NULL) LIMIT 1",
                (folder_id, model),
            )
            is not None
        )

    def _exists(self, folder_id: str) -> bool:
        return self.db.one("SELECT 1 AS x FROM folders WHERE id = ?", (folder_id,)) is not None

    def _set_state(self, folder_id: str, state: str, message: str | None) -> None:
        self.db.execute("UPDATE folders SET state = ?, message = ? WHERE id = ?", (state, message, folder_id))

    def _record(
        self,
        folder_id: str,
        row: dict[str, Any] | None,
        path: Path,
        stat: os.stat_result,
        state: str,
        reason: str | None,
    ) -> str:
        fid = row["id"] if row else new_id()
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM chunks WHERE file_id = ?", (fid,))
            conn.execute("DELETE FROM sections WHERE file_id = ?", (fid,))
            conn.execute(
                "INSERT INTO files(id, folder_id, path, size, mtime, state, reason, indexed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET size = excluded.size, "
                "mtime = excluded.mtime, state = excluded.state, reason = excluded.reason, "
                "indexed = excluded.indexed",
                (fid, folder_id, str(path), stat.st_size, stat.st_mtime, state, reason, now()),
            )
        return fid

    async def _index_file(
        self,
        folder_id: str,
        root: Path,
        row: dict[str, Any] | None,
        path: Path,
        stat: os.stat_result,
        extract: Extractor | None = None,
    ) -> bool:
        # The folder, or a file in it, became a link, or the file left the folder, since the scan listed
        # it: checked before each file, as a long scan gives time to swap a folder (round 7, row 7.7).
        if through_link(root) or inside(root, path) is None:
            self._record(folder_id, row, path, stat, "skipped", "a link, or outside the folder")
            return False
        result = await asyncio.to_thread(extract or self._extract, path)
        if result.error is not None:
            self._record(folder_id, row, path, stat, "error", result.error)
            return False
        chunks = chunk_sections(result.sections)
        try:
            embedder = await self._embedder()
            vectors: list[list[float]] = []
            for i in range(0, len(chunks), EMBED_BATCH):
                if i:  # fetched again per batch: a GPU hand-over between batches moves it to the CPU
                    embedder = await self._embedder()
                vectors += await embedder.embed([c.text for c in chunks[i : i + EMBED_BATCH]], "document")
        except Exception as exc:  # noqa: BLE001  (recorded as the file's reason; the scan goes on)
            self._record(
                folder_id, row, path, stat, "error", f"the embedding model failed ({type(exc).__name__})"
            )
            return False
        fid = self._record(folder_id, row, path, stat, "indexed", None)
        model = embedder_id(embedder)
        with self.db.transaction() as conn:
            conn.execute("UPDATE files SET warnings = ? WHERE id = ?", (json.dumps(result.warnings), fid))
            section_ids: list[int] = []
            for ordinal, s in enumerate(result.sections):
                cur = conn.execute(
                    "INSERT INTO sections(file_id, ordinal, page, heading, text) VALUES (?, ?, ?, ?, ?)",
                    (fid, ordinal, s.page, s.heading, s.text),
                )
                section_ids.append(int(cur.lastrowid or 0))
            for c, v in zip(chunks, vectors, strict=True):
                conn.execute(
                    "INSERT INTO chunks(file_id, section_id, ordinal, start, end, page, heading, text, "
                    "embedding, embed_model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        fid,
                        section_ids[c.section],
                        c.ordinal,
                        c.start,
                        c.end,
                        c.page,
                        c.heading,
                        c.text,
                        _blob(v),
                        model,
                    ),
                )
        return True

    # -- search -------------------------------------------------------------------------------------
    async def search(
        self,
        query: str,
        top: int = TOP,
        folder_ids: Sequence[str] | None = None,
        mode: SearchMode = "rerank",
        candidates: int | None = None,
    ) -> SearchResult:
        """Hybrid search with reranking by default; the other modes exist for the retrieval test."""
        if not query.strip():
            return SearchResult([], False, None)
        allowed = list(folder_ids) if folder_ids is not None else self._searchable()
        if not allowed:
            return SearchResult([], False, None)
        keyword = self._keyword(query, allowed) if mode != "vector" else []
        vector = await self._vector(query, allowed) if mode != "keyword" else []
        ids = fuse([keyword, vector])[: candidates or self.candidates]
        rows = self._chunks(ids)
        if not rows:
            return SearchResult([], False, None)
        reranker = await self._reranker() if mode == "rerank" else None
        if reranker is not None:
            if getattr(reranker, "device", "gpu") == "cpu" and candidates is None:
                rows = rows[:CPU_CANDIDATES]
            scores = await reranker.rerank(query, [_rerank_text(r) for r in rows])
            threshold = self.found_score
            if threshold is None:
                threshold = FOUND_SCORE.get(embedder_id(reranker), DEFAULT_FOUND_SCORE)
        else:  # rank order only, scored so the first result passes the threshold
            scores = [1.0 / (1 + i) for i in range(len(rows))]
            threshold = 1.0
        ranked = sorted(zip(rows, scores, strict=True), key=lambda p: -p[1])[:top]
        hits = [_hit(r, s) for r, s in ranked]
        best = hits[0].score if hits else None
        return SearchResult(hits, best is not None and best >= threshold, best)

    def _searchable(self) -> list[str]:
        """Folders the user added (and the demo folder); files dropped into chats are searched apart."""
        return [r["id"] for r in self.db.all("SELECT id FROM folders WHERE kind != 'attachment'")]

    def _keyword(self, query: str, folder_ids: Sequence[str], limit: int = 50) -> list[int]:
        match = fts_query(query)
        if not match:
            return []
        marks = ",".join("?" * len(folder_ids))  # only "?" placeholders are put into the SQL text
        head = (
            "SELECT chunks_fts.rowid AS id FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
            "JOIN files f ON f.id = c.file_id WHERE chunks_fts MATCH ? AND f.folder_id IN "
        )
        sql = head + "(" + marks + ") ORDER BY bm25(chunks_fts) LIMIT ?"
        return [int(r["id"]) for r in self.db.all(sql, (match, *folder_ids, limit))]

    async def _vector(self, query: str, folder_ids: Sequence[str], limit: int = 50) -> list[int]:
        embedder = await self._query_embedder()
        matrix, ids, folders = self._load_matrix(embedder_id(embedder))
        if not ids:
            return []
        mask = np.isin(folders, list(folder_ids))
        if not mask.any():
            return []
        q = np.asarray((await embedder.embed([query], "query"))[0], dtype=np.float32)
        q /= np.linalg.norm(q) or 1.0
        scores = np.where(mask, matrix @ q, -np.inf)
        order = np.argsort(-scores)[: min(limit, int(mask.sum()))]
        return [ids[int(i)] for i in order]

    def _load_matrix(self, model: str) -> tuple[np.ndarray[Any, Any], list[int], np.ndarray[Any, Any]]:
        """Vectors made by `model` only: another model's vectors live in a different space."""
        if self._matrix is None or self._matrix[0] != model:
            rows = self.db.all(
                "SELECT c.id, c.embedding, f.folder_id FROM chunks c JOIN files f ON f.id = c.file_id "
                "WHERE c.embedding IS NOT NULL AND c.embed_model = ? ORDER BY c.id",
                (model,),
            )
            if not rows:
                self._matrix = (model, np.zeros((0, 1), dtype=np.float32), [], np.array([], dtype=object))
            else:
                m = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
                folders = np.array([r["folder_id"] for r in rows], dtype=object)
                self._matrix = (model, m, [int(r["id"]) for r in rows], folders)
        return self._matrix[1:]

    def _chunks(self, ids: Sequence[int]) -> list[dict[str, Any]]:
        if not ids:
            return []
        marks = ",".join("?" * len(ids))  # only "?" placeholders are put into the SQL text
        sql = (
            "SELECT c.id, c.file_id, c.page, c.heading, c.text, f.path, f.folder_id, d.path AS folder_path "
            "FROM chunks c JOIN files f ON f.id = c.file_id JOIN folders d ON d.id = f.folder_id "
            "WHERE c.id IN (" + marks + ")"
        )
        rows = self.db.all(sql, tuple(ids))
        order = {cid: i for i, cid in enumerate(ids)}
        return sorted(rows, key=lambda r: order[int(r["id"])])

    # -- passages -----------------------------------------------------------------------------------
    def passage(self, chunk_id: int) -> dict[str, Any] | None:
        """The passage with its whole section, so the interface can show it in context."""
        row = self.db.one(
            "SELECT c.id, c.start, c.end, c.page, c.heading, s.text AS section_text, f.path, "
            "d.path AS folder FROM chunks c JOIN sections s ON s.id = c.section_id "
            "JOIN files f ON f.id = c.file_id JOIN folders d ON d.id = f.folder_id WHERE c.id = ?",
            (chunk_id,),
        )
        if row is None:
            return None
        return {
            "chunk_id": row["id"],
            "path": row["path"],
            "label": Path(row["path"]).name,
            "folder": row["folder"],
            "page": row["page"],
            "heading": row["heading"],
            "section_text": row["section_text"],
            "start": row["start"],
            "end": row["end"],
        }

    def supported(self) -> list[str]:
        return sorted(SUPPORTED)


def _blob(vector: Sequence[float]) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _rerank_text(row: dict[str, Any]) -> str:
    heading = f"{row['heading']}\n" if row["heading"] else ""
    return f"{Path(row['path']).name}\n{heading}{row['text']}"


def _hit(row: dict[str, Any], score: float) -> Hit:
    path = Path(row["path"])
    with contextlib.suppress(ValueError):
        path = path.relative_to(row["folder_path"])
    name = Path(row["path"]).name
    return Hit(
        int(row["id"]), row["file_id"], str(path), name, row["page"], row["heading"], row["text"], score
    )
