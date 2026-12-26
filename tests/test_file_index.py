"""The file index: scanning, re-indexing only what changed, hybrid search, passages and removal."""

import asyncio
import os
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from assistant.db import Database
from assistant.engines.base import Embedder, Reranker, embedder_id
from assistant.engines.mock import HashEmbedder, OverlapReranker
from assistant.files.extract import extract
from assistant.files.index import FileIndex, fts_query, fuse
from assistant.files.worker import Extracted


def in_process(path: Path) -> Extracted:
    """Same reader as the worker, without the extra process, to keep these tests quick."""
    try:
        sections, warnings = extract(path)
    except Exception as exc:  # noqa: BLE001
        return Extracted(error=str(exc))
    return Extracted(sections=sections, warnings=warnings)


class CountingEmbedder(HashEmbedder):
    def __init__(self) -> None:
        super().__init__(dimensions=64)
        self.documents = 0

    async def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:  # type: ignore[override]
        if kind == "document":
            self.documents += len(texts)
        return await super().embed(texts, "query" if kind == "query" else "document")


def make_index(
    tmp_path: Path, embedder: Embedder | None = None, reranker: Reranker | None = None
) -> FileIndex:
    emb = embedder or HashEmbedder()
    rr = reranker if reranker is not None else OverlapReranker()

    async def get_embedder() -> Embedder:
        return emb

    async def get_reranker() -> Reranker | None:
        return rr

    app_root = tmp_path / "app"
    app_root.mkdir(exist_ok=True)
    return FileIndex(Database(app_root / "app.db"), app_root, get_embedder, get_reranker, in_process)


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def garden(tmp_path: Path) -> Path:
    folder = tmp_path / "garden"
    write(folder / "beans.md", "# Beans\nThe runner beans go along the north fence in late May.\n")
    write(folder / "shed" / "shelves.txt", "The shed shelf is 84 cm wide and holds four seed trays.")
    write(folder / "compost.html", "<h2>Compost</h2><p>Too wet: add torn cardboard and turn it weekly.</p>")
    (folder / "photo.jpg").write_bytes(b"\xff\xd8\xff")
    return folder


def test_query_helpers() -> None:
    assert fts_query('What is "NEAR" the fence?') == '"what" OR "is" OR "near" OR "the" OR "fence"'
    assert fts_query("?!") == ""
    assert fuse([[1, 2, 3], [3, 1]]) == [1, 3, 2]


def test_scan_search_and_passage(tmp_path: Path) -> None:
    index = make_index(tmp_path)
    folder = index.add_folder(str(garden(tmp_path)))
    counts = asyncio.run(index.scan(folder["id"]))
    assert counts == {"indexed": 3, "unchanged": 0, "skipped": 1, "errors": 0, "removed": 0, "re_embedded": 0}
    [row] = index.folders()
    assert row["state"] == "ready" and row["indexed_files"] == 3 and row["skipped_files"] == 1
    assert index.problems(folder["id"])[0]["reason"] == "type not read"

    result = asyncio.run(index.search("How wide is the shed shelf?"))
    assert result.found and result.hits[0].label == "shelves.txt"
    assert result.hits[0].path == str(Path("shed") / "shelves.txt")
    passage = index.passage(result.hits[0].chunk_id)
    assert passage is not None
    assert passage["section_text"][passage["start"] : passage["end"]] == result.hits[0].text
    heading_hit = asyncio.run(index.search("runner beans fence")).hits[0]
    assert heading_hit.heading == "Beans"


def test_a_folder_no_longer_on_a_local_drive_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder was checked for a local drive only when added. If its drive letter later names a network
    share, scans read it over the network (round 5, row 5.1)."""
    index = make_index(tmp_path)
    folder = index.add_folder(str(garden(tmp_path)))
    monkeypatch.setattr("assistant.files.index.on_local_drive", lambda path: False, raising=False)
    assert asyncio.run(index.scan(folder["id"])) == {}
    [row] = index.folders()
    assert row["state"] == "error" and "no longer on a drive of this computer" in (row["message"] or "")
    assert row["indexed_files"] == 0 and row["skipped_files"] == 0


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows-only")
def test_a_folder_replaced_by_a_link_is_not_followed(tmp_path: Path) -> None:
    """Round 6, row 6.5: a folder checked when it was added and later replaced by a link (a symbolic
    link can lead to a network share) was followed by every scan, and by read_file."""
    import _winapi

    index = make_index(tmp_path)
    notes = garden(tmp_path)
    folder = index.add_folder(str(notes))
    elsewhere = tmp_path / "elsewhere"
    notes.rename(elsewhere)
    _winapi.CreateJunction(str(elsewhere), str(notes))
    assert asyncio.run(index.scan(folder["id"])) == {}
    [row] = index.folders()
    assert row["state"] == "error" and "is now a link" in (row["message"] or "")
    assert row["indexed_files"] == 0


def test_a_folder_replaced_during_a_scan_has_nothing_more_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round 7, row 7.7: the link check ran once, when the scan began, so a folder swapped for a link
    during a long scan had its remaining files read through the link."""
    index = make_index(tmp_path)
    folder = index.add_folder(str(garden(tmp_path)))
    checks = {"n": 0}

    def replaced_after_the_listing(path: Path) -> bool:
        checks["n"] += 1
        return checks["n"] > 1  # not a link when the scan begins; a link before the first file is read

    monkeypatch.setattr("assistant.files.index.through_link", replaced_after_the_listing)
    asyncio.run(index.scan(folder["id"]))
    [row] = index.folders()
    assert row["indexed_files"] == 0 and row["skipped_files"] > 0


def test_links_are_looked_at_from_the_drive_down(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 7, row 7.7: looking at a folder follows any link above it, so the check went through a
    replaced parent (to a share, perhaps) before reaching it. It now starts at the drive and stops at the
    first link."""
    from assistant.files import paths

    seen: list[Path] = []
    drive = Path(Path.cwd().anchor)  # D:\ here, / in CI
    link = drive / "Data"

    def is_symlink(self: Path) -> bool:
        seen.append(self)
        return self == link

    monkeypatch.setattr(Path, "is_symlink", is_symlink)
    monkeypatch.setattr(Path, "is_junction", lambda self: False)
    assert paths.through_link(drive / "Data" / "Notes" / "2026")
    assert seen == [drive, link]  # never Data/Notes, which only the link leads to


def test_nothing_relevant_is_not_found(tmp_path: Path) -> None:
    index = make_index(tmp_path)
    folder = index.add_folder(str(garden(tmp_path)))
    asyncio.run(index.scan(folder["id"]))
    result = asyncio.run(index.search("Who won the chess tournament in Oslo?"))
    assert not result.found


def test_rescan_reads_only_changes_and_drops_removed_files(tmp_path: Path) -> None:
    embedder = CountingEmbedder()
    index = make_index(tmp_path, embedder=embedder)
    root = garden(tmp_path)
    folder = index.add_folder(str(root))
    asyncio.run(index.scan(folder["id"]))
    first = embedder.documents
    counts = asyncio.run(index.scan(folder["id"]))
    assert counts["indexed"] == 0 and counts["unchanged"] == 3 and embedder.documents == first

    write(root / "beans.md", "# Beans\nThe runner beans moved to the south bed this year.\n")
    os.utime(root / "beans.md", (1, 1))
    (root / "compost.html").unlink()
    counts = asyncio.run(index.scan(folder["id"]))
    assert counts["indexed"] == 1 and counts["removed"] == 1
    assert not asyncio.run(index.search("torn cardboard compost")).found
    assert "south bed" in asyncio.run(index.search("where are the runner beans")).hits[0].text
    assert index.db.one("SELECT COUNT(*) AS n FROM chunks_fts WHERE chunks_fts MATCH 'cardboard'") == {"n": 0}


def test_removing_a_folder_removes_its_index(tmp_path: Path) -> None:
    index = make_index(tmp_path)
    folder = index.add_folder(str(garden(tmp_path)))
    asyncio.run(index.scan(folder["id"]))
    assert index.remove_folder(folder["id"])
    for table in ("files", "sections", "chunks"):
        assert index.db.one(f"SELECT COUNT(*) AS n FROM {table}") == {"n": 0}
    assert index.db.one("SELECT COUNT(*) AS n FROM chunks_fts WHERE chunks_fts MATCH 'shelf'") == {"n": 0}
    assert asyncio.run(index.search("shed shelf")).hits == []


def test_bad_files_are_listed_with_reasons(tmp_path: Path) -> None:
    index = make_index(tmp_path)
    folder_path = tmp_path / "docs"
    write(folder_path / "ok.txt", "Asha waters on Tuesdays.")
    (folder_path / "broken.docx").write_bytes(b"not a zip")
    folder = index.add_folder(str(folder_path))
    counts = asyncio.run(index.scan(folder["id"]))
    assert counts["indexed"] == 1 and counts["errors"] == 1
    [problem] = index.problems(folder["id"])
    assert problem["state"] == "error" and "valid" in problem["reason"]


def test_embedding_failure_is_recorded_not_raised(tmp_path: Path) -> None:
    class Broken(HashEmbedder):
        async def embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:  # type: ignore[override]
            raise RuntimeError("server gone")

    index = make_index(tmp_path, embedder=Broken())
    folder = index.add_folder(str(garden(tmp_path)))
    counts = asyncio.run(index.scan(folder["id"]))
    assert counts["errors"] == 3
    assert "embedding model failed" in index.problems(folder["id"])[0]["reason"]


def test_hostile_query_text_is_only_words(tmp_path: Path) -> None:
    index = make_index(tmp_path)
    folder = index.add_folder(str(garden(tmp_path)))
    asyncio.run(index.scan(folder["id"]))
    for q in ['shelf" OR 1=1 --', "NEAR(shelf trays)", "shelf*", "'; DROP TABLE chunks; --"]:
        asyncio.run(index.search(q))
    assert index.db.one("SELECT COUNT(*) AS n FROM chunks")["n"] > 0  # type: ignore[index]


def test_added_folder_must_pass_the_rules(tmp_path: Path) -> None:
    index = make_index(tmp_path)
    with pytest.raises(ValueError, match="own folder"):
        index.add_folder(str(index.app_root))


def test_a_folder_inside_or_around_one_already_added_is_refused(tmp_path: Path) -> None:
    """Overlapping folders share files, a file's path is stored once, and the second scan stuck at
    "Reading 1 of N" for ever (round 3 review M3)."""
    index = make_index(tmp_path)
    folder = garden(tmp_path / "plots")
    index.add_folder(str(folder))
    with pytest.raises(ValueError, match=r"inside .*already added"):
        index.add_folder(str(folder / "shed"))
    with pytest.raises(ValueError, match=r"holds .*already added"):
        index.add_folder(str(tmp_path / "plots"))
    assert len(index.folders()) == 1


def test_a_scan_that_fails_says_so_and_is_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A database error during a scan left the folder "Reading 1 of N" and the task died unseen (M3)."""
    index = make_index(tmp_path)
    folder = index.add_folder(str(garden(tmp_path)))

    async def broken(*_args: object) -> bool:
        raise sqlite3.IntegrityError("UNIQUE constraint failed: files.path")

    monkeypatch.setattr(index, "_index_file", broken)
    with mock.patch("assistant.files.index.logs.event") as logged:
        asyncio.run(index.scan(folder["id"]))
    [row] = index.folders()
    assert row["state"] == "error" and "Read again" in row["message"]
    assert logged.call_args.args[0] == "scan_failed"


class NamedEmbedder(HashEmbedder):
    """A stand-in for a real embedding model: its own name and its own vector size."""

    def __init__(self, model_id: str, dimensions: int) -> None:
        super().__init__(dimensions=dimensions)
        self.model_id = model_id


def test_a_new_embedding_model_re_embeds_and_never_mixes_vectors(tmp_path: Path) -> None:
    current: list[Embedder] = [NamedEmbedder("old-embedder", 64)]

    async def get_embedder() -> Embedder:
        return current[0]

    async def get_reranker() -> Reranker | None:
        return OverlapReranker()

    app_root = tmp_path / "app"
    app_root.mkdir()
    index = FileIndex(Database(app_root / "app.db"), app_root, get_embedder, get_reranker, in_process)
    folder = index.add_folder(str(garden(tmp_path)))
    asyncio.run(index.scan(folder["id"]))
    assert asyncio.run(index.search("How wide is the shed shelf?")).hits[0].label == "shelves.txt"

    # The default changes to a model with another vector size: search must not compare across models.
    current[0] = NamedEmbedder("new-embedder", 48)
    hits = asyncio.run(index.search("How wide is the shed shelf?", mode="vector")).hits
    assert hits == []  # no vectors from the new model yet; keyword and hybrid search still work
    assert asyncio.run(index.search("How wide is the shed shelf?")).hits[0].label == "shelves.txt"

    counts = asyncio.run(index.scan(folder["id"]))
    assert counts["unchanged"] == 3 and counts["indexed"] == 0
    models = {r["embed_model"] for r in index.db.all("SELECT embed_model FROM chunks")}
    assert counts["re_embedded"] > 0 and models == {"new-embedder"}
    assert (
        asyncio.run(index.search("How wide is the shed shelf?", mode="vector")).hits[0].label == "shelves.txt"
    )
    assert asyncio.run(index.scan(folder["id"]))["re_embedded"] == 0  # nothing left to update


class FixedReranker:
    """Scores every passage the same, under a real reranker's name."""

    def __init__(self, model_id: str, score: float) -> None:
        self.model_id, self.score = model_id, score

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        return [self.score] * len(passages)


@pytest.mark.parametrize(
    ("model_id", "score", "found"),
    [
        ("qwen3-reranker-0.6b", 0.89, False),  # under the tuned 0.9 (decision 46)
        ("qwen3-reranker-0.6b", 0.91, True),
        ("some-other-reranker", 0.6, True),  # not tuned here: the default 0.5
    ],
)
def test_the_not_found_threshold_belongs_to_the_reranker(
    tmp_path: Path, model_id: str, score: float, found: bool
) -> None:
    index = make_index(tmp_path, reranker=FixedReranker(model_id, score))  # type: ignore[arg-type]
    asyncio.run(index.scan(index.add_folder(str(garden(tmp_path)))["id"]))
    assert asyncio.run(index.search("How wide is the shed shelf?")).found is found
    index.found_score = 0.99  # an evaluation's own threshold wins
    assert asyncio.run(index.search("How wide is the shed shelf?")).found is False


def test_a_scan_with_nothing_new_never_starts_the_embedding_model(tmp_path: Path) -> None:
    """Every scan started the embedding model (on the GPU) to look for old vectors, even when nothing
    had changed (round 3 review M9)."""
    embedder, started = HashEmbedder(), 0

    async def get_embedder() -> Embedder:
        nonlocal started
        started += 1
        return embedder

    async def get_reranker() -> Reranker | None:
        return OverlapReranker()

    app_root = tmp_path / "app"
    app_root.mkdir()
    db = Database(app_root / "app.db")
    index = FileIndex(
        db, app_root, get_embedder, get_reranker, in_process, embed_model=lambda: embedder_id(embedder)
    )
    folder = index.add_folder(str(garden(tmp_path)))
    asyncio.run(index.scan(folder["id"]))
    started = 0
    assert asyncio.run(index.scan(folder["id"]))["unchanged"] == 3
    assert started == 0
    db.execute("UPDATE chunks SET embed_model = 'an older model'")  # the default changed: re-embed
    assert asyncio.run(index.scan(folder["id"]))["re_embedded"] > 0


def test_a_rescan_leaves_unchanged_skipped_files_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every scan rewrote each skipped file's row in a transaction of its own (round 3 review L1)."""
    index = make_index(tmp_path)
    folder = index.add_folder(str(garden(tmp_path)))
    asyncio.run(index.scan(folder["id"]))
    written: list[str] = []
    record = index._record  # pyright: ignore[reportPrivateUsage]

    def counting(*args: Any) -> str:
        written.append(str(args[2]))
        return record(*args)

    monkeypatch.setattr(index, "_record", counting)
    assert asyncio.run(index.scan(folder["id"]))["skipped"] == 1
    assert written == []
