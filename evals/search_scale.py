"""Search speed with 50,000 passages (section 10).

    python -m evals.search_scale [--pieces 50000] [--queries 100]

Builds an index of invented passages: sentences made from the words of the invented person's files,
500 files of 100 passages each. Their vectors are random unit vectors of the embedding model's size,
because embedding 50,000 passages would only change which passages come back, not how long the
search takes: the vector step is one matrix product over all rows either way. So this measures
speed, not search quality (the retrieval test measures quality).

Each query then goes through the app's whole search: keyword search over FTS5, the query embedding
from the real model, the vector step, rank fusion and the real reranker. Reports p50 and p95.
"""

import argparse
import asyncio
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from assistant.config import Settings
from assistant.db import Database, new_id, now
from assistant.engines.base import embedder_id
from assistant.files.index import FileIndex
from assistant.models import ModelManager
from evals.files_eval import load_questions, pct
from evals.person.make import FILES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "evals" / "search-scale"
PER_FILE = 100
SEED = 20261225


def vocabulary() -> list[str]:
    words: set[str] = set()
    for path in FILES.rglob("*"):
        if path.suffix in {".md", ".txt", ".csv", ".json", ".html", ".py", ".js", ".sql"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            words.update(w.lower() for w in re.findall(r"[A-Za-z]{3,}", text))
    return sorted(words)


def build(db_path: Path, pieces: int, dims: int, model: str) -> None:
    rng = random.Random(SEED)  # noqa: S311  (reproducible test data, not security)
    vectors = np.random.default_rng(SEED)
    words = vocabulary()
    db = Database(db_path)
    folder = new_id()
    db.execute(
        "INSERT INTO folders(id, path, added, state) VALUES (?, ?, ?, 'ready')",
        (folder, str(OUT / "pieces"), now()),
    )
    with db.transaction() as conn:
        for f in range(pieces // PER_FILE):
            file_id = new_id()
            conn.execute(
                "INSERT INTO files(id, folder_id, path, size, mtime, state, indexed) "
                "VALUES (?, ?, ?, 0, 0, 'indexed', ?)",
                (file_id, folder, str(OUT / "pieces" / f"file-{f:04d}.txt"), now()),
            )
            for p in range(PER_FILE):
                sentences = (" ".join(rng.choices(words, k=12)).capitalize() for _ in range(12))
                text = ". ".join(sentences) + "."
                section = conn.execute(
                    "INSERT INTO sections(file_id, ordinal, text) VALUES (?, ?, ?)", (file_id, p, text)
                ).lastrowid
                v = vectors.standard_normal(dims).astype(np.float32)
                conn.execute(
                    "INSERT INTO chunks(file_id, section_id, ordinal, start, end, text, embedding, "
                    "embed_model) VALUES (?, ?, ?, 0, ?, ?, ?, ?)",
                    (file_id, section, p, len(text), text, (v / np.linalg.norm(v)).tobytes(), model),
                )
    db.close()


async def run(pieces: int, queries: int) -> dict[str, Any]:
    manager = ModelManager(Settings())
    try:
        embedder = await manager.embedder()
        dims = len((await embedder.embed(["size"], "query"))[0])
        model = embedder_id(embedder)  # search uses only vectors stored under the current model's name
        OUT.mkdir(parents=True, exist_ok=True)
        db_path = OUT / f"pieces-{pieces}-{model}.db"
        if not db_path.exists():
            started = time.monotonic()
            build(db_path, pieces, dims, model)
            print(f"built {pieces:,} passages in {time.monotonic() - started:.0f} s")  # noqa: T201
        index = FileIndex(Database(db_path), ROOT, manager.embedder, manager.reranker)
        count = index.db.one("SELECT COUNT(*) AS n FROM chunks")
        searched = index.db.one("SELECT COUNT(*) AS n FROM chunks WHERE embed_model = ?", (model,))
        asked = [q["question"] for q in load_questions("all")][:queries]
        await index.search(asked[0])  # warm: loads the vectors and both models once
        seconds: list[float] = []
        for question in asked:
            started = time.monotonic()
            await index.search(question)
            seconds.append(time.monotonic() - started)
        devices = {m["id"]: m["device"] for m in manager.loaded()}
    finally:
        await manager.close()
    summary = {
        "passages": count and count["n"],
        "vectors_searched": searched and searched["n"],
        "queries": len(seconds),
        "vector_dims": dims,
        "search_p50_s": pct(seconds, 0.5, 3),
        "search_p95_s": pct(seconds, 0.95, 3),
        "candidates_reranked": index.candidates,
        "devices": devices,
        "note": "passage vectors are random unit vectors: this measures speed, not quality",
        "command": f"python -m evals.search_scale --pieces {pieces} --queries {queries}",
    }
    (OUT / f"summary-{pieces}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pieces", type=int, default=50_000)
    parser.add_argument("--queries", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.pieces, args.queries)), indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
