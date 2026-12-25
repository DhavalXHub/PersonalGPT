"""Structured logs: a line per request with an ID, nothing you wrote, and errors without their message."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from assistant import logs
from assistant.app import create_app
from assistant.config import Settings
from assistant.models import ModelManager
from assistant.services import build_services
from forge.gpulock import GpuLock
from tests.test_app import BASE, TOKEN, World, app_settings, events


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return app_settings(tmp_path)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    manager = ModelManager(settings, factory=World().factory, lock=GpuLock(settings.runs))
    with TestClient(create_app(build_services(settings, models=manager), token=TOKEN), base_url=BASE) as c:
        c.cookies.set("pgpt_session", TOKEN)
        yield c


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def log_file(settings: Settings) -> Path:
    return logs.setup(settings.personal / "logs")


def test_each_request_gets_an_id_and_a_line_without_its_words(client: TestClient, log_file: Path) -> None:
    cid = client.post("/api/conversations", json={"title": "Plum jam"}).json()["id"]
    reply = client.post(f"/api/conversations/{cid}/messages", json={"text": "How long to boil plum jam?"})
    events(reply)
    found = client.get("/api/search", params={"q": "plum jam"})
    rid = found.headers["x-request-id"]
    text = log_file.read_text(encoding="utf-8")
    assert "plum" not in text.lower() and "jam" not in text.lower()
    assert cid not in text  # route patterns, not raw paths
    requests = [r for r in lines(log_file) if r["event"] == "request"]
    assert {k: requests[1][k] for k in ("route", "method", "status")} == {
        "route": "/api/conversations/{cid}/messages",
        "method": "POST",
        "status": 200,
    }
    last = requests[-1]
    assert last["request_id"] == rid and last["route"] == "/api/search" and last["ms"] >= 0


def test_an_unhandled_error_names_the_request_but_not_the_message(
    client: TestClient, log_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    services: Any = client.app.app.state.services  # type: ignore[attr-defined]

    def broken(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("the diary entry about the plum tree")

    monkeypatch.setattr(services.conversations, "search", broken)
    response = client.get("/api/conversations")
    assert response.status_code == 500
    rid = response.headers["x-request-id"]
    assert rid in response.json()["detail"]
    text = log_file.read_text(encoding="utf-8")
    assert "diary" not in text and "plum" not in text
    error = next(r for r in lines(log_file) if r["event"] == "error")
    assert error["request_id"] == rid and error["error"] == "RuntimeError"
    assert any("broken" in frame for frame in error["frames"])


def test_refused_requests_are_logged_without_their_origin(client: TestClient, log_file: Path) -> None:
    client.get("/api/conversations", headers={"origin": "https://hostile.example"})
    with TestClient(client.app, base_url=BASE) as anonymous:
        anonymous.get("/api/conversations")
    refused = [r for r in lines(log_file) if r["event"] == "refused"]
    assert [r["status"] for r in refused] == [403, 401]
    assert "hostile" not in log_file.read_text(encoding="utf-8")
    assert TOKEN not in log_file.read_text(encoding="utf-8")


def test_the_log_file_rotates(tmp_path: Path) -> None:
    path = logs.setup(tmp_path, max_bytes=2000, keep=2)
    for i in range(200):
        logs.event("tick", n=i)
    assert path.stat().st_size <= 2200
    assert sorted(p.name for p in tmp_path.iterdir()) == ["app.jsonl", "app.jsonl.1", "app.jsonl.2"]
