"""Forge studio over HTTP: runs, curves, control, starting from a config, and the model viewer."""

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient

from assistant.app import create_app
from assistant.config import Settings
from assistant.models import ModelManager
from assistant.services import build_services
from assistant.studio import Studio, thin
from forge.gpulock import GpuLock
from forge.model import GPT, ModelConfig
from forge.tokenizer import Tokenizer
from tests.test_app import BASE, TOKEN, World, app_settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return app_settings(tmp_path)


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Path]]:
    calls: list[tuple[str, Path]] = []
    monkeypatch.setattr(Studio, "spawn", lambda _self, run_id, config: calls.append((run_id, config)))
    return calls


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    manager = ModelManager(settings, factory=World().factory, lock=GpuLock(settings.runs))
    with TestClient(create_app(build_services(settings, models=manager), token=TOKEN), base_url=BASE) as c:
        c.cookies.set("pgpt_session", TOKEN)
        yield c


def invented_run(
    settings: Settings, tok: Tokenizer, cfg: ModelConfig, run_id: str = "f2-mini", **status: Any
) -> Path:
    run = settings.runs / run_id
    (run / "ckpt").mkdir(parents=True)
    tok_path = run / "tokenizer.json"
    tok.save(tok_path)
    config = {
        "run_id": run_id,
        "stage": "F2",
        "tokenizer": str(tok_path),
        "model": cfg.to_dict(),
        "max_steps": 900,
        "batch_size": 8,
        "lr": 1e-3,
        "seed": 1,
        "notes": "invented",
    }
    (run / "config.json").write_text(json.dumps(config))
    torch.save({"model": GPT(cfg).state_dict(), "config": config}, run / "ckpt" / "best.pt")
    state = {
        "run_id": run_id,
        "stage": "F2",
        "state": "paused",
        "step": 900,
        "max_steps": 900,
        "loss": 2.1,
        "tokens_per_s": 51000.0,
        "eta_s": 0.0,
        "gpu_temp_c": 71,
        "updated": 1.0,
        **status,
    }
    (run / "status.json").write_text(json.dumps(state))
    with (run / "train.jsonl").open("w") as fh:
        for step in range(1, 901):
            fh.write(
                json.dumps({"step": step, "loss": 5 - step / 300, "tokens_per_s": 51000, "gpu_temp_c": 70})
                + "\n"
            )
    with (run / "metrics.jsonl").open("w") as fh:
        for step, bpb in ((300, 1.4), (600, 1.1), (900, 0.95)):
            fh.write(json.dumps({"step": step, "val_loss": bpb * 2, "val_bpb": bpb}) + "\n")
    (run / "samples.jsonl").write_text(
        json.dumps({"step": 900, "prompt": "", "text": "Once upon a time"}) + "\n"
    )
    return run


def test_runs_and_their_curves(
    client: TestClient, settings: Settings, tiny_tokenizer: Tokenizer, tiny_config: ModelConfig
) -> None:
    invented_run(settings, tiny_tokenizer, tiny_config)
    (settings.runs / "not-a-run").mkdir()
    runs = client.get("/api/forge/runs").json()
    assert [r["id"] for r in runs] == ["f2-mini"]
    run = runs[0]
    assert (
        run["best_val_bpb"] == 0.95
        and run["has_weights"]
        and run["alive"] is False
        and run["state"] == "paused"
    )
    detail = client.get("/api/forge/runs/f2-mini").json()
    assert (
        len(detail["train"]) == 400 and detail["train"][0]["step"] == 1 and detail["train"][-1]["step"] == 900
    )
    assert [m["val_bpb"] for m in detail["metrics"]] == [1.4, 1.1, 0.95]
    assert detail["samples"][0]["text"] == "Once upon a time"
    assert detail["config"]["model"]["n_layer"] == tiny_config.n_layer


@pytest.mark.parametrize("run_id", ["..", "..%2F..%2Fpersonal", "f2-mini%5C..", "nope", ".hidden"])
def test_run_ids_cannot_leave_the_runs_folder(client: TestClient, settings: Settings, run_id: str) -> None:
    assert client.get(f"/api/forge/runs/{run_id}").status_code in (404, 405)
    response = client.post(f"/api/forge/runs/{run_id}/control", json={"action": "pause"})
    assert response.status_code in (
        404,
        405,
        422,
    )  # 405: ".." was resolved before routing, so no route matched
    assert sorted(p.relative_to(settings.root).as_posix() for p in settings.root.rglob("control.json")) == []


def test_pause_resume_and_stop_write_the_control_file(
    client: TestClient,
    settings: Settings,
    tiny_tokenizer: Tokenizer,
    tiny_config: ModelConfig,
    spawned: list[tuple[str, Path]],
) -> None:
    run = invented_run(settings, tiny_tokenizer, tiny_config)
    control = run / "control.json"
    assert (
        client.post("/api/forge/runs/f2-mini/control", json={"action": "pause"}).json()["action"] == "pause"
    )
    assert json.loads(control.read_text())["action"] == "pause"
    resumed = client.post("/api/forge/runs/f2-mini/control", json={"action": "resume"}).json()
    assert resumed == {"action": "run", "started_process": True}  # nothing was training it: start the trainer
    assert spawned == [("f2-mini", run / "config.json")]
    assert client.post("/api/forge/runs/f2-mini/control", json={"action": "stop"}).json()["action"] == "stop"
    assert client.post("/api/forge/runs/f2-mini/control", json={"action": "explode"}).status_code == 422


def test_resume_never_starts_a_second_trainer_beside_a_paused_one(
    client: TestClient,
    settings: Settings,
    tiny_tokenizer: Tokenizer,
    tiny_config: ModelConfig,
    spawned: list[tuple[str, Path]],
) -> None:
    """A paused trainer holds no GPU lock, and one started from the command line or before the app
    restarted was not known to the app, so Resume started a second one on the same run (round 4,
    finding 6). This test's own process stands in for the trainer that wrote the status."""
    invented_run(settings, tiny_tokenizer, tiny_config, pid=os.getpid(), since=time.time())
    resumed = client.post("/api/forge/runs/f2-mini/control", json={"action": "resume"}).json()
    assert resumed == {"action": "run", "started_process": False}
    assert spawned == []
    gone = invented_run(settings, tiny_tokenizer, tiny_config, "f2-gone", pid=os.getpid(), since=1.0)
    resumed = client.post("/api/forge/runs/f2-gone/control", json={"action": "resume"}).json()
    assert resumed["started_process"] is True  # that process id now belongs to a later process
    assert spawned == [("f2-gone", gone / "config.json")]


def test_a_finished_run_is_not_started_again(
    client: TestClient,
    settings: Settings,
    tiny_tokenizer: Tokenizer,
    tiny_config: ModelConfig,
    spawned: list[tuple[str, Path]],
) -> None:
    invented_run(settings, tiny_tokenizer, tiny_config, state="done")
    response = client.post("/api/forge/runs/f2-mini/control", json={"action": "resume"})
    assert response.status_code == 400 and "finished" in response.json()["detail"]
    assert spawned == []


def test_start_takes_only_configs_from_forge_configs(
    client: TestClient, settings: Settings, spawned: list[tuple[str, Path]], network_resolves: list[str]
) -> None:
    configs = settings.root / "forge" / "configs"
    (configs / "f9").mkdir(parents=True)
    good = {"run_id": "f9-try", "stage": "F9", "model": {"n_layer": 2}, "max_steps": 10, "notes": "invented"}
    (configs / "f9" / "f9-try.json").write_text(json.dumps(good))
    (configs / "layout.json").write_text(json.dumps({"layout": {}}))
    (settings.root / "evil.json").write_text(json.dumps({**good, "run_id": "evil"}))
    listed = client.get("/api/forge/configs").json()
    assert [c["path"] for c in listed] == ["forge/configs/f9/f9-try.json"]
    assert client.post("/api/forge/start", json={"config": "forge/configs/f9/f9-try.json"}).json() == {
        "run_id": "f9-try"
    }
    for bad in (
        "evil.json",
        "forge/configs/../../evil.json",
        "forge/configs/layout.json",
        "C:/Windows/win.ini",
        "//host/share/f9-try.json",
    ):
        response = client.post("/api/forge/start", json={"config": bad})
        assert response.status_code == 400, bad
    assert [r for r, _ in spawned] == ["f9-try"]
    assert network_resolves == []  # the network path was refused unread (round 4 review, finding 3)


def test_the_viewer_looks_inside_a_saved_model(
    client: TestClient, settings: Settings, tiny_tokenizer: Tokenizer, tiny_config: ModelConfig
) -> None:
    invented_run(settings, tiny_tokenizer, tiny_config)
    view = client.post("/api/forge/runs/f2-mini/inspect", json={"text": "the beans climb"}).json()
    n = len(view["tokens"])
    assert view["checkpoint"] == "best.pt" and view["layers"] == tiny_config.n_layer
    assert len(view["attention"][0]) == tiny_config.n_head and len(view["attention"][0][0]) == n
    assert len(view["lens"]) == tiny_config.n_layer + 1
    assert client.post("/api/forge/runs/f2-mini/inspect", json={"text": ""}).status_code == 422


def test_thin_keeps_the_ends() -> None:
    points = [{"step": i} for i in range(1000)]
    out = thin(points, 10)
    assert len(out) == 10 and out[0]["step"] == 0 and out[-1]["step"] == 999
    assert thin(points[:5], 10) == points[:5]
