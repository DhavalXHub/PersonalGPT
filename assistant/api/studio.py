"""Forge studio: list, watch, control and start training runs, and look inside a saved model."""

import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from assistant.services import Services
from assistant.studio import Studio, StudioError


class ControlBody(BaseModel):
    action: str = Field(pattern="^(pause|resume|stop)$")


class StartBody(BaseModel):
    config: str = Field(max_length=300)


class InspectBody(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


def routes(s: Services) -> APIRouter:
    router = APIRouter()
    studio = Studio(s.settings.root, s.settings.runs, s.models.lock)

    def studio_call(fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except KeyError:
            raise HTTPException(404, "No such run.") from None
        except StudioError as exc:
            raise HTTPException(400, str(exc)) from None

    @router.get("/api/forge/runs")
    async def forge_runs() -> list[dict[str, Any]]:
        return await asyncio.to_thread(studio.all_runs)

    @router.get("/api/forge/runs/{run_id}")
    async def forge_run(run_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(studio_call, lambda: studio.detail(run_id))

    @router.post("/api/forge/runs/{run_id}/control")
    async def forge_control(run_id: str, body: ControlBody) -> dict[str, Any]:
        return studio_call(lambda: studio.control(run_id, body.action))

    @router.get("/api/forge/configs")
    async def forge_configs() -> list[dict[str, Any]]:
        return await asyncio.to_thread(studio.config_files)

    @router.post("/api/forge/start")
    async def forge_start(body: StartBody) -> dict[str, Any]:
        return studio_call(lambda: studio.start(body.config))

    @router.post("/api/forge/runs/{run_id}/inspect")
    async def forge_inspect(run_id: str, body: InspectBody) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(studio_call, lambda: studio.inspect(run_id, body.text))
        except ValueError as exc:  # empty after tokenising
            raise HTTPException(400, str(exc)) from None

    return router
