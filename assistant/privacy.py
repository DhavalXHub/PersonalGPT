"""What the Privacy page shows: where each kind of data lives, and the measured network status.

Nothing here reads the person's files: only the app's own folders and the saved offline-check results.
"""

import json
from pathlib import Path
from typing import Any

from assistant import netguard
from assistant.config import Settings


def locations(settings: Settings) -> list[dict[str, Any]]:
    """Each kind of data the app keeps, and the folder or file it lives in on this laptop."""
    personal = settings.personal
    rows = [
        ("Conversations, memories, notes, to-dos, personas, settings and the index of your folders",
         settings.db_path),
        ("Pictures you sent", personal / "uploads"),
        ("Files dropped into a conversation", personal / "attachments"),
        ("Your writing samples for style tuning, read only when you run it", personal / "writing"),
        ("The style adapter made from them", personal / "style"),
        ("The app's logs (no message text)", personal / "logs"),
        ("Model files", settings.models),
    ]  # fmt: skip
    return [{"what": what, "path": str(path), "exists": path.exists()} for what, path in rows]


def last_offline_check(runs: Path) -> dict[str, Any] | None:
    """The newest saved run of scripts\\check-offline.ps1, or None if it never ran here."""
    newest: tuple[float, Path, dict[str, Any]] | None = None
    for path in (runs / "offline-check").glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            when = float(data["time"])
        except (OSError, ValueError, KeyError, TypeError):
            continue  # a damaged or partial file is not a result
        if newest is None or when > newest[0]:
            newest = (when, path, data)
    if newest is None:
        return None
    when, path, data = newest
    checks = [c for c in data.get("checks", []) if isinstance(c, dict)]
    return {
        "time": when,
        "file": f"runs/offline-check/{path.name}",
        "passed": sum(1 for c in checks if c.get("ok") is True),
        "total": len(checks),
        "outside_connections": len(data.get("outside_connections", [])),
        "looks": data.get("looks"),
        "failed_looks": data.get("failed_looks"),
        "wifi_off": bool(data.get("wifi_off")),
    }


def network(runs: Path) -> dict[str, Any]:
    return {"guard": netguard.installed(), "refused": netguard.refused(), "check": last_offline_check(runs)}
