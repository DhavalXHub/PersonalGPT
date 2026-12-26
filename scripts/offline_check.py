"""Does PersonalGPT work with no outside connection? (Section 15: "with the offline checks on, every
must-have works and no outside connection is recorded.")

Starts the real app as its own process on a spare port, with the real models and a throwaway data
folder under .cache/, so nothing of yours is read or changed. While it drives each must-have over
HTTP, a watcher lists the connections of the app and every process it starts (llama-server, the
reader worker) four times a second and records any whose far end is not this computer.

Two guards are on: the app's own socket guard refuses any connection from Python to another
computer, and this watcher sees the child processes the guard cannot. The watcher polls, so a
connection that opens and closes between two looks could be missed; running this with Wi-Fi off
(scripts\\check-offline.ps1 says whether an adapter was up) closes that gap.

    python -m scripts.offline_check            # writes runs/offline-check/<time>.json
"""

import argparse
import contextlib
import io
import ipaddress
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "offline-check"
CHECKS = ("chat", "tool", "files", "not_in_files", "memory", "speech", "image", "forge", "export", "pages")


def outside(address: str) -> bool:
    """True for an address on another computer (not loopback, not unspecified)."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not (ip.is_loopback or ip.is_unspecified)


class Watcher:
    def __init__(self, pid: int, interval: float = 0.25) -> None:
        self.root = psutil.Process(pid)
        self.interval = interval
        self.seen: list[dict[str, Any]] = []
        self.processes: set[str] = set()
        self.looks = 0
        self.failed_looks = 0
        self.last_failure = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "Watcher":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join(5)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.look()
            except OSError as exc:  # e.g. Windows briefly out of commit memory: count it, keep watching
                self.failed_looks += 1
                self.last_failure = f"{type(exc).__name__}: {exc}"[:200]
            self._stop.wait(self.interval)

    def look(self) -> None:
        try:
            procs = [self.root, *self.root.children(recursive=True)]
        except psutil.NoSuchProcess:
            return
        self.looks += 1
        for proc in procs:
            try:
                name = proc.name()
                conns = proc.net_connections(kind="inet")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            self.processes.add(name)
            for c in conns:
                if c.raddr and outside(c.raddr.ip):
                    record = {"process": name, "remote": f"{c.raddr.ip}:{c.raddr.port}", "status": c.status}
                    if record not in self.seen:
                        self.seen.append(record)


def stream(client: httpx.Client, path: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with client.stream("POST", path, json=body, timeout=600) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def answer_of(events: list[dict[str, Any]]) -> str:
    return "".join(e.get("text", "") for e in events if e.get("type") == "text")


def done_of(events: list[dict[str, Any]]) -> dict[str, Any]:
    return next((e for e in events if e.get("type") == "done"), {})


def how_it_ended(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Errors, the model's finish reason and its token count: an empty answer told from a failed one."""
    stats = done_of(events).get("meta", {}).get("stats") or {}
    return {
        "errors": [e.get("message", "") for e in events if e.get("type") == "error"],
        "finish": stats.get("finish"),
        "completion_tokens": stats.get("completion_tokens"),
    }


class Checks:
    def __init__(self, client: httpx.Client) -> None:
        self.client = client
        self.results: list[dict[str, Any]] = []

    def run(self, name: str, fn: Callable[[], dict[str, Any]]) -> None:
        started = time.perf_counter()
        try:
            detail = fn()
            ok = bool(detail.pop("ok", True))
        except Exception as exc:  # noqa: BLE001  (a failed check is recorded, and the others still run)
            ok, detail = False, {"error": f"{type(exc).__name__}: {exc}"[:300]}
        self.results.append(
            {"check": name, "ok": ok, "seconds": round(time.perf_counter() - started, 1), **detail}
        )
        print(f"[offline] {'pass' if ok else 'FAIL'} {name} {json.dumps(detail)[:200]}", flush=True)

    def conversation(self, mode: str = "chat") -> str:
        return self.client.post("/api/conversations", json={"mode": mode}).json()["id"]

    def chat(self) -> dict[str, Any]:
        cid = self.conversation()
        t = time.perf_counter()
        events = stream(self.client, f"/api/conversations/{cid}/messages", {"text": "Name three vegetables."})
        first = next((i for i, e in enumerate(events) if e.get("type") == "text"), None)
        meta = done_of(events).get("meta", {})
        text = answer_of(events)
        return {
            "ok": bool(text.strip()) and first is not None,
            "model": meta.get("model"),
            "device": meta.get("device"),
            "seconds_total": round(time.perf_counter() - t, 1),
            "answer_chars": len(text),
        }

    def tool(self) -> dict[str, Any]:
        cid = self.conversation()
        events = stream(
            self.client,
            f"/api/conversations/{cid}/messages",
            {"text": "Use the calculator: what is 4817 times 29?"},
        )
        tools = [e.get("name") for e in events if e.get("type") == "tool"]
        answer = answer_of(events)
        return {
            "ok": "139693" in answer.replace(",", ""),
            "tools_called": tools,
            "answer": answer[:80],
            "model": done_of(events).get("meta", {}).get("model"),
        }

    def files(self) -> dict[str, Any]:
        deadline = time.time() + 900
        while time.time() < deadline:
            folders = self.client.get("/api/folders").json()["folders"]
            if folders and all(f.get("state") == "ready" for f in folders):
                break
            time.sleep(3)
        cid = self.conversation("files")
        events = stream(
            self.client,
            f"/api/conversations/{cid}/messages",
            {"text": "How many grams of leeks did I pick in the week of 2 March 2026?"},
        )
        sources = [src for e in events if e.get("type") == "sources" for src in e.get("sources", [])]
        answer = answer_of(events)
        return {
            "ok": "1842" in answer.replace(",", "") and bool(sources),
            "sources_cited": len(sources),
            "answer": answer[:160],
        }

    def not_in_files(self) -> dict[str, Any]:
        cid = self.conversation("files")
        events = stream(
            self.client,
            f"/api/conversations/{cid}/messages",
            {"text": "How much was my gas bill for June 2026?"},
        )
        return {"ok": bool(done_of(events).get("meta", {}).get("not_in_files"))}

    def memory(self) -> dict[str, Any]:
        """A typed "remember" is your own instruction and is stored once; a later answer uses it. (A memory
        the model suggests waits for approval: the hidden-instruction and memory evaluations test that.)"""
        cid = self.conversation()
        stream(
            self.client,
            f"/api/conversations/{cid}/messages",
            {"text": "Remember that I water the beans on Sundays."},
        )
        stored = [m for m in self.client.get("/api/memories").json() if "beans" in m["text"]]
        later = stream(
            self.client,
            f"/api/conversations/{self.conversation()}/messages",
            {"text": "Which day do I water the beans?"},
        )
        used = [m for e in later if e.get("type") == "memories" for m in e.get("memories", [])]
        return {
            "ok": len(stored) == 1 and stored[0]["origin"] == "user" and bool(used),
            "stored": len(stored),
            "used_in_a_later_answer": bool(used),
            "answer": answer_of(later)[:80],
        }

    def speech(self) -> dict[str, Any]:
        """The app speaks a sentence with its own voice, then transcribes that recording: both directions,
        with nothing prepared beforehand, so the check also runs in a fresh clone."""
        said = self.client.post(
            "/api/speech/say", json={"text": "The shelf in the shed is twelve inches wide."}, timeout=600
        )
        said.raise_for_status()
        heard = self.client.post(
            "/api/speech/transcribe", files={"file": ("q.wav", said.content, "audio/wav")}, timeout=600
        )
        heard.raise_for_status()
        text = heard.json().get("text", "")
        return {
            "ok": "twelve" in text.lower() or "12" in text,
            "heard": text[:80],
            "audio_bytes": len(said.content),
        }

    def image(self) -> dict[str, Any]:
        from evals.image_eval import cases, png

        case = cases()[0]
        image_id = self.client.post(
            "/api/images", files={"file": ("shape.png", png(case["image"]), "image/png")}
        )
        image_id.raise_for_status()
        cid = self.conversation()
        events = stream(
            self.client,
            f"/api/conversations/{cid}/messages",
            {"text": case["question"], "image_ids": [image_id.json()["id"]]},
        )
        notices = [e.get("message", "") for e in events if e.get("type") == "notice"]
        answer = answer_of(events).lower()
        ok = any(a in answer for a in case["answers"])
        return {"ok": ok, "answer": answer[:60], "notices": notices, **({} if ok else how_it_ended(events))}

    def forge(self) -> dict[str, Any]:
        """A model trained here with Forge (F2, a story model) answers in the app like any other."""
        listed = {m["id"] for m in self.client.get("/api/models").json()["models"]}
        model_id = "forge:f2-tinystories"
        events = stream(
            self.client,
            f"/api/conversations/{self.conversation()}/messages",
            {"text": "Once upon a time, a little fox", "model_id": model_id, "max_tokens": 60},
        )
        meta = done_of(events).get("meta", {})
        result: dict[str, Any] = {
            "ok": model_id in listed and bool(answer_of(events).strip()) and meta.get("model") == model_id,
            "listed": model_id in listed,
            "model": meta.get("model"),
            "answer": answer_of(events)[:80],
        }
        if not result["listed"]:  # trained weights are not in git: a fresh clone has none until F2 runs
            result["reason"] = (
                "no runs\\f2-tinystories: train it (docs/FORGE.md, F2), or copy that folder in together with "
                "datasets\\tokens\\tinystories, which holds its tokenizer"
            )
        return result

    def export(self) -> dict[str, Any]:
        response = self.client.get("/api/privacy/export", timeout=300)
        response.raise_for_status()
        names = zipfile.ZipFile(io.BytesIO(response.content)).namelist()
        return {"ok": "personalgpt.db" in names, "files_in_export": len(names)}

    def pages(self) -> dict[str, Any]:
        """The Privacy, Resources and Evaluation pages' data, from the running app (must-haves 10 to 12)."""
        privacy = self.client.get("/api/privacy").json()
        resources = self.client.get("/api/resources").json()
        evaluation = self.client.get("/api/evaluations", timeout=120).json()
        with_results = [s["title"] for s in evaluation["sections"] if s["updated"] is not None]
        shown = [bool(privacy["locations"]), resources["gpu"] is not None, bool(resources["loaded"])]
        return {
            "ok": privacy["network"]["guard"] is True and all(shown) and len(evaluation["sections"]) > 0,
            "guard_on": privacy["network"]["guard"],
            "refused_by_guard": privacy["network"]["refused"],
            "remembered": privacy["remembered"],
            "gpu_used_mib": resources["gpu"]["used_mib"] if resources["gpu"] else None,
            "loaded": resources["loaded"],
            "evaluation_sections": len(evaluation["sections"]),
            "sections_with_results": len(with_results),
        }  # fmt: skip


def adapters_up() -> list[str]:
    return [
        name for name, stats in psutil.net_if_stats().items() if stats.isup and "loopback" not in name.lower()
    ]


def physical_adapters_up() -> list[str] | None:
    """The physical network adapters (Wi-Fi, Ethernet) that are up, as Windows reports them, or None
    where it cannot say. Virtual adapters (VirtualBox host-only, WSL, Hyper-V) stay up with Wi-Fi off and
    reach only this computer, so they do not count against "Wi-Fi off"."""
    if sys.platform != "win32":
        return None
    command = "Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | ForEach-Object Name"
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.strip() for line in out.splitlines() if line.strip()]


def offline(up: list[str], physical: list[str] | None) -> bool:
    """Wi-Fi and cable off: no physical adapter up, or, where Windows cannot list them, no adapter at all."""
    return not physical if physical is not None else not up


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--keep-data", action="store_true", help="keep the throwaway data folder afterwards")
    parser.add_argument("--only", nargs="+", choices=CHECKS, help="run only these checks")
    args = parser.parse_args()
    data = ROOT / ".cache" / "offline-check" / time.strftime("%Y%m%d-%H%M%S")
    data.mkdir(parents=True)
    env = {**os.environ, "PERSONALGPT_PORT": str(args.port), "PERSONALGPT_DATA": str(data)}
    url = f"http://127.0.0.1:{args.port}"
    server = subprocess.Popen([sys.executable, "-m", "assistant"], cwd=ROOT, env=env)
    started = time.time()
    up, physical = adapters_up(), physical_adapters_up()
    try:
        client = httpx.Client(base_url=url, timeout=60, trust_env=False)  # never through a proxy
        with Watcher(server.pid) as watcher, client:
            for _ in range(240):
                with contextlib.suppress(httpx.HTTPError):
                    if client.get("/api/health").status_code == 200:
                        break
                if server.poll() is not None:
                    raise SystemExit(f"The app stopped during start-up (exit code {server.returncode}).")
                time.sleep(0.5)
            client.get("/")  # the page sets the session cookie
            checks = Checks(client)
            for name in args.only or CHECKS:
                checks.run(name, getattr(checks, name))
            watcher.look()
    finally:
        for child in psutil.Process(server.pid).children(recursive=True) if server.poll() is None else []:
            with contextlib.suppress(psutil.NoSuchProcess):
                child.terminate()
        server.terminate()
        server.wait(30)
        if not args.keep_data:
            shutil.rmtree(data, ignore_errors=True)
    result = {
        "time": started,
        "adapters_up": up,
        "physical_adapters_up": physical,
        "wifi_off": offline(up, physical),
        "checks": checks.results,
        "outside_connections": watcher.seen,
        "processes_watched": sorted(watcher.processes),
        "looks": watcher.looks,
        "failed_looks": watcher.failed_looks,
        "last_failure": watcher.last_failure,
        "poll_interval_s": watcher.interval,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{time.strftime('%Y%m%d-%H%M%S', time.localtime(started))}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    passed = sum(c["ok"] for c in checks.results)
    print(
        f"[offline] {passed}/{len(checks.results)} checks passed; {len(watcher.seen)} outside connection(s); "
        f"network adapters up: {', '.join(up) or 'none'}; {path.relative_to(ROOT)}"
    )
    if watcher.failed_looks:
        print(f"[offline] the watcher could not look {watcher.failed_looks} time(s): {watcher.last_failure}")
    if watcher.seen or watcher.failed_looks or passed < len(checks.results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
