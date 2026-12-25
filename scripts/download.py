"""Download approved files listed in scripts/downloads.json and verify each one.

A file is checked against its publisher's SHA-256 when one is published, otherwise against its git
blob id; failing that, its SHA-256 is recorded on first download. Results go to <dest>/.verified.json.
Usage: python scripts/download.py --group runtime [--group shortlist] [--id gsm8k] [--list]
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "scripts" / "downloads.json"
APPROVED_HOSTS = {"huggingface.co", "github.com", "raw.githubusercontent.com"}
CHUNK = 4 * 1024 * 1024


class VerifyError(RuntimeError):
    pass


def load_manifest() -> list[dict[str, Any]]:
    return json.loads(MANIFEST.read_text())


def file_hashes(path: Path) -> tuple[str, str]:
    """SHA-256 and git blob SHA-1 of a file, in one pass."""
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            sha256.update(chunk)
            blob.update(chunk)
    return sha256.hexdigest(), blob.hexdigest()


def fetch(url: str, target: Path, size: int) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise VerifyError(f"{url}: only https downloads are allowed")
    host = parsed.hostname or ""
    if host not in APPROVED_HOSTS:
        raise VerifyError(f"{url}: host {host} is not an approved source")
    part = target.with_name(target.name + ".part")
    done = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "personalgpt-setup"})  # noqa: S310
    if done:
        request.add_header("Range", f"bytes={done}-")
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 (host checked above)
        # Publishers redirect to their own download hosts; whatever the host, the file's hash is checked.
        if urlparse(response.geturl()).scheme != "https":
            raise VerifyError(f"{url}: redirected to a download that is not https")
        if done and response.status != 206:
            done = 0
        started, last = time.monotonic(), 0.0
        with part.open("ab" if done else "wb") as out:
            while chunk := response.read(CHUNK):
                out.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last > 5:
                    rate = done / max(now - started, 1e-6) / 1e6
                    print(
                        f"    {target.name}: {done / 1e9:.2f}/{size / 1e9:.2f} GB ({rate:.0f} MB/s)",
                        flush=True,
                    )
                    last = now
    part.replace(target)


def verify(path: Path, spec: dict[str, Any]) -> tuple[str, str]:
    if spec.get("size") and path.stat().st_size != spec["size"]:
        raise VerifyError(f"{path.name}: size {path.stat().st_size} != expected {spec['size']}")
    sha256, blob = file_hashes(path)
    if spec.get("sha256"):
        if sha256 != spec["sha256"]:
            raise VerifyError(f"{path.name}: SHA-256 mismatch")
        return sha256, "publisher SHA-256"
    if spec.get("git_oid"):
        if blob != spec["git_oid"]:
            raise VerifyError(f"{path.name}: git blob id mismatch")
        return sha256, "publisher git blob id"
    return sha256, "SHA-256 recorded on first download (no published hash)"


def safe_extract(archive: Path, dest: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise VerifyError(f"{archive.name}: unsafe path {member.filename}")
        zf.extractall(dest)


def download_entry(entry: dict[str, Any]) -> None:
    dest = ROOT / entry["dest"]
    dest.mkdir(parents=True, exist_ok=True)
    record_path = dest / ".verified.json"
    record: dict[str, Any] = json.loads(record_path.read_text()) if record_path.exists() else {}
    print(f"== {entry['id']} ({entry['source']})")
    for spec in entry["files"]:
        target = dest / spec["name"]
        known = record.get(spec["name"])
        if known and known.get("url") == spec["url"] and (target.exists() or known.get("extracted")):
            print(f"    {spec['name']}: already verified")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            fetch(spec["url"], target, spec.get("size") or 0)
        try:
            sha256, how = verify(target, spec)
        except VerifyError:
            target.unlink(missing_ok=True)
            raise
        record[spec["name"]] = {
            "url": spec["url"],
            "size": target.stat().st_size,
            "sha256": sha256,
            "checked": how,
        }
        if entry.get("extract") and target.suffix == ".zip":
            safe_extract(target, dest)
            target.unlink()
            record[spec["name"]]["extracted"] = True
        record_path.write_text(json.dumps(record, indent=1))
        print(f"    {spec['name']}: ok ({how})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--id", action="append", default=[])
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    entries = [e for e in load_manifest() if e["group"] in args.group or e["id"] in args.id]
    if args.list or not entries:
        for e in load_manifest():
            size = sum(f["size"] or 0 for f in e["files"]) / 1e9
            print(f"{e['id']:24s} {e['group']:11s} {size:7.3f} GB  {e['source']}")
        return 0 if args.list else 1
    for entry in entries:
        download_entry(entry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
