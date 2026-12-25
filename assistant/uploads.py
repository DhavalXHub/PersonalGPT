"""Images the user attaches to a message, kept under personal/uploads.

The type is decided from the file's first bytes, never from its name or the browser's claim.
"""

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from assistant.db import new_id

MAX_IMAGE_BYTES = 20 * 1024 * 1024
SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": "png",
    b"\xff\xd8\xff": "jpg",
    b"GIF87a": "gif",
    b"GIF89a": "gif",
}
ID = re.compile(r"^[0-9a-f]{32}$")


class UploadError(ValueError):
    pass


def image_kind(data: bytes) -> str | None:
    for magic, kind in SIGNATURES.items():
        if data.startswith(magic):
            return kind
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


class Uploads:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def save_image(self, data: bytes) -> dict[str, Any]:
        if len(data) > MAX_IMAGE_BYTES:
            raise UploadError("Images can be at most 20 MB.")
        kind = image_kind(data)
        if kind is None:
            raise UploadError("Only PNG, JPEG, GIF and WebP images are accepted.")
        self.directory.mkdir(parents=True, exist_ok=True)
        image_id = new_id()
        (self.directory / f"{image_id}.{kind}").write_bytes(data)
        return {"id": image_id, "kind": kind, "bytes": len(data)}

    def delete(self, image_ids: Iterable[str]) -> None:
        for image_id in image_ids:
            if ID.match(image_id):
                for path in self.directory.glob(f"{image_id}.*"):
                    path.unlink(missing_ok=True)

    def read_image(self, image_id: str) -> bytes:
        if not ID.match(image_id):
            raise UploadError("Unknown image.")
        matches = list(self.directory.glob(f"{image_id}.*"))
        if not matches:
            raise UploadError("Unknown image.")
        return matches[0].read_bytes()
