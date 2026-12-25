import struct
import zlib
from pathlib import Path

import numpy as np

from scripts.readme_gif import read_png, write_gif


def png(rows: list[bytes], width: int, height: int) -> bytes:
    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


def test_png_rows_with_and_without_filters_decode(tmp_path: Path) -> None:
    plain = bytes([10, 20, 30, 40, 50, 60])
    sub = bytes([1, 2, 3, 4, 5, 6])  # Sub: each pixel adds the one to its left
    up = bytes([1, 1, 1, 1, 1, 1])  # Up: each byte adds the byte above
    path = tmp_path / "f.png"
    path.write_bytes(png([b"\0" + plain, b"\1" + sub, b"\2" + up], 2, 3))
    image = read_png(path)
    assert image[0].tolist() == [[10, 20, 30], [40, 50, 60]]
    assert image[1].tolist() == [[1, 2, 3], [5, 7, 9]]
    assert image[2].tolist() == [[2, 3, 4], [6, 8, 10]]


def test_gif_has_one_image_per_frame_and_stores_only_the_change(tmp_path: Path) -> None:
    first = np.full((40, 60, 3), 250, dtype=np.uint8)
    second = first.copy()
    second[10:12, 20:25] = (20, 40, 60)
    out = tmp_path / "a.gif"
    write_gif([first, second], [500, 900], out)
    data = out.read_bytes()
    assert data.startswith(b"GIF89a") and data.endswith(b";")
    assert struct.unpack("<HH", data[6:10]) == (60, 40)
    descriptors = [
        i for i in range(len(data) - 9) if data[i] == 0x2C and data[i - 1] == 0 and data[i - 8] == 0x21
    ]
    assert len(descriptors) == 2
    left, top, width, height = struct.unpack("<HHHH", data[descriptors[1] + 1 : descriptors[1] + 9])
    assert (left, top, width, height) == (20, 10, 5, 2)
