"""Turn the README demo frames into an animated GIF, with no image library.

    python scripts/readme_gif.py .cache/gif docs/images/demo.gif

Frames are the PNG files in the folder, in name order; a name ending in `-<ms>ms` sets how long
that frame shows (default 900 ms). The web test `web/e2e/readme-gif.spec.ts` (GIF=1) takes them
with the mock model and invented data. Every frame shares one 256-colour palette taken from the
most common colours, and each frame after the first stores only the rectangle that changed.
"""

import argparse
import re
import struct
import zlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_MS = 900
Image = NDArray[np.uint8]


def read_png(path: Path) -> Image:
    """Decode an 8-bit, non-interlaced RGB or RGBA PNG (what browsers write) into an RGB array."""
    data = path.read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"{path.name} is not a PNG file")
    pos, idat, header = len(PNG_SIGNATURE), bytearray(), b""
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        if kind == b"IHDR":
            header = body
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", header)
    if depth != 8 or colour not in (2, 6) or interlace:
        raise ValueError(f"{path.name}: only 8-bit RGB or RGBA PNGs without interlacing are read")
    bpp = 3 if colour == 2 else 4
    raw = np.frombuffer(zlib.decompress(bytes(idat)), dtype=np.uint8).reshape(height, 1 + width * bpp)
    out = np.zeros((height, width * bpp), dtype=np.uint8)
    previous = np.zeros(width * bpp, dtype=np.int32)
    for y in range(height):
        kind, line = raw[y, 0], raw[y, 1:].astype(np.int32)
        if kind == 0:
            row = line
        elif kind == 1:
            row = _unsub(line, bpp)
        elif kind == 2:
            row = (line + previous) & 0xFF
        else:
            row = _sequential(line, previous, bpp, average=kind == 3)
        out[y] = row
        previous = row
    return out.reshape(height, width, bpp)[:, :, :3].copy()


def _unsub(line: NDArray[np.int32], bpp: int) -> NDArray[np.int32]:
    pixels = line.reshape(-1, bpp)
    return (np.cumsum(pixels, axis=0) & 0xFF).reshape(-1)


def _sequential(line: NDArray[np.int32], up: NDArray[np.int32], bpp: int, average: bool) -> NDArray[np.int32]:
    """The Average and Paeth filters depend on the byte just decoded, so they run byte by byte."""
    row, ups = [0] * len(line), up.tolist()
    for i, value in enumerate(line.tolist()):
        a = row[i - bpp] if i >= bpp else 0
        b, c = ups[i], (ups[i - bpp] if i >= bpp else 0)
        if average:
            row[i] = (value + (a + b) // 2) & 0xFF
            continue
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        guess = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
        row[i] = (value + guess) & 0xFF
    return np.array(row, dtype=np.int32)


def palette_for(frames: list[Image]) -> Image:
    packed = np.concatenate([_pack(f).reshape(-1) for f in frames])
    colours, counts = np.unique(packed, return_counts=True)
    top = colours[np.argsort(counts)[::-1][:256]]
    rgb = np.stack([(top >> 16) & 0xFF, (top >> 8) & 0xFF, top & 0xFF], axis=1).astype(np.uint8)
    return np.vstack([rgb, np.zeros((256 - len(rgb), 3), dtype=np.uint8)])


def _pack(frame: Image) -> NDArray[np.int64]:
    f = frame.astype(np.int64)
    return (f[..., 0] << 16) | (f[..., 1] << 8) | f[..., 2]


def to_indices(frame: Image, palette: Image) -> NDArray[np.uint8]:
    packed = _pack(frame).reshape(-1)
    colours, inverse = np.unique(packed, return_inverse=True)
    rgb = np.stack([(colours >> 16) & 0xFF, (colours >> 8) & 0xFF, colours & 0xFF], axis=1).astype(np.int32)
    pal = palette.astype(np.int32)
    nearest = np.empty(len(colours), dtype=np.uint8)
    for start in range(0, len(colours), 4096):
        chunk = rgb[start : start + 4096]
        distance = ((chunk[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2)
        nearest[start : start + 4096] = distance.argmin(axis=1)
    return nearest[inverse].reshape(frame.shape[:2])


def lzw(indices: NDArray[np.uint8]) -> bytes:
    """GIF's variable-width LZW for 8-bit codes, packed least significant bit first."""
    clear, end = 256, 257
    table: dict[bytes, int] = {bytes([i]): i for i in range(256)}
    width, next_code, bits, nbits = 9, 258, 0, 0
    out = bytearray()

    def emit(code: int) -> None:
        nonlocal bits, nbits
        bits |= code << nbits
        nbits += width
        while nbits >= 8:
            out.append(bits & 0xFF)
            bits >>= 8
            nbits -= 8

    emit(clear)
    current = b""
    for value in indices.reshape(-1).tobytes():
        extended = current + bytes([value])
        if extended in table:
            current = extended
            continue
        emit(table[current])
        if next_code == 4096:
            emit(clear)
            table = {bytes([i]): i for i in range(256)}
            width, next_code = 9, 258
        else:
            table[extended] = next_code
            next_code += 1
            if next_code > (1 << width) and width < 12:
                width += 1
        current = bytes([value])
    emit(table[current])
    emit(end)
    if nbits:
        out.append(bits & 0xFF)
    return bytes(out)


def _blocks(data: bytes) -> bytes:
    return (
        b"".join(bytes([len(data[i : i + 255])]) + data[i : i + 255] for i in range(0, len(data), 255))
        + b"\0"
    )


def write_gif(frames: list[Image], delays_ms: list[int], out: Path) -> None:
    height, width = frames[0].shape[:2]
    palette = palette_for(frames)
    parts = [b"GIF89a", struct.pack("<HHBBB", width, height, 0xF7, 0, 0), palette.tobytes()]
    parts.append(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")  # loop for ever
    previous: NDArray[np.uint8] | None = None
    for frame, delay in zip(frames, delays_ms, strict=True):
        indices = to_indices(frame, palette)
        top, left, bottom, right = 0, 0, height, width
        if previous is not None:
            changed = np.argwhere(indices != previous)
            if len(changed):
                (top, left), (bottom, right) = changed.min(axis=0), changed.max(axis=0) + 1
            else:
                bottom, right = 1, 1
        previous = indices
        part = indices[top:bottom, left:right]
        parts.append(struct.pack("<BBBBHBB", 0x21, 0xF9, 4, 0x04, round(delay / 10), 0, 0))
        parts.append(struct.pack("<BHHHHB", 0x2C, int(left), int(top), part.shape[1], part.shape[0], 0))
        parts.append(b"\x08" + _blocks(lzw(part)))
    parts.append(b"\x3b")
    out.write_bytes(b"".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("frames", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    paths = sorted(args.frames.glob("*.png"))
    if not paths:
        raise SystemExit(f"No PNG frames in {args.frames}")
    delays = [int(m.group(1)) if (m := re.search(r"-(\d+)ms$", p.stem)) else DEFAULT_MS for p in paths]
    write_gif([read_png(p) for p in paths], delays, args.out)
    print(f"{args.out}: {len(paths)} frames, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
