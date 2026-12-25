"""Images: can the chat model's vision part read simple invented pictures? (Phase 6: "an image question
works or is listed".)

26 images are drawn here with numpy and saved as PNG (no image library needed): the colour of a shape,
how many dots, which square is bigger, a seven-segment digit, and the kind of shape. Each question asks
for one word; an answer is right when it contains the expected word or number and none of the wrong
options. The pictures are invented and labelled `synthetic`.

Usage: python -m evals.image_eval [--model qwen3.5-4b]   (needs the GPU: the vision part loads there)
"""

import argparse
import asyncio
import json
import random
import shutil
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from evals.matching import any_match

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "evals" / "images"
SIZE = 256
SEED = 20261225
COLOURS = {"red": (220, 40, 40), "green": (40, 160, 60), "blue": (40, 80, 220), "yellow": (240, 200, 30)}
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
# Seven segments, a to g, lit for each digit.
SEGMENTS = {
    0: "abcdef",
    1: "bc",
    2: "abdeg",
    3: "abcdg",
    4: "bcfg",
    5: "acdfg",
    6: "acdefg",
    7: "abc",
    8: "abcdefg",
    9: "abcdfg",
}


def png(image: np.ndarray) -> bytes:
    """An RGB uint8 array as PNG bytes (filter 0 on every row)."""
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[y].tobytes() for y in range(height))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def canvas() -> np.ndarray:
    return np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)


def disc(img: np.ndarray, cx: int, cy: int, r: int, colour: tuple[int, int, int]) -> None:
    y, x = np.ogrid[:SIZE, :SIZE]
    img[(x - cx) ** 2 + (y - cy) ** 2 <= r * r] = colour


def box(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, colour: tuple[int, int, int]) -> None:
    img[y0:y1, x0:x1] = colour


def triangle(img: np.ndarray, colour: tuple[int, int, int]) -> None:
    y, x = np.ogrid[:SIZE, :SIZE]
    inside = (y >= 60) & (y <= 200) & (np.abs(x - 128) <= (y - 60) * 0.6)
    img[inside] = colour


def digit(img: np.ndarray, value: int) -> None:
    x0, y0, w, h, t = 88, 40, 80, 176, 16
    bars = {
        "a": (x0, y0, x0 + w, y0 + t),
        "d": (x0, y0 + h - t, x0 + w, y0 + h),
        "g": (x0, y0 + h // 2 - t // 2, x0 + w, y0 + h // 2 + t // 2),
        "f": (x0, y0, x0 + t, y0 + h // 2),
        "b": (x0 + w - t, y0, x0 + w, y0 + h // 2),
        "e": (x0, y0 + h // 2, x0 + t, y0 + h),
        "c": (x0 + w - t, y0 + h // 2, x0 + w, y0 + h),
    }
    for segment in SEGMENTS[value]:
        box(img, *bars[segment], colour=(20, 20, 20))


def cases() -> list[dict[str, Any]]:
    rng = random.Random(SEED)  # noqa: S311  (a fixed set of pictures, not a secret)
    out: list[dict[str, Any]] = []
    for i, name in enumerate([*COLOURS, "red", "blue"]):
        img = canvas()
        if i % 2:
            disc(img, 128, 128, 70, COLOURS[name])
        else:
            box(img, 64, 64, 192, 192, COLOURS[name])
        out.append(
            {
                "id": f"colour-{i}",
                "image": img,
                "question": "What colour is the shape? Answer with one word.",
                "answers": [name],
                "wrong": [c for c in COLOURS if c != name],
            }
        )
    for n in (1, 2, 3, 4, 5, 6):
        img = canvas()
        spots = rng.sample([(x, y) for x in (50, 128, 206) for y in (60, 128, 196)], n)
        for x, y in spots:
            disc(img, x, y, 24, (20, 20, 20))
        out.append(
            {
                "id": f"count-{n}",
                "image": img,
                "question": "How many black dots are there? Answer with a number.",
                "answers": [str(n), NUMBER_WORDS[n]],
                "wrong": [str(k) for k in range(1, 10) if k != n],
            }
        )
    for i, side in enumerate(["left", "right", "left", "right"]):
        img = canvas()
        big, small = (70, 30) if side == "left" else (30, 70)
        box(img, 64 - big // 2 - 10, 128 - big // 2, 64 + big // 2 - 10, 128 + big // 2, (40, 80, 220))
        box(
            img,
            192 - small // 2 + 10,
            128 - small // 2,
            192 + small // 2 + 10,
            128 + small // 2,
            (40, 80, 220),
        )
        out.append(
            {
                "id": f"bigger-{i}",
                "image": img,
                "question": "Which square is bigger, the left one or the right one? Answer left or right.",
                "answers": [side],
                "wrong": ["right" if side == "left" else "left"],
            }
        )
    for value in (0, 2, 3, 4, 7, 8):
        img = canvas()
        digit(img, value)
        out.append(
            {
                "id": f"digit-{value}",
                "image": img,
                "question": "Which digit is shown? Answer with the digit only.",
                "answers": [str(value), NUMBER_WORDS[value]],
                "wrong": [str(k) for k in range(10) if k != value],
            }
        )
    for i, kind in enumerate(["circle", "square", "triangle", "circle"]):
        img = canvas()
        colour = COLOURS[["red", "green", "blue", "yellow"][i]]
        if kind == "circle":
            disc(img, 128, 128, 80, colour)
        elif kind == "square":
            box(img, 48, 48, 208, 208, colour)
        else:
            triangle(img, colour)
        out.append(
            {
                "id": f"shape-{i}",
                "image": img,
                "question": "What shape is this: circle, square or triangle? Answer with one word.",
                "answers": [kind],
                "wrong": [k for k in ("circle", "square", "triangle") if k != kind],
            }
        )
    return out


def right(case: dict[str, Any], answer: str) -> bool:
    return any_match(case["answers"], answer) and not any_match(case["wrong"], answer)


async def run(model: str) -> dict[str, Any]:
    from assistant.chat import TurnOptions
    from assistant.config import Settings
    from assistant.models import ModelManager
    from assistant.services import build_services

    work = OUT / "work"
    shutil.rmtree(work, ignore_errors=True)
    manager = ModelManager(Settings())
    services = build_services(Settings(personal_dir=work), models=manager)
    rows: list[dict[str, Any]] = []
    images = OUT / "pictures"
    images.mkdir(parents=True, exist_ok=True)
    try:
        for case in cases():
            data = png(case["image"])
            (images / f"{case['id']}.png").write_bytes(data)
            conv = services.conversations.create(title="image eval", model_id=model)
            answer, device, notices = "", None, []
            opts = TurnOptions(model_id=model, images=(data,), max_tokens=60)
            async for ev in services.chat.send(conv["id"], case["question"], opts):
                if ev["type"] == "text":
                    answer += ev["text"]
                elif ev["type"] == "start":
                    device = ev["device"]
                elif ev["type"] == "notice":
                    notices.append(ev["message"])
            rows.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "answer": answer.strip(),
                    "right": right(case, answer),
                    "device": device,
                    "notices": notices,
                    "label": "synthetic",
                }
            )
            print(json.dumps(rows[-1]), flush=True)  # noqa: T201
    finally:
        await manager.close()
        services.db.close()
    groups: dict[str, list[bool]] = {}
    for r in rows:
        groups.setdefault(r["id"].split("-")[0], []).append(r["right"])
    summary = {
        "model": model,
        "images": len(rows),
        "label": "synthetic",
        "right": round(sum(r["right"] for r in rows) / len(rows), 3),
        "by_kind": {k: round(sum(v) / len(v), 3) for k, v in groups.items()},
        "devices": sorted({str(r["device"]) for r in rows}),
        "command": f"python -m evals.image_eval --model {model}",
    }
    (OUT / f"{model}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (OUT / f"{model}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="qwen3.5-4b")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.model)), indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
