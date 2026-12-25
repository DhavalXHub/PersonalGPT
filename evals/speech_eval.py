"""Speech: word error rate on recorded and synthetic clips, and the time from the end of a spoken
question to the first spoken word of the answer (section 10).

Clips, each labelled with its kind and source:
- recorded: 25 per language (English, Hindi, Gujarati) from the FLEURS dev split (Google, CC-BY-4.0),
  one clip per sentence, 3 to 20 seconds long, chosen with a fixed seed;
- synthetic: 24 invented English questions spoken by Kokoro 82M in eight voices and three speeds.

Usage:
  python -m evals.speech_eval prepare                      # extract FLEURS clips, make Kokoro clips
  python -m evals.speech_eval stt --model whisper-large-v3-turbo --device gpu
  python -m evals.speech_eval latency [--model qwen3.5-4b] # through the app's own speech path
  python -m evals.speech_eval table
"""

import argparse
import asyncio
import csv
import json
import random
import subprocess
import tarfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from assistant import voice

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "raw" / "fleurs"
CLIPS = ROOT / "datasets" / "speech"
MANIFEST = CLIPS / "clips.jsonl"
OUT = ROOT / "runs" / "evals" / "speech"
SEED = 20261225
PER_LANGUAGE = 25
FLEURS = {"en": "en_us", "hi": "hi_in", "gu": "gu_in"}
FLEURS_LABEL = "recorded: FLEURS dev (Google, CC-BY-4.0)"
# A language is offered for spoken questions if Whisper large-v3 turbo's word error rate on its 25
# recorded clips is at most this (set before the first run; decision 29).
OFFER_WER = 0.25

QUESTIONS = [
    "What is twelve times seven?",
    "How many minutes are there in three hours?",
    "Give me one tip for sleeping better.",
    "Which planet is closest to the sun?",
    "Convert five kilometres to miles.",
    "What day of the week comes after Thursday?",
    "Name three primary colours.",
    "Suggest a name for a small vegetable garden.",
    "What is the square root of one hundred and forty four?",
    "How long should I boil an egg for a soft yolk?",
    "Write one sentence about the monsoon.",
    "What is the opposite of generous?",
    "How many days are there in a leap year?",
    "Give me a short reason to drink more water.",
    "What is fifteen percent of two hundred?",
    "Why do leaves change colour in autumn?",
    "How many grams are there in a kilogram?",
    "Tell me a fun fact about octopuses.",
    "Recommend a quick breakfast with oats.",
    "What should I pack for a one day hike?",
    "How do bees find flowers?",
    "What makes bread rise?",
    "Describe a kettle in one sentence.",
    "What is a good way to remember a new word?",
]
VOICES = ["af_heart", "am_adam", "bf_emma", "bm_george", "af_bella", "am_michael", "bf_isabella", "bm_lewis"]
SPEEDS = [1.0, 0.9, 1.1]


# -- scoring ---------------------------------------------------------------------------------------------
_UNIT_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"
)
_UNITS = {w: i for i, w in enumerate(_UNIT_WORDS.split())}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80}
_TENS["ninety"] = 90


def _numbers(words: list[str]) -> list[str]:
    """English number words to digits ("one hundred and forty four" -> "144"), as Whisper writes them.

    A number ends where a second unit or tens word would follow directly, so "one two" stays two numbers.
    """
    out: list[str] = []
    i = 0
    while i < len(words):
        if words[i] not in _UNITS and words[i] not in _TENS:
            out.append(words[i])
            i += 1
            continue
        total = current = 0
        last = ""
        j = i
        while j < len(words):
            w = words[j]
            following = words[j + 1] if j + 1 < len(words) else ""
            if w in _UNITS and last != "unit":
                current, last = current + _UNITS[w], "unit"
            elif w in _TENS and last not in ("unit", "tens"):
                current, last = current + _TENS[w], "tens"
            elif w == "hundred" and last in ("unit", "tens"):
                current, last = current * 100, "scale"
            elif w == "thousand" and last in ("unit", "tens", "scale"):
                total, current, last = total + current * 1000, 0, "scale"
            elif w == "and" and last == "scale" and (following in _UNITS or following in _TENS):
                last = "and"
            else:
                break
            j += 1
        out.append(str(total + current))
        i = j
    return out


_JOINERS = str.maketrans("", "", ".'\u2019")


def normalise(text: str, lang: str) -> list[str]:
    """Case, punctuation and symbols removed; nukta dropped (written both ways); English numbers as digits."""
    text = unicodedata.normalize("NFC", text).casefold()
    if lang != "en":
        text = text.replace("\u093c", "").replace("\u0abc", "")
    text = text.translate(_JOINERS)  # "U.N." and "UN", "don't" and "dont" are the same word
    text = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)
    words = text.split()
    return _numbers(words) if lang == "en" else words


def edits(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Corpus word and character error rates: all edits over all reference words (or characters)."""
    ref_words = sum(len(normalise(r["reference"], r["lang"])) for r in rows)
    word_edits = sum(
        edits(normalise(r["reference"], r["lang"]), normalise(r["text"], r["lang"])) for r in rows
    )
    ref_chars = sum(len("".join(normalise(r["reference"], r["lang"]))) for r in rows)
    char_edits = sum(
        edits(
            list("".join(normalise(r["reference"], r["lang"]))),
            list("".join(normalise(r["text"], r["lang"]))),
        )
        for r in rows
    )
    return {
        "clips": len(rows),
        "wer": round(word_edits / max(ref_words, 1), 4),
        "cer": round(char_edits / max(ref_chars, 1), 4),
        "audio_s": round(sum(r["audio_s"] for r in rows), 1),
        "seconds": round(sum(r["seconds"] for r in rows), 1),
    }


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))], 3)


# -- clips -------------------------------------------------------------------------------------------------
def _fleurs(lang: str) -> list[dict[str, Any]]:
    folder = RAW / FLEURS[lang]
    with (folder / "dev.tsv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    by_sentence: dict[str, list[str]] = {}
    for row in rows:
        seconds = int(row[5]) / 16_000
        if 3 <= seconds <= 20:
            by_sentence.setdefault(row[0], []).append(row[1])
    chosen = random.Random(SEED).sample(sorted(by_sentence), PER_LANGUAGE)  # noqa: S311  (a fixed sample)
    text = {row[1]: row[2] for row in rows}
    picks = {sorted(by_sentence[s])[0]: s for s in chosen}
    target = CLIPS / "fleurs" / lang
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(folder / "audio" / "dev.tar.gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and name in picks and not (target / name).exists():
                source = archive.extractfile(member)
                assert source is not None
                (target / name).write_bytes(source.read())
    return [
        {"id": f"fleurs-{lang}-{picks[name]}", "lang": lang, "kind": "recorded", "label": FLEURS_LABEL,
         "path": (target / name).relative_to(ROOT).as_posix(), "reference": text[name]}
        for name in sorted(picks)
    ]  # fmt: skip


async def _kokoro() -> list[dict[str, Any]]:
    from assistant.config import Settings
    from assistant.models import ModelManager

    manager = ModelManager(Settings())
    target = CLIPS / "kokoro"
    target.mkdir(parents=True, exist_ok=True)
    out = []
    try:
        speaker = await manager.speaker()
        for i, question in enumerate(QUESTIONS):
            name, speed = VOICES[i % len(VOICES)], SPEEDS[i % len(SPEEDS)]
            path = target / f"q{i:02d}-{name}.wav"
            if not path.exists():
                path.write_bytes(await speaker.speak(question, name, speed))
            out.append({"id": f"kokoro-{i:02d}", "lang": "en", "kind": "synthetic",
                        "label": f"synthetic: Kokoro 82M, voice {name}, speed {speed}",
                        "path": path.relative_to(ROOT).as_posix(), "reference": question})  # fmt: skip
    finally:
        await manager.close()
    return out


def prepare() -> list[dict[str, Any]]:
    clips = [c for lang in FLEURS for c in _fleurs(lang)] + asyncio.run(_kokoro())
    MANIFEST.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in clips), encoding="utf-8")
    return clips


def load_clips() -> list[dict[str, Any]]:
    return [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines()]


def audio_of(clip: dict[str, Any]) -> Any:
    samples, rate = voice.decode_wav((ROOT / clip["path"]).read_bytes())
    return voice.resample(samples, rate)


# -- speech to text ----------------------------------------------------------------------------------------
def _gpu_used_mib() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=30,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return float(out.stdout.split()[0])


async def stt(model_id: str, device: str) -> dict[str, Any]:
    from assistant.catalog import entry
    from assistant.engines.whisper import WhisperTranscriber
    from forge.gpulock import GpuLock

    lock = GpuLock(ROOT / "runs")
    if device == "gpu" and not lock.try_acquire("speech eval"):
        raise SystemExit("The GPU is busy; run this when runs/gpu.lock is free.")
    try:
        before = _gpu_used_mib() if device == "gpu" else None
        engine = WhisperTranscriber(entry(model_id).path(ROOT / "models").parent, model_id, device)
        rows: list[dict[str, Any]] = []
        for clip in load_clips():
            audio = audio_of(clip)
            started = time.perf_counter()
            result = await engine.transcribe(audio, clip["lang"])
            rows.append({**clip, "text": result.text, "audio_s": result.audio_s,
                         "seconds": round(time.perf_counter() - started, 3)})  # fmt: skip
        peak = None
        if device == "gpu":
            import torch

            peak = round(torch.cuda.max_memory_reserved() / 2**20)
        after = _gpu_used_mib() if device == "gpu" else None
        await engine.close()
    finally:
        if device == "gpu":
            lock.release()
    first, rest = rows[0], rows[1:]
    groups: dict[str, Any] = {}
    for lang in FLEURS:
        groups[f"recorded-{lang}"] = score([r for r in rows if r["kind"] == "recorded" and r["lang"] == lang])
    groups["synthetic-en"] = score([r for r in rows if r["kind"] == "synthetic"])
    summary = {
        "model": model_id, "device": device, "load_s": engine.load_s,
        "first_clip_s": first["seconds"], "warm_real_time_factor": round(
            sum(r["seconds"] for r in rest) / sum(r["audio_s"] for r in rest), 3),
        "gpu_reserved_peak_mib": peak,
        "gpu_used_delta_mib": None if before is None or after is None else round(after - before),
        "groups": groups,
        "offer": {lang: groups[f"recorded-{lang}"]["wer"] <= OFFER_WER for lang in FLEURS},
        "offer_rule": f"WER <= {OFFER_WER} on the recorded clips, with Whisper large-v3 turbo",
        "command": f"python -m evals.speech_eval stt --model {model_id} --device {device}",
    }  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"stt-{model_id}-{device}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (OUT / f"stt-{model_id}-{device}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return summary


# -- end of speech to the first spoken word ------------------------------------------------------------
async def latency(model: str | None) -> dict[str, Any]:
    """The app's own speech path: transcribe, stream the answer, speak its first sentence group."""
    import shutil

    from assistant.app import build_services
    from assistant.chat import TurnOptions
    from assistant.config import Settings
    from assistant.models import ModelManager

    clips = [c for c in load_clips() if c["kind"] == "synthetic"]
    manager = ModelManager(Settings())
    work = OUT / "work"
    shutil.rmtree(work, ignore_errors=True)
    services = build_services(Settings(personal_dir=work), models=manager)
    rows: list[dict[str, Any]] = []
    try:
        for n, clip in enumerate([clips[-1], *clips]):  # the first run is cold; it is reported apart
            audio = audio_of(clip)
            t0 = time.perf_counter()
            stt_engine = await manager.transcriber()
            heard = await stt_engine.transcribe(audio, "en")
            t1 = time.perf_counter()
            conv = services.conversations.create(title="speech eval", model_id=model)
            answer, first = "", ""
            t2 = None
            async for ev in services.chat.send(
                conv["id"], heard.text, TurnOptions(max_tokens=300, model_id=model)
            ):
                if ev["type"] == "text":
                    answer += ev["text"]
                    cut = voice.ready_to_speak(answer, done=False)
                    if cut and not first:
                        pieces = voice.chunks(voice.speakable(answer[:cut]))
                        if pieces:
                            first, t2 = pieces[0], time.perf_counter()
                            break
            if not first:
                pieces = voice.chunks(voice.speakable(answer))
                first, t2 = (pieces[0] if pieces else ""), time.perf_counter()
            speaker = await manager.speaker()
            wav = await speaker.speak(first or "Sorry.", "af_heart", 1.0)
            t3 = time.perf_counter()
            assert t2 is not None
            rows.append({"id": clip["id"], "cold": n == 0, "heard": heard.text, "first": first,
                         "stt_s": round(t1 - t0, 3), "first_sentence_s": round(t2 - t1, 3),
                         "tts_s": round(t3 - t2, 3), "total_s": round(t3 - t0, 3), "audio_bytes": len(wav),
                         "placement": manager.loaded()})  # fmt: skip
            print(json.dumps(rows[-1]), flush=True)  # noqa: T201
    finally:
        await manager.close()
        services.db.close()
    warm = [r for r in rows if not r["cold"]]
    summary = {
        "model": model or "default", "questions": len(warm),
        "cold_total_s": rows[0]["total_s"],
        "warm": {key: {"p50": pct([r[key] for r in warm], 0.5), "p95": pct([r[key] for r in warm], 0.95)}
                 for key in ("stt_s", "first_sentence_s", "tts_s", "total_s")},
        "placement": rows[-1]["placement"],
        "note": "Speech ends when the clip is complete; the first spoken word is when the first sentence "
                "group's audio is ready to play (browser playback start is not included).",
        "command": "python -m evals.speech_eval latency" + (f" --model {model}" if model else ""),
    }  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"latency-{model or 'default'}"
    (OUT / f"{name}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (OUT / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return summary


def table() -> str:
    lines = ["| Model | Device | Clips | WER | CER | Warm real-time factor |", "|---|---|---|---|---|---|"]
    for path in sorted(OUT.glob("stt-*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        for group, g in s["groups"].items():
            lines.append(f"| {s['model']} | {s['device']} | {group} ({g['clips']}) | {g['wer']:.1%} | "
                         f"{g['cer']:.1%} | {s['warm_real_time_factor']} |")  # fmt: skip
    for path in sorted(OUT.glob("latency-*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        w = s["warm"]
        head = f"End of speech to first spoken word ({s['model']}, {s['questions']} questions)"
        values = f"p50 {w['total_s']['p50']} s, p95 {w['total_s']['p95']} s; cold {s['cold_total_s']} s"
        lines += ["", f"{head}: {values}."]
    text = "\n".join(lines) + "\n"
    (OUT / "table.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("task", choices=["prepare", "stt", "latency", "table"])
    parser.add_argument("--model")
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    args = parser.parse_args()
    if args.task == "prepare":
        clips = prepare()
        counts = Counter(f"{c['kind']} {c['lang']}" for c in clips)
        print(f"{len(clips)} clips in {MANIFEST.relative_to(ROOT)}: {dict(sorted(counts.items()))}")  # noqa: T201
    elif args.task == "stt":
        print(json.dumps(asyncio.run(stt(args.model or "whisper-large-v3-turbo", args.device)), indent=1))  # noqa: T201
    elif args.task == "latency":
        print(json.dumps(asyncio.run(latency(args.model)), indent=1))  # noqa: T201
    else:
        print(table())  # noqa: T201


if __name__ == "__main__":
    main()
