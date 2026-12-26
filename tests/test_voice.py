"""Voice: WAV handling, what is read aloud, the speech API with mock engines, and model placement."""

import asyncio
import io
import json
import math
import os
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from assistant import voice
from assistant.app import create_app
from assistant.catalog import entry
from assistant.config import Settings
from assistant.engines.mock import HashEmbedder, MockSpeaker, MockTranscriber, OverlapReranker
from assistant.models import STT_CPU, STT_GPU, ModelManager
from assistant.services import build_services
from forge.gpulock import GpuLock
from tests.test_app import BASE, TOKEN, World, app_settings


def tone(seconds: float, rate: int = 48_000, channels: int = 1, width: int = 2, amp: float = 0.3) -> bytes:
    n = int(seconds * rate)
    t = np.arange(n) / rate
    mono = amp * np.sin(2 * math.pi * 440 * t)
    data = np.repeat(mono[:, None], channels, axis=1).reshape(-1)
    if width == 1:
        raw = (data * 127 + 128).astype(np.uint8).tobytes()
    elif width == 2:
        raw = (data * 32767).astype("<i2").tobytes()
    elif width == 3:
        ints = (data * ((1 << 23) - 1)).astype(np.int32)
        raw = np.stack([ints & 255, (ints >> 8) & 255, (ints >> 16) & 255], axis=1).astype(np.uint8).tobytes()
    else:
        raw = (data * ((1 << 31) - 1)).astype("<i4").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(raw)
    return out.getvalue()


# -- audio ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("channels", [1, 2])
def test_wav_of_every_common_depth_decodes_to_mono(width: int, channels: int) -> None:
    samples, rate = voice.decode_wav(tone(0.5, 22_050, channels, width))
    assert rate == 22_050
    assert samples.dtype == np.float32
    assert len(samples) == 11_025
    assert 0.28 < float(np.abs(samples).max()) < 0.32


def float_wav(samples: np.ndarray, rate: int, extensible: bool = False) -> bytes:
    raw = samples.astype("<f4").tobytes()
    if extensible:  # WAVE_FORMAT_EXTENSIBLE with the IEEE float sub-format
        guid = (3).to_bytes(2, "little") + bytes.fromhex("000000001000800000aa00389b71")
        fmt = (0xFFFE).to_bytes(2, "little") + (1).to_bytes(2, "little") + rate.to_bytes(4, "little")
        fmt += (rate * 4).to_bytes(4, "little") + (4).to_bytes(2, "little") + (32).to_bytes(2, "little")
        fmt += (22).to_bytes(2, "little") + (32).to_bytes(2, "little") + (4).to_bytes(4, "little") + guid
    else:
        fmt = (3).to_bytes(2, "little") + (1).to_bytes(2, "little") + rate.to_bytes(4, "little")
        fmt += (rate * 4).to_bytes(4, "little") + (4).to_bytes(2, "little") + (32).to_bytes(2, "little")
    body = b"WAVE" + b"fmt " + len(fmt).to_bytes(4, "little") + fmt
    body += b"data" + len(raw).to_bytes(4, "little") + raw
    return b"RIFF" + len(body).to_bytes(4, "little") + body


@pytest.mark.parametrize("extensible", [False, True])
def test_float_wav_decodes(extensible: bool) -> None:
    samples = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    back, rate = voice.decode_wav(float_wav(samples, 16_000, extensible))
    assert rate == 16_000
    assert np.allclose(back, samples)


def test_a_wav_cut_short_keeps_the_whole_frames() -> None:
    data = tone(1.0, 16_000, channels=2)
    back, _ = voice.decode_wav(data[:-3])
    assert len(back) == 16_000 - 1


def test_resampling_keeps_length_and_pitch() -> None:
    samples, rate = voice.decode_wav(tone(1.0, 48_000))
    out = voice.resample(samples, rate)
    assert len(out) == 16_000
    peak = int(np.argmax(np.abs(np.fft.rfft(out))))  # bins are 1 Hz apart for one second
    assert abs(peak - 440) <= 1


def test_encode_then_decode_round_trips() -> None:
    samples = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
    back, rate = voice.decode_wav(voice.encode_wav(samples, 24_000))
    assert rate == 24_000
    assert np.allclose(back, samples, atol=1e-4)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"not audio at all", "not a WAV file"),
        (b"RIFF\x00\x00\x00\x00WAVE", "not a WAV file"),
        (tone(0.1)[:40], "not a WAV file"),
        (tone(0.1, 4_000), "sample rate"),
        (tone(301, 8_000, amp=0.0), "at most 5 minutes"),
    ],
)
def test_bad_recordings_are_refused_plainly(data: bytes, message: str) -> None:
    with pytest.raises(voice.AudioError, match=message):
        voice.decode_wav(data)


@hsettings(max_examples=60, deadline=None)
@given(st.binary(max_size=2000))
def test_any_bytes_either_decode_or_raise_audio_error(data: bytes) -> None:
    try:
        samples, _ = voice.decode_wav(data)
    except voice.AudioError:
        return
    assert samples.dtype == np.float32


# -- what is read aloud ---------------------------------------------------------------------------------
def test_speakable_drops_marks_citations_links_and_code() -> None:
    answer = (
        "# Beans\nRunner beans **twine** round canes [1]. See [the guide](https://x.example/a) or "
        "https://y.example/b.\n\n- canes 2.4 m tall\n* tie in a row\n1. first\n\n| a | b |\n\n"
        "```py\nprint(1)\n```\nDone [2, 3]. snake_case _stays_?"
    )
    said = voice.speakable(answer)
    assert said == (
        "Beans. Runner beans twine round canes. See the guide or a link. canes 2.4 m tall. tie in a row. "
        "first. a b. There is a code block here; it is shown on screen. Done. snake_case stays?"
    )


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        ("> quoted line one\n>\n> quoted line two", "quoted line one. quoted line two."),
        ("#\nHeading on next line", "Heading on next line."),
        ("-\nitem", "item."),
        ("-\u00a0item with a no-break space", "item with a no-break space."),
        ('Read [the guide](https://example.com/guide "Guide title") now.', "Read the guide now."),
        ("See [Foo](https://en.wikipedia.org/wiki/Foo_(bar)) for more.", "See Foo for more."),
        ("See [Foo](./my file.pdf) for more.", "See Foo for more."),
        ("[link text\nacross lines](https://x.y)", "link text. across lines."),
        ("A claim\n[1] at line start.", "A claim at line start."),
    ],
)
def test_speakable_reads_these_shapes_as_before_decision_50(answer: str, said: str) -> None:
    """Round 8 (audit 8.21): the linear patterns of decision 50 read these differently from the forms
    they replaced ("quoted line one. >. quoted line two", "[the guide](a link "Guide title")")."""
    assert voice.speakable(answer) == said


def test_no_answer_shape_makes_speakable_slow() -> None:
    """CodeQL found four patterns slow on long runs of tabs, spaces, underscores or brackets, and a run
    of blank lines took 5 seconds (decision 50). The limit sits well above what each shape takes now, at
    the longest text read aloud, and below what the slow forms took: each slow form, put back alone,
    fails this test (round 8, audit 8.13)."""
    import time

    n = voice.MAX_TEXT_CHARS
    shapes = [
        "\t" * (n - 1) + "x",
        " " * (n - 1) + "x",
        "\n" * (n - 1) + "x",
        "a" + "_" * (n - 2) + "b",
        "[" + "[\\" * (n // 2 - 1),
        "[](" + "[(](" * (n // 4 - 1),
        "a" + " " * (n - 10) + "[1]",
        # The link, block and citation forms of round 8 (audit 8.21).
        "[a](" + "(b)" * (n // 3 - 2),
        "[a](" + "x " * (n // 2 - 3),
        "[" + "a\n" * (n // 2 - 1),
        "[a]((b)" * (n // 7),
        "\n>" * (n // 2),
        "\n[1]" * (n // 4),
        ("\t" * 50 + "x\n") * (n // 52),
    ]
    for text in shapes:
        started = time.perf_counter()
        voice.speakable(text)
        assert time.perf_counter() - started < 0.15, repr(text[:12])


def test_chunks_start_with_one_sentence_and_respect_the_limit() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    parts = voice.chunks(text, limit=120)
    assert parts[0] == "Sentence number 0 is here."
    assert all(len(p) <= 120 for p in parts)
    assert " ".join(parts) == text


def test_a_long_first_sentence_starts_with_its_first_clause() -> None:
    text = "Runner beans climb best on canes, so set them in before sowing, and water the base. Done."
    parts = voice.chunks(text)
    assert parts[0] == "Runner beans climb best on canes,"  # the last clause end within 60 characters
    assert parts[1] == "so set them in before sowing, and water the base. Done."
    assert " ".join(parts) == text
    # Short first sentences, and long ones without a clause end in reach, stay whole.
    assert voice.chunks("12 times 7 is 84. That is all.")[0] == "12 times 7 is 84."
    long_plain = "The shed shelf is eighty four centimetres wide and holds the seed trays in winter."
    assert voice.chunks(long_plain)[0] == long_plain
    assert voice.chunks("Yes, the troughs close in November once the frost arrives at the allotment.")[0] == (
        "Yes, the troughs close in November once the frost arrives at the allotment."
    )  # the only comma is too early to be worth a pause


def test_a_very_long_sentence_is_split_at_spaces() -> None:
    text = "word " * 400
    parts = voice.chunks(text.strip(), limit=100)
    assert all(0 < len(p) <= 100 for p in parts)
    assert " ".join(parts).split() == text.split()


@hsettings(max_examples=80, deadline=None)
@given(st.text(alphabet=st.characters(codec="utf-8"), max_size=3000))
def test_chunks_never_lose_words_or_exceed_the_limit(text: str) -> None:
    parts = voice.chunks(" ".join(text.split()), limit=200)
    assert all(0 < len(p) <= 200 for p in parts)
    assert " ".join(parts).split() == text.split()


def test_only_latin_script_answers_are_spoken() -> None:
    assert voice.mostly_latin("The beans go north.")
    assert voice.mostly_latin("12 + 4 = 16")
    assert not voice.mostly_latin("बीन्स उत्तर की ओर जाती हैं।")
    assert not voice.mostly_latin("કઠોળ ઉત્તર તરફ જાય છે.")


# -- the API --------------------------------------------------------------------------------------------
@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return app_settings(tmp_path / "app")


@pytest.fixture
def ears() -> MockTranscriber:
    return MockTranscriber()


@pytest.fixture
def mouth() -> MockSpeaker:
    return MockSpeaker()


@pytest.fixture
def client(settings: Settings, ears: MockTranscriber, mouth: MockSpeaker) -> Iterator[TestClient]:
    manager = ModelManager(
        settings,
        factory=World().factory,
        lock=GpuLock(settings.runs),
        embedder=HashEmbedder(),
        reranker=OverlapReranker(),
        transcriber=ears,
        speaker=mouth,
    )
    app = create_app(build_services(settings, models=manager), token=TOKEN)
    with TestClient(app, base_url=BASE) as c:
        c.cookies.set("pgpt_session", TOKEN)
        yield c


def send(client: TestClient, data: bytes, **params: str) -> Any:
    return client.post(
        "/api/speech/transcribe", files={"file": ("rec.wav", data, "audio/wav")}, params=params
    )


def test_a_recording_is_resampled_transcribed_and_not_kept(
    client: TestClient, ears: MockTranscriber, settings: Settings
) -> None:
    r = send(client, tone(2.0, 48_000, channels=2), language="en")
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "What time does the garden open?"
    assert body["language"] == "en"
    assert body["notice"] is None
    assert ears.heard == [(32_000, "en")]  # 2 s at 16 kHz, mono
    stored = [p for p in settings.personal.rglob("*") if p.is_file() and p.suffix != ".sqlite3"]
    assert not [p for p in stored if p.suffix in (".wav", ".webm", ".ogg")]


def test_a_long_recording_stays_in_memory(
    client: TestClient, ears: MockTranscriber, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 20 s browser recording (3.8 MB) is never spooled to a temporary file on the disk."""
    import tempfile

    def no_disk(self: tempfile.SpooledTemporaryFile[bytes]) -> None:
        raise AssertionError("the recording was written to a temporary file")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", no_disk)
    r = send(client, tone(20.0, 48_000, channels=2), language="en")
    assert r.status_code == 200 and ears.heard[-1] == (320_000, "en")


def test_only_tested_languages_are_accepted(client: TestClient, ears: MockTranscriber) -> None:
    assert send(client, tone(1.0)).json()["language"] == "en"  # the default
    assert set(voice.INPUT_LANGUAGES) == {"en"}  # until the speech evaluation supports more
    r = send(client, tone(1.0), language="auto")
    assert r.status_code == 400 and "English" in r.json()["detail"]
    assert send(client, tone(1.0), language="hi").status_code == 400
    assert [lang for _, lang in ears.heard] == ["en"]


def test_auto_detection_is_offered_once_two_languages_are(
    client: TestClient, ears: MockTranscriber, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(voice, "INPUT_LANGUAGES", {"en": "English", "hi": "Hindi"})
    send(client, tone(1.0), language="auto")
    send(client, tone(1.0), language="hi")
    assert [lang for _, lang in ears.heard] == [None, "hi"]
    codes = [x["code"] for x in client.get("/api/speech/voices").json()["languages"]]
    assert codes == ["auto", "en", "hi"]


def test_silence_is_not_sent_to_whisper(client: TestClient, ears: MockTranscriber) -> None:
    for data in (tone(2.0, amp=0.0), tone(0.1)):
        body = send(client, data).json()
        assert body["text"] == ""
        assert "No speech was heard" in body["notice"]
    assert ears.heard == []


@pytest.mark.parametrize(
    ("data", "params", "status"),
    [
        (b"nope", {}, 400),
        (tone(1.0), {"language": "fr"}, 400),
        (b"RIFF" + b"\x00" * (voice.MAX_AUDIO_BYTES + 10), {}, 413),
    ],
)
def test_bad_requests(client: TestClient, data: bytes, params: dict[str, str], status: int) -> None:
    assert send(client, data, **params).status_code == status


def test_plan_reads_english_answers_and_explains_other_scripts(client: TestClient) -> None:
    body = client.post("/api/speech/plan", json={"text": "Canes are **2.4 m** tall [1]. Tie them."}).json()
    assert body == {"chunks": ["Canes are 2.4 m tall.", "Tie them."], "reason": None}
    other = client.post("/api/speech/plan", json={"text": "बीन्स उत्तर की ओर जाती हैं।"}).json()
    assert other["chunks"] == []
    assert "English only" in other["reason"]
    empty = client.post("/api/speech/plan", json={"text": "```\ncode only\n``` "}).json()
    assert empty["chunks"] == ["There is a code block here; it is shown on screen."]


def test_say_uses_the_saved_voice_and_rate(client: TestClient, mouth: MockSpeaker) -> None:
    r = client.post("/api/speech/say", json={"text": "Hello there."})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert "no-store" in r.headers["cache-control"]
    samples, rate = voice.decode_wav(r.content)
    assert rate == 24_000 and len(samples) > 0
    client.put("/api/settings", json={"values": {"voice": "bf_emma", "speech_rate": 1.5}})
    client.post("/api/speech/say", json={"text": "Again."})
    client.post("/api/speech/say", json={"text": "Slow.", "voice": "af_heart", "speed": 0.75})
    assert mouth.spoken == [
        ("Hello there.", "af_heart", 1.0),
        ("Again.", "bf_emma", 1.5),
        ("Slow.", "af_heart", 0.75),
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"text": "Hi", "voice": "zz_nobody"},
        {"text": "Hi", "speed": 3.0},
        {"text": "x" * (voice.MAX_SPEECH_CHARS + 1)},
        {"text": ""},
    ],
)
def test_say_refuses_bad_input(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/api/speech/say", json=body).status_code in (400, 422)


def test_voices_lists_english_voices(client: TestClient) -> None:
    assert client.get("/api/speech/voices").json() == {
        "voices": ["af_heart", "bf_emma"],
        "default": "af_heart",
        "languages": [{"code": "en", "name": "English"}],
    }


def test_speech_settings_are_allowed(client: TestClient) -> None:
    r = client.put("/api/settings", json={"values": {"speech_language": "en", "speak_replies": True}})
    assert r.status_code == 200
    assert r.json()["speech_language"] == "en" and r.json()["speak_replies"] is True


# -- where speech models run ----------------------------------------------------------------------------
def fake_models(settings: Settings) -> None:
    for model_id in (STT_GPU, STT_CPU, "kokoro-82m", "gemma-4-e4b"):
        path = entry(model_id).path(settings.models)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


def test_whisper_turbo_uses_the_gpu_when_free(settings: Settings) -> None:
    async def go() -> None:
        fake_models(settings)
        manager = ModelManager(settings, factory=World().factory, lock=GpuLock(settings.runs))
        stt = await manager.transcriber()
        assert (stt.model_id, stt.device) == (STT_GPU, "gpu")
        assert manager.planned_gpu_gb() == entry(STT_GPU).vram_gb
        await manager.close()
        assert manager.lock.holder() is None

    asyncio.run(go())


def test_whisper_small_on_the_cpu_while_training_holds_the_gpu(settings: Settings) -> None:
    async def go() -> None:
        fake_models(settings)
        (settings.runs / "gpu.lock").write_text(
            json.dumps({"pid": os.getppid(), "job": "train f5", "since": time.time()})
        )
        manager = ModelManager(settings, factory=World().factory, lock=GpuLock(settings.runs))
        stt = await manager.transcriber()
        assert (stt.model_id, stt.device) == (STT_CPU, "cpu")

    asyncio.run(go())


def test_whisper_moves_to_the_cpu_when_the_gpu_plan_is_full(settings: Settings) -> None:
    async def go() -> None:
        fake_models(settings)
        manager = ModelManager(settings, factory=World().factory, lock=GpuLock(settings.runs))
        await manager.chat_engine("gemma-4-e4b")  # 5.0 GB planned: turbo (1.8 GB) would pass 5.2 GB
        stt = await manager.transcriber()
        assert (stt.model_id, stt.device) == (STT_CPU, "cpu")
        await manager.close()

    asyncio.run(go())


def test_whisper_small_on_the_gpu_beside_the_4b_chat_model(settings: Settings) -> None:
    async def go() -> None:
        fake_models(settings)
        manager = ModelManager(settings, factory=World().factory, lock=GpuLock(settings.runs))
        await manager.chat_engine("qwen3.5-4b")  # 3.9 GB planned: turbo would pass 5.2 GB, small fits
        stt = await manager.transcriber()
        assert (stt.model_id, stt.device) == (STT_CPU, "gpu")
        assert manager.planned_gpu_gb() <= 5.2
        await manager.close()

    asyncio.run(go())


def test_chat_comes_first_whisper_leaves_the_gpu_for_a_bigger_model(settings: Settings) -> None:
    async def go() -> None:
        fake_models(settings)
        manager = ModelManager(settings, factory=World().factory, lock=GpuLock(settings.runs))
        stt = await manager.transcriber()
        assert (stt.model_id, stt.device) == (STT_GPU, "gpu")
        choice = await manager.chat_engine("gemma-4-e4b")
        assert choice.notice is None
        assert manager.planned_gpu_gb() == entry("gemma-4-e4b").vram_gb
        again = await manager.transcriber()
        assert (again.model_id, again.device) == (STT_CPU, "cpu")
        await manager.close()

    asyncio.run(go())


def test_streaming_answers_are_spoken_sentence_by_sentence() -> None:
    assert voice.ready_to_speak("Canes are 2.", done=False) == 0
    assert voice.ready_to_speak("Canes are 2.4 m tall. Tie", done=False) == len("Canes are 2.4 m tall.")
    code = "Run this:\n```\nx = 1. y = 2\n```\nThen stop. And"
    assert voice.ready_to_speak(code, done=False) == code.index(" And")
    assert voice.ready_to_speak("```\nhalf. open code", done=False) == 0
    assert voice.ready_to_speak("No end yet", done=True) == len("No end yet")


def test_a_minute_long_recording_is_accepted(client: TestClient, ears: MockTranscriber) -> None:
    data = tone(60.0, 48_000)  # 5.8 MB: above the 2 MB limit for JSON bodies
    assert len(data) > 2 * 1024 * 1024
    assert send(client, data).status_code == 200
    assert ears.heard == [(960_000, "en")]


def test_closing_whisper_during_a_transcription_does_not_stall_the_server(tmp_path: Path) -> None:
    """close() once waited for the transcription's lock on the event loop (Phase 10 review, M6)."""
    import asyncio
    import threading
    import time

    from assistant.engines.whisper import WhisperTranscriber

    stt = WhisperTranscriber(tmp_path, "whisper-small", "cpu")
    held = threading.Event()

    def transcribing() -> None:
        with stt._lock:  # pyright: ignore[reportPrivateUsage]
            held.set()
            time.sleep(1.0)

    async def scenario() -> float:
        threading.Thread(target=transcribing).start()
        held.wait()
        closing = asyncio.create_task(stt.close())
        started = time.perf_counter()
        await asyncio.sleep(0.05)  # other requests keep being served meanwhile
        tick = time.perf_counter() - started
        await closing
        return tick

    assert asyncio.run(scenario()) < 0.5


def test_a_closed_whisper_never_loads_its_weights_again(tmp_path: Path) -> None:
    """Closed to free the GPU, it once loaded itself again on the next request, behind the GPU lock's
    back (round 3 review M6)."""
    import asyncio

    import numpy as np

    from assistant.engines.whisper import WhisperTranscriber

    stt = WhisperTranscriber(tmp_path, "whisper-small", "cpu")
    asyncio.run(stt.close())
    with pytest.raises(RuntimeError, match="was closed"):
        asyncio.run(stt.transcribe(np.zeros(16_000, dtype=np.float32), "en"))
