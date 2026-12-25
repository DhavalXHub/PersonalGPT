"""Speech: transcribe a spoken question, and plan and speak an answer.

Recordings are kept in memory only: never written to disk, logged or stored with the conversation.
"""

import asyncio
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from assistant import voice as speech
from assistant.models import STT_CPU, ModelUnavailableError
from assistant.services import Services

DEFAULT_VOICE = "af_heart"
SILENCE_RMS = 0.003  # below this a recording is treated as silence (Whisper invents words for silence)


class PlanBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=speech.MAX_TEXT_CHARS)


class SayBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=speech.MAX_SPEECH_CHARS)
    voice: str | None = Field(None, max_length=40)
    speed: float | None = Field(None, ge=0.5, le=2.0)


def routes(s: Services) -> APIRouter:
    router = APIRouter()

    @router.post("/api/speech/transcribe")
    async def transcribe(file: UploadFile, language: str | None = None) -> dict[str, Any]:
        wanted = language or s.db.get_setting("speech_language") or "en"
        detect = wanted == "auto" and len(speech.INPUT_LANGUAGES) > 1
        if not detect and wanted not in speech.INPUT_LANGUAGES:
            names = ", ".join(speech.INPUT_LANGUAGES.values())
            raise HTTPException(400, f"Spoken questions can be in: {names}.")
        data = bytearray()
        while chunk := await file.read(1024 * 1024):
            data += chunk
            if len(data) > speech.MAX_AUDIO_BYTES:
                raise HTTPException(413, "The recording is larger than 25 MB.")
        try:  # decoding and resampling 25 MB take a while: off the event loop
            samples, rate = await asyncio.to_thread(speech.decode_wav, bytes(data))
        except speech.AudioError as exc:
            raise HTTPException(400, str(exc)) from None
        audio = await asyncio.to_thread(speech.resample, samples, rate)
        if len(audio) < speech.STT_RATE // 4 or float(np.sqrt(np.mean(audio**2))) < SILENCE_RMS:
            return {"text": "", "notice": "No speech was heard. Check the microphone and try again."}
        try:
            stt = await s.models.transcriber()
        except ModelUnavailableError as exc:
            raise HTTPException(503, str(exc)) from None
        chosen = None if detect else wanted
        result = await stt.transcribe(audio, chosen)
        notice = None
        if stt.model_id == STT_CPU:
            notice = "Transcribed with Whisper small (the larger one does not fit now), so check the words."
        if not result.text:
            notice = "No words were recognised. Try again a little closer to the microphone."
        return {
            "text": result.text,
            "language": chosen,
            "audio_s": result.audio_s,
            "model": stt.model_id,
            "device": stt.device,
            "notice": notice,
        }

    @router.post("/api/speech/plan")
    async def speech_plan(body: PlanBody) -> dict[str, Any]:
        """Split an answer into the pieces that are spoken one after another."""
        text = speech.speakable(body.text)
        if not text:
            return {"chunks": [], "reason": "There is nothing to read aloud in this answer."}
        if not speech.mostly_latin(text):
            return {
                "chunks": [],
                "reason": "Spoken replies are in English only, so this answer is shown but not read aloud.",
            }
        return {"chunks": speech.chunks(text), "reason": None}

    @router.get("/api/speech/voices")
    async def speech_voices() -> dict[str, Any]:
        try:
            speaker = await s.models.speaker()
        except ModelUnavailableError as exc:
            raise HTTPException(503, str(exc)) from None
        # Kokoro reads English text only: American (a) and British (b) English voices (decision 4).
        english = [v for v in await speaker.voices() if v[:1] in ("a", "b")]
        languages = [{"code": k, "name": v} for k, v in speech.INPUT_LANGUAGES.items()]
        if len(languages) > 1:
            languages.insert(0, {"code": "auto", "name": "Detect automatically"})
        return {"voices": english, "default": DEFAULT_VOICE, "languages": languages}

    @router.post("/api/speech/say")
    async def say(body: SayBody) -> Response:
        try:
            speaker = await s.models.speaker()
        except ModelUnavailableError as exc:
            raise HTTPException(503, str(exc)) from None
        name = body.voice or s.db.get_setting("voice") or DEFAULT_VOICE
        if name not in await speaker.voices() or name[:1] not in ("a", "b"):
            raise HTTPException(400, f"Unknown voice: {name}")
        speed = body.speed or float(s.db.get_setting("speech_rate") or 1.0)
        audio = await speaker.speak(body.text, name, min(2.0, max(0.5, speed)))
        return Response(audio, media_type="audio/wav")  # the security middleware adds no-store

    return router
