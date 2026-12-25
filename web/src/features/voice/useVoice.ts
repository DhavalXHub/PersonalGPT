import { createContext, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { getJson, sendJson, uploadSpeech } from "../../api/client";
import type { Settings, Transcription } from "../../api/types";
import { canRecord, startRecording } from "./recorder";
import type { Recording } from "./recorder";
import { SILENT, Speaker } from "./speaker";
import type { SpeakerState } from "./speaker";

export type MicState = "idle" | "starting" | "listening" | "transcribing";

/** A press shorter than this starts hands-free listening; the next press sends. */
const TAP_MS = 400;
/** The server accepts five minutes; recording stops a little before. */
const LONGEST_MS = 295_000;
export const SPEEDS = [0.75, 1, 1.25, 1.5, 2] as const;

export interface VoiceControls {
  speech: SpeakerState;
  speak: (key: string, text: string) => void;
  stopSpeaking: () => void;
}

/** Lets each answer offer "Read aloud" without passing the speaker through every component. */
export const VoiceContext = createContext<VoiceControls | null>(null);

interface VoiceOptions {
  onError: (message: string) => void;
  onHeard: (result: Transcription) => void;
}

/** Read through a function: the flag changes while the microphone starts, which narrowing cannot see. */
function releasedEarly(s: { released: boolean }): boolean {
  return s.released;
}

export function useVoice({ onError, onHeard }: VoiceOptions) {
  const [mic, setMic] = useState<MicState>("idle");
  const [micLevel, setMicLevel] = useState(0);
  const [handsFree, setHandsFree] = useState(false);
  const [speech, setSpeech] = useState<SpeakerState>(SILENT);
  const [speed, setSpeedState] = useState(1);
  const [speakReplies, setSpeakReplies] = useState(true);
  const [language, setLanguage] = useState<string | null>(null);
  const [speechError, setSpeechError] = useState<string | null>(null);
  const latest = useRef({ onError, onHeard });
  useLayoutEffect(() => {
    latest.current = { onError, onHeard };
  });
  const [speaker] = useState(() => new Speaker(setSpeech, setSpeechError));
  const recording = useRef<Recording | null>(null);
  const mounted = useRef(true);
  const state = useRef<{ mic: MicState; pressedAt: number; handsFree: boolean; released: boolean; timer: number | null }>({ mic: "idle", pressedAt: 0, handsFree: false, released: false, timer: null });

  const move = useCallback((next: MicState) => {
    state.current.mic = next;
    setMic(next);
  }, []);

  useEffect(() => {
    mounted.current = true;
    getJson<Settings>("/api/settings").then((saved) => {
      const rate = saved.speech_rate ?? 1;
      speaker.speed = rate;
      setSpeedState(rate);
      setSpeakReplies(saved.speak_replies ?? true);
      setLanguage(saved.speech_language);
    }, (error: unknown) => {
      latest.current.onError(error instanceof Error ? error.message : "Your voice settings could not be loaded.");
    });
    const current = state.current;
    return () => {
      mounted.current = false;
      speaker.stop();
      recording.current?.cancel();
      if (current.timer !== null) window.clearTimeout(current.timer);
    };
  }, [speaker]);

  // Escape stops reading aloud, unless it is closing a dialog.
  useEffect(() => {
    if (!speech.speaking) return;
    const onKey = (event: KeyboardEvent) => {
      const inDialog = event.target instanceof Element && event.target.closest("[role='dialog']");
      if (event.key === "Escape" && !event.defaultPrevented && !inDialog) speaker.stop();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, [speech.speaking, speaker]);

  const finish = useCallback(async () => {
    const s = state.current;
    if (s.timer !== null) window.clearTimeout(s.timer);
    s.timer = null;
    s.handsFree = false;
    setHandsFree(false);
    const active = recording.current;
    recording.current = null;
    if (!active) return;
    move("transcribing");
    setMicLevel(0);
    try {
      const wav = await active.stop();
      if (wav) latest.current.onHeard(await uploadSpeech<Transcription>(wav, language));
    } catch (error) {
      latest.current.onError(error instanceof Error ? error.message : "The recording could not be transcribed.");
    } finally {
      move("idle");
    }
  }, [language, move]);

  /** Pointer or key down on the microphone button. */
  const press = useCallback(async () => {
    const s = state.current;
    if (s.mic === "listening" && s.handsFree) {
      await finish();
      return;
    }
    if (s.mic !== "idle") return;
    speaker.stop(); // talking over an answer stops it being read
    s.pressedAt = performance.now();
    s.released = false;
    move("starting");
    try {
      const active = await startRecording(setMicLevel);
      if (!mounted.current) {
        // The screen closed while the browser asked for the microphone: never record, never send.
        active.cancel();
        return;
      }
      recording.current = active;
      move("listening");
      if (releasedEarly(s)) {
        // Released before the microphone was ready (a tap, or a hold during the browser's permission
        // prompt): keep listening until the next press.
        s.handsFree = true;
        setHandsFree(true);
      }
      s.timer = window.setTimeout(() => void finish(), LONGEST_MS);
    } catch (error) {
      move("idle");
      latest.current.onError(error instanceof Error ? error.message : "The microphone could not be started.");
    }
  }, [finish, move, speaker]);

  /** Pointer or key up: a hold sends at once; a tap keeps listening hands-free. */
  const release = useCallback(async () => {
    const s = state.current;
    const tap = performance.now() - s.pressedAt < TAP_MS;
    if (s.mic === "starting") {
      s.released = true;
      return;
    }
    if (s.mic !== "listening" || s.handsFree) return;
    if (tap) {
      s.handsFree = true;
      setHandsFree(true);
      return;
    }
    await finish();
  }, [finish]);

  const setSpeed = useCallback(
    (value: number) => {
      speaker.setSpeed(value);
      setSpeedState(value);
      void sendJson("PUT", "/api/settings", { values: { speech_rate: value } }).catch(() => {
        setSpeechError("The reading speed is used now but could not be saved for next time.");
      });
    },
    [speaker],
  );

  const speak = useCallback(
    (key: string, text: string) => {
      setSpeechError(null);
      speaker.speak(key, text);
    },
    [speaker],
  );
  const stopSpeaking = useCallback(() => {
    speaker.stop();
  }, [speaker]);

  const clearSpeechError = useCallback(() => {
    setSpeechError(null);
  }, []);

  return { supported: canRecord(), mic, micLevel, handsFree, press, release, speaker, speech, speechError, clearSpeechError, speak, stopSpeaking, speed, setSpeed, speakReplies };
}
