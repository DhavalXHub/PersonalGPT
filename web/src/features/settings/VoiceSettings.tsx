import { Volume2 } from "lucide-react";
import { useEffect, useState } from "react";
import { getJson, postForBlob, sendJson } from "../../api/client";
import type { Settings, SpeechOptions } from "../../api/types";
import { Button } from "../../components/Button";
import { Notice } from "../../components/Notice";
import { SPEEDS } from "../voice/useVoice";

const VOICE_NAMES: Record<string, string> = { a: "American English", b: "British English" };

function voiceLabel(id: string): string {
  const [prefix = "", name = id] = id.split("_");
  const gender = prefix[1] === "f" ? "female" : prefix[1] === "m" ? "male" : "";
  return `${name.charAt(0).toUpperCase()}${name.slice(1)} (${[VOICE_NAMES[prefix[0] ?? ""], gender].filter(Boolean).join(", ")})`;
}

export function Voice() {
  const [saved, setSaved] = useState<Settings | null>(null);
  const [options, setOptions] = useState<SpeechOptions | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [trying, setTrying] = useState(false);
  useEffect(() => {
    getJson<Settings>("/api/settings").then(setSaved, (e: unknown) => {
      setError(e instanceof Error ? e.message : "The settings could not be loaded.");
    });
    getJson<SpeechOptions>("/api/speech/voices").then(setOptions, (e: unknown) => {
      setError(e instanceof Error ? e.message : "The voices could not be loaded.");
    });
  }, []);
  /** Shown at once, put back if the server refuses it. */
  const save = (values: Partial<Settings>) => {
    if (!saved) return;
    const before = saved;
    setError(null);
    setSaved({ ...saved, ...values });
    sendJson<Settings>("PUT", "/api/settings", { values }).then(setSaved, (e: unknown) => {
      setSaved(before);
      setError(e instanceof Error ? e.message : "The change could not be saved.");
    });
  };
  const voice = saved?.voice ?? options?.default ?? "";
  const tryVoice = () => {
    setTrying(true);
    postForBlob("/api/speech/say", { text: "This is how answers will sound.", voice, speed: saved?.speech_rate ?? 1 })
      .then(async (blob) => {
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        audio.onended = () => {
          URL.revokeObjectURL(url);
        };
        await audio.play();
      })
      .catch((e: unknown) => {
        setError(e instanceof Error ? e.message : "The voice could not be played.");
      })
      .finally(() => {
        setTrying(false);
      });
  };
  const languages = options?.languages ?? [];
  return (
    <section aria-labelledby="voice">
      <h2 id="voice" className="text-h3 font-semibold">
        Voice
      </h2>
      <p className="mt-1 text-ui text-muted">Speech is turned into text and back on this computer. Recordings are not saved.</p>
      {error && (
        <div className="mt-3">
          <Notice tone="error">{error}</Notice>
        </div>
      )}
      <div className="mt-4 flex flex-col gap-4">
        <label className="flex min-h-11 items-center gap-3 text-body">
          <input
            type="checkbox"
            className="size-5 accent-ink"
            checked={saved?.speak_replies ?? true}
            disabled={!saved}
            onChange={(event) => {
              save({ speak_replies: event.target.checked });
            }}
          />
          Read the answer aloud when I ask by voice
        </label>
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex flex-col gap-1">
            <label htmlFor="voice-choice" className="text-ui font-medium">
              Speaking voice
            </label>
            <select
              id="voice-choice"
              value={voice}
              disabled={!options}
              onChange={(event) => {
                save({ voice: event.target.value });
              }}
              className="min-h-11 rounded-control border border-line bg-raised px-3 text-body"
            >
              {(options?.voices ?? []).map((v) => (
                <option key={v} value={v}>
                  {voiceLabel(v)}
                </option>
              ))}
            </select>
          </div>
          <Button icon={<Volume2 aria-hidden className="size-4" strokeWidth={1.75} />} onClick={tryVoice} disabled={!options || trying}>
            {trying ? "Playing…" : "Try this voice"}
          </Button>
        </div>
        <div className="flex flex-col gap-1">
          <label htmlFor="voice-speed" className="text-ui font-medium">
            Speed
          </label>
          <select
            id="voice-speed"
            value={saved?.speech_rate ?? 1}
            disabled={!saved}
            onChange={(event) => {
              save({ speech_rate: Number(event.target.value) });
            }}
            className="min-h-11 w-32 rounded-control border border-line bg-raised px-3 text-body"
          >
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s}×
              </option>
            ))}
          </select>
        </div>
        {languages.length > 1 ? (
          <div className="flex flex-col gap-1">
            <label htmlFor="voice-language" className="text-ui font-medium">
              Language of spoken questions
            </label>
            <select
              id="voice-language"
              value={saved?.speech_language ?? languages[0]?.code ?? "en"}
              onChange={(event) => {
                save({ speech_language: event.target.value });
              }}
              className="min-h-11 w-64 rounded-control border border-line bg-raised px-3 text-body"
            >
              {languages.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.name}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <p className="text-ui text-muted">Spoken questions and spoken answers are in English. Answers in other languages are shown but not read aloud.</p>
        )}
      </div>
    </section>
  );
}
