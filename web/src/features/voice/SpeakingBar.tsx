import { Square, Volume2 } from "lucide-react";
import { Notice } from "../../components/Notice";
import type { SpeakerState } from "./speaker";
import { SPEEDS } from "./useVoice";

interface SpeakingBarProps {
  speech: SpeakerState;
  speed: number;
  onSpeed: (speed: number) => void;
  onStop: () => void;
  onDismissReason: () => void;
}

/** Shown while an answer is read aloud: the speed and a stop button (Escape also stops). */
export function SpeakingBar({ speech, speed, onSpeed, onStop, onDismissReason }: SpeakingBarProps) {
  if (speech.reason) {
    return (
      <div className="mb-3">
        <Notice action={<button type="button" className="min-h-11 px-2 text-ui underline" onClick={onDismissReason}>Dismiss</button>}>{speech.reason}</Notice>
      </div>
    );
  }
  if (!speech.speaking) return null;
  return (
    <div role="group" aria-label="Reading aloud" className="mb-3 flex flex-wrap items-center gap-2 rounded-control border border-line bg-surface py-1 pr-1 pl-3 text-ui">
      <Volume2 aria-hidden className="size-4 text-muted" strokeWidth={1.75} />
      <span className="mr-auto">Reading the answer aloud</span>
      <label htmlFor="speech-speed" className="text-muted">
        Speed
      </label>
      <select
        id="speech-speed"
        value={speed}
        onChange={(event) => {
          onSpeed(Number(event.target.value));
        }}
        className="min-h-11 rounded-control border border-line bg-raised px-2"
      >
        {SPEEDS.map((s) => (
          <option key={s} value={s}>
            {s}×
          </option>
        ))}
      </select>
      <button type="button" onClick={onStop} className="inline-flex min-h-11 items-center gap-1.5 rounded-control bg-ink px-3 font-medium text-on-ink hover:bg-ink/90">
        <Square aria-hidden className="size-3.5 fill-current" strokeWidth={1.75} />
        Stop
      </button>
    </div>
  );
}
