import { postForBlob, sendJson } from "../../api/client";
import type { SpeechPlan } from "../../api/types";
import { readyToSpeak } from "./speakable";

export interface SpeakerState {
  speaking: boolean;
  /** What is being read: "live" for the answer being written, or a saved answer's text. */
  key: string | null;
  /** Why an answer was not read aloud, such as an answer in Hindi or Gujarati script. */
  reason: string | null;
}

export const SILENT: SpeakerState = { speaking: false, key: null, reason: null };

interface Clip {
  url: string;
  speed: number;
}

/**
 * Reads an answer aloud one sentence group at a time: the server splits the text into pieces, the
 * audio of the next piece is fetched while the current one plays, and pieces play in order.
 */
export class Speaker {
  speed = 1;
  private audio: HTMLAudioElement | null = null;
  private generation = 0;
  private controller = new AbortController();
  private pieces: string[] = [];
  private clips = new Map<number, Promise<Clip>>();
  private urls: string[] = [];
  private next = 0;
  private fed = 0;
  private done = false;
  private playing = false;
  private planning: Promise<void> = Promise.resolve();
  private skipped: string | null = null;
  private state: SpeakerState = SILENT;

  constructor(
    private readonly onState: (state: SpeakerState) => void,
    private readonly onError: (message: string) => void,
  ) {}

  get current(): SpeakerState {
    return this.state;
  }

  /** Starts reading a new answer, stopping anything being read. */
  begin(key: string): void {
    this.stop();
    this.set({ speaking: true, key, reason: null });
  }

  /** Reads a whole answer. */
  speak(key: string, text: string): void {
    this.begin(key);
    this.feed(text, true);
  }

  /** The answer so far: whole sentences are planned and spoken while the rest is still coming. */
  feed(text: string, done: boolean): void {
    if (!this.state.speaking) return;
    const cut = readyToSpeak(text, done);
    const fresh = cut > this.fed ? text.slice(this.fed, cut) : "";
    this.fed = Math.max(this.fed, cut);
    const generation = this.generation;
    this.planning = this.planning
      .then(async () => {
        if (fresh.trim()) {
          const plan = await sendJson<SpeechPlan>("POST", "/api/speech/plan", { text: fresh });
          if (generation !== this.generation) return;
          if (plan.reason && plan.chunks.length === 0) this.skipped = plan.reason;
          this.pieces.push(...plan.chunks);
        }
        if (generation !== this.generation) return;
        if (done) this.done = true;
        this.pump();
      })
      .catch((error: unknown) => {
        this.fail(generation, error);
      });
  }

  /** Stops at once and forgets the rest of the answer. */
  stop(): void {
    this.generation += 1;
    this.controller.abort();
    this.controller = new AbortController();
    if (this.audio) {
      this.audio.onended = null;
      this.audio.onerror = null;
      this.audio.pause();
      this.audio.removeAttribute("src");
    }
    for (const url of this.urls) URL.revokeObjectURL(url);
    this.urls = [];
    this.clips.clear();
    this.pieces = [];
    this.next = this.fed = 0;
    this.done = this.playing = false;
    this.planning = Promise.resolve();
    this.skipped = null;
    if (this.state.speaking) this.set(SILENT);
  }

  /** Applies at once to the piece playing (by playback rate) and to the pieces still to be made. */
  setSpeed(speed: number): void {
    this.speed = speed;
    if (this.audio && this.playing) this.audio.playbackRate = speed / Number(this.audio.dataset.speed ?? "1");
  }

  /** The live answer, once saved, is known by its text, so its own button can stop it. */
  rekey(from: string, to: string): void {
    if (this.state.key === from) this.set({ ...this.state, key: to });
  }

  dismissReason(): void {
    if (this.state.reason) this.set(SILENT);
  }

  private set(state: SpeakerState): void {
    this.state = state;
    this.onState(state);
  }

  private fetchClip(index: number): void {
    const text = this.pieces[index];
    if (text === undefined || this.clips.has(index)) return;
    const speed = this.speed;
    const clip = postForBlob("/api/speech/say", { text, speed }, this.controller.signal).then((blob) => {
      const url = URL.createObjectURL(blob);
      this.urls.push(url);
      return { url, speed };
    });
    clip.catch(() => undefined); // handled where it is awaited
    this.clips.set(index, clip);
  }

  private pump(): void {
    this.fetchClip(this.next);
    this.fetchClip(this.next + 1);
    if (this.playing) return;
    if (this.next < this.pieces.length) {
      void this.play(this.next, this.generation);
    } else if (this.done) {
      const reason = this.pieces.length === 0 ? this.skipped : null;
      this.set(reason ? { speaking: false, key: this.state.key, reason } : SILENT);
    }
  }

  private async play(index: number, generation: number): Promise<void> {
    this.playing = true;
    try {
      const clip = await this.clips.get(index);
      if (!clip || generation !== this.generation) return;
      this.audio ??= new Audio();
      const audio = this.audio;
      audio.src = clip.url;
      audio.dataset.speed = String(clip.speed);
      audio.playbackRate = this.speed / clip.speed;
      audio.onended = () => {
        if (generation !== this.generation) return;
        this.playing = false;
        this.next = index + 1;
        this.pump();
      };
      audio.onerror = () => {
        this.fail(generation, new Error("The spoken answer could not be played."));
      };
      await audio.play();
    } catch (error) {
      this.fail(generation, error);
    }
  }

  private fail(generation: number, error: unknown): void {
    if (generation !== this.generation) return;
    if (error instanceof DOMException && error.name === "AbortError") return;
    const blocked = error instanceof DOMException && error.name === "NotAllowedError";
    this.stop();
    this.onError(blocked ? "The browser blocked the sound. Use Read aloud on the answer to hear it." : error instanceof Error ? error.message : "The answer could not be read aloud.");
  }
}
