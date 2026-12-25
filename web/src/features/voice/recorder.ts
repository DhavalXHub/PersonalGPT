import { TARGET_RATE, downsample, encodeWav, level } from "./wav";

export class MicrophoneError extends Error {}

export interface Recording {
  /** Stops recording and returns 16 kHz WAV, or null when nothing was captured. */
  stop: () => Promise<Blob | null>;
  cancel: () => void;
}

export function canRecord(): boolean {
  // mediaDevices is missing outside secure contexts; 127.0.0.1 counts as secure.
  return typeof AudioWorkletNode !== "undefined" && "mediaDevices" in navigator && typeof navigator.mediaDevices.getUserMedia === "function";
}

function reason(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") return "PersonalGPT may not use the microphone. Allow it in the browser's site settings, then try again.";
  if (name === "NotFoundError") return "No microphone was found. Connect one and try again.";
  if (name === "NotReadableError") return "Another program is using the microphone.";
  return "The microphone could not be started.";
}

/** Records the microphone in this page; the audio is only ever sent to the local server. */
export async function startRecording(onLevel: (value: number) => void): Promise<Recording> {
  if (!canRecord()) throw new MicrophoneError("This browser cannot record audio.");
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  } catch (error) {
    throw new MicrophoneError(reason(error));
  }
  const context = new AudioContext();
  const stopTracks = () => {
    for (const track of stream.getTracks()) track.stop();
  };
  try {
    await context.audioWorklet.addModule("/audio/recorder-worklet.js");
  } catch {
    stopTracks();
    await context.close();
    throw new MicrophoneError("The recorder could not be loaded. Reload the page and try again.");
  }
  const source = context.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(context, "pgpt-recorder");
  const blocks: Float32Array[] = [];
  node.port.onmessage = (event: MessageEvent<Float32Array>) => {
    blocks.push(event.data);
    onLevel(level(event.data));
  };
  source.connect(node);
  node.connect(context.destination); // the node outputs silence; the connection keeps it running
  const rate = context.sampleRate;
  let released = false;
  const release = async () => {
    if (released) return;
    released = true;
    node.port.onmessage = null;
    source.disconnect();
    node.disconnect();
    stopTracks();
    await context.close();
  };
  return {
    stop: async () => {
      await release();
      return blocks.length === 0 ? null : encodeWav(downsample(blocks, rate, TARGET_RATE), TARGET_RATE);
    },
    cancel: () => {
      void release();
    },
  };
}
