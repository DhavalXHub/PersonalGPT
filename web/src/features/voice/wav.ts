/** Speech for Whisper: mono, 16 kHz, 16-bit PCM WAV. */
export const TARGET_RATE = 16_000;

/** Joins blocks and averages each output sample's input window (a simple low-pass for speech). */
export function downsample(blocks: Float32Array[], from: number, to = TARGET_RATE): Float32Array {
  const length = blocks.reduce((sum, b) => sum + b.length, 0);
  const input = new Float32Array(length);
  let offset = 0;
  for (const block of blocks) {
    input.set(block, offset);
    offset += block.length;
  }
  if (from === to) return input;
  const ratio = from / to;
  const out = new Float32Array(Math.floor(length / ratio));
  for (let i = 0; i < out.length; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
    let sum = 0;
    for (let j = start; j < end; j++) sum += input[j] ?? 0;
    out[i] = sum / (end - start);
  }
  return out;
}

export function encodeWav(samples: Float32Array, rate = TARGET_RATE): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (at: number, value: string) => {
    for (let i = 0; i < value.length; i++) view.setUint8(at + i, value.charCodeAt(i));
  };
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i] ?? 0));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

/** Root-mean-square level of the latest block, for the listening indicator (0 to 1). */
export function level(block: Float32Array): number {
  let sum = 0;
  for (const s of block) sum += s * s;
  return Math.min(1, Math.sqrt(sum / Math.max(1, block.length)) * 4);
}
