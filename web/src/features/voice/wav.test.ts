import { describe, expect, it } from "vitest";
import { readyToSpeak } from "./speakable";
import { downsample, encodeWav, level } from "./wav";

describe("wav", () => {
  it("downsamples 48 kHz blocks to 16 kHz, keeping a steady level", () => {
    const block = new Float32Array(4800).fill(0.5);
    const out = downsample([block, block], 48_000);
    expect(out.length).toBe(3200);
    expect(out.every((s) => Math.abs(s - 0.5) < 1e-6)).toBe(true);
  });

  it("writes a 16-bit mono PCM header and clips samples", async () => {
    const blob = encodeWav(new Float32Array([0, 1, -1, 2]), 16_000);
    const view = new DataView(await blob.arrayBuffer());
    expect(blob.size).toBe(44 + 8);
    expect(String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3))).toBe("RIFF");
    expect(view.getUint16(20, true)).toBe(1);
    expect(view.getUint32(24, true)).toBe(16_000);
    expect([view.getInt16(44, true), view.getInt16(46, true), view.getInt16(48, true), view.getInt16(50, true)]).toEqual([0, 32767, -32768, 32767]);
  });

  it("measures a level between 0 and 1", () => {
    expect(level(new Float32Array(100))).toBe(0);
    expect(level(new Float32Array(100).fill(1))).toBe(1);
  });
});

describe("readyToSpeak", () => {
  it("matches the server's rule", () => {
    expect(readyToSpeak("Canes are 2.", false)).toBe(0);
    expect(readyToSpeak("Canes are 2.4 m tall. Tie", false)).toBe("Canes are 2.4 m tall.".length);
    const code = "Run this:\n```\nx = 1. y = 2\n```\nThen stop. And";
    expect(readyToSpeak(code, false)).toBe(code.indexOf(" And"));
    expect(readyToSpeak("```\nhalf. open code", false)).toBe(0);
    expect(readyToSpeak("No end yet", true)).toBe("No end yet".length);
  });
});
