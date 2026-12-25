import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Recording } from "./recorder";

let resolveStart: (value: Recording) => void = () => undefined;
const upload = vi.fn();

vi.mock("./recorder", () => ({
  canRecord: () => true,
  startRecording: () =>
    new Promise<Recording>((resolve) => {
      resolveStart = resolve;
    }),
}));

vi.mock("../../api/client", () => ({
  getJson: () => Promise.resolve({ speech_rate: 1, speak_replies: false, speech_language: null }),
  sendJson: () => Promise.resolve({}),
  uploadSpeech: (...args: unknown[]) => upload(...args) as Promise<unknown>,
}));

const { useVoice } = await import("./useVoice");

afterEach(() => {
  vi.useRealTimers();
  upload.mockReset();
});

describe("leaving Ask while the browser asks for the microphone", () => {
  it("never starts recording and never sends audio (round 4 review, finding 8)", async () => {
    vi.useFakeTimers();
    const heard = vi.fn();
    const { result, unmount } = renderHook(() => useVoice({ onError: () => undefined, onHeard: heard }));
    let pressing: Promise<void> = Promise.resolve();
    act(() => {
      pressing = result.current.press();
    });
    unmount(); // the person went to another screen while the permission prompt was open
    const cancel = vi.fn();
    const stop = vi.fn(() => Promise.resolve(new Blob(["wav"])));
    await act(async () => {
      resolveStart({ stop, cancel }); // then clicked Allow
      await pressing;
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300_000); // past the five-minute recording limit
    });
    expect(cancel).toHaveBeenCalledOnce();
    expect(stop).not.toHaveBeenCalled();
    expect(upload).not.toHaveBeenCalled();
    expect(heard).not.toHaveBeenCalled();
  });
});
