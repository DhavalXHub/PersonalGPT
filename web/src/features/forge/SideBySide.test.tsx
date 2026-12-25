import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { ChatEvent } from "../../api/types";

vi.mock("../../api/client", () => ({
  getJson: () =>
    Promise.resolve({ models: [{ id: "qwen3.5-4b", label: "Qwen3.5 4B", kind: "gguf", available: true, role: "chat" }] }),
  sendJson: () => Promise.resolve({ id: "c1" }),
  streamEvents: async function* (_url: string, body: { model_id: string }): AsyncGenerator<ChatEvent> {
    await Promise.resolve();
    if (body.model_id.startsWith("forge:")) {
      yield { type: "error", message: "The Forge model's weights are missing." };
      return;
    }
    yield { type: "text", text: "A dog found a ball." };
  },
}));

const { SideBySide } = await import("./SideBySide");

describe("Side by side", () => {
  it("shows why an answer stopped instead of an empty column (round 4 review, finding 14)", async () => {
    render(<SideBySide runs={["f2-tinystories"]} initial={null} />);
    const ask = await screen.findByRole<HTMLButtonElement>("button", { name: "Ask both" });
    await vi.waitFor(() => {
      expect(ask.disabled).toBe(false); // the models list has loaded
    });
    await act(async () => {
      fireEvent.click(ask);
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
    expect(await screen.findByText("This answer stopped: The Forge model's weights are missing.")).toBeTruthy();
    expect(screen.queryByText("(no answer)")).toBeNull();
    expect(screen.getByText("A dog found a ball.")).toBeTruthy();
  });
});
