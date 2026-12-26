import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Memory } from "../../api/types";

class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

// Invented memories; the replies stand in for the server's DELETE /api/memories/{id}.
const calls: string[] = [];
let reply: () => Promise<void> = () => Promise.resolve();

vi.mock("../../api/client", () => ({
  ApiError,
  remove: (path: string) => {
    calls.push(path);
    return reply();
  },
}));

const { AssistantMessage } = await import("./Messages");

const plot: Memory = { id: "m1", text: "My plot is number 7", origin: "user", created: 1, updated: 1.5 };
const bike: Memory = { id: "m2", text: "My bike frame is 54 cm", origin: "user", created: 2, updated: 2 };

// No answer text: the Answer component measures its layout, which jsdom cannot.
function answer(meta: Parameters<typeof AssistantMessage>[0]["meta"]) {
  render(<AssistantMessage text="" thinking="" meta={meta} streaming={false} onOpenSource={() => undefined} />);
}

async function click(button: HTMLElement, times = 1) {
  await act(async () => {
    for (let i = 0; i < times; i++) fireEvent.click(button);
    await new Promise((resolve) => setTimeout(resolve, 10));
  });
}

afterEach(cleanup);

beforeEach(() => {
  calls.length = 0;
  reply = () => Promise.resolve();
});

describe("Memory buttons in an answer (round 8, audit 8.10 and 8.25)", () => {
  it("removes a memory once however often Undo is clicked, and says so", async () => {
    answer({ memory_saved: plot });
    await click(screen.getByRole("button", { name: "Undo" }), 2);
    expect(calls).toEqual(["/api/memories/m1?updated=1.5"]);
    expect(screen.getByRole("status").textContent).toBe("Removed from memory.");
    expect(document.activeElement).toBe(screen.getByRole("status"));
  });

  it("says a memory deleted already is gone, not that removing it failed", async () => {
    reply = () => Promise.reject(new ApiError("No such memory.", 404));
    answer({ memory_saved: plot });
    await click(screen.getByRole("button", { name: "Undo" }));
    expect(screen.getByRole("status").textContent).toBe("Not in memory any more: it was deleted already.");
  });

  it("does not delete a memory edited since the answer", async () => {
    reply = () => Promise.reject(new ApiError("This memory was edited after that answer.", 409));
    answer({ forget_candidates: [bike] });
    await click(screen.getByRole("button", { name: "Delete the memory: My bike frame is 54 cm" }));
    expect(screen.getByRole("status").textContent).toContain("it was edited after this answer");
    expect(screen.getByText("My bike frame is 54 cm").className).not.toContain("line-through");
  });

  it("strikes a memory through only once it is deleted", async () => {
    reply = () => Promise.reject(new Error("offline"));
    answer({ forget_candidates: [plot, bike] });
    await click(screen.getByRole("button", { name: "Delete the memory: My plot is number 7" }));
    expect(screen.getByText("My plot is number 7").className).not.toContain("line-through");
    reply = () => Promise.resolve();
    await click(screen.getByRole("button", { name: "Delete the memory: My bike frame is 54 cm" }));
    expect(screen.getByText("My bike frame is 54 cm").className).toContain("line-through");
  });
});
