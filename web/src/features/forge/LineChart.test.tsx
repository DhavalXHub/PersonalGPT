import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LineChart } from "./LineChart";

/** A ResizeObserver the test drives by hand, as jsdom has none. */
class Observer {
  static last: Observer | null = null;
  constructor(private readonly callback: ResizeObserverCallback) {
    Observer.last = this;
  }
  observe() {}
  disconnect() {}
  report(width: number) {
    const entry = { contentRect: { width } } as ResizeObserverEntry;
    this.callback([entry], this as unknown as ResizeObserver);
  }
}

const series = [{ name: "loss", slot: 1, points: [0, 100, 200].map((x, i) => ({ x, y: 3 - i })) }];

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("LineChart", () => {
  it("draws at its box's width and starts a new drawing when the width changes (round 4, row 4.21)", () => {
    vi.stubGlobal("ResizeObserver", Observer);
    vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(374);
    render(<LineChart title="Training loss" series={series} xLabel="Step" yLabel="Loss" />);
    const first = screen.getByRole("img", { name: "Training loss" });
    expect(first.getAttribute("width")).toBe("374"); // never the 560 px guess it used to draw first

    act(() => {
      Observer.last?.report(446);
    });
    const second = screen.getByRole("img", { name: "Training loss" });
    expect(second.getAttribute("width")).toBe("446");
    // Nothing of the old drawing is updated in place, so no line from the old width can stay on screen.
    expect(second).not.toBe(first);
    expect(first.isConnected).toBe(false);
  });
});
