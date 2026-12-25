import { describe, expect, it } from "vitest";
import { reasonLine, stateLabel } from "./runText";

describe("run state text", () => {
  it("says a run is waiting for the GPU and who holds it", () => {
    const run = { state: "waiting", alive: true, reason: "waiting for the GPU (held by assistant)" };
    expect(stateLabel(run)).toBe("waiting");
    expect(reasonLine(run)).toBe("Waiting for the GPU (held by assistant)");
  });

  it("says why a run stopped or paused, and corrects states whose trainer is gone", () => {
    expect(reasonLine({ state: "stopped", reason: "C: lost 3.1 GB while this job ran" })).toBe("Stopped: C: lost 3.1 GB while this job ran");
    expect(reasonLine({ state: "paused", reason: "on battery" })).toBe("Paused: on battery");
    expect(reasonLine({ state: "running", reason: "x" })).toBeNull();
    expect(stateLabel({ state: "waiting", alive: false })).toBe("waiting (trainer closed)");
    expect(stateLabel({ state: "running", alive: false })).toBe("stopped (no trainer)");
  });
});
