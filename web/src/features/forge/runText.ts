import type { RunRow } from "./types";

/** The state a run is in, corrected when its trainer is gone. */
export function stateLabel(run: Pick<RunRow, "state" | "alive">): string {
  if (run.state === "running" && !run.alive) return "stopped (no trainer)";
  if (run.state === "paused" && !run.alive) return "paused (trainer closed)";
  if (run.state === "waiting" && !run.alive) return "waiting (trainer closed)";
  return run.state ?? "unknown";
}

/** Why a run is paused, waiting or stopped, as one sentence; null when there is nothing to explain. */
export function reasonLine(run: Pick<RunRow, "state" | "reason">): string | null {
  if (!run.reason) return null;
  if (run.state === "paused") return `Paused: ${run.reason}`;
  if (run.state === "stopped") return `Stopped: ${run.reason}`;
  if (run.state === "waiting") return run.reason.charAt(0).toUpperCase() + run.reason.slice(1);
  return null;
}
