import { useEffect, useState } from "react";
import { getJson, sendJson } from "../../api/client";
import type { Settings, StyleStatus } from "../../api/types";
import { Notice } from "../../components/Notice";

export function WritingStyle() {
  const [status, setStatus] = useState<StyleStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getJson<StyleStatus>("/api/style").then(setStatus, (e: unknown) => {
      setError(e instanceof Error ? e.message : "The writing style could not be loaded.");
    });
  }, []);
  /** Shown at once, put back if the server refuses it. */
  const toggle = (on: boolean) => {
    if (!status || status.state === "none") return;
    const before = status;
    setError(null);
    setStatus({ ...status, state: on ? "on" : "switched off" });
    sendJson<Settings>("PUT", "/api/settings", { values: { style_adapter: on } }).catch((e: unknown) => {
      setStatus(before);
      setError(e instanceof Error ? e.message : "The change could not be saved.");
    });
  };
  const [without, withIt] = status && status.state !== "none" ? (status.style_distance ?? [null, null]) : [null, null];
  return (
    <section aria-labelledby="writing-style">
      <h2 id="writing-style" className="text-h3 font-semibold">
        Writing style
      </h2>
      <p className="mt-1 text-ui text-muted">A style adapter teaches a model to write more like you. It is made on this computer from your own writing and stays here.</p>
      {error && (
        <div className="mt-3">
          <Notice tone="error">{error}</Notice>
        </div>
      )}
      {status?.state === "none" && (
        <p className="mt-4 text-body">
          No style adapter yet. Put .txt or .md files of your own writing in <code className="font-mono">personal\writing</code>, then run{" "}
          <code className="font-mono">scripts\style-tune.ps1</code>. It learns from most of the files, tests on the rest, and turns itself on only if
          answers come out closer to your style and no worse at anything else.
        </p>
      )}
      {status && status.state !== "none" && (
        <div className="mt-4 flex flex-col gap-2">
          {status.state === "left off" ? (
            <p className="text-body">
              The last adapter, for {status.label}, was left off: {status.reason ?? "it did not win its tests"}.
            </p>
          ) : (
            <label className="flex min-h-11 items-center gap-3 text-body">
              <input
                type="checkbox"
                className="size-5 accent-ink"
                checked={status.state === "on"}
                onChange={(event) => {
                  toggle(event.target.checked);
                }}
              />
              Answer in my writing style when {status.label} answers
            </label>
          )}
          <p className="text-ui text-muted">
            Learned from {status.train_passages ?? "?"} passages
            {status.trained_at ? ` on ${new Date(status.trained_at * 1000).toLocaleDateString()}` : ""}.
            {without !== null && withIt !== null && ` Distance from your style: ${without.toFixed(2)} without it, ${withIt.toFixed(2)} with it (lower is closer).`}
          </p>
        </div>
      )}
    </section>
  );
}
