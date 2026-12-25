import { useState } from "react";
import { sendJson } from "../../api/client";
import { Button } from "../../components/Button";
import { Notice } from "../../components/Notice";
import type { Inspection } from "./types";

const show = (t: string) => t.replace(/\n/g, "⏎").replace(/ /g, "·") || "∅";

/** One sequential hue: the weight sets how much of series 1 is mixed into the surface. */
const shade = (v: number) => `color-mix(in oklab, var(--series-1) ${Math.round(Math.min(1, Math.max(0, v)) * 100)}%, var(--color-raised))`;

export function Inspector({ runId }: { runId: string }) {
  const [text, setText] = useState("Once upon a time, a little girl found a");
  const [view, setView] = useState<Inspection | null>(null);
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [hover, setHover] = useState<{ q: number; k: number } | null>(null);

  const look = () => {
    setBusy(true);
    setError(null);
    sendJson<Inspection>("POST", `/api/forge/runs/${encodeURIComponent(runId)}/inspect`, { text })
      .then((v) => {
        setView(v);
        setLayer(Math.min(layer, v.layers - 1));
        setHead(Math.min(head, v.heads - 1));
      })
      .catch((e: unknown) => {
        setError(e instanceof Error ? e.message : "The model could not be read.");
      })
      .finally(() => {
        setBusy(false);
      });
  };

  const grid = view?.attention[layer]?.[head] ?? [];
  const n = view?.tokens.length ?? 0;
  const cell = n > 40 ? 10 : n > 24 ? 14 : 20;

  return (
    <div className="space-y-4">
      <p className="text-ui text-muted">
        Runs the saved weights of <span className="font-mono">{runId}</span> on the CPU, so training is not disturbed. Up to 64 tokens.
      </p>
      <div className="flex gap-2">
        <label htmlFor="inspect-text" className="sr-only">
          Text to look at
        </label>
        <input
          id="inspect-text"
          value={text}
          maxLength={2000}
          onChange={(e) => {
            setText(e.target.value);
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && text.trim()) look();
          }}
          className="min-h-11 flex-1 rounded-control border border-line bg-raised px-3 font-mono text-ui"
        />
        <Button variant="primary" disabled={busy || !text.trim()} onClick={look}>
          {busy ? "Reading…" : "Look inside"}
        </Button>
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      {view && (
        <>
          {view.truncated && <Notice>Only the first 64 tokens are shown.</Notice>}
          <section aria-labelledby="attn-h" className="rounded-sheet border border-line bg-raised p-4">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <h3 id="attn-h" className="text-ui font-medium">
                  Attention
                </h3>
                <p className="text-caption text-muted">Row: the token reading. Column: the earlier token it reads from. Darker means more weight; each row sums to 1.</p>
              </div>
              <div className="flex gap-3 text-ui">
                <label className="flex items-center gap-2">
                  Layer
                  <select value={layer} onChange={(e) => { setLayer(Number(e.target.value)); }} className="min-h-11 rounded-control border border-line bg-raised px-2">
                    {Array.from({ length: view.layers }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}
                  </select>
                </label>
                <label className="flex items-center gap-2">
                  Head
                  <select value={head} onChange={(e) => { setHead(Number(e.target.value)); }} className="min-h-11 rounded-control border border-line bg-raised px-2">
                    {Array.from({ length: view.heads }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}
                  </select>
                </label>
              </div>
            </div>
            <div className="mt-3 overflow-auto" tabIndex={0} role="region" aria-label="Attention grid">
              <table className="border-separate border-spacing-0.5 font-mono text-[11px]" aria-label={`Attention weights, layer ${layer + 1}, head ${head + 1}`}>
                <thead>
                  <tr>
                    <th />
                    {view.tokens.map((t, k) => (
                      <th key={k} scope="col" className="h-16 align-bottom font-normal text-muted">
                        <span className="inline-block max-w-4 [writing-mode:vertical-rl] rotate-180 truncate" title={t}>{show(t)}</span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {grid.map((row, q) => (
                    <tr key={q}>
                      <th scope="row" className="max-w-24 truncate pr-2 text-right font-normal text-muted" title={view.tokens[q]}>
                        {show(view.tokens[q] ?? "")}
                      </th>
                      {row.map((v, k) => (
                        <td
                          key={k}
                          style={{ width: cell, height: cell, background: k <= q ? shade(v) : "transparent" }}
                          className="rounded-[2px] p-0"
                          title={k <= q ? `${show(view.tokens[q] ?? "")} → ${show(view.tokens[k] ?? "")}: ${v.toFixed(3)}` : undefined}
                          onPointerEnter={() => { setHover({ q, k }); }}
                          onPointerLeave={() => { setHover(null); }}
                        >
                          <span className="sr-only">{k <= q ? v.toFixed(2) : ""}</span>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-2 h-5 text-caption text-muted tabular-nums" aria-live="polite">
              {hover && hover.k <= hover.q
                ? `“${show(view.tokens[hover.q] ?? "")}” reads “${show(view.tokens[hover.k] ?? "")}” with weight ${(grid[hover.q]?.[hover.k] ?? 0).toFixed(3)}`
                : ""}
            </p>
          </section>
          <section aria-labelledby="lens-h" className="rounded-sheet border border-line bg-raised p-4">
            <h3 id="lens-h" className="text-ui font-medium">
              Logit lens
            </h3>
            <p className="text-caption text-muted">
              What the model would predict next if it stopped after each layer: the most likely token and its probability. The last row is its real prediction.
            </p>
            <div className="mt-3 overflow-auto" tabIndex={0} role="region" aria-label="Logit lens grid">
              <table className="font-mono text-[11px] tabular-nums">
                <thead>
                  <tr>
                    <th className="pr-2 text-left font-normal text-muted">After</th>
                    {view.tokens.map((t, i) => (
                      <th key={i} scope="col" className="px-1 font-normal text-muted">{show(t)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {view.lens.map((row, l) => (
                    <tr key={l} className="border-t border-line">
                      <th scope="row" className="pr-2 text-left font-normal whitespace-nowrap text-muted">
                        {l === 0 ? "embeddings" : `layer ${l}`}
                      </th>
                      {row.map((top, i) => {
                        const best = top[0];
                        return (
                          <td key={i} className="px-1 py-0.5 text-center" style={{ background: shade((best?.p ?? 0) * 0.8) }} title={top.map((c) => `${show(c.token)} ${(c.p * 100).toFixed(1)}%`).join(", ")}>
                            <div>{show(best?.token ?? "")}</div>
                            <div className="text-muted">{((best?.p ?? 0) * 100).toFixed(0)}%</div>
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
