import { useId, useLayoutEffect, useRef, useState } from "react";

export interface Series {
  name: string;
  /** Categorical slot 1 to 4, in fixed order (a run keeps its slot when others are added or removed). */
  slot: number;
  points: { x: number; y: number }[];
}

interface LineChartProps {
  title: string;
  series: Series[];
  xLabel: string;
  yLabel: string;
  format?: (y: number) => string;
  height?: number;
}

const PAD = { top: 12, right: 16, bottom: 40 };

function niceTicks(lo: number, hi: number, count = 4): number[] {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
  if (lo === hi) return [lo];
  const raw = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

const compact = (v: number) => (Math.abs(v) >= 1000 ? `${(v / 1000).toFixed(v >= 10000 ? 0 : 1)}k` : String(v));

/** One measure, one y-axis. Hover (or focus and arrow keys) shows a crosshair and every series' value there. */
export function LineChart({ title, series, xLabel, yLabel, format = (y) => y.toPrecision(3), height = 220 }: LineChartProps) {
  const box = useRef<HTMLDivElement>(null);
  // Null until the box is measured: nothing is drawn at a guessed width (round 4, row 4.21).
  const [measured, setWidth] = useState<number | null>(null);
  const width = measured ?? 240;
  const [hover, setHover] = useState<number | null>(null);
  const [table, setTable] = useState(false);
  const id = useId();
  const hasPoints = series.some((s) => s.points.length > 0);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    // Measure now, before the first paint, rather than drawing at a guessed width until the observer reports.
    setWidth(Math.max(240, Math.round(el.clientWidth)));
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.max(240, Math.round(entry.contentRect.width)));
    });
    observer.observe(el);
    return () => {
      observer.disconnect();
    };
  }, [table, hasPoints]);

  const all = series.flatMap((s) => s.points);
  if (all.length === 0) {
    return (
      <figure className="rounded-sheet border border-line bg-raised p-4">
        <figcaption className="text-ui font-medium">{title}</figcaption>
        <p className="mt-2 text-ui text-muted">No points logged yet.</p>
      </figure>
    );
  }
  const xs = all.map((p) => p.x);
  const ys = all.map((p) => p.y);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const padY = (y1 - y0) * 0.08 || Math.abs(y1) * 0.05 || 1;
  y0 -= padY;
  y1 += padY;
  const labelled = series.length > 1;
  const right = labelled ? 96 : PAD.right;
  const yTicks = niceTicks(y0, y1);
  // Room for the longest tick label (about 7 px a character at 11 px) plus the rotated axis title.
  const left = Math.max(48, 34 + Math.max(...yTicks.map((t) => format(t).length)) * 7);
  const w = width - left - right;
  const h = height - PAD.top - PAD.bottom;
  const sx = (x: number) => left + (x1 === x0 ? w / 2 : ((x - x0) / (x1 - x0)) * w);
  const sy = (y: number) => PAD.top + h - ((y - y0) / (y1 - y0)) * h;
  const xTicks = niceTicks(x0, x1);
  const nearest = (s: Series, x: number) =>
    s.points.reduce<{ x: number; y: number } | null>((best, p) => (best === null || Math.abs(p.x - x) < Math.abs(best.x - x) ? p : best), null);
  const steps = Array.from(new Set(xs)).sort((a, b) => a - b);

  const onMove = (event: React.PointerEvent<SVGRectElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = x0 + ((event.clientX - rect.left) / rect.width) * (x1 - x0);
    setHover(steps.reduce((best, s) => (Math.abs(s - x) < Math.abs(best - x) ? s : best), steps[0] ?? x0));
  };
  const onKey = (event: React.KeyboardEvent<SVGSVGElement>) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const i = hover === null ? steps.length - 1 : steps.indexOf(hover) + (event.key === "ArrowRight" ? 1 : -1);
    setHover(steps[Math.max(0, Math.min(steps.length - 1, i))] ?? null);
  };
  const readout = hover === null ? [] : series.map((s) => ({ s, p: nearest(s, hover) }));
  const tipLeft = hover === null ? 0 : Math.min(sx(hover) + 12, width - 180);

  return (
    <figure className="viz relative rounded-sheet border border-line bg-raised p-4">
      <div className="flex items-center justify-between gap-2">
        <figcaption id={`${id}-t`} className="text-ui font-medium">
          {title}
        </figcaption>
        <button
          type="button"
          className="inline-flex min-h-11 items-center rounded-control px-3 text-caption text-muted hover:bg-surface"
          aria-pressed={table}
          onClick={() => {
            setTable(!table);
          }}
        >
          {table ? "Show chart" : "Show table"}
        </button>
      </div>
      {series.length > 1 && (
        <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-caption text-muted" aria-label="Legend">
          {series.map((s) => (
            <li key={s.name} className="flex items-center gap-1.5">
              <span aria-hidden className="inline-block h-0.5 w-4 rounded-full" style={{ background: `var(--series-${s.slot})` }} />
              {s.name}
            </li>
          ))}
        </ul>
      )}
      {table ? (
        <div className="mt-3 max-h-64 overflow-auto" tabIndex={0} role="region" aria-label={`${title}, table`}>
          <table className="w-full text-caption tabular-nums">
            <thead className="sticky top-0 bg-raised text-left text-muted">
              <tr>
                <th className="py-1 pr-3 font-medium">{xLabel}</th>
                {series.map((s) => (
                  <th key={s.name} className="py-1 pr-3 font-medium">
                    {series.length > 1 ? s.name : yLabel}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {steps.map((x) => (
                <tr key={x} className="border-t border-line">
                  <td className="py-1 pr-3">{x}</td>
                  {series.map((s) => {
                    const p = s.points.find((q) => q.x === x);
                    return (
                      <td key={s.name} className="py-1 pr-3">
                        {p ? format(p.y) : ""}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div ref={box} className="mt-2" style={{ minHeight: height }}>
          {measured !== null && (
            <svg
              // A new element for each width. Edge was seen to keep painting a line from an earlier
              // width beside axes redrawn at the new one, so nothing is left to repaint in place.
              key={measured}
              width={width}
              height={height}
              role="img"
              aria-labelledby={`${id}-t`}
              tabIndex={0}
              onKeyDown={onKey}
              onBlur={() => {
                setHover(null);
              }}
              className="block max-w-full overflow-visible focus-visible:outline-2 focus-visible:outline-accent"
            >
              {yTicks.map((t) => (
                <g key={`y${t}`}>
                  <line x1={left} x2={left + w} y1={sy(t)} y2={sy(t)} stroke="var(--grid)" strokeWidth={1} />
                  <text x={left - 8} y={sy(t)} dy="0.32em" textAnchor="end" className="fill-muted text-[11px] tabular-nums">
                    {format(t)}
                  </text>
                </g>
              ))}
              {xTicks.map((t) => (
                <text key={`x${t}`} x={sx(t)} y={PAD.top + h + 16} textAnchor="middle" className="fill-muted text-[11px] tabular-nums">
                  {compact(t)}
                </text>
              ))}
              <line x1={left} x2={left + w} y1={PAD.top + h} y2={PAD.top + h} stroke="var(--axis)" strokeWidth={1} />
              <text x={left + w / 2} y={height - 4} textAnchor="middle" className="fill-muted text-[11px]">
                {xLabel}
              </text>
              <text transform={`translate(12 ${PAD.top + h / 2}) rotate(-90)`} textAnchor="middle" className="fill-muted text-[11px]">
                {yLabel}
              </text>
              {series.map((s) => (
                <path
                  key={s.name}
                  d={s.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("")}
                  fill="none"
                  stroke={`var(--series-${s.slot})`}
                  strokeWidth={2}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              ))}
              {labelled &&
                series.map((s) => {
                  const last = s.points.at(-1);
                  return last ? (
                    <text key={`l${s.name}`} x={sx(last.x) + 6} y={sy(last.y)} dy="0.32em" className="fill-ink text-[11px]" stroke="var(--color-raised)" strokeWidth={3} paintOrder="stroke">
                      {s.name.length > 14 ? `${s.name.slice(0, 13)}…` : s.name}
                    </text>
                  ) : null;
                })}
              {hover !== null && (
                <g aria-hidden>
                  <line x1={sx(hover)} x2={sx(hover)} y1={PAD.top} y2={PAD.top + h} stroke="var(--axis)" strokeWidth={1} />
                  {readout.map(({ s, p }) =>
                    p ? <circle key={s.name} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={`var(--series-${s.slot})`} stroke="var(--color-raised)" strokeWidth={2} /> : null,
                  )}
                </g>
              )}
              <rect
                x={left}
                y={PAD.top}
                width={w}
                height={h}
                fill="transparent"
                onPointerMove={onMove}
                onPointerLeave={() => {
                  setHover(null);
                }}
              />
            </svg>
          )}
          {hover !== null && (
            <div
              role="status"
              className="pointer-events-none absolute z-10 min-w-40 rounded-control border border-line bg-raised px-3 py-2 text-caption shadow-md"
              style={{ left: tipLeft, top: 56 }}
            >
              <div className="text-muted tabular-nums">
                {xLabel} {hover}
              </div>
              {readout.map(({ s, p }) => (
                <div key={s.name} className="flex items-center gap-2 tabular-nums">
                  <span aria-hidden className="inline-block size-2 rounded-full" style={{ background: `var(--series-${s.slot})` }} />
                  <span className="text-muted">{series.length > 1 ? s.name : yLabel}</span>
                  <span className="ml-auto font-medium">{p ? format(p.y) : "–"}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </figure>
  );
}
