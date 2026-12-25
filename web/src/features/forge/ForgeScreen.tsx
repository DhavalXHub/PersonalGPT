import { Pause, Play, Plus, Square } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { KeyboardEvent } from "react";
import { getJson, sendJson } from "../../api/client";
import { Button } from "../../components/Button";
import { Modal } from "../../components/Modal";
import { Notice } from "../../components/Notice";
import { Inspector } from "./Inspector";
import { LineChart } from "./LineChart";
import type { Series } from "./LineChart";
import { reasonLine, stateLabel } from "./runText";
import { SideBySide } from "./SideBySide";
import type { ConfigFile, RunDetail, RunRow } from "./types";

type Tab = "training" | "compare" | "inside" | "chat";
const TABS: { id: Tab; label: string }[] = [
  { id: "training", label: "Training" },
  { id: "compare", label: "Compare runs" },
  { id: "inside", label: "Inside the model" },
  { id: "chat", label: "Side by side" },
];
const MAX_COMPARE = 4;

function duration(seconds: number | undefined): string {
  if (seconds === undefined || !Number.isFinite(seconds)) return "–";
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const m = Math.round(seconds / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

const fmt = (digits: number) => (v: number) => v.toFixed(digits);

export function ForgeScreen() {
  const [runs, setRuns] = useState<RunRow[] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [tab, setTab] = useState<Tab>("training");
  /** Arrow keys, Home and End move between the views, as the tabs pattern expects. */
  const onTabKey = (event: KeyboardEvent<HTMLDivElement>) => {
    const at = TABS.findIndex((t) => t.id === tab);
    const moves: Record<string, number> = { ArrowRight: at + 1, ArrowLeft: at - 1 + TABS.length, Home: 0, End: TABS.length - 1 };
    const target = moves[event.key];
    if (target === undefined) return;
    event.preventDefault();
    const next = TABS[target % TABS.length];
    if (!next) return;
    setTab(next.id);
    document.getElementById(`forge-tab-${next.id}`)?.focus();
  };
  const [compare, setCompare] = useState<string[]>([]);
  const [compared, setCompared] = useState<Record<string, RunDetail>>({});
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const loadRuns = useCallback(() => {
    getJson<RunRow[]>("/api/forge/runs").then(
      (rows) => {
        setRuns(rows);
        setSelected((current) => current ?? rows.find((r) => r.alive)?.id ?? rows.at(-1)?.id ?? null);
      },
      (e: unknown) => {
        setError(e instanceof Error ? e.message : "Runs could not be loaded.");
      },
    );
  }, []);
  const loadDetail = useCallback((id: string) => {
    getJson<RunDetail>(`/api/forge/runs/${encodeURIComponent(id)}`).then(setDetail, (e: unknown) => {
      setError(e instanceof Error ? e.message : "The run could not be loaded.");
    });
  }, []);

  useEffect(() => {
    loadRuns();
    const timer = window.setInterval(loadRuns, 5000);
    return () => {
      window.clearInterval(timer);
    };
  }, [loadRuns]);
  const selectedRow = runs?.find((r) => r.id === selected);
  const live = selectedRow?.alive ?? false;
  useEffect(() => {
    if (!selected) return;
    loadDetail(selected);
    if (!live) return;
    const timer = window.setInterval(() => {
      loadDetail(selected);
    }, 5000);
    return () => {
      window.clearInterval(timer);
    };
  }, [selected, live, loadDetail]);

  useEffect(() => {
    for (const id of compare) {
      if (compared[id]) continue;
      getJson<RunDetail>(`/api/forge/runs/${encodeURIComponent(id)}`).then(
        (d) => {
          setCompared((all) => ({ ...all, [id]: d }));
        },
        (e: unknown) => {
          setError(e instanceof Error ? e.message : "That run could not be loaded for comparison.");
        },
      );
    }
  }, [compare, compared]);

  const control = (action: "pause" | "resume" | "stop") => {
    if (!selected) return;
    setError(null);
    sendJson("POST", `/api/forge/runs/${encodeURIComponent(selected)}/control`, { action }).then(loadRuns, (e: unknown) => {
      setError(e instanceof Error ? e.message : "The run did not take the request.");
    });
  };

  // A run keeps its colour slot while others are added or removed: a new run takes the first free slot.
  const [slots, setSlots] = useState<Record<string, number>>({});
  const toggleCompare = (id: string) => {
    if (compare.includes(id)) {
      setCompare(compare.filter((x) => x !== id));
      setSlots(Object.fromEntries(Object.entries(slots).filter(([k]) => k !== id)));
    } else if (compare.length < MAX_COMPARE) {
      const used = new Set(Object.values(slots));
      setCompare([...compare, id]);
      setSlots({ ...slots, [id]: [1, 2, 3, 4].find((n) => !used.has(n)) ?? 1 });
    }
  };

  const compareSeries = useMemo(() => {
    const pick = (key: "val_bpb" | "loss") =>
      compare.flatMap((id): Series[] => {
        const d = compared[id];
        if (!d) return [];
        const points =
          key === "val_bpb"
            ? d.metrics.filter((m) => m.val_bpb !== undefined).map((m) => ({ x: m.step, y: m.val_bpb ?? 0 }))
            : d.train.filter((t) => t.loss !== undefined).map((t) => ({ x: t.step, y: t.loss ?? 0 }));
        return [{ name: id, slot: slots[id] ?? 1, points }];
      });
    return { bpb: pick("val_bpb"), loss: pick("loss") };
  }, [compare, compared, slots]);

  return (
    <div className="flex h-full min-h-0">
      <aside aria-label="Runs" className="flex w-64 shrink-0 flex-col border-r border-line lg:w-80">
        <div className="flex items-center justify-between gap-2 p-4">
          <h1 className="text-h3 font-semibold">Forge studio</h1>
          <Button
            icon={<Plus aria-hidden className="size-4" strokeWidth={2} />}
            onClick={() => {
              setStarting(true);
            }}
          >
            Start
          </Button>
        </div>
        <p className="px-4 pb-2 text-caption text-muted">Models trained in this repository. Tick up to four to compare.</p>
        <ul className="min-h-0 flex-1 overflow-y-auto px-2 pb-4">
          {runs === null && <li className="px-2 text-ui text-muted">Loading…</li>}
          {runs?.length === 0 && <li className="px-2 text-ui text-muted">No training runs yet.</li>}
          {runs?.map((r) => (
            <li key={r.id} className="flex items-start gap-2 rounded-control px-2 py-2 hover:bg-surface aria-[current=true]:bg-surface" aria-current={r.id === selected}>
              <label className="-my-2 -ml-2 flex size-11 shrink-0 cursor-pointer items-center justify-center">
                <input
                  type="checkbox"
                  className="size-4 accent-[var(--accent)]"
                  aria-label={`Compare ${r.id}`}
                  checked={compare.includes(r.id)}
                  disabled={!compare.includes(r.id) && compare.length >= MAX_COMPARE}
                  onChange={() => {
                    toggleCompare(r.id);
                  }}
                />
              </label>
              <button
                type="button"
                className="min-w-0 flex-1 text-left"
                onClick={() => {
                  setSelected(r.id);
                  setDetail(null);
                }}
              >
                <span className="block truncate font-mono text-ui">{r.id}</span>
                <span className="block text-caption text-muted">
                  {r.stage ?? "?"} · {stateLabel(r)} · {r.step ?? 0}/{r.max_steps ?? "?"} steps
                  {r.best_val_bpb !== null ? ` · ${r.best_val_bpb.toFixed(3)} bits/byte` : ""}
                </span>
              </button>
            </li>
          ))}
        </ul>
      </aside>

      <section className="min-w-0 flex-1 overflow-y-auto">
        <div className="sticky top-0 z-20 border-b border-line bg-paper px-6 pt-4">
          <div role="tablist" aria-label="Studio views" className="flex gap-1 overflow-x-auto" onKeyDown={onTabKey}>
            {TABS.map((t) => (
              <button
                key={t.id}
                id={`forge-tab-${t.id}`}
                role="tab"
                type="button"
                aria-selected={tab === t.id}
                aria-controls="forge-panel"
                tabIndex={tab === t.id ? 0 : -1}
                className="min-h-11 shrink-0 whitespace-nowrap rounded-t-control px-3 text-ui text-muted aria-selected:border-b-2 aria-selected:border-accent aria-selected:font-medium aria-selected:text-ink"
                onClick={() => {
                  setTab(t.id);
                }}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>
        <div id="forge-panel" className="mx-auto max-w-5xl space-y-4 p-6" role="tabpanel" aria-labelledby={`forge-tab-${tab}`}>
          {error && <Notice tone="error">{error}</Notice>}
          {tab === "training" && (
            <Training
              row={selectedRow}
              detail={detail?.id === selected ? detail : null}
              onControl={control}
            />
          )}
          {tab === "compare" &&
            (compare.length === 0 ? (
              <p className="text-ui text-muted">Tick runs in the list to compare their curves on the same axes.</p>
            ) : (
              <>
                <LineChart title="Validation bits per byte (lower is better)" series={compareSeries.bpb} xLabel="Step" yLabel="Bits per byte" format={fmt(3)} />
                <LineChart title="Training loss" series={compareSeries.loss} xLabel="Step" yLabel="Loss (nats per token)" format={fmt(2)} />
              </>
            ))}
          {tab === "inside" && (selectedRow?.has_weights ? <Inspector runId={selectedRow.id} /> : <p className="text-ui text-muted">Choose a run with saved weights.</p>)}
          {tab === "chat" && <SideBySide runs={(runs ?? []).filter((r) => r.has_weights).map((r) => r.id)} initial={selected} />}
        </div>
      </section>
      <StartDialog
        open={starting}
        onClose={() => {
          setStarting(false);
        }}
        onStarted={(id) => {
          setStarting(false);
          setSelected(id);
          loadRuns();
        }}
      />
    </div>
  );
}

function Training({ row, detail, onControl }: { row: RunRow | undefined; detail: RunDetail | null; onControl: (a: "pause" | "resume" | "stop") => void }) {
  if (!row) return <p className="text-ui text-muted">Choose a run.</p>;
  const running = row.alive && row.state === "running";
  const waiting = row.alive && row.state === "waiting"; // its trainer takes the GPU as soon as it can
  const canResume = row.state !== "done" && !running && !waiting;
  const reason = reasonLine(row);
  const train = detail?.train ?? [];
  const one = (key: "loss" | "tokens_per_s" | "gpu_temp_c"): Series[] => [
    { name: row.id, slot: 1, points: train.flatMap((t) => { const y = t[key]; return typeof y === "number" ? [{ x: t.step, y }] : []; }) },
  ];
  const bpb: Series[] = [{ name: row.id, slot: 1, points: (detail?.metrics ?? []).filter((m) => m.val_bpb !== undefined).map((m) => ({ x: m.step, y: m.val_bpb ?? 0 })) }];
  const stats: [string, string][] = [
    ["State", stateLabel(row)],
    ["Step", `${row.step ?? 0} of ${row.max_steps ?? "?"}`],
    ["Training loss", row.loss !== undefined ? row.loss.toFixed(3) : "–"],
    ["Best validation", row.best_val_bpb !== null ? `${row.best_val_bpb.toFixed(3)} bits/byte` : "–"],
    ["Speed", row.tokens_per_s !== undefined ? `${Math.round(row.tokens_per_s).toLocaleString()} tokens/s` : "–"],
    ["Time left", running ? duration(row.eta_s) : "–"],
    ["GPU", row.gpu_temp_c !== undefined && row.gpu_temp_c !== null ? `${row.gpu_temp_c} °C` : "–"],
  ];
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="font-mono text-h3">{row.id}</h2>
          {detail?.config.notes && <p className="text-ui text-muted">{detail.config.notes}</p>}
          {reason && <p className="text-caption text-muted">{reason}</p>}
        </div>
        <div className="flex gap-2">
          {running ? (
            <Button
              icon={<Pause aria-hidden className="size-4" strokeWidth={1.75} />}
              onClick={() => {
                onControl("pause");
              }}
            >
              Pause
            </Button>
          ) : (
            <Button
              icon={<Play aria-hidden className="size-4" strokeWidth={1.75} />}
              disabled={!canResume}
              onClick={() => {
                onControl("resume");
              }}
            >
              Resume
            </Button>
          )}
          <Button
            variant="quiet"
            icon={<Square aria-hidden className="size-4" strokeWidth={1.75} />}
            disabled={!row.alive}
            onClick={() => {
              onControl("stop");
            }}
          >
            Stop
          </Button>
        </div>
      </div>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-2 rounded-sheet border border-line bg-raised p-4 sm:grid-cols-4">
        {stats.map(([k, v]) => (
          <div key={k}>
            <dt className="text-caption text-muted">{k}</dt>
            <dd className="text-ui font-medium tabular-nums">{v}</dd>
          </div>
        ))}
      </dl>
      {detail === null ? (
        <p className="text-ui text-muted">Loading curves…</p>
      ) : (
        <>
          <div className="grid gap-4 lg:grid-cols-2">
            <LineChart title="Training loss" series={one("loss")} xLabel="Step" yLabel="Nats per token" format={fmt(2)} />
            <LineChart title="Validation bits per byte" series={bpb} xLabel="Step" yLabel="Bits per byte" format={fmt(3)} />
            <LineChart title="Speed" series={one("tokens_per_s")} xLabel="Step" yLabel="Tokens per second" format={(v) => Math.round(v).toLocaleString()} />
            <LineChart title="GPU temperature" series={one("gpu_temp_c")} xLabel="Step" yLabel="°C" format={fmt(0)} />
          </div>
          <section aria-labelledby="samples-h" className="rounded-sheet border border-line bg-raised p-4">
            <h3 id="samples-h" className="text-ui font-medium">
              Samples during training
            </h3>
            {detail.samples.length === 0 ? (
              <p className="mt-2 text-ui text-muted">This run saved no samples.</p>
            ) : (
              <ol className="mt-2 space-y-3">
                {detail.samples.toReversed().map((s, i) => (
                  <li key={`${s.step ?? 0}-${i}`}>
                    <div className="text-caption text-muted tabular-nums">Step {s.step}</div>
                    <p className="font-mono text-ui whitespace-pre-wrap">
                      {s.prompt && <span className="text-muted">{s.prompt}</span>}
                      {s.text?.slice((s.prompt ?? "").length > 0 && s.text.startsWith(s.prompt ?? "") ? (s.prompt ?? "").length : 0)}
                    </p>
                  </li>
                ))}
              </ol>
            )}
          </section>
        </>
      )}
    </>
  );
}

function StartDialog({ open, onClose, onStarted }: { open: boolean; onClose: () => void; onStarted: (id: string) => void }) {
  const [configs, setConfigs] = useState<ConfigFile[]>([]);
  const [choice, setChoice] = useState("");
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!open) return;
    getJson<ConfigFile[]>("/api/forge/configs").then(
      (c) => {
        setConfigs(c);
        setChoice(c.find((x) => x.state !== "done")?.path ?? "");
      },
      (e: unknown) => {
        setError(e instanceof Error ? e.message : "The training settings could not be loaded.");
      },
    );
  }, [open]);
  const start = () => {
    setError(null);
    sendJson<{ run_id: string }>("POST", "/api/forge/start", { config: choice }).then(
      (r) => {
        onStarted(r.run_id);
      },
      (e: unknown) => {
        setError(e instanceof Error ? e.message : "The run did not start.");
      },
    );
  };
  return (
    <Modal
      open={open}
      onClose={() => {
        setError(null);
        onClose();
      }}
      title="Start a training run" width="max-w-lg">
      <p className="text-ui text-muted">
        Training takes the GPU. While it runs, chat answers with the small model on the CPU. A run pauses when you ask, when the laptop gets too hot or runs on battery, and resumes from its last checkpoint.
      </p>
      <label htmlFor="config" className="mt-4 block text-ui font-medium">
        Config
      </label>
      <select
        id="config"
        value={choice}
        onChange={(e) => {
          setChoice(e.target.value);
        }}
        className="mt-1 min-h-11 w-full rounded-control border border-line bg-raised px-3 text-ui"
      >
        {configs.map((c) => (
          <option key={c.path} value={c.path} disabled={c.state === "done"}>
            {c.run_id} ({c.stage}){c.state ? `, ${c.state}` : ""}
          </option>
        ))}
      </select>
      {configs.find((c) => c.path === choice)?.notes && <p className="mt-2 text-caption text-muted">{configs.find((c) => c.path === choice)?.notes}</p>}
      {error && (
        <div className="mt-3">
          <Notice tone="error">{error}</Notice>
        </div>
      )}
      <div className="mt-6 flex justify-end gap-2">
        <Button variant="quiet" onClick={onClose}>
          Cancel
        </Button>
        <Button variant="primary" disabled={!choice} onClick={start}>
          Start training
        </Button>
      </div>
    </Modal>
  );
}
