import { Popover, PopoverButton, PopoverPanel } from "@headlessui/react";
import { Gauge } from "lucide-react";
import { useEffect, useState } from "react";
import { getJson } from "../../api/client";
import type { Resources } from "../../api/types";

const POLL_MS = 5000;

/** VRAM, RAM and loaded models, refreshed while open. */
export function ResourcesPopover() {
  return (
    <Popover className="relative">
      <PopoverButton className="inline-flex min-h-11 w-full items-center gap-3 rounded-control px-3 text-ui text-muted hover:bg-surface hover:text-ink data-open:text-ink">
        <Gauge aria-hidden className="size-5 shrink-0" strokeWidth={1.75} />
        <span className="hidden lg:inline">Resources</span>
      </PopoverButton>
      <PopoverPanel anchor="right end" className="z-50 w-80 rounded-sheet border border-line bg-raised p-4 shadow-lg [--anchor-gap:8px] focus:outline-none">
        <ResourcesBody />
      </PopoverPanel>
    </Popover>
  );
}

function ResourcesBody() {
  const [data, setData] = useState<Resources | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    let live = true;
    const load = () => {
      getJson<Resources>("/api/resources").then(
        (r) => {
          if (live) {
            setData(r);
            setError(false);
          }
        },
        () => {
          if (live) setError(true);
        },
      );
    };
    load();
    const timer = window.setInterval(load, POLL_MS);
    return () => {
      live = false;
      window.clearInterval(timer);
    };
  }, []);

  if (error) return <p className="text-ui">The server is not answering. Start it with scripts\start.ps1.</p>;
  if (!data) return <p className="text-ui text-muted">Reading…</p>;
  const gpu = data.gpu;
  return (
    <div className="flex flex-col gap-3 text-ui">
      <h2 className="font-semibold">Resources</h2>
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 num">
        <dt className="text-muted">GPU memory</dt>
        <dd>{gpu ? `${(gpu.used_mib / 1024).toFixed(1)} of ${(gpu.total_mib / 1024).toFixed(1)} GB` : "no GPU found"}</dd>
        {gpu && (
          <>
            <dt className="text-muted">GPU temperature</dt>
            <dd>{gpu.temp_c} °C</dd>
          </>
        )}
        <dt className="text-muted">App memory</dt>
        <dd>{data.ram.app_gb.toFixed(1)} GB (free {data.ram.free_gb.toFixed(1)} GB)</dd>
        {Object.entries(data.drives).map(([name, d]) => (
          <div key={name} className="contents">
            <dt className="text-muted">{name === "project" ? "Project drive free" : "System drive free"}</dt>
            <dd>{d.free_gb.toFixed(1)} GB</dd>
          </div>
        ))}
      </dl>
      <div>
        <h3 className="text-caption font-medium text-muted">Loaded models</h3>
        {data.loaded.length === 0 ? (
          <p>None yet. The first question loads one.</p>
        ) : (
          <ul>
            {data.loaded.map((m) => (
              <li key={`${m.id}-${m.device}`}>
                {m.id} on the {m.device === "gpu" ? "GPU" : "CPU"}
              </li>
            ))}
          </ul>
        )}
      </div>
      {data.gpu_busy_with && <p className="text-muted">The GPU is in use by {data.gpu_busy_with}; chat uses the small model on the CPU meanwhile.</p>}
    </div>
  );
}
