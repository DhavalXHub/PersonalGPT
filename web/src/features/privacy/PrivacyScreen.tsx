import { useEffect, useState } from "react";
import { getJson } from "../../api/client";
import type { PrivacyPage } from "../../api/types";
import { Notice } from "../../components/Notice";
import { ResourcesBody } from "../status/ResourcesPopover";
import { YourData } from "./YourData";

const count = (n: number, one: string, many: string) => `${n.toLocaleString()} ${n === 1 ? one : many}`;
const when = (seconds: number) => new Date(seconds * 1000).toLocaleString();

/** Where everything lives, what is kept, and the measured network status (section 8, must-have 10). */
export function PrivacyScreen() {
  const [page, setPage] = useState<PrivacyPage | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getJson<PrivacyPage>("/api/privacy").then(setPage, (e: unknown) => {
      setError(e instanceof Error ? e.message : "The privacy details could not be loaded.");
    });
  }, []);

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-2xl flex-col gap-10 px-6 py-10">
        <header>
          <h1 className="text-h1 font-semibold">Privacy</h1>
          <p className="mt-2 max-w-[62ch] text-body text-muted">
            Everything PersonalGPT keeps stays on this laptop, in the folders below. The network status is measured, not promised.
          </p>
        </header>
        {error && <Notice tone="error">{error}</Notice>}
        {page && (
          <>
            <Network network={page.network} />
            <section aria-labelledby="kept">
              <h2 id="kept" className="text-h3 font-semibold">
                What is kept
              </h2>
              <ul className="mt-3 flex flex-col gap-1.5 text-ui num">
                <li>
                  Indexed from your folders: {count(page.indexed.folders, "folder", "folders")}, {count(page.indexed.files, "file", "files")},{" "}
                  {count(page.indexed.passages, "passage", "passages")}.{" "}
                  <a href="#/files" className="text-accent underline underline-offset-2">
                    My files
                  </a>
                </li>
                <li>
                  Remembered: {count(page.remembered.memories, "memory", "memories")}, {count(page.remembered.notes, "note", "notes")},{" "}
                  {count(page.remembered.todos, "to-do", "to-dos")}.{" "}
                  <a href="#/memory" className="text-accent underline underline-offset-2">
                    Memory
                  </a>
                </li>
              </ul>
            </section>
            <section aria-labelledby="where">
              <h2 id="where" className="text-h3 font-semibold">
                Where it lives
              </h2>
              <dl className="mt-3 flex flex-col gap-3 text-ui">
                {page.locations.map((row) => (
                  <div key={row.what}>
                    <dt>{row.what}</dt>
                    <dd className="text-caption text-muted">
                      {/* Only the path may break anywhere; the note wraps between words (round 7, 7.4). */}
                      <span className="font-mono break-all">{row.path}</span>
                      {!row.exists && <span className="whitespace-nowrap"> (not created yet)</span>}
                    </dd>
                  </div>
                ))}
              </dl>
            </section>
          </>
        )}
        <section aria-label="Resources">
          <ResourcesBody section />
        </section>
        <YourData />
      </div>
    </div>
  );
}

function Network({ network }: { network: PrivacyPage["network"] }) {
  const check = network.check;
  return (
    <section aria-labelledby="network">
      <h2 id="network" className="text-h3 font-semibold">
        Network
      </h2>
      <div className="mt-3 flex flex-col gap-3 text-ui">
        <p>
          {network.guard
            ? `Connection guard on: the app and its file reader refuse every connection their own code opens to another computer. ${count(network.refused, "connection was", "connections were")} refused since the app started. The model servers are separate programs, which the offline check watches.`
            : "Connection guard off in this process. It is on whenever the app is started with scripts\\start.ps1."}
        </p>
        {check ? (
          <p className="num">
            Last offline check, {when(check.time)}: {check.passed} of {check.total} checks passed and {count(check.outside_connections, "connection", "connections")} to
            other computers were seen
            {check.looks !== null && `, in ${check.looks.toLocaleString()} looks at every connection of the app and its model servers`}
            {check.failed_looks ? ` (${count(check.failed_looks, "look", "looks")} could not be made)` : ""}
            {check.wifi_off ? ", with Wi-Fi off" : ""}. Result file: <span className="font-mono text-caption">{check.file}</span>
          </p>
        ) : (
          <p>
            No offline check has run on this computer yet. To measure it, run <span className="font-mono text-caption">scripts\check-offline.ps1</span>.
          </p>
        )}
      </div>
    </section>
  );
}
