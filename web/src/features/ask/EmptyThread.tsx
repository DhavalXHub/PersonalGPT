import { useEffect, useState } from "react";
import { getJson } from "../../api/client";
import type { Folder } from "../../api/types";
import { Notice } from "../../components/Notice";

interface EmptyThreadProps {
  gpuBusyWith: string | null;
  hasModels: boolean;
}

/** What a new conversation shows before the first message. */
export function EmptyThread({ gpuBusyWith, hasModels }: EmptyThreadProps) {
  const folders = useFolderCounts();
  return (
    <div className="frame py-16">
      <div className="lane flex flex-col gap-4">
      <h2 className="text-h2 font-semibold">What would you like to know?</h2>
      <p className="text-body text-muted">
        Everything stays on this laptop. Answers that use your files show where each sentence came from.
      </p>
      {folders?.own === 0 && (
        <p className="text-body text-muted">
          To ask about your own files: <a href="#/files" className="text-ink underline underline-offset-2">add a folder</a>,
          wait while it is read, then turn on My files and ask.
          {folders.demo && " Until then, My files answers from the invented demo files."}
        </p>
      )}
      {!hasModels && (
        <Notice tone="warning">
          No assistant model is downloaded yet. Run <code className="font-mono">scripts\setup.ps1</code>, then reload this page.
        </Notice>
      )}
      {gpuBusyWith && (
        <Notice>
          The GPU is busy with {gpuBusyWith}. A small model will answer on the CPU, more slowly, until it finishes.
        </Notice>
      )}
      </div>
    </div>
  );
}

/** How many folders the person added, and whether the demo folder is there; null until known. */
function useFolderCounts(): { own: number; demo: boolean } | null {
  const [count, setCount] = useState<{ own: number; demo: boolean } | null>(null);
  useEffect(() => {
    getJson<{ folders: Folder[] }>("/api/folders").then(
      (body) => {
        setCount({ own: body.folders.filter((f) => !f.demo).length, demo: body.folders.some((f) => f.demo) });
      },
      () => {
        setCount(null); // the hint is optional; the folders screen reports its own errors
      },
    );
  }, []);
  return count;
}
