import { useEffect, useRef, useState } from "react";
import { getJson, sendJson, streamEvents } from "../../api/client";
import type { ModelsResponse } from "../../api/types";
import { Button } from "../../components/Button";
import { Notice } from "../../components/Notice";

interface Column {
  model: string;
  label: string;
  text: string;
  notes: string[];
  done: boolean;
  error?: string;
}

/** The same question to the assistant and to a Forge model, answered next to each other. Each side is a
 * normal conversation, so both stay in the conversation list. */
/** The column's words so far: "…" while it waits, "(no answer)" if it finished with none. */
function shown(c: Column): string {
  if (c.text) return c.text;
  if (!c.done) return "…";
  return c.error ? "" : "(no answer)";
}

export function SideBySide({ runs, initial }: { runs: string[]; initial: string | null }) {
  const [assistant, setAssistant] = useState<string>("");
  const [forge, setForge] = useState<string>(initial && runs.includes(initial) ? initial : (runs.at(-1) ?? ""));
  const [chatModels, setChatModels] = useState<{ id: string; label: string }[]>([]);
  const [question, setQuestion] = useState("Tell me a short story about a dog who finds a ball.");
  const [columns, setColumns] = useState<Column[]>([]);
  const [error, setError] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    getJson<ModelsResponse>("/api/models").then(
      (r) => {
        const usable = r.models.filter((m) => m.kind !== "forge" && m.available && m.role === "chat");
        setChatModels(usable);
        setAssistant((current) => current || usable[0]?.id || "");
      },
      (e: unknown) => {
        setError(e instanceof Error ? e.message : "The list of models could not be loaded.");
      },
    );
    return () => abort.current?.abort();
  }, []);

  const ask = async () => {
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    setError(null);
    const sides = [
      { model: assistant, label: chatModels.find((m) => m.id === assistant)?.label ?? assistant },
      { model: `forge:${forge}`, label: `Forge ${forge}` },
    ];
    setColumns(sides.map((s) => ({ ...s, text: "", notes: [], done: false })));
    await Promise.all(
      sides.map(async (side, index) => {
        try {
          const conv = await sendJson<{ id: string }>("POST", "/api/conversations", { title: `Side by side: ${question.slice(0, 40)}`, model_id: side.model });
          for await (const ev of streamEvents(`/api/conversations/${conv.id}/messages`, { text: question, model_id: side.model, max_tokens: 300 }, controller.signal)) {
            setColumns((cols) =>
              cols.map((c, i) => {
                if (i !== index) return c;
                if (ev.type === "text") return { ...c, text: c.text + ev.text };
                if (ev.type === "notice") return { ...c, notes: [...c.notes, ev.message] };
                if (ev.type === "done") return { ...c, done: true };
                if (ev.type === "error") return { ...c, error: ev.message, done: true };
                return c;
              }),
            );
          }
        } catch (e) {
          if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "An answer could not be fetched.");
        }
      }),
    );
  };

  if (runs.length === 0) return <p className="text-ui text-muted">No Forge run has saved weights yet.</p>;
  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="text-ui font-medium">
          Assistant
          <select value={assistant} onChange={(e) => { setAssistant(e.target.value); }} className="mt-1 block min-h-11 w-full rounded-control border border-line bg-raised px-3 font-normal">
            {chatModels.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
        </label>
        <label className="text-ui font-medium">
          Forge model
          <select value={forge} onChange={(e) => { setForge(e.target.value); }} className="mt-1 block min-h-11 w-full rounded-control border border-line bg-raised px-3 font-mono font-normal">
            {runs.map((r) => <option key={r} value={r}>{r}</option>)}
          </select>
        </label>
      </div>
      <div className="flex gap-2">
        <label htmlFor="sbs-q" className="sr-only">Question for both</label>
        <input id="sbs-q" value={question} onChange={(e) => { setQuestion(e.target.value); }} onKeyDown={(e) => { if (e.key === "Enter" && question.trim()) void ask(); }} className="min-h-11 flex-1 rounded-control border border-line bg-raised px-3 text-ui" />
        <Button variant="primary" disabled={!question.trim() || !assistant || !forge} onClick={() => { void ask(); }}>
          Ask both
        </Button>
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      {columns.length > 0 && (
        <div className="grid gap-4 md:grid-cols-2">
          {columns.map((c) => (
            <article key={c.model} className="rounded-sheet border border-line bg-raised p-4" aria-busy={!c.done}>
              <h3 className="text-ui font-medium">{c.label}</h3>
              {c.notes.map((n) => <p key={n} className="mt-1 text-caption text-muted">{n}</p>)}
              <p className="mt-2 text-body whitespace-pre-wrap">{shown(c)}</p>
              {c.error && <p className="mt-2 text-ui">This answer stopped: {c.error}</p>}
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
