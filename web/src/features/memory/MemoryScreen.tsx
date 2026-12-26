import { Pencil, Plus, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { getJson, remove, sendJson } from "../../api/client";
import type { Memory } from "../../api/types";
import { Button, IconButton } from "../../components/Button";
import { Notice } from "../../components/Notice";

const ORIGIN: Record<Memory["origin"], string> = {
  user: "You asked to remember this",
  approved: "You approved this suggestion",
};

export function MemoryScreen() {
  const [memories, setMemories] = useState<Memory[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [deleted, setDeleted] = useState<Memory | null>(null);

  const reload = useCallback(async () => {
    try {
      setMemories(await getJson<Memory[]>("/api/memories"));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Memories could not be loaded.");
    }
  }, []);
  useEffect(() => {
    getJson<Memory[]>("/api/memories").then(setMemories, (e: unknown) => {
      setError(e instanceof Error ? e.message : "Memories could not be loaded.");
    });
  }, []);

  const run = (work: Promise<unknown>) => {
    setError(null);
    work.then(() => reload(), (e: unknown) => {
      setError(e instanceof Error ? e.message : "The change could not be saved.");
    });
  };

  const shown = (memories ?? []).filter((m) => m.text.toLowerCase().includes(query.trim().toLowerCase()));

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-2xl flex-col gap-8 px-6 py-10">
        <header>
          <h1 className="text-h1 font-semibold">Memory</h1>
          <p className="mt-2 max-w-[62ch] text-body text-muted">
            Facts PersonalGPT keeps about you and uses when they are relevant. It stores one only when a message you type asks it to (“Remember that …”, “Save this to memory: …”, also in Hindi, Gujarati and Hinglish) or when you approve its suggestion. Documents never add one, nor does text you paste of 100 characters or more, which is sent apart; a shorter paste counts as typed. Each answer lists the memories it used.
          </p>
        </header>
        <AddMemory
          onAdd={(text) => {
            run(sendJson("POST", "/api/memories", { text }));
          }}
        />
        {error && <Notice tone="error">{error}</Notice>}
        {deleted && (
          <Notice
            action={
              <button
                type="button"
                className="min-h-11 px-2 text-ui font-medium underline"
                onClick={() => {
                  run(sendJson("POST", "/api/memories", { text: deleted.text }));
                  setDeleted(null);
                }}
              >
                Undo
              </button>
            }
          >
            Deleted “{deleted.text}”.
          </Notice>
        )}
        <section aria-labelledby="memories-heading">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 id="memories-heading" className="text-h3 font-semibold">
              {memories === null ? "Saved memories" : `${memories.length.toLocaleString()} saved ${memories.length === 1 ? "memory" : "memories"}`}
            </h2>
            {memories !== null && memories.length > 5 && (
              <>
                <label htmlFor="memory-filter" className="sr-only">
                  Filter memories
                </label>
                <input
                  id="memory-filter"
                  type="search"
                  value={query}
                  onChange={(event) => {
                    setQuery(event.target.value);
                  }}
                  placeholder="Filter"
                  className="min-h-11 w-48 rounded-control border border-line bg-raised px-3 text-ui placeholder:text-muted"
                />
              </>
            )}
          </div>
          {memories?.length === 0 && <p className="mt-3 text-body text-muted">Nothing saved yet. Try typing “Remember that my plot is number 7” in a conversation.</p>}
          <ul className="mt-3 flex flex-col divide-y divide-line border-y border-line empty:border-0">
            {shown.map((memory) => (
              <MemoryRow
                key={memory.id}
                memory={memory}
                onSave={(text) => {
                  run(sendJson("PATCH", `/api/memories/${memory.id}`, { text }));
                }}
                onDelete={() => {
                  setDeleted(memory);
                  run(remove(`/api/memories/${memory.id}`));
                }}
              />
            ))}
          </ul>
        </section>
      </div>
    </div>
  );
}

function AddMemory({ onAdd }: { onAdd: (text: string) => void }) {
  const [text, setText] = useState("");
  return (
    <form
      className="flex gap-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (!text.trim()) return;
        onAdd(text.trim());
        setText("");
      }}
    >
      <label htmlFor="new-memory" className="sr-only">
        New memory
      </label>
      <input
        id="new-memory"
        value={text}
        maxLength={500}
        onChange={(event) => {
          setText(event.target.value);
        }}
        placeholder="Add a fact, for example: I'm vegetarian"
        className="min-h-11 min-w-0 flex-1 rounded-control border border-line bg-raised px-3 text-body placeholder:text-muted"
      />
      <Button type="submit" disabled={!text.trim()} icon={<Plus aria-hidden className="size-4" strokeWidth={2} />}>
        Add
      </Button>
    </form>
  );
}

function MemoryRow({ memory, onSave, onDelete }: { memory: Memory; onSave: (text: string) => void; onDelete: () => void }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(memory.text);
  if (editing) {
    return (
      <li className="py-3">
        <form
          className="flex flex-col gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            if (!draft.trim()) return;
            setEditing(false);
            onSave(draft.trim());
          }}
        >
          <label htmlFor={`memory-${memory.id}`} className="sr-only">
            Edit memory
          </label>
          <textarea
            id={`memory-${memory.id}`}
            value={draft}
            maxLength={500}
            rows={2}
            onChange={(event) => {
              setDraft(event.target.value);
            }}
            className="w-full resize-y rounded-control border border-line bg-raised px-3 py-2 text-body"
          />
          <div className="flex justify-end gap-2">
            <Button
              variant="quiet"
              onClick={() => {
                setEditing(false);
                setDraft(memory.text);
              }}
            >
              Cancel
            </Button>
            <Button variant="primary" type="submit" disabled={!draft.trim()}>
              Save
            </Button>
          </div>
        </form>
      </li>
    );
  }
  return (
    <li className="flex items-start gap-2 py-3">
      <div className="min-w-0 flex-1">
        <p className="text-body break-words">{memory.text}</p>
        <p className="mt-0.5 text-caption text-muted">
          {ORIGIN[memory.origin]} · {new Date(memory.updated * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" })}
        </p>
      </div>
      <IconButton
        label={`Edit “${memory.text}”`}
        onClick={() => {
          setEditing(true);
        }}
      >
        <Pencil className="size-4" strokeWidth={1.75} />
      </IconButton>
      <IconButton label={`Delete “${memory.text}”`} onClick={onDelete}>
        <Trash2 className="size-4" strokeWidth={1.75} />
      </IconButton>
    </li>
  );
}
