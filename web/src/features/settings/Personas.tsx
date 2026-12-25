import { Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import { remove, sendJson } from "../../api/client";
import type { Persona } from "../../api/types";
import { Button, IconButton } from "../../components/Button";
import { Notice } from "../../components/Notice";
import { usePersonas } from "../ask/useAskData";

export function Personas() {
  const [error, setError] = useState<string | null>(null);
  const { personas, reload } = usePersonas(setError);
  const [adding, setAdding] = useState(false);
  const run = (work: Promise<unknown>) => {
    setError(null);
    work.then(() => reload(), (e: unknown) => {
      setError(e instanceof Error ? e.message : "The change could not be saved.");
    });
  };
  return (
    <section aria-labelledby="personas">
      <div className="flex items-center justify-between gap-4">
        <h2 id="personas" className="text-h3 font-semibold">
          Personas
        </h2>
        <Button
          icon={<Plus aria-hidden className="size-4" strokeWidth={2} />}
          onClick={() => {
            setAdding(true);
          }}
        >
          Add persona
        </Button>
      </div>
      <p className="mt-1 text-ui text-muted">A persona is a reusable system prompt you can pick per conversation.</p>
      {error && (
        <div className="mt-3">
          <Notice tone="error">{error}</Notice>
        </div>
      )}
      <ul className="mt-4 flex flex-col divide-y divide-line border-y border-line">
        {adding && (
          <li className="py-4">
            <PersonaForm
              onCancel={() => {
                setAdding(false);
              }}
              onSave={(name, prompt) => {
                setAdding(false);
                run(sendJson("POST", "/api/personas", { name, system_prompt: prompt }));
              }}
            />
          </li>
        )}
        {personas.length === 0 && !adding && <li className="py-4 text-ui text-muted">No personas yet.</li>}
        {personas.map((p) => (
          <PersonaRow key={p.id} persona={p} onSave={(name, prompt) => { run(sendJson("PUT", `/api/personas/${p.id}`, { name, system_prompt: prompt })); }} onDelete={() => { run(remove(`/api/personas/${p.id}`)); }} />
        ))}
      </ul>
    </section>
  );
}

function PersonaRow({ persona, onSave, onDelete }: { persona: Persona; onSave: (name: string, prompt: string) => void; onDelete: () => void }) {
  const [editing, setEditing] = useState(false);
  if (editing) {
    return (
      <li className="py-4">
        <PersonaForm
          initial={persona}
          onCancel={() => {
            setEditing(false);
          }}
          onSave={(name, prompt) => {
            setEditing(false);
            onSave(name, prompt);
          }}
        />
      </li>
    );
  }
  return (
    <li className="flex items-start gap-3 py-4">
      <div className="min-w-0 flex-1">
        <p className="text-body font-medium">{persona.name}</p>
        <p className="mt-0.5 line-clamp-2 text-ui text-muted">{persona.system_prompt}</p>
      </div>
      <Button
        variant="quiet"
        onClick={() => {
          setEditing(true);
        }}
      >
        Edit
      </Button>
      <IconButton label={`Delete ${persona.name}`} onClick={onDelete}>
        <Trash2 className="size-4" strokeWidth={1.75} />
      </IconButton>
    </li>
  );
}

function PersonaForm({ initial, onCancel, onSave }: { initial?: Persona; onCancel: () => void; onSave: (name: string, prompt: string) => void }) {
  const [name, setName] = useState(initial?.name ?? "");
  const [prompt, setPrompt] = useState(initial?.system_prompt ?? "");
  const id = initial?.id ?? "new";
  return (
    <form
      className="flex flex-col gap-3"
      onSubmit={(event) => {
        event.preventDefault();
        onSave(name.trim(), prompt);
      }}
    >
      <label className="text-ui font-medium" htmlFor={`persona-name-${id}`}>
        Name
      </label>
      <input id={`persona-name-${id}`} value={name} maxLength={100} onChange={(e) => { setName(e.target.value); }} className="min-h-11 rounded-control border border-line bg-raised px-3 text-body" />
      <label className="text-ui font-medium" htmlFor={`persona-prompt-${id}`}>
        System prompt
      </label>
      <textarea id={`persona-prompt-${id}`} value={prompt} maxLength={8000} rows={5} onChange={(e) => { setPrompt(e.target.value); }} className="resize-y rounded-control border border-line bg-raised px-3 py-2 text-body" />
      <div className="flex justify-end gap-2">
        <Button variant="quiet" onClick={onCancel}>
          Cancel
        </Button>
        <Button variant="primary" type="submit" disabled={!name.trim()}>
          Save
        </Button>
      </div>
    </form>
  );
}
