import { Radio, RadioGroup } from "@headlessui/react";
import { Download, Plus, Trash2, Upload, Volume2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { getJson, postForBlob, remove, sendJson, uploadRestore } from "../../api/client";
import type { Persona, Settings, SpeechOptions, StyleStatus } from "../../api/types";
import { Button, IconButton } from "../../components/Button";
import { Modal } from "../../components/Modal";
import { Notice } from "../../components/Notice";
import type { ThemeChoice } from "../../app/theme";
import { usePersonas } from "../ask/useAskData";
import { SPEEDS } from "../voice/useVoice";

interface SettingsScreenProps {
  theme: ThemeChoice;
  onTheme: (theme: ThemeChoice) => void;
}

const THEMES: { value: ThemeChoice; label: string }[] = [
  { value: "system", label: "Match Windows" },
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
];

export function SettingsScreen({ theme, onTheme }: SettingsScreenProps) {
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-2xl flex-col gap-10 px-6 py-10">
        <h1 className="text-h1 font-semibold">Settings</h1>
        <section aria-labelledby="appearance">
          <h2 id="appearance" className="text-h3 font-semibold">
            Appearance
          </h2>
          <RadioGroup value={theme} onChange={onTheme} aria-label="Theme" className="mt-3 flex flex-wrap gap-2">
            {THEMES.map((t) => (
              <Radio key={t.value} value={t.value} className="inline-flex min-h-11 cursor-pointer items-center rounded-control border border-line px-4 text-ui data-checked:border-ink data-checked:font-medium data-focus:outline-2 data-focus:outline-accent">
                {t.label}
              </Radio>
            ))}
          </RadioGroup>
        </section>
        <Voice />
        <WritingStyle />
        <Personas />
        <YourData />
      </div>
    </div>
  );
}

const VOICE_NAMES: Record<string, string> = { a: "American English", b: "British English" };

function voiceLabel(id: string): string {
  const [prefix = "", name = id] = id.split("_");
  const gender = prefix[1] === "f" ? "female" : prefix[1] === "m" ? "male" : "";
  return `${name.charAt(0).toUpperCase()}${name.slice(1)} (${[VOICE_NAMES[prefix[0] ?? ""], gender].filter(Boolean).join(", ")})`;
}

function Voice() {
  const [saved, setSaved] = useState<Settings | null>(null);
  const [options, setOptions] = useState<SpeechOptions | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [trying, setTrying] = useState(false);
  useEffect(() => {
    getJson<Settings>("/api/settings").then(setSaved, (e: unknown) => {
      setError(e instanceof Error ? e.message : "The settings could not be loaded.");
    });
    getJson<SpeechOptions>("/api/speech/voices").then(setOptions, (e: unknown) => {
      setError(e instanceof Error ? e.message : "The voices could not be loaded.");
    });
  }, []);
  /** Shown at once, put back if the server refuses it. */
  const save = (values: Partial<Settings>) => {
    if (!saved) return;
    const before = saved;
    setError(null);
    setSaved({ ...saved, ...values });
    sendJson<Settings>("PUT", "/api/settings", { values }).then(setSaved, (e: unknown) => {
      setSaved(before);
      setError(e instanceof Error ? e.message : "The change could not be saved.");
    });
  };
  const voice = saved?.voice ?? options?.default ?? "";
  const tryVoice = () => {
    setTrying(true);
    postForBlob("/api/speech/say", { text: "This is how answers will sound.", voice, speed: saved?.speech_rate ?? 1 })
      .then(async (blob) => {
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        audio.onended = () => {
          URL.revokeObjectURL(url);
        };
        await audio.play();
      })
      .catch((e: unknown) => {
        setError(e instanceof Error ? e.message : "The voice could not be played.");
      })
      .finally(() => {
        setTrying(false);
      });
  };
  const languages = options?.languages ?? [];
  return (
    <section aria-labelledby="voice">
      <h2 id="voice" className="text-h3 font-semibold">
        Voice
      </h2>
      <p className="mt-1 text-ui text-muted">Speech is turned into text and back on this computer. Recordings are not saved.</p>
      {error && (
        <div className="mt-3">
          <Notice tone="error">{error}</Notice>
        </div>
      )}
      <div className="mt-4 flex flex-col gap-4">
        <label className="flex min-h-11 items-center gap-3 text-body">
          <input
            type="checkbox"
            className="size-5 accent-ink"
            checked={saved?.speak_replies ?? true}
            disabled={!saved}
            onChange={(event) => {
              save({ speak_replies: event.target.checked });
            }}
          />
          Read the answer aloud when I ask by voice
        </label>
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex flex-col gap-1">
            <label htmlFor="voice-choice" className="text-ui font-medium">
              Speaking voice
            </label>
            <select
              id="voice-choice"
              value={voice}
              disabled={!options}
              onChange={(event) => {
                save({ voice: event.target.value });
              }}
              className="min-h-11 rounded-control border border-line bg-raised px-3 text-body"
            >
              {(options?.voices ?? []).map((v) => (
                <option key={v} value={v}>
                  {voiceLabel(v)}
                </option>
              ))}
            </select>
          </div>
          <Button icon={<Volume2 aria-hidden className="size-4" strokeWidth={1.75} />} onClick={tryVoice} disabled={!options || trying}>
            {trying ? "Playing…" : "Try this voice"}
          </Button>
        </div>
        <div className="flex flex-col gap-1">
          <label htmlFor="voice-speed" className="text-ui font-medium">
            Speed
          </label>
          <select
            id="voice-speed"
            value={saved?.speech_rate ?? 1}
            disabled={!saved}
            onChange={(event) => {
              save({ speech_rate: Number(event.target.value) });
            }}
            className="min-h-11 w-32 rounded-control border border-line bg-raised px-3 text-body"
          >
            {SPEEDS.map((s) => (
              <option key={s} value={s}>
                {s}×
              </option>
            ))}
          </select>
        </div>
        {languages.length > 1 ? (
          <div className="flex flex-col gap-1">
            <label htmlFor="voice-language" className="text-ui font-medium">
              Language of spoken questions
            </label>
            <select
              id="voice-language"
              value={saved?.speech_language ?? languages[0]?.code ?? "en"}
              onChange={(event) => {
                save({ speech_language: event.target.value });
              }}
              className="min-h-11 w-64 rounded-control border border-line bg-raised px-3 text-body"
            >
              {languages.map((l) => (
                <option key={l.code} value={l.code}>
                  {l.name}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <p className="text-ui text-muted">Spoken questions and spoken answers are in English. Answers in other languages are shown but not read aloud.</p>
        )}
      </div>
    </section>
  );
}

function WritingStyle() {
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

function Personas() {
  const { personas, reload } = usePersonas();
  const [error, setError] = useState<string | null>(null);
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

interface Counts {
  conversations: number;
  memories: number;
}

const CONFIRM = "delete everything";

function YourData() {
  const [message, setMessage] = useState<{ tone: "info" | "error"; text: string } | null>(null);
  const [restoreFile, setRestoreFile] = useState<File | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [typed, setTyped] = useState("");
  const [busy, setBusy] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const fail = (e: unknown, fallback: string) => {
    setMessage({ tone: "error", text: e instanceof Error ? e.message : fallback });
  };
  const restore = () => {
    if (!restoreFile) return;
    setBusy(true);
    uploadRestore<{ restored: Counts }>(restoreFile)
      .then((r) => {
        setMessage({ tone: "info", text: `Restored ${r.restored.conversations} conversations and ${r.restored.memories} memories. Reloading…` });
        window.setTimeout(() => {
          window.location.reload();
        }, 1200);
      })
      .catch((e: unknown) => {
        fail(e, "The export could not be restored.");
      })
      .finally(() => {
        setBusy(false);
        setRestoreFile(null);
      });
  };
  const deleteAll = () => {
    setBusy(true);
    sendJson<{ deleted: Counts }>("POST", "/api/privacy/delete-all", { confirm: typed.trim().toLowerCase() })
      .then((r) => {
        setMessage({ tone: "info", text: `Deleted ${r.deleted.conversations} conversations and ${r.deleted.memories} memories. Reloading…` });
        window.setTimeout(() => {
          window.location.reload();
        }, 1200);
      })
      .catch((e: unknown) => {
        fail(e, "Nothing was deleted.");
      })
      .finally(() => {
        setBusy(false);
        setDeleting(false);
        setTyped("");
      });
  };
  return (
    <section aria-labelledby="your-data">
      <h2 id="your-data" className="text-h3 font-semibold">
        Your data
      </h2>
      <p className="mt-1 text-ui text-muted">
        Chats, memories, notes, to-dos, settings, personas, images and files sent in chats, and the style adapter. Folders you added to My files stay where they are and
        are never deleted here.
      </p>
      {message && (
        <div className="mt-3">
          <Notice tone={message.tone}>{message.text}</Notice>
        </div>
      )}
      <div className="mt-4 flex flex-wrap gap-2">
        <a
          href="/api/privacy/export"
          download
          className="inline-flex min-h-11 items-center justify-center gap-2 rounded-control border border-line px-4 text-ui font-medium text-ink transition-colors hover:bg-surface focus-visible:outline-2 focus-visible:outline-accent"
        >
          <Download aria-hidden className="size-4" strokeWidth={1.75} />
          Export everything
        </a>
        <Button
          icon={<Upload aria-hidden className="size-4" strokeWidth={1.75} />}
          onClick={() => {
            picker.current?.click();
          }}
        >
          Restore from an export
        </Button>
        <input
          ref={picker}
          type="file"
          accept=".zip,application/zip"
          className="sr-only"
          tabIndex={-1}
          aria-label="Export file to restore"
          onChange={(event) => {
            setRestoreFile(event.target.files?.[0] ?? null);
            event.target.value = "";
          }}
        />
        <Button
          variant="danger"
          icon={<Trash2 aria-hidden className="size-4" strokeWidth={1.75} />}
          onClick={() => {
            setDeleting(true);
          }}
        >
          Delete everything
        </Button>
      </div>
      <Modal
        open={restoreFile !== null}
        onClose={() => {
          setRestoreFile(null);
        }}
        title="Restore from this export?"
      >
        <p className="text-body">
          Everything in the app now is replaced by what is in “{restoreFile?.name}”. Export first if you want to keep what is here.
        </p>
        <div className="mt-6 flex justify-end gap-2">
          <Button
            variant="quiet"
            onClick={() => {
              setRestoreFile(null);
            }}
          >
            Cancel
          </Button>
          <Button variant="danger" disabled={busy} onClick={restore}>
            Replace and restore
          </Button>
        </div>
      </Modal>
      <Modal
        open={deleting}
        onClose={() => {
          setDeleting(false);
          setTyped("");
        }}
        title="Delete everything?"
      >
        <p className="text-body">
          Every chat, memory, note, to-do, setting, persona, image and file sent in chats, and the style adapter, is removed from this laptop. This cannot be undone.
        </p>
        <label htmlFor="confirm-delete" className="mt-4 block text-ui font-medium">
          Type “{CONFIRM}” to confirm
        </label>
        <input
          id="confirm-delete"
          value={typed}
          autoComplete="off"
          onChange={(event) => {
            setTyped(event.target.value);
          }}
          className="mt-1 min-h-11 w-full rounded-control border border-line bg-raised px-3 text-body"
        />
        <div className="mt-6 flex justify-end gap-2">
          <Button
            variant="quiet"
            onClick={() => {
              setDeleting(false);
              setTyped("");
            }}
          >
            Keep everything
          </Button>
          <Button variant="danger" disabled={busy || typed.trim().toLowerCase() !== CONFIRM} onClick={deleteAll}>
            Delete everything
          </Button>
        </div>
      </Modal>
    </section>
  );
}
