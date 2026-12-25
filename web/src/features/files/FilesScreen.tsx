import { Field, Input, Label } from "@headlessui/react";
import { FileText, FolderPlus, RefreshCw, Search, Trash2 } from "lucide-react";
import { useState } from "react";
import { getJson } from "../../api/client";
import type { Folder, FolderProblem, SearchResponse, Source } from "../../api/types";
import { Button, IconButton } from "../../components/Button";
import { Modal } from "../../components/Modal";
import { Notice } from "../../components/Notice";
import { locationLabel } from "../answer/SourceNote";
import { SourceSheet } from "../answer/SourceSheet";
import { useFolders } from "./useFolders";

export function FilesScreen() {
  const { folders, types, loaded, error, add, rescan, drop } = useFolders();
  const [actionError, setActionError] = useState<string | null>(null);
  const [removing, setRemoving] = useState<Folder | null>(null);
  const [source, setSource] = useState<Source | null>(null);
  const run = (work: Promise<unknown>) => {
    setActionError(null);
    work.catch((e: unknown) => {
      setActionError(e instanceof Error ? e.message : "That did not work.");
    });
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-3xl flex-col gap-10 px-6 py-10">
        <header>
          <h1 className="text-h1 font-semibold">My files</h1>
          <p className="mt-2 max-w-[62ch] text-body text-muted">
            Add the folders PersonalGPT may read. It reads nothing else on this laptop, and the index stays in its own folder. Turn on My files in a conversation to answer from these files with sources.
          </p>
        </header>
        <AddFolder onAdd={add} />
        {(error ?? actionError) && <Notice tone="error">{error ?? actionError}</Notice>}
        <section aria-labelledby="folders-heading">
          <h2 id="folders-heading" className="text-h3 font-semibold">
            Folders
          </h2>
          {loaded && folders.length === 0 && <p className="mt-3 text-body text-muted">No folders yet.</p>}
          <ul className="mt-3 flex flex-col divide-y divide-line border-y border-line">
            {folders.map((folder) => (
              <FolderRow
                key={folder.id}
                folder={folder}
                onRescan={() => {
                  run(rescan(folder.id));
                }}
                onRemove={() => {
                  setRemoving(folder);
                }}
              />
            ))}
          </ul>
          {types.length > 0 && (
            <details className="mt-3 text-caption text-muted">
              <summary className="inline-flex min-h-11 cursor-pointer items-center hover:text-ink">
                Reads text, Markdown, PDF, Word (.docx), web pages, CSV, JSON and source code. Scanned PDFs without a text layer are not read.
              </summary>
              <p className="pb-2">All {types.length} file types: {types.map((t) => t.replace(".", "")).join(", ")}.</p>
            </details>
          )}
        </section>
        <TrySearch onOpen={setSource} disabled={folders.length === 0} />
      </div>
      <Modal
        open={removing !== null}
        onClose={() => {
          setRemoving(null);
        }}
        title="Remove this folder?"
      >
        <p className="text-body break-all">{removing?.path}</p>
        <p className="mt-2 text-ui text-muted">The files stay where they are. Only PersonalGPT's index of them is deleted.</p>
        <div className="mt-6 flex justify-end gap-2">
          <Button
            variant="quiet"
            onClick={() => {
              setRemoving(null);
            }}
          >
            Cancel
          </Button>
          <Button
            variant="danger"
            onClick={() => {
              if (removing) run(drop(removing.id));
              setRemoving(null);
            }}
          >
            Remove folder
          </Button>
        </div>
      </Modal>
      <SourceSheet
        source={source}
        onClose={() => {
          setSource(null);
        }}
      />
    </div>
  );
}

function AddFolder({ onAdd }: { onAdd: (path: string) => Promise<"added" | "already"> }) {
  const [path, setPath] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [already, setAlready] = useState(false);
  const [saving, setSaving] = useState(false);
  return (
    <form
      className="flex flex-col gap-2"
      onSubmit={(event) => {
        event.preventDefault();
        if (!path.trim() || saving) return;
        setSaving(true);
        setError(null);
        setAlready(false);
        onAdd(path.trim()).then(
          (outcome) => {
            setPath("");
            setAlready(outcome === "already");
          },
          (e: unknown) => {
            setError(e instanceof Error ? e.message : "The folder could not be added.");
          },
        ).finally(() => {
          setSaving(false);
        });
      }}
    >
      <Field>
        <Label className="text-ui font-medium">Add a folder</Label>
        <div className="mt-1 flex gap-2">
          <Input
            value={path}
            maxLength={1000}
            onChange={(event) => {
              setPath(event.target.value);
            }}
            placeholder="D:\Notes"
            spellCheck={false}
            autoComplete="off"
            invalid={error !== null}
            aria-describedby={error ? "folder-error" : "folder-help"}
            className="min-h-11 min-w-0 flex-1 rounded-control border border-line bg-raised px-3 font-mono text-ui placeholder:text-muted data-invalid:border-danger"
          />
          <Button variant="primary" type="submit" disabled={!path.trim() || saving} icon={<FolderPlus aria-hidden className="size-4" strokeWidth={2} />}>
            Add
          </Button>
        </div>
      </Field>
      {error ? (
        <p id="folder-error" className="text-ui text-danger">
          {error}
        </p>
      ) : (
        <p id="folder-help" className="text-caption text-muted" aria-live="polite">
          {already
            ? "That folder is already in the list below. Use its Read again button to pick up changes."
            : "Paste the full path from File Explorer's address bar. Whole drives and system folders are refused."}
        </p>
      )}
    </form>
  );
}

function folderStatus(folder: Folder): string {
  if (folder.state === "new") return "Waiting to be read";
  if (folder.state === "indexing") return folder.message ?? "Reading";
  if (folder.state === "error") return folder.message ?? "Could not be read";
  const files = folder.indexed_files === 1 ? "1 file" : `${folder.indexed_files.toLocaleString()} files`;
  return `${files}, ${folder.passages.toLocaleString()} passages`;
}

function FolderRow({ folder, onRescan, onRemove }: { folder: Folder; onRescan: () => void; onRemove: () => void }) {
  const problems = folder.error_files + folder.skipped_files;
  const working = folder.state === "new" || folder.state === "indexing";
  return (
    <li className="flex flex-col gap-1 py-4">
      <div className="flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <p className="font-mono text-ui break-all">{folder.path}</p>
          <p className="mt-1 text-ui text-muted" aria-live={working ? "polite" : undefined}>
            {folder.demo && <span className="mr-2 rounded-control border border-line px-1.5 py-0.5 text-caption">Invented demo files</span>}
            <span className={folder.state === "error" ? "text-danger" : undefined}>{folderStatus(folder)}</span>
          </p>
        </div>
        <IconButton label={`Read ${folder.path} again`} disabled={working} onClick={onRescan}>
          <RefreshCw className={`size-4 ${working ? "motion-safe:animate-spin" : ""}`} strokeWidth={1.75} />
        </IconButton>
        <IconButton label={`Remove ${folder.path}`} onClick={onRemove}>
          <Trash2 className="size-4" strokeWidth={1.75} />
        </IconButton>
      </div>
      {problems > 0 && <Problems folder={folder} count={problems} />}
    </li>
  );
}

function Problems({ folder, count }: { folder: Folder; count: number }) {
  const [rows, setRows] = useState<FolderProblem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  return (
    <details
      className="text-ui"
      onToggle={(event) => {
        if (!event.currentTarget.open || rows) return;
        getJson<FolderProblem[]>(`/api/folders/${folder.id}/problems`).then(setRows, (e: unknown) => {
          setError(e instanceof Error ? e.message : "The list could not be loaded.");
        });
      }}
    >
      <summary className="inline-flex min-h-11 cursor-pointer items-center text-muted hover:text-ink">
        {count === 1 ? "1 file was not read" : `${count.toLocaleString()} files were not read`}
      </summary>
      {error && <Notice tone="error">{error}</Notice>}
      {rows && (
        <ul className="mt-1 flex flex-col gap-1 pl-4">
          {rows.map((row) => (
            <li key={row.path} className="break-all">
              <span className="font-mono text-caption">{row.path.slice(folder.path.length + 1)}</span>
              <span className="text-muted">: {row.reason ?? (row.state === "skipped" ? "skipped" : "could not be read")}</span>
            </li>
          ))}
        </ul>
      )}
    </details>
  );
}

function TrySearch({ onOpen, disabled }: { onOpen: (source: Source) => void; disabled: boolean }) {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [searching, setSearching] = useState(false);
  return (
    <section aria-labelledby="search-heading">
      <h2 id="search-heading" className="text-h3 font-semibold">
        Search your files
      </h2>
      <p className="mt-1 text-ui text-muted">See which passages a question finds, before you ask it in a conversation.</p>
      <form
        className="mt-3 flex gap-2"
        role="search"
        onSubmit={(event) => {
          event.preventDefault();
          if (!query.trim()) return;
          setSearching(true);
          setError(null);
          getJson<SearchResponse>(`/api/search?q=${encodeURIComponent(query.trim())}`).then(setResult, (e: unknown) => {
            setError(e instanceof Error ? e.message : "The search did not work.");
          }).finally(() => {
            setSearching(false);
          });
        }}
      >
        <label htmlFor="file-search" className="sr-only">
          Search your files
        </label>
        <input
          id="file-search"
          type="search"
          value={query}
          maxLength={500}
          disabled={disabled}
          onChange={(event) => {
            setQuery(event.target.value);
          }}
          placeholder="A question your files should answer"
          className="min-h-11 min-w-0 flex-1 rounded-control border border-line bg-raised px-3 text-body placeholder:text-muted disabled:opacity-50"
        />
        <Button type="submit" disabled={disabled || !query.trim() || searching} icon={<Search aria-hidden className="size-4" strokeWidth={2} />}>
          Search
        </Button>
      </form>
      {error && (
        <div className="mt-3">
          <Notice tone="error">{error}</Notice>
        </div>
      )}
      {result && (
        <div className="mt-4" aria-live="polite">
          {!result.found && <Notice>Nothing in your files looks relevant. In a conversation with My files on, the answer would say so.</Notice>}
          {result.found && (
            <ol className="flex flex-col gap-2">
              {result.hits.map((hit) => (
                <li key={hit.chunk_id}>
                  <Hit source={hit} onOpen={onOpen} />
                </li>
              ))}
            </ol>
          )}
        </div>
      )}
    </section>
  );
}

function Hit({ source, onOpen }: { source: Source; onOpen: (source: Source) => void }) {
  const where = locationLabel(source);
  return (
    <button
      type="button"
      className="block w-full rounded-control border border-line px-3 py-2.5 text-left hover:border-accent/60 hover:bg-surface"
      onClick={() => {
        onOpen(source);
      }}
    >
      <span className="flex items-baseline gap-2 text-caption">
        <FileText aria-hidden className="size-3.5 shrink-0 translate-y-0.5 text-muted" strokeWidth={1.75} />
        <span className="min-w-0 truncate font-medium text-ink">{source.path}</span>
        {where && <span className="shrink-0 text-muted">{where}</span>}
      </span>
      <span className="mt-1 line-clamp-3 block text-ui text-ink/85">{source.text}</span>
    </button>
  );
}
