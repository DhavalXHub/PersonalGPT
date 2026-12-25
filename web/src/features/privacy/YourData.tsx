import { Download, Trash2, Upload } from "lucide-react";
import { useRef, useState } from "react";
import { sendJson, uploadRestore } from "../../api/client";
import { Button } from "../../components/Button";
import { Modal } from "../../components/Modal";
import { Notice } from "../../components/Notice";

interface Counts {
  conversations: number;
  memories: number;
}

const CONFIRM = "delete everything";

export function YourData() {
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
    <section aria-labelledby="your-data" className="relative">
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
