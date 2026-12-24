import type { Command } from "../../app/commands";
import { Button } from "../../components/Button";
import { Kbd } from "../../components/Kbd";
import { Modal } from "../../components/Modal";

const FIXED: { label: string; keys: string }[] = [
  { label: "Send the message", keys: "Enter" },
  { label: "New line in the message", keys: "Shift+Enter" },
  { label: "Close a dialog or panel", keys: "Esc" },
];

export function ShortcutsDialog({ open, onClose, commands }: { open: boolean; onClose: () => void; commands: Command[] }) {
  const rows = [...commands.filter((c) => c.keys).map((c) => ({ label: c.label, keys: c.keys ?? "" })), ...FIXED];
  return (
    <Modal open={open} onClose={onClose} title="Keyboard shortcuts" width="max-w-lg">
      <dl className="divide-y divide-line">
        {rows.map((row) => (
          <div key={row.label} className="flex min-h-11 items-center justify-between gap-4">
            <dt className="text-ui">{row.label}</dt>
            <dd>
              <Kbd>{row.keys}</Kbd>
            </dd>
          </div>
        ))}
      </dl>
      <div className="mt-5 flex justify-end">
        <Button variant="primary" onClick={onClose}>
          Done
        </Button>
      </div>
    </Modal>
  );
}
