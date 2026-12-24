import { Combobox, ComboboxInput, ComboboxOption, ComboboxOptions, Dialog, DialogPanel, DialogTitle } from "@headlessui/react";
import { Search } from "lucide-react";
import { useState } from "react";
import type { Command } from "../../app/commands";
import { Kbd } from "../../components/Kbd";

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  commands: Command[];
}

export function CommandPalette({ open, onClose, commands }: CommandPaletteProps) {
  return (
    <Dialog open={open} onClose={onClose} className="relative z-50">
      <div className="fixed inset-0 bg-scrim" aria-hidden />
      <div className="fixed inset-0 flex items-start justify-center p-4 pt-[14vh]">
        <DialogPanel className="w-full max-w-lg overflow-hidden rounded-sheet border border-line bg-paper shadow-xl">
          <DialogTitle className="sr-only">Command palette</DialogTitle>
          {open && <PaletteBody commands={commands} onClose={onClose} />}
        </DialogPanel>
      </div>
    </Dialog>
  );
}

function PaletteBody({ commands, onClose }: { commands: Command[]; onClose: () => void }) {
  const [query, setQuery] = useState("");
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  // The palette does not list itself.
  const shown = commands.filter((c) => c.id !== "palette" && words.every((w) => c.label.toLowerCase().includes(w)));
  return (
    <Combobox
      onChange={(command: Command | null) => {
        if (!command) return;
        onClose();
        command.run();
      }}
    >
      <div className="flex items-center gap-3 border-b border-line px-4">
        <Search aria-hidden className="size-4 text-muted" strokeWidth={1.75} />
        <ComboboxInput
          autoFocus
          aria-label="Type a command"
          placeholder="Type a command"
          onChange={(event) => {
            setQuery(event.target.value);
          }}
          className="min-h-12 w-full bg-transparent text-body placeholder:text-muted focus:outline-none"
        />
      </div>
      <ComboboxOptions static className="max-h-80 overflow-y-auto p-1">
        {shown.length === 0 && <p className="px-3 py-3 text-ui text-muted">No command matches “{query}”.</p>}
        {shown.map((command) => (
          <ComboboxOption key={command.id} value={command} className="flex min-h-11 cursor-default items-center justify-between gap-3 rounded-control px-3 text-ui data-focus:bg-line/70">
            {command.label}
            {command.keys && <Kbd>{command.keys}</Kbd>}
          </ComboboxOption>
        ))}
      </ComboboxOptions>
    </Combobox>
  );
}
