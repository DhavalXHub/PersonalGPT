import { Listbox, ListboxButton, ListboxOption, ListboxOptions } from "@headlessui/react";
import { Check, ChevronsUpDown } from "lucide-react";
import type { ModelInfo } from "../../api/types";

interface ModelPickerProps {
  models: ModelInfo[];
  value: string | null;
  onChange: (id: string) => void;
}

const GROUPS: { title: string; test: (m: ModelInfo) => boolean }[] = [
  { title: "Assistant models", test: (m) => m.kind === "llama.cpp" },
  { title: "Forge models", test: (m) => m.kind === "forge" },
];

export function ModelPicker({ models, value, onChange }: ModelPickerProps) {
  const current = models.find((m) => m.id === value);
  return (
    <Listbox value={value} onChange={(id: string | null) => { if (id) onChange(id); }}>
      <ListboxButton className="inline-flex min-h-11 max-w-56 items-center gap-1.5 rounded-control px-3 text-ui text-muted hover:bg-surface hover:text-ink">
        <span className="sr-only">Model: </span>
        <span className="truncate">{current?.label ?? "Choose a model"}</span>
        <ChevronsUpDown aria-hidden className="size-4 shrink-0" strokeWidth={1.75} />
      </ListboxButton>
      <ListboxOptions anchor="top start" className="z-50 w-72 rounded-sheet border border-line bg-raised p-1 shadow-lg [--anchor-gap:6px] focus:outline-none">
        {GROUPS.map(({ title, test }) => {
          const group = models.filter(test);
          if (group.length === 0) return null;
          return (
            <div key={title} role="group" aria-label={title}>
              <p className="px-3 pt-2 pb-1 text-caption font-medium text-muted">{title}</p>
              {group.map((model) => (
                <ListboxOption
                  key={model.id}
                  value={model.id}
                  disabled={!model.available}
                  className="group flex min-h-11 cursor-default items-center gap-2 rounded-control px-3 text-ui data-disabled:opacity-50 data-focus:bg-surface"
                >
                  <Check aria-hidden className="invisible size-4 shrink-0 group-data-selected:visible" strokeWidth={2} />
                  <span className="min-w-0 flex-1 truncate">{model.label}</span>
                  <span className="text-caption text-muted">{model.available ? (model.role === "small" ? "CPU" : "") : "not downloaded"}</span>
                </ListboxOption>
              ))}
            </div>
          );
        })}
      </ListboxOptions>
    </Listbox>
  );
}
