import { FileText } from "lucide-react";
import type { Ref } from "react";
import type { Source } from "../../api/types";

interface SourceNoteProps {
  ref: Ref<HTMLButtonElement>;
  source: Source;
  active: boolean;
  top: number;
  onActivate: (ns: number[]) => void;
  onOpen: (source: Source) => void;
}

export function locationLabel(source: Source): string {
  const parts = [source.page === null ? null : `page ${source.page}`, source.heading].filter(Boolean);
  return parts.join(" · ");
}

/** A passage set in the margin beside the sentence that cites it. */
export function SourceNote({ ref, source, active, top, onActivate, onOpen }: SourceNoteProps) {
  const where = locationLabel(source);
  return (
    <button
      ref={ref}
      type="button"
      style={{ top }}
      data-active={active}
      className="absolute inset-x-0 block w-full rounded-control border border-line bg-paper px-3 py-2.5 text-left transition-[top,background-color,border-color] duration-180 ease-out-expo hover:border-accent/60 data-[active=true]:border-accent data-[active=true]:bg-accent-wash"
      onMouseEnter={() => {
        onActivate([source.n]);
      }}
      onMouseLeave={() => {
        onActivate([]);
      }}
      onFocus={() => {
        onActivate([source.n]);
      }}
      onBlur={() => {
        onActivate([]);
      }}
      onClick={() => {
        onOpen(source);
      }}
    >
      <span className="flex items-baseline gap-2 text-caption">
        <span className="font-semibold text-accent num">{source.n}</span>
        <FileText aria-hidden className="size-3.5 shrink-0 translate-y-0.5 text-muted" strokeWidth={1.75} />
        <span className="min-w-0 truncate font-medium text-ink">{source.label}</span>
      </span>
      {where && <span className="mt-0.5 block pl-5 text-caption text-muted">{where}</span>}
      <span className="mt-1.5 line-clamp-4 block text-ui text-ink/85">{source.text}</span>
    </button>
  );
}
