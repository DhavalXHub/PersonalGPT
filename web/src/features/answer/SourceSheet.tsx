import type { Source } from "../../api/types";
import { Sheet } from "../../components/Sheet";
import { locationLabel } from "./SourceNote";

interface SourceSheetProps {
  source: Source | null;
  onClose: () => void;
}

/** The cited passage in full, with where it sits in its file. */
export function SourceSheet({ source, onClose }: SourceSheetProps) {
  return (
    <Sheet open={source !== null} onClose={onClose} title={source ? `Source ${source.n}` : "Source"}>
      {source && (
        <article aria-label={`Passage from ${source.label}`}>
          <p className="text-body font-medium break-words">{source.label}</p>
          <p className="mt-1 text-caption break-all text-muted">{source.path}</p>
          {locationLabel(source) && <p className="mt-1 text-caption text-muted">{locationLabel(source)}</p>}
          <blockquote className="mt-5 rounded-control bg-accent-wash px-4 py-3 text-answer leading-relaxed whitespace-pre-wrap">{source.text}</blockquote>
        </article>
      )}
    </Sheet>
  );
}
