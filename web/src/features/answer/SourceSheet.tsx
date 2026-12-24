import { useEffect, useRef, useState } from "react";
import { getJson } from "../../api/client";
import type { Passage, Source } from "../../api/types";
import { Notice } from "../../components/Notice";
import { Sheet } from "../../components/Sheet";
import { locationLabel } from "./SourceNote";

interface SourceSheetProps {
  source: Source | null;
  onClose: () => void;
}

type Loaded = { id: number; passage: Passage | null; error: string | null };

/** The cited passage, marked inside the whole section of its file it comes from. */
export function SourceSheet({ source, onClose }: SourceSheetProps) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const mark = useRef<HTMLElement>(null);
  const id = source?.chunk_id;

  useEffect(() => {
    if (id === undefined) return;
    let live = true;
    getJson<Passage>(`/api/passages/${id}`).then(
      (passage) => {
        if (live) setLoaded({ id, passage, error: null });
      },
      (e: unknown) => {
        if (live) setLoaded({ id, passage: null, error: e instanceof Error ? e.message : "The passage could not be opened." });
      },
    );
    return () => {
      live = false;
    };
  }, [id]);

  const current = loaded && loaded.id === id ? loaded : null;
  useEffect(() => {
    mark.current?.scrollIntoView({ block: "center" });
  }, [current]);

  return (
    <Sheet open={source !== null} onClose={onClose} title={source ? `Source ${source.n}` : "Source"}>
      {source && (
        <article aria-label={`Passage from ${source.label}`}>
          <p className="text-body font-medium break-words">{source.label}</p>
          <p className="mt-1 text-caption break-all text-muted">{current?.passage ? `${current.passage.folder}\\${source.path.replaceAll("/", "\\")}` : source.path}</p>
          {locationLabel(source) && <p className="mt-1 text-caption text-muted">{locationLabel(source)}</p>}
          {current?.error && (
            <div className="mt-4">
              <Notice tone="warning">{current.error} The text below is what the answer was given.</Notice>
            </div>
          )}
          {current?.passage ? (
            <div className="mt-5 text-answer leading-relaxed whitespace-pre-wrap">
              {current.passage.section_text.slice(0, current.passage.start)}
              <mark ref={mark} className="rounded-sm bg-accent-wash px-0.5 text-ink">
                {current.passage.section_text.slice(current.passage.start, current.passage.end)}
              </mark>
              {current.passage.section_text.slice(current.passage.end)}
            </div>
          ) : (
            <blockquote className="mt-5 rounded-control bg-accent-wash px-4 py-3 text-answer leading-relaxed whitespace-pre-wrap">{source.text}</blockquote>
          )}
        </article>
      )}
    </Sheet>
  );
}
