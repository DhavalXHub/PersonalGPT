import { useCallback, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ComponentPropsWithoutRef, ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";
import type { Source } from "../../api/types";
import { citedNumbers, remarkCitations } from "./citations";
import { SourceNote } from "./SourceNote";

interface AnswerProps {
  text: string;
  sources: Source[];
  onOpenSource: (source: Source) => void;
}

const NOTE_GAP = 12;

function numbers(value: unknown): number[] {
  return typeof value === "string" ? value.split(" ").map(Number) : [];
}

/**
 * An answer set as prose, with each cited sentence linked to its passage in the margin.
 * Hovering or focusing a sentence, its marker or its note highlights all three.
 */
export function Answer({ text, sources, onOpenSource }: AnswerProps) {
  const [active, setActive] = useState<number[]>([]);
  const body = useRef<HTMLDivElement>(null);
  const [tops, setTops] = useState<Record<number, number>>({});
  const [marginHeight, setMarginHeight] = useState(0);
  const noteRefs = useRef(new Map<number, HTMLElement>());
  const cited = useMemo(() => citedNumbers(text, sources.length), [text, sources.length]);
  const bySource = useMemo(() => new Map(sources.map((s) => [s.n, s])), [sources]);

  const layout = useCallback(() => {
    const root = body.current;
    if (!root) return;
    const next: Record<number, number> = {};
    let floor = 0;
    for (const n of cited) {
      const marker = root.querySelector<HTMLElement>(`sup[data-n~="${n}"]`);
      const line = marker?.closest<HTMLElement>(".cited") ?? marker;
      const anchor = line ? line.getBoundingClientRect().top - root.getBoundingClientRect().top : floor;
      const top = Math.max(anchor, floor);
      next[n] = top;
      floor = top + (noteRefs.current.get(n)?.offsetHeight ?? 96) + NOTE_GAP;
    }
    setTops(next);
    setMarginHeight(floor);
  }, [cited]);

  useLayoutEffect(() => {
    layout();
    const root = body.current;
    if (!root) return;
    const observer = new ResizeObserver(layout);
    observer.observe(root);
    return () => {
      observer.disconnect();
    };
  }, [layout, text]);

  const highlight = useMemo(
    () => ({
      span: ({ className, children, ...rest }: ComponentPropsWithoutRef<"span"> & { "data-sources"?: string }) => {
        if (className !== "cited") return <span className={className} {...rest}>{children}</span>;
        const ns = numbers(rest["data-sources"]);
        const on = ns.some((n) => active.includes(n));
        return (
          <span
            className="cited"
            data-active={on}
            onMouseEnter={() => {
              setActive(ns);
            }}
            onMouseLeave={() => {
              setActive([]);
            }}
          >
            {children}
          </span>
        );
      },
      sup: ({ className, children, ...rest }: ComponentPropsWithoutRef<"sup"> & { "data-n"?: string }) => {
        if (className !== "cite-marker") return <sup {...rest}>{children}</sup>;
        const ns = numbers(rest["data-n"]);
        return (
          <sup data-n={rest["data-n"]} className="ml-0.5 align-super text-[0.72em] leading-none">
            {ns.map((n, i) => (
              <Marker key={n} n={n} source={bySource.get(n)} onActivate={setActive} onOpen={onOpenSource} separator={i > 0} />
            ))}
          </sup>
        );
      },
    }),
    [active, bySource, onOpenSource],
  );

  return (
    <div className="relative xl:grid xl:grid-cols-[minmax(0,68ch)_18rem] xl:gap-10">
      <div ref={body} className="prose-answer min-w-0">
        <ReactMarkdown remarkPlugins={[remarkGfm, [remarkCitations, { count: sources.length }]]} rehypePlugins={[rehypeHighlight]} components={highlight} skipHtml>
          {text}
        </ReactMarkdown>
      </div>
      {cited.length > 0 && (
        <aside aria-label="Sources for this answer" style={{ minHeight: marginHeight }} className="relative hidden xl:block">
          {cited.map((n) => {
            const source = bySource.get(n);
            if (!source) return null;
            return (
              <SourceNote
                key={n}
                ref={(el) => {
                  if (el) noteRefs.current.set(n, el);
                  else noteRefs.current.delete(n);
                }}
                source={source}
                active={active.includes(n)}
                top={tops[n] ?? 0}
                onActivate={setActive}
                onOpen={onOpenSource}
              />
            );
          })}
        </aside>
      )}
    </div>
  );
}

interface MarkerProps {
  n: number;
  source: Source | undefined;
  separator: boolean;
  onActivate: (ns: number[]) => void;
  onOpen: (source: Source) => void;
}

function Marker({ n, source, separator, onActivate, onOpen }: MarkerProps): ReactNode {
  if (!source) return null;
  return (
    <>
      {separator && <span aria-hidden>,</span>}
      <button
        type="button"
        className="relative rounded-sm px-0.5 font-semibold text-accent num before:absolute before:-inset-2 before:content-[''] hover:underline"
        aria-label={`Source ${n}: ${source.label}`}
        onFocus={() => {
          onActivate([n]);
        }}
        onBlur={() => {
          onActivate([]);
        }}
        onMouseEnter={() => {
          onActivate([n]);
        }}
        onMouseLeave={() => {
          onActivate([]);
        }}
        onClick={() => {
          onOpen(source);
        }}
      >
        {n}
      </button>
    </>
  );
}
