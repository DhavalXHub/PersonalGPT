import { createContext, use, useCallback, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ComponentPropsWithoutRef, ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";
import type { Source } from "../../api/types";
import { citedNumbers, remarkCitations } from "./citations";
import { locationLabel, SourceNote } from "./SourceNote";

interface AnswerProps {
  text: string;
  sources: Source[];
  onOpenSource: (source: Source) => void;
}

const NOTE_GAP = 12;

function numbers(value: unknown): number[] {
  return typeof value === "string" ? value.split(" ").map(Number) : [];
}

interface Citing {
  active: number[];
  setActive: (ns: number[]) => void;
  bySource: Map<number, Source>;
  onOpen: (source: Source) => void;
}

// The Markdown components below must keep their identity between renders: if they changed whenever
// the highlight changed, React would remount a marker between mouse-down and mouse-up and the click
// would be lost. So they read the highlight from this context instead of closing over it.
const CitingContext = createContext<Citing | null>(null);

function CitedSpan({ className, children, ...rest }: ComponentPropsWithoutRef<"span"> & { "data-sources"?: string }) {
  const citing = use(CitingContext);
  if (className !== "cited" || !citing) return <span className={className} {...rest}>{children}</span>;
  const ns = numbers(rest["data-sources"]);
  return (
    <span
      className="cited"
      data-active={ns.some((n) => citing.active.includes(n))}
      onMouseEnter={() => {
        citing.setActive(ns);
      }}
      onMouseLeave={() => {
        citing.setActive([]);
      }}
    >
      {children}
    </span>
  );
}

function CiteSup({ className, children, ...rest }: ComponentPropsWithoutRef<"sup"> & { "data-n"?: string }) {
  const citing = use(CitingContext);
  if (className !== "cite-marker" || !citing) return <sup {...rest}>{children}</sup>;
  const ns = numbers(rest["data-n"]);
  return (
    <sup data-n={rest["data-n"]} className="ml-0.5 align-super text-[0.72em] leading-none">
      {ns.map((n, i) => (
        <Marker key={n} n={n} source={citing.bySource.get(n)} onActivate={citing.setActive} onOpen={citing.onOpen} separator={i > 0} />
      ))}
    </sup>
  );
}

// Links and images in an answer stay text. A click would leave this offline app, and a link written
// by instructions hidden in a document could carry your words in its address (section 13).
function LinkText({ href, children }: ComponentPropsWithoutRef<"a">) {
  const label = typeof children === "string" ? children : null;
  return (
    <span className="answer-link">
      {children}
      {href && href !== label && <span className="text-muted"> ({href})</span>}
    </span>
  );
}

function ImageText({ alt, src }: ComponentPropsWithoutRef<"img">) {
  const target = typeof src === "string" && src ? ` (${src})` : "";
  return <span className="text-muted">[image{alt ? `: ${alt}` : ""}{target}]</span>;
}

const COMPONENTS = { span: CitedSpan, sup: CiteSup, a: LinkText, img: ImageText };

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

  const citing = useMemo(() => ({ active, setActive, bySource, onOpen: onOpenSource }), [active, bySource, onOpenSource]);

  return (
    <CitingContext value={citing}>
    <div className="answer-grid">
      <div className="min-w-0">
        <div ref={body} className="prose-answer">
          <ReactMarkdown remarkPlugins={[remarkGfm, [remarkCitations, { count: sources.length }]]} rehypePlugins={[rehypeHighlight]} components={COMPONENTS} skipHtml>
            {text}
          </ReactMarkdown>
        </div>
        {cited.length === 0 && sources.length > 0 && (
          <SourceList caption="This answer cites no passage. It was written from these:" sources={sources} onOpen={onOpenSource} />
        )}
        {cited.length > 0 && (
          <SourceList
            caption="Sources"
            className="answer-inline-sources"
            sources={cited.flatMap((n) => bySource.get(n) ?? [])}
            onOpen={onOpenSource}
          />
        )}
      </div>
      {cited.length > 0 && (
        <aside aria-label="Sources for this answer" style={{ minHeight: marginHeight }} className="answer-margin relative">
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
    </CitingContext>
  );
}

interface SourceListProps {
  caption: string;
  sources: Source[];
  onOpen: (source: Source) => void;
  className?: string;
}

/**
 * Passages listed under an answer: the cited ones when the margin is too narrow to show them (the class
 * hides the list once the margin appears), or all of them when the answer cites none, so it can still be
 * checked against the files.
 */
function SourceList({ caption, sources, onOpen, className = "" }: SourceListProps) {
  return (
    <div className={`mt-4 border-t border-line pt-3 ${className}`}>
      <p className="text-caption text-muted">{caption}</p>
      <ul className="mt-1.5 flex flex-wrap gap-1.5">
        {sources.map((source) => {
          const where = locationLabel(source);
          return (
            <li key={source.n}>
              <button
                type="button"
                className="inline-flex min-h-11 max-w-72 items-center gap-1.5 rounded-control border border-line bg-paper px-2.5 text-left text-caption hover:border-accent/60 focus-visible:border-accent"
                onClick={() => {
                  onOpen(source);
                }}
              >
                <span className="font-semibold text-accent num">{source.n}</span>
                <span className="min-w-0 truncate text-ink">{source.label}</span>
                {where && <span className="shrink-0 text-muted">{where}</span>}
              </button>
            </li>
          );
        })}
      </ul>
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
