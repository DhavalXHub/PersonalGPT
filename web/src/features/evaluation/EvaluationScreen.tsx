import { ChevronRight } from "lucide-react";
import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { getJson } from "../../api/client";
import type { EvaluationPage } from "../../api/types";
import { Notice } from "../../components/Notice";

/** The latest section 10 results, each with its date and the commands that produce it (must-have 12). */
export function EvaluationScreen() {
  const [page, setPage] = useState<EvaluationPage | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    getJson<EvaluationPage>("/api/evaluations").then(setPage, (e: unknown) => {
      setError(e instanceof Error ? e.message : "The results could not be loaded.");
    });
  }, []);

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-3xl flex-col gap-10 px-6 py-10">
        <header>
          <h1 className="text-h1 font-semibold">Evaluation</h1>
          <p className="mt-2 max-w-[62ch] text-body text-muted">
            Every number below is read from a result file on this computer that an evaluation script wrote. To run them all again, use{" "}
            <span className="font-mono text-caption">{page?.command ?? "scripts\\eval.ps1"}</span>; it takes hours and needs the GPU.
          </p>
        </header>
        {error && <Notice tone="error">{error}</Notice>}
        {!page && !error && <p className="text-ui text-muted">Reading the result files…</p>}
        {page?.sections.map((section, i) => (
          <section key={section.title} aria-labelledby={`eval-${String(i)}`} className="border-t border-line pt-6">
            <h2 id={`eval-${String(i)}`} className="text-h3 font-semibold">
              {section.title}
            </h2>
            {section.updated !== null && <p className="mt-1 text-ui text-muted num">Results from {new Date(section.updated * 1000).toLocaleString()}.</p>}
            <div className="prose-answer mt-3 overflow-x-auto">
              <ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml>
                {section.markdown}
              </ReactMarkdown>
            </div>
            <details className="group mt-3 text-ui">
              <summary className="inline-flex min-h-11 cursor-pointer list-none items-center gap-1 text-muted hover:text-ink [&::-webkit-details-marker]:hidden">
                <ChevronRight aria-hidden className="size-4 shrink-0 transition-transform group-open:rotate-90" strokeWidth={1.75} />
                {section.commands.length === 1 ? "The command that produces it" : "The commands that produce it"}
              </summary>
              <ul className="mt-1 flex flex-col gap-1">
                {section.commands.map((command) => (
                  <li key={command} className="font-mono text-caption break-all">
                    {command}
                  </li>
                ))}
              </ul>
            </details>
          </section>
        ))}
      </div>
    </div>
  );
}
