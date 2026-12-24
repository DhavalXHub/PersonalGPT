import { CircleAlert, Info, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";

type Tone = "info" | "warning" | "error";

const ICONS = { info: Info, warning: TriangleAlert, error: CircleAlert } as const;
const TONES: Record<Tone, string> = {
  info: "border-line bg-surface text-ink",
  warning: "border-accent/40 bg-accent-wash text-ink",
  error: "border-danger/40 bg-danger-wash text-ink",
};
const LABELS: Record<Tone, string> = { info: "Note", warning: "Heads up", error: "Error" };

/** A status line that always pairs an icon and a word with its colour. */
export function Notice({ tone = "info", children, action }: { tone?: Tone; children: ReactNode; action?: ReactNode }) {
  const Icon = ICONS[tone];
  return (
    <div role={tone === "error" ? "alert" : "status"} className={`flex items-start gap-3 rounded-control border px-3 py-2.5 text-ui ${TONES[tone]}`}>
      <Icon aria-hidden className={`mt-0.5 size-4 shrink-0 ${tone === "error" ? "text-danger" : tone === "warning" ? "text-accent" : "text-muted"}`} strokeWidth={1.75} />
      <p className="min-w-0 flex-1">
        <span className="sr-only">{LABELS[tone]}: </span>
        {children}
      </p>
      {action}
    </div>
  );
}
