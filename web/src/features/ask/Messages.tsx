import { Check, ChevronRight, ClipboardPaste, Copy, Pencil, RotateCcw, Square, Volume2, Wrench } from "lucide-react";
import { use, useState } from "react";
import { remove } from "../../api/client";
import type { Memory, MessageMeta, Source, StoredMessage } from "../../api/types";
import { Button, IconButton } from "../../components/Button";
import { Notice } from "../../components/Notice";
import { Answer } from "../answer/Answer";
import { VoiceContext } from "../voice/useVoice";

export function UserMessage({ message, onEdit, disabled }: { message: StoredMessage; onEdit: (text: string) => void; disabled: boolean }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(message.content);
  if (editing) {
    return (
      <form
        className="ml-auto flex max-w-[68ch] flex-col gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          setEditing(false);
          onEdit(draft);
        }}
      >
        <label className="sr-only" htmlFor={`edit-${message.id}`}>
          Edit your message
        </label>
        <textarea
          id={`edit-${message.id}`}
          value={draft}
          rows={Math.min(10, draft.split("\n").length + 1)}
          onChange={(event) => {
            setDraft(event.target.value);
          }}
          className="w-full resize-y rounded-control border border-line bg-raised px-3 py-2 text-body"
        />
        <div className="flex justify-end gap-2">
          <Button
            variant="quiet"
            onClick={() => {
              setEditing(false);
              setDraft(message.content);
            }}
          >
            Cancel
          </Button>
          <Button variant="primary" type="submit" disabled={!draft.trim() && !message.meta.pasted?.length}>
            Send edited
          </Button>
        </div>
      </form>
    );
  }
  return (
    <div className="lane group flex justify-end gap-1">
      <IconButton label="Edit and resend" disabled={disabled} className="opacity-0 group-focus-within:opacity-100 group-hover:opacity-100" onClick={() => { setEditing(true); }}>
        <Pencil className="size-4" strokeWidth={1.75} />
      </IconButton>
      <div className="flex max-w-[85%] flex-col items-end gap-2">
        {message.meta.pasted?.map((text, i) => (
          <PastedBlock key={i} text={text} />
        ))}
        {message.content && <p className="rounded-sheet bg-surface px-4 py-2.5 text-body whitespace-pre-wrap">{message.content}</p>}
      </div>
    </div>
  );
}

/** A long paste, folded: it was sent as material to work on, apart from the typed message. */
export function PastedBlock({ text }: { text: string }) {
  return (
    <details className="w-full max-w-[68ch] rounded-sheet border border-line bg-raised text-ui">
      <summary className="flex min-h-11 cursor-pointer items-center gap-2 px-4 py-2 text-muted">
        <ClipboardPaste aria-hidden className="size-4 shrink-0" strokeWidth={1.75} />
        <span>Pasted text · {text.length.toLocaleString()} characters</span>
      </summary>
      <p className="max-h-72 overflow-y-auto border-t border-line px-4 py-3 text-body whitespace-pre-wrap" tabIndex={0} role="region" aria-label="Pasted text">
        {text}
      </p>
    </details>
  );
}

interface AssistantProps {
  text: string;
  thinking: string;
  meta: MessageMeta;
  streaming: boolean;
  onOpenSource: (source: Source) => void;
  onRegenerate?: (() => void) | undefined;
}

export function AssistantMessage({ text, thinking, meta, streaming, onOpenSource, onRegenerate }: AssistantProps) {
  return (
    <div className="message flex flex-col gap-3">
      {meta.notices?.map((notice) => <Notice key={notice}>{notice}</Notice>)}
      {meta.summarised ? <Notice>Older messages were summarised to fit the model's context. The summary is used instead of {meta.summarised} earlier messages.</Notice> : null}
      {thinking && <Thinking text={thinking} streaming={streaming && !text} />}
      {meta.tools?.map((tool, i) => <ToolLine key={i} name={tool.name} status={tool.status} detail={tool.result ?? tool.error ?? tool.summary} />)}
      {text && <Answer text={text} sources={meta.sources ?? []} onOpenSource={onOpenSource} />}
      {meta.memory_saved && !streaming && <SavedMemory memory={meta.memory_saved} />}
      {meta.memories && meta.memories.length > 0 && (
        <details className="text-ui text-muted">
          <summary className="cursor-pointer">Used {meta.memories.length === 1 ? "1 memory" : `${meta.memories.length} memories`}</summary>
          <ul className="mt-1 list-disc pl-5">
            {meta.memories.map((m) => <li key={m.id}>{m.text}</li>)}
          </ul>
        </details>
      )}
      {!streaming && <MessageFooter text={text} meta={meta} onRegenerate={onRegenerate} />}
    </div>
  );
}

/** Undo for a fact stored because the message began with "remember". */
function SavedMemory({ memory }: { memory: Memory }) {
  const [state, setState] = useState<"saved" | "undone" | "failed">("saved");
  if (state === "undone") return <p className="text-ui text-muted">Removed from memory.</p>;
  return (
    <p className="flex flex-wrap items-center gap-x-2 text-ui text-muted">
      {state === "failed" ? "It could not be removed here. Delete it on the Memory page." : "Saved to memory."}
      <button
        type="button"
        className="min-h-11 font-medium text-ink underline"
        onClick={() => {
          remove(`/api/memories/${memory.id}`).then(() => {
            setState("undone");
          }, () => {
            setState("failed");
          });
        }}
      >
        Undo
      </button>
      <a href="#/memory" className="inline-flex min-h-11 items-center underline">
        Open Memory
      </a>
    </p>
  );
}

function Thinking({ text, streaming }: { text: string; streaming: boolean }) {
  return (
    <details className="group rounded-control border border-line text-ui" open={streaming}>
      <summary className="flex min-h-11 cursor-pointer list-none items-center gap-2 px-3 text-muted">
        <ChevronRight aria-hidden className="size-4 transition-transform group-open:rotate-90" strokeWidth={1.75} />
        {streaming ? "Thinking…" : "Reasoning"}
      </summary>
      <p className="border-t border-line px-3 py-2 whitespace-pre-wrap text-muted">{text}</p>
    </details>
  );
}

function ToolLine({ name, status, detail }: { name: string; status: string; detail: string | undefined }) {
  const word = status === "ok" ? "Used" : status === "approval" ? "Asked to use" : status === "refused" ? "Refused" : "Could not use";
  return (
    <p className="flex items-start gap-2 text-ui text-muted">
      <Wrench aria-hidden className="mt-0.5 size-4 shrink-0" strokeWidth={1.75} />
      <span>
        {word} <span className="font-medium text-ink">{name.replaceAll("_", " ")}</span>
        {detail ? <>: {detail}</> : null}
      </span>
    </p>
  );
}

function MessageFooter({ text, meta, onRegenerate }: { text: string; meta: MessageMeta; onRegenerate?: (() => void) | undefined }) {
  const [copied, setCopied] = useState(false);
  const voice = use(VoiceContext);
  const reading = voice?.speech.speaking === true && voice.speech.key === text;
  const stats = meta.stats;
  const parts = [
    meta.model ? `${meta.model_label ?? meta.model} on the ${meta.device === "gpu" ? "GPU" : "CPU"}` : null,
    stats?.tokens_per_s ? `${stats.tokens_per_s.toFixed(1)} tokens/s` : null,
    stats?.ttft_s ? `first word after ${stats.ttft_s.toFixed(2)} s` : null,
    meta.stopped ? "stopped" : stats?.finish === "length" ? "cut off at the length limit" : null,
  ].filter(Boolean);
  return (
    <div className="-ml-3 flex flex-wrap items-center gap-x-1 text-caption text-muted">
      {text && (
        <IconButton
          label={copied ? "Copied" : "Copy answer"}
          onClick={() => {
            void navigator.clipboard.writeText(text).then(() => {
              setCopied(true);
              window.setTimeout(() => {
                setCopied(false);
              }, 1500);
            });
          }}
        >
          {copied ? <Check className="size-4" strokeWidth={1.75} /> : <Copy className="size-4" strokeWidth={1.75} />}
        </IconButton>
      )}
      {text && voice && (
        <IconButton
          label={reading ? "Stop reading aloud" : "Read aloud"}
          onClick={() => {
            if (reading) voice.stopSpeaking();
            else voice.speak(text, text);
          }}
        >
          {reading ? <Square className="size-4" strokeWidth={1.75} /> : <Volume2 className="size-4" strokeWidth={1.75} />}
        </IconButton>
      )}
      {onRegenerate && (
        <IconButton label="Answer again" onClick={onRegenerate}>
          <RotateCcw className="size-4" strokeWidth={1.75} />
        </IconButton>
      )}
      <span className="num">{parts.join(" · ")}</span>
    </div>
  );
}
