import { useEffect, useRef, useState } from "react";
import type { ConversationDetail, MessageMeta, Source, StoredMessage } from "../../api/types";
import { Button } from "../../components/Button";
import { Notice } from "../../components/Notice";
import { ApprovalRequest } from "./ApprovalRequest";
import { AssistantMessage, PastedBlock, UserMessage } from "./Messages";
import type { LiveTurn } from "./useTurn";

interface ThreadProps {
  detail: ConversationDetail | null;
  /** While an edited or regenerated answer streams, older messages from this position are hidden. */
  hideFrom: number | null;
  turn: LiveTurn | null;
  streaming: boolean;
  announcement: string;
  onEdit: (message: StoredMessage, text: string) => void;
  onRegenerate: () => void;
  onOpenSource: (source: Source) => void;
  onDecided: () => void;
  onError: (message: string) => void;
  onDismissTurn: () => void;
}

const SLOW_AFTER_MS = 2500;

function liveMeta(turn: LiveTurn): MessageMeta {
  return {
    ...(turn.model ? { model: turn.model.id, model_label: turn.model.label, device: turn.model.device } : {}),
    notices: turn.notices,
    sources: turn.sources,
    memories: turn.memories,
    tools: turn.tools,
    ...(turn.summarised ? { summarised: turn.summarised } : {}),
    ...(turn.meta ?? {}),
  };
}

export function Thread({ detail, hideFrom, turn, streaming, announcement, onEdit, onRegenerate, onOpenSource, onDecided, onError, onDismissTurn }: ThreadProps) {
  const end = useRef<HTMLDivElement>(null);
  const messages = (detail?.messages ?? []).filter(
    (m) => (m.role === "user" || m.role === "assistant") && (hideFrom === null || m.position < hideFrom),
  );
  const lastAssistant = messages.findLast((m) => m.role === "assistant");
  // Once the reloaded conversation holds what this turn saved, the stored copy replaces the live one.
  const settled = turn !== null && turn.finished && !turn.error && turn.savedIds.some((id) => messages.some((m) => m.id === id));

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [messages.length, turn?.userText]);

  return (
    <div className="frame flex flex-col gap-8 py-8">
      {messages.map((m) =>
        m.role === "user" ? (
          <UserMessage
            key={m.id}
            message={m}
            disabled={streaming}
            onEdit={(text) => {
              onEdit(m, text);
            }}
          />
        ) : (
          <AssistantMessage
            key={m.id}
            text={m.content}
            thinking={m.thinking}
            meta={m.meta}
            streaming={false}
            onOpenSource={onOpenSource}
            onRegenerate={m.id === lastAssistant?.id && !streaming && !turn ? onRegenerate : undefined}
          />
        ),
      )}
      {detail?.pending_actions.map((action) => <ApprovalRequest key={action.id} action={action} onDecided={onDecided} onError={onError} />)}
      {turn && !settled && <LiveAnswer turn={turn} onOpenSource={onOpenSource} onDismiss={onDismissTurn} />}
      <p className="sr-only" role="status">
        {announcement}
      </p>
      <div ref={end} />
    </div>
  );
}

function LiveAnswer({ turn, onOpenSource, onDismiss }: { turn: LiveTurn; onOpenSource: (source: Source) => void; onDismiss: () => void }) {
  const waiting = !turn.finished && !turn.text && !turn.thinking;
  const elapsed = useElapsed(waiting ? turn.startedAt : null);
  return (
    <>
      {(turn.userText || turn.userPasted.length > 0) && (
        <div className="lane flex flex-col items-end gap-2">
          {turn.userPasted.map((text, i) => (
            <PastedBlock key={i} text={text} />
          ))}
          {turn.userText && <p className="max-w-[85%] rounded-sheet bg-surface px-4 py-2.5 text-body whitespace-pre-wrap">{turn.userText}</p>}
        </div>
      )}
      <div aria-live="off">
        <AssistantMessage text={turn.text} thinking={turn.thinking} meta={liveMeta(turn)} streaming={!turn.finished} onOpenSource={onOpenSource} />
      </div>
      {waiting && (
        <p className="lane text-ui text-muted num" role="status">
          {turn.model ? `${turn.model.label} is reading the conversation` : "Loading the model"}
          {elapsed >= SLOW_AFTER_MS ? ` · ${Math.round(elapsed / 1000)} s` : ""}
        </p>
      )}
      {turn.error && (
        <div className="lane">
          <Notice tone="error" action={<Button variant="quiet" onClick={onDismiss}>Dismiss</Button>}>
            {turn.error}
          </Notice>
        </div>
      )}
    </>
  );
}

function useElapsed(since: number | null): number {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    if (since === null) return;
    const timer = window.setInterval(() => {
      setNow(performance.now());
    }, 500);
    return () => {
      window.clearInterval(timer);
    };
  }, [since]);
  return since === null ? 0 : now - since;
}
