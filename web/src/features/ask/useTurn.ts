import { useCallback, useEffect, useLayoutEffect, useReducer, useRef, useState } from "react";
import { sendJson, streamEvents } from "../../api/client";
import type { ChatEvent, MemoryUsed, MessageMeta, PendingAction, Source } from "../../api/types";

export interface ToolRun {
  name: string;
  status: "ok" | "error" | "unknown" | "refused";
  result?: string;
  error?: string;
}

export interface LiveTurn {
  cid: string;
  userText: string | null;
  userPasted: string[];
  model: { id: string; label: string; device: "gpu" | "cpu" } | null;
  text: string;
  thinking: string;
  notices: string[];
  sources: Source[];
  memories: MemoryUsed[];
  tools: ToolRun[];
  approvals: PendingAction[];
  summarised: number | null;
  error: string | null;
  finished: boolean;
  stopped: boolean;
  meta: MessageMeta | null;
  startedAt: number;
  firstTokenAt: number | null;
  /** Ids of the messages the server saved for this turn: once they are loaded, the live copy goes. */
  savedIds: string[];
}

type Action = { type: "begin"; cid: string; userText: string | null; userPasted: string[] } | { type: "event"; event: ChatEvent } | { type: "fail"; message: string } | { type: "clear" };

function fresh(cid: string, userText: string | null, userPasted: string[] = []): LiveTurn {
  return {
    cid,
    userText,
    userPasted,
    model: null,
    text: "",
    thinking: "",
    notices: [],
    sources: [],
    memories: [],
    tools: [],
    approvals: [],
    summarised: null,
    error: null,
    finished: false,
    stopped: false,
    meta: null,
    startedAt: performance.now(),
    firstTokenAt: null,
    savedIds: [],
  };
}

function fold(turn: LiveTurn, event: ChatEvent): LiveTurn {
  switch (event.type) {
    case "start":
      return {
        ...turn,
        model: { id: event.model, label: event.label, device: event.device },
        savedIds: event.user_message_id ? [...turn.savedIds, event.user_message_id] : turn.savedIds,
      };
    case "notice":
      return { ...turn, notices: [...turn.notices, event.message] };
    case "summarised":
      return { ...turn, summarised: event.messages };
    case "thinking":
      return { ...turn, thinking: turn.thinking + event.text, firstTokenAt: turn.firstTokenAt ?? performance.now() };
    case "text":
      return { ...turn, text: turn.text + event.text, firstTokenAt: turn.firstTokenAt ?? performance.now() };
    case "tool":
      return { ...turn, tools: [...turn.tools, { name: event.name, status: event.status, ...(event.result === undefined ? {} : { result: event.result }), ...(event.error === undefined ? {} : { error: event.error }) }] };
    case "approval":
      return { ...turn, approvals: [...turn.approvals, event.action] };
    case "sources":
      return { ...turn, sources: event.sources };
    case "memories":
      return { ...turn, memories: event.memories };
    case "memory_saved":
      return turn; // the saved memory arrives again in the final meta
    case "error":
      return { ...turn, error: event.message };
    case "done":
      return {
        ...turn,
        finished: true,
        stopped: event.stopped,
        meta: event.meta,
        savedIds: event.message_id ? [...turn.savedIds, event.message_id] : turn.savedIds,
      };
    case "title":
      return turn;
  }
}

function reducer(turn: LiveTurn | null, action: Action): LiveTurn | null {
  switch (action.type) {
    case "begin":
      return fresh(action.cid, action.userText, action.userPasted);
    case "clear":
      return null;
    case "fail":
      return turn ? { ...turn, error: action.message, finished: true } : null;
    case "event":
      return turn ? fold(turn, action.event) : turn;
  }
}

interface TurnCallbacks {
  onTitle: (title: string) => void;
  onFinished: () => Promise<void>;
}

/** One streamed answer at a time for the open conversation. */
export function useTurn(conversationId: string | null, callbacks: TurnCallbacks) {
  const [turn, dispatch] = useReducer(reducer, null);
  // Read out by a live region that stays mounted, so it is announced even after the turn is cleared.
  const [announcement, setAnnouncement] = useState("");
  const abort = useRef<AbortController | null>(null);
  const running = useRef<string | null>(null);
  const latest = useRef(callbacks);
  useLayoutEffect(() => {
    latest.current = callbacks;
  });

  // Opening another conversation abandons the answer in progress. A turn that just created
  // this conversation (and so changed the route) keeps going.
  useEffect(() => {
    if (running.current !== null && running.current !== conversationId) {
      abort.current?.abort();
      running.current = null;
      dispatch({ type: "clear" });
    }
  }, [conversationId]);

  useEffect(() => {
    return () => {
      abort.current?.abort();
    };
  }, []);

  const run = useCallback(async (cid: string, path: string, body: unknown, userText: string | null, userPasted: string[] = []) => {
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    running.current = cid;
    dispatch({ type: "begin", cid, userText, userPasted });
    setAnnouncement("");
    let failed = false;
    try {
      for await (const event of streamEvents(`/api/conversations/${cid}/${path}`, body, controller.signal)) {
        if (event.type === "title") latest.current.onTitle(event.title);
        if (event.type === "error") failed = true;
        if (event.type === "done" && !failed) setAnnouncement(event.stopped ? "Answer stopped." : "Answer finished.");
        dispatch({ type: "event", event });
      }
      await latest.current.onFinished();
      // A failed turn stays on screen until the user dismisses it; a finished one is now saved.
      if (!controller.signal.aborted && !failed) {
        running.current = null;
        dispatch({ type: "clear" });
      }
    } catch (error) {
      if (controller.signal.aborted) return;
      dispatch({ type: "fail", message: error instanceof Error ? error.message : "The answer stopped unexpectedly." });
    }
  }, []);

  const stop = useCallback(async (cid: string) => {
    await sendJson("POST", `/api/conversations/${cid}/stop`, {});
  }, []);

  const dismiss = useCallback(() => {
    running.current = null;
    dispatch({ type: "clear" });
  }, []);

  return { turn, streaming: turn !== null && !turn.finished, announcement, run, stop, dismiss };
}
