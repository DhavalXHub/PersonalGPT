import { PanelLeft, SlidersHorizontal } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { sendJson } from "../../api/client";
import type { Source, StoredMessage, Transcription } from "../../api/types";
import { IconButton } from "../../components/Button";
import { Notice } from "../../components/Notice";
import { Sheet } from "../../components/Sheet";
import { navigate } from "../../app/route";
import { SourceSheet } from "../answer/SourceSheet";
import { SpeakingBar } from "../voice/SpeakingBar";
import { VoiceContext, useVoice } from "../voice/useVoice";
import { Composer } from "./Composer";
import type { Draft } from "./Composer";
import { ConversationList } from "./ConversationList";
import { ConversationSettings } from "./ConversationSettings";
import { EmptyThread } from "./EmptyThread";
import { Thread } from "./Thread";
import { useConversation, useConversationList, useModels, usePersonas } from "./useAskData";
import { useAttachments } from "./useAttachments";
import { useTurn } from "./useTurn";

const WIDE = "(min-width: 64rem)";

interface AskScreenProps {
  conversationId: string | null;
}

export function AskScreen({ conversationId }: AskScreenProps) {
  const [error, setError] = useState<string | null>(null);
  // Wide windows show the list beside the thread; narrower ones open it over the thread.
  const [listOpen, setListOpen] = useState(() => window.matchMedia(WIDE).matches);
  const [wide, setWide] = useState(() => window.matchMedia(WIDE).matches);
  useEffect(() => {
    // Zooming or resizing moves the list between beside the thread and a dialog over it.
    const query = window.matchMedia(WIDE);
    const follow = () => {
      setWide(query.matches);
      setListOpen(query.matches); // as at the start: beside the thread when wide, closed when narrow
    };
    query.addEventListener("change", follow);
    return () => {
      query.removeEventListener("change", follow);
    };
  }, []);
  const closeListIfNarrow = () => {
    if (!window.matchMedia(WIDE).matches) setListOpen(false);
  };
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [source, setSource] = useState<Source | null>(null);
  const [modelId, setModelId] = useState<string | null>(null);
  const [thinking, setThinking] = useState(false);
  const [newMode, setNewMode] = useState<"chat" | "files">("chat");
  const [draft, setDraft] = useState("");
  const [voiceNotice, setVoiceNotice] = useState<string | null>(null);
  const onError = useCallback((message: string) => {
    setError(message);
  }, []);
  // A spoken question gets a spoken answer: set when one is sent, cleared when its answer is fed in full.
  const speakLive = useRef(false);
  const spokenDraft = useRef(false);
  const sendRef = useRef<(draft: Draft, spoken: boolean) => Promise<void>>(() => Promise.resolve());
  const onHeard = useCallback((result: Transcription) => {
    setError(null);
    if (!result.text) {
      setVoiceNotice(result.notice ?? "No words were recognised.");
      return;
    }
    if (result.notice) {
      // A weaker model heard it: put the words in the box to check before sending.
      setVoiceNotice(result.notice);
      setDraft(result.text);
      spokenDraft.current = true;
      return;
    }
    setVoiceNotice(null);
    void sendRef.current({ text: result.text, imageIds: [], pasted: [] }, true);
  }, []);
  const voice = useVoice({ onError, onHeard });
  const [hideFrom, setHideFrom] = useState<number | null>(null);
  const list = useConversationList(onError);
  const reloadRef = useRef<() => Promise<void>>(() => Promise.resolve());
  const { turn, streaming, announcement, run, stop, dismiss } = useTurn(conversationId, {
    onTitle: () => void list.refresh(),
    onFinished: async () => {
      await Promise.all([reloadRef.current(), list.refresh()]);
      setHideFrom(null);
    },
  });
  const { detail, reload } = useConversation(conversationId, onError, streaming && turn?.cid === conversationId);
  useLayoutEffect(() => {
    reloadRef.current = reload;
  }, [reload]);
  const models = useModels(onError);
  const attachments = useAttachments(conversationId, onError);
  const { personas } = usePersonas(onError);
  const chosenModel = modelId ?? detail?.model_id ?? null;
  const mode = conversationId ? (detail?.mode ?? "chat") : newMode;

  const turnBody = { thinking, model_id: chosenModel, max_tokens: 1024 };

  /** A file dropped before the first message starts the conversation, so it has somewhere to live. */
  const ensureConversation = async (): Promise<string> => {
    if (conversationId) return conversationId;
    const cid = (await list.create({ model_id: chosenModel, mode })).id;
    navigate({ screen: "ask", conversationId: cid });
    return cid;
  };

  const attachFiles = async (files: File[]) => {
    try {
      const cid = await ensureConversation();
      for (const file of files) await attachments.add(cid, file);
    } catch (err) {
      onError(err instanceof Error ? err.message : "The file could not be attached.");
    }
  };

  const send = async (draft: Draft, spoken = false) => {
    setError(null);
    setVoiceNotice(null);
    if ((spoken || spokenDraft.current) && voice.speakReplies) {
      voice.speaker.begin("live");
      speakLive.current = true;
    }
    spokenDraft.current = false;
    try {
      const cid = await ensureConversation();
      await run(cid, "messages", { ...turnBody, text: draft.text, image_ids: draft.imageIds, pasted: draft.pasted }, draft.text, draft.pasted);
    } catch (err) {
      onError(err instanceof Error ? err.message : "The message could not be sent.");
    }
  };

  useLayoutEffect(() => {
    sendRef.current = send;
  });

  // Feed the answer being written to the speaker; whole sentences are read while the rest streams.
  const liveText = useRef("");
  useEffect(() => {
    if (!speakLive.current) return;
    if (turn) liveText.current = turn.text;
    const over = !turn || turn.finished || turn.error !== null || turn.approvals.length > 0;
    voice.speaker.feed(liveText.current, over);
    if (over) {
      voice.speaker.rekey("live", liveText.current);
      speakLive.current = false;
      liveText.current = "";
    }
  }, [turn, voice.speaker]);

  const voiceControls = useMemo(() => ({ speech: voice.speech, speak: voice.speak, stopSpeaking: voice.stopSpeaking }), [voice.speech, voice.speak, voice.stopSpeaking]);

  const edit = (message: StoredMessage, text: string) => {
    if (!conversationId) return;
    setHideFrom(message.position);
    const pasted = message.meta.pasted ?? [];
    void run(conversationId, `messages/${message.id}/edit`, { ...turnBody, text, pasted }, text, pasted);
  };

  const regenerate = () => {
    const last = detail?.messages.findLast((m) => m.role === "assistant");
    if (!conversationId || !last) return;
    setHideFrom(last.position);
    void run(conversationId, "regenerate", turnBody, null);
  };

  const conversationList = (
    <ConversationList
      conversations={list.conversations}
      activeId={conversationId}
      query={list.query}
      onQuery={list.setQuery}
      onNew={() => {
        closeListIfNarrow();
        navigate({ screen: "ask", conversationId: null });
      }}
      onOpen={(id) => {
        closeListIfNarrow();
        navigate({ screen: "ask", conversationId: id });
      }}
      onRename={(id, title) => void list.update(id, { title }).catch((e: unknown) => { onError(String(e)); })}
      onPin={(id, pinned) => void list.update(id, { pinned }).catch((e: unknown) => { onError(String(e)); })}
      onDelete={(id) =>
        void list.destroy(id).then(() => {
          if (id === conversationId) navigate({ screen: "ask", conversationId: null });
        }, (e: unknown) => { onError(String(e)); })
      }
    />
  );

  return (
    <div className="relative flex h-full min-h-0">
      {wide ? (
        listOpen && <aside className="w-72 shrink-0 border-r border-line bg-surface">{conversationList}</aside>
      ) : (
        // Narrow windows (or 200% zoom) open the list as a dialog over the thread: focus moves into it and
        // stays there, Escape closes it, and focus returns to the button (round 4, row 4.19).
        <Sheet open={listOpen} onClose={() => { setListOpen(false); }} title="Conversations" width="max-w-xs" side="left" padded={false}>
          {conversationList}
        </Sheet>
      )}
      <section aria-label="Conversation" className="conversation flex min-w-0 flex-1 flex-col">
        <header className="flex min-h-14 items-center gap-1 border-b border-line px-2">
          <IconButton
            label={listOpen ? "Hide conversations" : "Show conversations"}
            aria-expanded={listOpen}
            onClick={() => {
              setListOpen((open) => !open);
            }}
          >
            <PanelLeft className="size-5" strokeWidth={1.75} />
          </IconButton>
          <h1 className="min-w-0 flex-1 truncate px-2 text-body font-medium">{detail?.title ?? "New conversation"}</h1>
          {detail && (
            <IconButton
              label="Conversation settings"
              onClick={() => {
                setSettingsOpen(true);
              }}
            >
              <SlidersHorizontal className="size-5" strokeWidth={1.75} />
            </IconButton>
          )}
        </header>
        <VoiceContext value={voiceControls}>
        <div className="min-h-0 flex-1 overflow-y-auto">
          {!detail && !turn ? (
            <EmptyThread gpuBusyWith={models.gpu_busy_with} hasModels={models.models.some((m) => m.available)} />
          ) : (
            <Thread
              detail={detail}
              hideFrom={turn ? hideFrom : null}
              turn={turn}
              streaming={streaming}
              announcement={announcement}
              onEdit={edit}
              onRegenerate={regenerate}
              onOpenSource={setSource}
              onDecided={() => void reload()}
              onError={onError}
              onDismissTurn={dismiss}
            />
          )}
        </div>
        </VoiceContext>
        <div className="frame pb-5">
          <div className="lane">
          {error && (
            <div className="mb-3">
              <Notice tone="error" action={<button type="button" className="min-h-11 px-2 text-ui underline" onClick={() => { setError(null); }}>Dismiss</button>}>
                {error}
              </Notice>
            </div>
          )}
          {voice.speechError && (
            <div className="mb-3">
              <Notice tone="error" action={<button type="button" className="min-h-11 px-2 text-ui underline" onClick={voice.clearSpeechError}>Dismiss</button>}>
                {voice.speechError}
              </Notice>
            </div>
          )}
          {voiceNotice && (
            <div className="mb-3">
              <Notice action={<button type="button" className="min-h-11 px-2 text-ui underline" onClick={() => { setVoiceNotice(null); }}>Dismiss</button>}>
                {voiceNotice}
              </Notice>
            </div>
          )}
          <SpeakingBar
            speech={voice.speech}
            speed={voice.speed}
            onSpeed={voice.setSpeed}
            onStop={voice.stopSpeaking}
            onDismissReason={() => {
              voice.speaker.dismissReason();
            }}
          />
          <Composer
            text={draft}
            onTextChange={(text) => {
              setDraft(text);
              if (!text) spokenDraft.current = false;
            }}
            mic={{
              supported: voice.supported,
              state: voice.mic,
              level: voice.micLevel,
              handsFree: voice.handsFree,
              onPress: () => void voice.press(),
              onRelease: () => void voice.release(),
            }}
            streaming={streaming}
            models={models.models}
            modelId={chosenModel}
            onModelChange={(id) => {
              setModelId(id);
              if (conversationId) void list.update(conversationId, { model_id: id });
            }}
            thinking={thinking}
            onThinkingChange={setThinking}
            attachments={attachments.files}
            uploading={attachments.uploading}
            readWhole={attachments.readWhole}
            onAttachFiles={(files) => void attachFiles(files)}
            onRemoveAttachment={(id) => {
              if (conversationId) void attachments.drop(conversationId, id);
            }}
            filesMode={mode === "files"}
            onFilesModeChange={(on) => {
              const next = on ? "files" : "chat";
              if (!conversationId) {
                setNewMode(next);
                return;
              }
              void list.update(conversationId, { mode: next }).then(() => reload(), (e: unknown) => {
                onError(e instanceof Error ? e.message : "The change could not be saved.");
              });
            }}
            onSend={(d) => void send(d)}
            onStop={() => {
              if (conversationId)
                void stop(conversationId).catch(() => {
                  onError("The answer could not be stopped. It ends on its own, or reload the page.");
                });
            }}
            onError={onError}
          />
          </div>
        </div>
      </section>
      {detail && (
        <ConversationSettings
          open={settingsOpen}
          conversation={detail}
          personas={personas}
          onClose={() => {
            setSettingsOpen(false);
          }}
          onSave={(changes) => {
            setSettingsOpen(false);
            void sendJson("PATCH", `/api/conversations/${detail.id}`, changes).then(() => reload(), (e: unknown) => { onError(String(e)); });
          }}
        />
      )}
      <SourceSheet
        source={source}
        onClose={() => {
          setSource(null);
        }}
      />
    </div>
  );
}
