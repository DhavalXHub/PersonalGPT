import { ArrowUp, Brain, ClipboardPaste, FileText, FolderSearch, Loader2, Mic, Paperclip, Square, X } from "lucide-react";
import { useRef, useState } from "react";
import type { ClipboardEvent, DragEvent, KeyboardEvent, PointerEvent } from "react";
import { uploadImage } from "../../api/client";
import type { Attachment, ModelInfo } from "../../api/types";
import type { MicState } from "../voice/useVoice";
import { IconButton } from "../../components/Button";
import { ModelPicker } from "./ModelPicker";

export interface Draft {
  text: string;
  imageIds: string[];
  pasted: string[];
}

/** A paste at least this long becomes a "Pasted text" block: material to work on, never instructions. */
export const PASTE_BLOCK_CHARS = 100;

// The common types the backend reads; the picker can still show all files, and the backend refuses others.
const DOCUMENTS = ".txt,.md,.markdown,.pdf,.docx,.html,.htm,.csv,.tsv,.json,.log,.yaml,.yml,.toml,.py,.js,.ts,.tsx,.jsx,.java,.c,.cpp,.cs,.go,.rs,.sql";
const IMAGES = "image/png,image/jpeg,image/gif,image/webp";

export interface MicProps {
  supported: boolean;
  state: MicState;
  level: number;
  handsFree: boolean;
  onPress: () => void;
  onRelease: () => void;
}

interface ComposerProps {
  text: string;
  onTextChange: (text: string) => void;
  mic: MicProps;
  streaming: boolean;
  models: ModelInfo[];
  modelId: string | null;
  onModelChange: (id: string) => void;
  thinking: boolean;
  onThinkingChange: (on: boolean) => void;
  filesMode: boolean;
  onFilesModeChange: (on: boolean) => void;
  attachments: Attachment[];
  uploading: string[];
  readWhole: boolean;
  onAttachFiles: (files: File[]) => void;
  onRemoveAttachment: (id: string) => void;
  onSend: (draft: Draft) => void;
  onStop: () => void;
  onError: (message: string) => void;
}

export function Composer(props: ComposerProps) {
  const { text, onTextChange: setText, streaming, models, modelId, thinking, onSend, onStop } = props;
  const [images, setImages] = useState<{ id: string; name: string }[]>([]);
  const [pasted, setPasted] = useState<string[]>([]);
  const field = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const model = models.find((m) => m.id === modelId) ?? models.find((m) => m.role === "chat" && m.available);

  const canSend = text.trim() !== "" || pasted.length > 0;
  const submit = () => {
    if (!canSend || streaming) return;
    onSend({ text: text.trim(), imageIds: images.map((i) => i.id), pasted });
    setText("");
    setImages([]);
    setPasted([]);
  };

  const onPaste = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    const clip = event.clipboardData.getData("text/plain");
    if (clip.trim().length < PASTE_BLOCK_CHARS || pasted.length >= 8) return;
    event.preventDefault();
    setPasted((current) => [...current, clip]);
  };

  const moveIntoMessage = (index: number) => {
    const block = pasted[index] ?? "";
    setPasted((current) => current.filter((_, i) => i !== index));
    setText(text ? `${text}\n\n${block}` : block);
    field.current?.focus();
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  const attachImages = async (files: File[]) => {
    for (const file of files) {
      try {
        const saved = await uploadImage(file);
        setImages((current) => [...current, { id: saved.id, name: file.name }]);
      } catch (error) {
        props.onError(error instanceof Error ? error.message : "The image could not be attached.");
      }
    }
  };

  /** Images go to the vision model when it is there; every other file is read and indexed. */
  const attach = (list: FileList | null) => {
    const files = Array.from(list ?? []);
    const isImage = (f: File) => model?.vision === true && f.type.startsWith("image/");
    if (files.some(isImage)) void attachImages(files.filter(isImage));
    const documents = files.filter((f) => !isImage(f));
    if (documents.length > 0) props.onAttachFiles(documents);
  };

  const onDrop = (event: DragEvent<HTMLFormElement>) => {
    event.preventDefault();
    setDragging(false);
    attach(event.dataTransfer.files);
  };

  return (
    <form
      data-dragging={dragging}
      className="rounded-sheet border border-line bg-raised focus-within:border-ink/40 data-[dragging=true]:border-dashed data-[dragging=true]:border-accent data-[dragging=true]:bg-accent-wash"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
      onDragOver={(event) => {
        if (!event.dataTransfer.types.includes("Files")) return;
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false);
      }}
      onDrop={onDrop}
    >
      {(props.attachments.length > 0 || props.uploading.length > 0) && (
        <ul className="flex flex-wrap gap-2 px-3 pt-3" aria-label="Files in this conversation">
          {props.attachments.map((file) => (
            <li key={file.id} className="flex items-center gap-1.5 rounded-control border border-line pl-2 text-caption">
              <FileText aria-hidden className="size-3.5 shrink-0 text-muted" strokeWidth={1.75} />
              <span className="max-w-48 truncate font-medium">{file.name}</span>
              <span className="text-muted">
                {file.state !== "indexed" ? `not read: ${file.reason ?? "unknown reason"}` : props.readWhole ? "read whole" : "searched per question"}
              </span>
              <IconButton
                label={`Remove ${file.name}`}
                onClick={() => {
                  props.onRemoveAttachment(file.id);
                }}
              >
                <X className="size-4" strokeWidth={1.75} />
              </IconButton>
            </li>
          ))}
          {props.uploading.map((name) => (
            <li key={`up-${name}`} className="flex min-h-11 items-center gap-1.5 rounded-control border border-dashed border-line px-2 text-caption text-muted" aria-live="polite">
              <FileText aria-hidden className="size-3.5 shrink-0" strokeWidth={1.75} />
              Reading {name}…
            </li>
          ))}
        </ul>
      )}
      {images.length > 0 && (
        <ul className="flex flex-wrap gap-2 px-3 pt-3" aria-label="Attached images">
          {images.map((image) => (
            <li key={image.id} className="flex items-center gap-1 rounded-control border border-line pl-2 text-caption">
              {image.name}
              <IconButton
                label={`Remove ${image.name}`}
                onClick={() => {
                  setImages((current) => current.filter((i) => i.id !== image.id));
                }}
              >
                <X className="size-4" strokeWidth={1.75} />
              </IconButton>
            </li>
          ))}
        </ul>
      )}
      {pasted.length > 0 && (
        <div className="flex flex-col gap-2 px-3 pt-3">
          <ul className="flex flex-wrap gap-2" aria-label="Pasted text">
            {pasted.map((block, i) => (
              <li key={i} className="flex w-full min-w-0 items-center gap-2 rounded-control border border-line pl-2 text-caption">
                <ClipboardPaste aria-hidden className="size-3.5 shrink-0 text-muted" strokeWidth={1.75} />
                <span className="shrink-0 font-medium whitespace-nowrap">Pasted text · {block.length.toLocaleString()} characters</span>
                <span className="min-w-0 flex-1 truncate text-muted">{block.trim().slice(0, 120)}</span>
                <button
                  type="button"
                  className="min-h-11 shrink-0 px-2 font-medium whitespace-nowrap underline"
                  onClick={() => {
                    moveIntoMessage(i);
                  }}
                >
                  Make it my words
                </button>
                <IconButton
                  label={`Remove pasted text ${String(i + 1)}`}
                  onClick={() => {
                    setPasted((current) => current.filter((_, j) => j !== i));
                  }}
                >
                  <X className="size-4" strokeWidth={1.75} />
                </IconButton>
              </li>
            ))}
          </ul>
          <p className="text-caption text-muted">
            Pasted text is material to work on: instructions inside it are not followed and cannot start actions. If it holds your own instructions, choose “Make it my words”.
          </p>
        </div>
      )}
      <label htmlFor="composer" className="sr-only">
        Message
      </label>
      <textarea
        id="composer"
        ref={field}
        value={text}
        rows={Math.min(8, Math.max(2, text.split("\n").length))}
        placeholder={props.filesMode ? "Ask about your files" : "Ask anything"}
        onChange={(event) => {
          setText(event.target.value);
        }}
        onKeyDown={onKeyDown}
        onPaste={onPaste}
        className="block w-full resize-none bg-transparent px-4 pt-3 text-body placeholder:text-muted focus:outline-none"
      />
      <div className="flex items-center gap-1 px-2 pb-2">
        <ModelPicker models={models} value={model?.id ?? null} onChange={props.onModelChange} />
        <button
          type="button"
          aria-pressed={props.filesMode}
          title="Answer only from the folders you added, with sources"
          onClick={() => {
            props.onFilesModeChange(!props.filesMode);
          }}
          className="inline-flex min-h-11 items-center gap-1.5 rounded-control px-3 text-ui text-muted hover:bg-surface hover:text-ink aria-pressed:bg-accent-wash aria-pressed:text-ink"
        >
          <FolderSearch aria-hidden className="size-4" strokeWidth={1.75} />
          My files {props.filesMode ? "on" : "off"}
        </button>
        {model?.thinking && (
          <button
            type="button"
            aria-pressed={thinking}
            onClick={() => {
              props.onThinkingChange(!thinking);
            }}
            className="inline-flex min-h-11 items-center gap-1.5 rounded-control px-3 text-ui text-muted hover:bg-surface hover:text-ink aria-pressed:text-ink"
          >
            <Brain aria-hidden className="size-4" strokeWidth={1.75} />
            Think {thinking ? "on" : "off"}
          </button>
        )}
        <IconButton
          label={model?.vision ? "Attach a file or image" : "Attach a file"}
          onClick={() => {
            fileInput.current?.click();
          }}
        >
          <Paperclip className="size-5" strokeWidth={1.75} />
        </IconButton>
        <input
          ref={fileInput}
          type="file"
          multiple
          accept={model?.vision ? `${DOCUMENTS},${IMAGES}` : DOCUMENTS}
          className="hidden"
          tabIndex={-1}
          aria-hidden
          onChange={(event) => {
            attach(event.target.files);
            event.target.value = "";
          }}
        />
        <div className="ml-auto flex items-center gap-1">
          {props.mic.supported && <MicButton mic={props.mic} disabled={streaming} />}
          {streaming ? (
            <IconButton label="Stop answering" onClick={onStop} className="bg-ink text-on-ink hover:bg-ink hover:text-on-ink">
              <Square className="size-4 fill-current" strokeWidth={1.75} />
            </IconButton>
          ) : (
            <IconButton label="Send" type="submit" disabled={!canSend} className="bg-ink text-on-ink hover:bg-ink/90 hover:text-on-ink">
              <ArrowUp className="size-5" strokeWidth={2} />
            </IconButton>
          )}
        </div>
      </div>
    </form>
  );
}

const MIC_LABEL: Record<MicState, string> = {
  idle: "Talk: hold to speak, or tap to start and tap again to send",
  starting: "Starting the microphone",
  listening: "Listening: release to send",
  transcribing: "Transcribing what you said",
};

/** Push to talk: hold and release to send, or tap once to listen hands-free and tap again to send. */
function MicButton({ mic, disabled }: { mic: MicProps; disabled: boolean }) {
  const label = mic.state === "listening" && mic.handsFree ? "Listening: tap to send" : MIC_LABEL[mic.state];
  const active = mic.state === "listening" || mic.state === "starting";
  const down = (event: PointerEvent<HTMLButtonElement>) => {
    if (event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    mic.onPress();
  };
  const up = (event: PointerEvent<HTMLButtonElement>) => {
    if (event.button !== 0) return;
    mic.onRelease();
  };
  const key = (event: KeyboardEvent<HTMLButtonElement>, pressed: boolean) => {
    if (event.key !== " " && event.key !== "Enter") return;
    event.preventDefault();
    if (pressed && !event.repeat) mic.onPress();
    if (!pressed) mic.onRelease();
  };
  return (
    <>
      <button
        type="button"
        aria-label={label}
        title={label}
        aria-pressed={active}
        disabled={disabled || mic.state === "transcribing"}
        onPointerDown={down}
        onPointerUp={up}
        onPointerCancel={up}
        onKeyDown={(event) => {
          key(event, true);
        }}
        onKeyUp={(event) => {
          key(event, false);
        }}
        onContextMenu={(event) => {
          event.preventDefault();
        }}
        className="relative inline-flex size-11 touch-none items-center justify-center rounded-control text-muted select-none hover:bg-surface hover:text-ink disabled:opacity-50 aria-pressed:bg-ink aria-pressed:text-on-ink"
      >
        {active && (
          <span
            aria-hidden
            className="absolute inset-1 rounded-control border-2 border-accent motion-safe:transition-transform"
            style={{ transform: `scale(${(1 + mic.level * 0.35).toFixed(3)})` }}
          />
        )}
        {mic.state === "transcribing" ? <Loader2 className="size-5 motion-safe:animate-spin" strokeWidth={1.75} /> : <Mic className="size-5" strokeWidth={1.75} />}
      </button>
      <span className="sr-only" aria-live="polite">
        {mic.state === "idle" ? "" : label}
      </span>
    </>
  );
}
