import { ArrowUp, Brain, FolderSearch, ImagePlus, Square, X } from "lucide-react";
import { useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { uploadImage } from "../../api/client";
import type { ModelInfo } from "../../api/types";
import { IconButton } from "../../components/Button";
import { ModelPicker } from "./ModelPicker";

export interface Draft {
  text: string;
  imageIds: string[];
}

interface ComposerProps {
  streaming: boolean;
  models: ModelInfo[];
  modelId: string | null;
  onModelChange: (id: string) => void;
  thinking: boolean;
  onThinkingChange: (on: boolean) => void;
  filesMode: boolean;
  onFilesModeChange: (on: boolean) => void;
  onSend: (draft: Draft) => void;
  onStop: () => void;
  onError: (message: string) => void;
}

export function Composer(props: ComposerProps) {
  const { streaming, models, modelId, thinking, onSend, onStop } = props;
  const [text, setText] = useState("");
  const [images, setImages] = useState<{ id: string; name: string }[]>([]);
  const field = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const model = models.find((m) => m.id === modelId) ?? models.find((m) => m.role === "chat" && m.available);

  const submit = () => {
    if (!text.trim() || streaming) return;
    onSend({ text: text.trim(), imageIds: images.map((i) => i.id) });
    setText("");
    setImages([]);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  const attach = async (files: FileList | null) => {
    for (const file of Array.from(files ?? [])) {
      try {
        const saved = await uploadImage(file);
        setImages((current) => [...current, { id: saved.id, name: file.name }]);
      } catch (error) {
        props.onError(error instanceof Error ? error.message : "The image could not be attached.");
      }
    }
  };

  return (
    <form
      className="rounded-sheet border border-line bg-raised focus-within:border-ink/40"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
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
        {model?.vision && (
          <>
            <IconButton
              label="Attach an image"
              onClick={() => {
                fileInput.current?.click();
              }}
            >
              <ImagePlus className="size-5" strokeWidth={1.75} />
            </IconButton>
            <input
              ref={fileInput}
              type="file"
              accept="image/png,image/jpeg,image/gif,image/webp"
              className="hidden"
              tabIndex={-1}
              aria-hidden
              onChange={(event) => {
                void attach(event.target.files);
                event.target.value = "";
              }}
            />
          </>
        )}
        <div className="ml-auto">
          {streaming ? (
            <IconButton label="Stop answering" onClick={onStop} className="bg-ink text-on-ink hover:bg-ink hover:text-on-ink">
              <Square className="size-4 fill-current" strokeWidth={1.75} />
            </IconButton>
          ) : (
            <IconButton label="Send" type="submit" disabled={!text.trim()} className="bg-ink text-on-ink hover:bg-ink/90 hover:text-on-ink">
              <ArrowUp className="size-5" strokeWidth={2} />
            </IconButton>
          )}
        </div>
      </div>
    </form>
  );
}
