export interface Conversation {
  id: string;
  title: string;
  persona_id: string | null;
  system_prompt: string;
  model_id: string | null;
  mode: "chat" | "files";
  pinned: boolean;
  summary: string;
  summary_upto: number;
  created: number;
  updated: number;
}

export interface Source {
  n: number;
  chunk_id: number;
  path: string;
  label: string;
  page: number | null;
  heading: string | null;
  text: string;
}

export interface TurnStats {
  prompt_tokens?: number;
  completion_tokens?: number;
  ttft_s?: number | null;
  tokens_per_s?: number | null;
  finish?: string;
}

export interface MessageMeta {
  model?: string;
  model_label?: string;
  device?: "gpu" | "cpu";
  stats?: TurnStats;
  stopped?: boolean;
  sources?: Source[];
  memories?: MemoryUsed[];
  notices?: string[];
  summarised?: number;
  tools?: SavedToolRun[];
  not_in_files?: boolean;
  memory_saved?: Memory;
  /** A memory kept before that the saved one may replace: the person decides whether to delete it. */
  memory_older?: Memory;
  /** Memories matching "Forget …": nothing is deleted until the person chooses Delete on one. */
  forget_candidates?: Memory[];
  /** "What do you remember about me?": how many memories the answer lists. */
  memory_list?: number;
  /** Long pastes sent with the message: shown apart, and given to the model as data. */
  pasted?: string[];
}

export interface SavedToolRun {
  name: string;
  status: "ok" | "error" | "unknown" | "approval" | "refused";
  result?: string;
  error?: string;
  summary?: string;
  action_id?: string;
}

export interface MemoryUsed {
  id: string;
  text: string;
}

export interface Memory extends MemoryUsed {
  origin: "user" | "approved";
  created: number;
  updated: number;
}

export interface Folder {
  id: string;
  path: string;
  demo: boolean;
  added: number;
  scanned: number | null;
  state: "new" | "indexing" | "ready" | "error";
  message: string | null;
  indexed_files: number;
  error_files: number;
  skipped_files: number;
  passages: number;
}

export interface Attachment {
  id: string;
  folder_id: string;
  path: string;
  name: string;
  state: "indexed" | "error" | "skipped";
  reason: string | null;
  size: number;
  chars: number;
  passages: number;
}

export interface AttachmentList {
  files: Attachment[];
  read_whole: boolean;
  inline_chars: number;
}

export interface FolderProblem {
  path: string;
  state: "error" | "skipped";
  reason: string | null;
}

export interface Passage {
  chunk_id: number;
  path: string;
  label: string;
  folder: string;
  page: number | null;
  heading: string | null;
  section_text: string;
  start: number;
  end: number;
}

export interface SearchResponse {
  found: boolean;
  best: number | null;
  hits: Source[];
}

export interface StoredMessage {
  id: string;
  position: number;
  role: "user" | "assistant" | "tool" | "system";
  content: string;
  thinking: string;
  meta: MessageMeta;
  created: number;
}

export interface PendingAction {
  id: string;
  kind: string;
  arguments: Record<string, unknown>;
  summary: string;
  status: "pending" | "approved" | "declined";
  conversation_id: string | null;
  result?: string | null;
}

export interface ConversationDetail extends Conversation {
  messages: StoredMessage[];
  pending_actions: PendingAction[];
}

export interface ModelInfo {
  id: string;
  label: string;
  kind: "llama.cpp" | "forge";
  role: "chat" | "small";
  available: boolean;
  thinking: boolean;
  vision: boolean;
  tools: boolean;
}

export interface ModelsResponse {
  models: ModelInfo[];
  loaded: { id: string; device: string }[];
  gpu_busy_with: string | null;
}

export interface Persona {
  id: string;
  name: string;
  system_prompt: string;
}

export interface Resources {
  gpu: { used_mib: number; total_mib: number; temp_c: number; util_pct: number | null } | null;
  gpu_busy_with: string | null;
  loaded: { id: string; device: string }[];
  ram: { app_gb: number; free_gb: number };
  drives: Record<string, { free_gb: number; total_gb: number }>;
}

export type ChatEvent =
  | { type: "start"; model: string; label: string; device: "gpu" | "cpu"; user_message_id: string | null }
  | { type: "notice"; message: string }
  | { type: "summarised"; upto: number; messages: number }
  | { type: "thinking"; text: string }
  | { type: "text"; text: string }
  | { type: "tool"; name: string; status: "ok" | "error" | "unknown" | "refused"; arguments?: unknown; result?: string; error?: string }
  | { type: "approval"; action: PendingAction }
  | { type: "sources"; sources: Source[] }
  | { type: "memories"; memories: MemoryUsed[] }
  | { type: "memory_saved"; memory: Memory }
  | { type: "title"; title: string }
  | { type: "done"; stopped: boolean; meta: MessageMeta; message_id: string | null }
  | { type: "error"; message: string };

export interface Settings {
  theme: "system" | "light" | "dark" | null;
  speech_rate: number | null;
  voice: string | null;
  speech_language: string | null;
  speak_replies: boolean | null;
  style_adapter: boolean | null;
}

/** The last style-tuning run. "left off" means it did not beat the untuned model. */
export type StyleStatus =
  | { state: "none" }
  | {
      state: "on" | "switched off" | "left off";
      model: string;
      label: string;
      reason: string | null;
      trained_at: number | null;
      train_passages: number | null;
      style_distance?: [number | null, number | null];
      tests?: Record<string, [number, number]>;
    };

export interface SpeechOptions {
  voices: string[];
  default: string;
  languages: { code: string; name: string }[];
}

export interface Transcription {
  text: string;
  language?: string | null;
  audio_s?: number;
  model?: string;
  device?: "gpu" | "cpu";
  notice: string | null;
}

export interface SpeechPlan {
  chunks: string[];
  reason: string | null;
}

export interface PrivacyPage {
  network: {
    guard: boolean;
    refused: number;
    check: {
      time: number;
      file: string;
      passed: number;
      total: number;
      outside_connections: number;
      looks: number | null;
      failed_looks: number | null;
      wifi_off: boolean;
    } | null;
  };
  locations: { what: string; path: string; exists: boolean }[];
  indexed: { folders: number; files: number; passages: number };
  remembered: { memories: number; notes: number; todos: number };
}

export interface EvaluationPage {
  command: string;
  sections: { title: string; markdown: string; commands: string[]; updated: number | null }[];
}
