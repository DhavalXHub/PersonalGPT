import type { ChatEvent } from "./types";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

export class ServerStoppedError extends ApiError {
  constructor() {
    super("The PersonalGPT server is not running. Start it with scripts\\start.ps1, then reload this page.", 0);
  }
}

async function send(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, {
      method,
      credentials: "same-origin",
      headers: body === undefined ? {} : { "content-type": "application/json" },
      body: body === undefined ? null : JSON.stringify(body),
      signal: signal ?? null,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ServerStoppedError();
  }
  if (!response.ok) throw new ApiError(await errorText(response), response.status);
  return response;
}

async function errorText(response: Response): Promise<string> {
  if (response.status === 401) return "Your session expired. Reload the page to continue.";
  const text = await response.text();
  try {
    const parsed = JSON.parse(text) as { detail?: unknown };
    if (typeof parsed.detail === "string") return parsed.detail;
    if (Array.isArray(parsed.detail)) return "Some of the values sent were not accepted.";
  } catch {
    // plain-text error bodies are shown as they are
  }
  return text || `The server answered with status ${response.status}.`;
}

export async function getJson<T>(path: string): Promise<T> {
  return (await send("GET", path)).json() as Promise<T>;
}

export async function sendJson<T>(method: "POST" | "PUT" | "PATCH", path: string, body: unknown): Promise<T> {
  return (await send(method, path, body)).json() as Promise<T>;
}

export async function remove(path: string): Promise<void> {
  await send("DELETE", path);
}

async function upload<T>(path: string, file: Blob, name?: string): Promise<T> {
  const form = new FormData();
  if (name === undefined) form.append("file", file);
  else form.append("file", file, name);
  let response: Response;
  try {
    response = await fetch(path, { method: "POST", body: form, credentials: "same-origin" });
  } catch {
    throw new ServerStoppedError();
  }
  if (!response.ok) throw new ApiError(await errorText(response), response.status);
  return response.json() as Promise<T>;
}

/** POST JSON and return the binary reply, such as spoken audio. */
export async function postForBlob(path: string, body: unknown, signal?: AbortSignal): Promise<Blob> {
  return (await send("POST", path, body, signal)).blob();
}

export function uploadImage(file: File): Promise<{ id: string }> {
  return upload("/api/images", file);
}

export function uploadRestore<T>(file: File): Promise<T> {
  return upload("/api/privacy/restore", file);
}

export function uploadAttachment<T>(conversationId: string, file: File): Promise<T> {
  return upload(`/api/conversations/${conversationId}/attachments`, file);
}

/** POST a body and yield each server-sent event of the streamed reply. */
export async function* streamEvents(path: string, body: unknown, signal: AbortSignal): AsyncGenerator<ChatEvent> {
  const response = await send("POST", path, body, signal);
  if (!response.body) return;
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const line of block.split("\n")) {
        if (line.startsWith("data: ")) yield JSON.parse(line.slice(6)) as ChatEvent;
      }
      boundary = buffer.indexOf("\n\n");
    }
  }
}

export function uploadSpeech<T>(wav: Blob, language: string | null): Promise<T> {
  const query = language ? `?language=${encodeURIComponent(language)}` : "";
  return upload(`/api/speech/transcribe${query}`, wav, "speech.wav");
}
