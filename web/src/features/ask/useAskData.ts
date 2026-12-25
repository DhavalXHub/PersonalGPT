import { useCallback, useEffect, useState } from "react";
import { getJson, remove, sendJson } from "../../api/client";
import type { Conversation, ConversationDetail, ModelsResponse, Persona } from "../../api/types";

export function useConversationList(onError: (message: string) => void) {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [query, setQuery] = useState("");

  const refresh = useCallback(async () => {
    try {
      setConversations(await getJson<Conversation[]>(`/api/conversations?q=${encodeURIComponent(query)}`));
    } catch (error) {
      onError(error instanceof Error ? error.message : "Conversations could not be loaded.");
    }
  }, [query, onError]);

  useEffect(() => {
    const timer = window.setTimeout(() => void refresh(), query ? 200 : 0);
    return () => {
      window.clearTimeout(timer);
    };
  }, [refresh, query]);

  const create = useCallback(async (body: Partial<Conversation> = {}) => {
    const conv = await sendJson<Conversation>("POST", "/api/conversations", body);
    await refresh();
    return conv;
  }, [refresh]);

  const update = useCallback(async (id: string, changes: Partial<Conversation>) => {
    await sendJson<Conversation>("PATCH", `/api/conversations/${id}`, changes);
    await refresh();
  }, [refresh]);

  const destroy = useCallback(async (id: string) => {
    await remove(`/api/conversations/${id}`);
    await refresh();
  }, [refresh]);

  return { conversations, query, setQuery, refresh, create, update, destroy };
}

/** The open conversation. While its first answer streams, loading waits until the answer is saved. */
export function useConversation(id: string | null, onError: (message: string) => void, holdLoading: boolean) {
  const [detail, setDetail] = useState<ConversationDetail | null>(null);
  const fail = useCallback(
    (error: unknown) => {
      onError(error instanceof Error ? error.message : "The conversation could not be loaded.");
    },
    [onError],
  );

  const reload = useCallback(async () => {
    if (!id) return;
    try {
      setDetail(await getJson<ConversationDetail>(`/api/conversations/${id}`));
    } catch (error) {
      fail(error);
    }
  }, [id, fail]);

  useEffect(() => {
    if (!id || holdLoading) return;
    let live = true;
    getJson<ConversationDetail>(`/api/conversations/${id}`).then(
      (loaded) => {
        if (live) setDetail(loaded);
      },
      (error: unknown) => {
        if (live) fail(error);
      },
    );
    return () => {
      live = false;
    };
  }, [id, holdLoading, fail]);

  return { detail: id !== null && detail?.id === id ? detail : null, reload };
}

export function useModels(onError: (message: string) => void) {
  const [models, setModels] = useState<ModelsResponse>({ models: [], loaded: [], gpu_busy_with: null });
  useEffect(() => {
    getJson<ModelsResponse>("/api/models").then(setModels, (error: unknown) => {
      onError(error instanceof Error ? error.message : "The list of models could not be loaded.");
    });
  }, [onError]);
  return models;
}

export function usePersonas(onError: (message: string) => void) {
  const [personas, setPersonas] = useState<Persona[]>([]);
  const reload = useCallback(async () => {
    setPersonas(await getJson<Persona[]>("/api/personas"));
  }, []);
  useEffect(() => {
    getJson<Persona[]>("/api/personas").then(setPersonas, (error: unknown) => {
      onError(error instanceof Error ? error.message : "Personas could not be loaded.");
    });
  }, [onError]);
  return { personas, reload };
}
