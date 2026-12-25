import { useCallback, useEffect, useRef, useState } from "react";
import { getJson, remove, sendJson } from "../../api/client";
import type { Folder } from "../../api/types";

const POLL_MS = 1500;

interface FolderList {
  folders: Folder[];
  types: string[];
}

const load = () => getJson<FolderList>("/api/folders");

/** The added folders. While any folder is being read, the list refreshes every 1.5 s. */
export function useFolders() {
  const [folders, setFolders] = useState<Folder[]>([]);
  const [types, setTypes] = useState<string[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<number | null>(null);

  const apply = useCallback((body: FolderList) => {
    setFolders(body.folders);
    setTypes(body.types);
    setError(null);
    setLoaded(true);
  }, []);
  const fail = useCallback((e: unknown) => {
    setError(e instanceof Error ? e.message : "The folders could not be loaded.");
    setLoaded(true);
  }, []);
  const refresh = useCallback(() => load().then(apply, fail), [apply, fail]);

  useEffect(() => {
    load().then(apply, fail);
  }, [apply, fail]);

  const busy = folders.some((f) => f.state === "new" || f.state === "indexing");
  useEffect(() => {
    if (!busy) return;
    timer.current = window.setInterval(() => void refresh(), POLL_MS);
    return () => {
      if (timer.current !== null) window.clearInterval(timer.current);
    };
  }, [busy, refresh]);

  const add = useCallback(
    async (path: string): Promise<"added" | "already"> => {
      const known = new Set(folders.map((f) => f.id));
      const folder = await sendJson<Folder>("POST", "/api/folders", { path });
      await refresh();
      return known.has(folder.id) ? "already" : "added";
    },
    [folders, refresh],
  );

  const rescan = useCallback(
    async (id: string) => {
      await sendJson<Folder>("POST", `/api/folders/${id}/scan`, {});
      await refresh();
    },
    [refresh],
  );

  const drop = useCallback(
    async (id: string) => {
      await remove(`/api/folders/${id}`);
      await refresh();
    },
    [refresh],
  );

  return { folders, types, loaded, error, busy, add, rescan, drop, refresh };
}
