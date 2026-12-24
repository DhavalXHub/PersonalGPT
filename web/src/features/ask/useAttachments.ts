import { useCallback, useEffect, useState } from "react";
import { getJson, remove, uploadAttachment } from "../../api/client";
import type { Attachment, AttachmentList } from "../../api/types";

const EMPTY: AttachmentList = { files: [], read_whole: true, inline_chars: 0 };

/** Files dropped into the open conversation. */
export function useAttachments(conversationId: string | null, onError: (message: string) => void) {
  const [list, setList] = useState<{ cid: string | null; value: AttachmentList }>({ cid: null, value: EMPTY });
  const [uploading, setUploading] = useState<string[]>([]);

  const load = useCallback(
    (cid: string) =>
      getJson<AttachmentList>(`/api/conversations/${cid}/attachments`).then(
        (value) => {
          setList({ cid, value });
        },
        (e: unknown) => {
          onError(e instanceof Error ? e.message : "The attached files could not be loaded.");
        },
      ),
    [onError],
  );

  useEffect(() => {
    if (conversationId) void load(conversationId);
  }, [conversationId, load]);

  const add = useCallback(
    async (cid: string, file: File) => {
      setUploading((names) => [...names, file.name]);
      try {
        const saved = await uploadAttachment<Attachment>(cid, file);
        if (saved.state !== "indexed") onError(`${saved.name} could not be read: ${saved.reason ?? "unknown reason"}.`);
      } catch (e) {
        onError(e instanceof Error ? e.message : `${file.name} could not be attached.`);
      } finally {
        setUploading((names) => names.filter((n) => n !== file.name));
        await load(cid);
      }
    },
    [load, onError],
  );

  const drop = useCallback(
    async (cid: string, id: string) => {
      try {
        await remove(`/api/conversations/${cid}/attachments/${id}`);
      } catch (e) {
        onError(e instanceof Error ? e.message : "The file could not be removed.");
      }
      await load(cid);
    },
    [load, onError],
  );

  const current = list.cid === conversationId ? list.value : EMPTY;
  return { files: current.files, readWhole: current.read_whole, uploading, add, drop };
}
