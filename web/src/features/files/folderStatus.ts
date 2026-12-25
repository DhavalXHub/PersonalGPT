import type { Folder } from "../../api/types";

function count(n: number, one: string, many: string): string {
  return n === 1 ? `1 ${one}` : `${n.toLocaleString()} ${many}`;
}

/** The line under a folder's path: its state, or what was read from it. */
export function folderStatus(folder: Folder): string {
  if (folder.state === "new") return "Waiting to be read";
  if (folder.state === "indexing") return folder.message ?? "Reading";
  if (folder.state === "error") return folder.message ?? "Could not be read";
  return `${count(folder.indexed_files, "file", "files")}, ${count(folder.passages, "passage", "passages")}`;
}
